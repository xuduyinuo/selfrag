import argparse
import random
from typing import Any, Dict, List, Sequence, Union

import torch
import torch.nn.functional as F
from tqdm import tqdm

from utils.selfrag import (
    Action,
    SelfRAG,
    STOP_ACTION,
    build_graph_tensors,
    build_vocab,
    candidate_to_string,
    find_action_index,
    get_candidate_actions,
    normalize_expert_action,
    normalize_string_list,
    parse_maybe_list,
)
from utils.warmup_utils import (
    DEFAULT_CHECKPOINT_DIR,
    WarmupDataset,
    build_timestamped_save_path,
    set_seed,
)


def train(args: argparse.Namespace) -> None:
    """
    warm-up 训练。

    - 外层遍历 sample
    - 每个 sample 编码一次局部图
    - 内层遍历该 sample 的 action_labels
    - 对每个 action_label 做一次候选动作分类
    """
    set_seed(args.seed)
    # 选择cuda 或 cpu
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dataset = WarmupDataset(args.train_file)
    if args.max_samples is not None:
        # 调试最大样本选择
        dataset.samples = dataset.samples[:args.max_samples]
    entity2id, relation2id = build_vocab(dataset.samples, add_reverse=args.add_reverse)

    model = SelfRAG(
        num_entities=len(entity2id),
        num_relations=len(relation2id),
        hidden_dim=args.hidden_dim,
        num_gnn_layers=args.num_gnn_layers,
        query_vocab_size=args.query_vocab_size,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"Loaded samples: {len(dataset)}")
    print(f"Entities: {len(entity2id)}")
    print(f"Relations: {len(relation2id)}")
    print(f"Device: {device}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        sample_indices = list(range(len(dataset)))
        # 按样本打乱，而不是按 action step 打乱；同一样本内共享一次 GNN 编码。
        random.shuffle(sample_indices)

        total_loss = 0.0
        updated_samples = 0
        valid_steps = 0
        skipped_steps = 0

        progress = tqdm(
            sample_indices,
            desc=f"Epoch {epoch}/{args.epochs}",
            dynamic_ncols=True,
        )
        for step_idx, sample_idx in enumerate(progress, start=1):
            sample = dataset[sample_idx]
            action_labels = parse_maybe_list(sample.get("action_labels"))
            if not action_labels:
                # 没有监督动作的样本不需要构图，提前跳过能节省大量时间。
                continue
            # 构建当前样本的局部图张量，包括 edge_index/edge_type/node_ids/local_entity2idx。
            graph_tensors = build_graph_tensors(
                sample=sample,
                entity2id=entity2id,
                relation2id=relation2id,
                add_reverse=args.add_reverse,
                device=device,
            )

            optimizer.zero_grad(set_to_none=True)
            # 一个样本只编码一次图，后续每个 action label 共享 node_repr。
            node_repr = model.encode_graph(graph_tensors)
            losses = []

            for label in action_labels:
                if not isinstance(label, dict):
                    skipped_steps += 1
                    continue
                current_entity = str(label.get("current_entity", "")).strip()
                expert_action_raw = label.get("expert_action", label.get("action"))
                expert_action = normalize_expert_action(expert_action_raw)
                if not current_entity or expert_action is None:
                    skipped_steps += 1
                    continue

                # 当前实体处动态枚举候选动作。候选动作不预存在数据里，
                candidate_actions = get_candidate_actions(
                    sample=sample,
                    current_entity=current_entity,
                    add_reverse=args.add_reverse,
                )
                target_id = find_action_index(candidate_actions, expert_action)
                if target_id is None:
                    # gold path 方向和当前 candidate 枚举不一致时跳过该监督步，避免单条坏数据中断整个训练。
                    skipped_steps += 1
                    print(
                        "warning: expert_action not found; "
                        f"sample_id={sample.get('id', '')} "
                        f"current_entity={current_entity} "
                        f"expert_action={candidate_to_string(expert_action)}"
                    )
                    continue

                # logits [num_candidate_actions]。
                logits = model.score_actions_from_encoded(
                    question=str(sample.get("question", "")),
                    current_entity=current_entity,
                    candidate_actions=candidate_actions,
                    graph_tensors=graph_tensors,
                    node_repr=node_repr,
                    relation2id=relation2id,
                    device=device,
                )
                # CrossEntropyLoss 输入要求 [batch, num_classes]
                target = torch.tensor([target_id], dtype=torch.long, device=device)
                loss = F.cross_entropy(logits.unsqueeze(0), target)
                losses.append(loss)
                valid_steps += 1

            if not losses:
                continue

            # 对同一个 sample 内的所有有效 action step 求平均，避免长路径样本权重过大。
            sample_loss = torch.stack(losses).mean()
            sample_loss.backward()
            if args.grad_clip > 0:
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            total_loss += float(sample_loss.detach().cpu())
            updated_samples += 1
            if step_idx % args.log_every == 0:
                running_hit_rate = valid_steps / max(valid_steps + skipped_steps, 1)
                running_loss = total_loss / max(updated_samples, 1)
                progress.set_postfix(
                    loss=f"{running_loss:.4f}",
                    valid=valid_steps,
                    skipped=skipped_steps,
                    hit=f"{running_hit_rate:.3f}",
                )

        attempted_steps = valid_steps + skipped_steps
        hit_rate = valid_steps / attempted_steps if attempted_steps > 0 else 0.0
        avg_loss = total_loss / max(updated_samples, 1)
       
        print(
            f"epoch={epoch} "
            f"average_loss={avg_loss:.6f} "
            f"valid_action_steps={valid_steps} "
            f"skipped_action_steps={skipped_steps} "
            f"expert_action_hit_rate={hit_rate:.4f}"
        )

        # 每个 epoch 后做少量评估看模型是否能走到答案实体。
        run_greedy_eval(
            model=model,
            samples=dataset.samples,
            entity2id=entity2id,
            relation2id=relation2id,
            max_hop=args.max_hop,
            device=device,
            add_reverse=args.add_reverse,
            num_examples=args.eval_examples,
        )

    save_path = build_timestamped_save_path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    # 保存模型权重和词表。后续推理必须使用同一份 entity2id/relation2id。
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "entity2id": entity2id,
            "relation2id": relation2id,
            "hidden_dim": args.hidden_dim,
            "num_gnn_layers": args.num_gnn_layers,
            "add_reverse": args.add_reverse,
            "query_vocab_size": args.query_vocab_size,
            "stage": "warmup",
        },
        save_path,
    )
    print(f"Saved checkpoint to {save_path}")


@torch.no_grad()
def greedy_search(
    model: SelfRAG,
    sample: Dict[str, Any],
    entity2id: Dict[str, int],
    relation2id: Dict[str, int],
    max_hop: int,
    device: Union[str, torch.device],
    add_reverse: bool = False,
) -> List[Action]:
    """用当前策略做贪心路径搜索。

    从第一个 topic_entity 出发，每一步选择 logits 最大的动作：
    - 如果选中 STOP，则停止
    - 否则把三元组加入 path，并跳到 tail entity

    返回预测路径，不直接返回 logits，便于在 epoch 末尾打印可读结果。
    """
    model.eval()
    topic_entities = normalize_string_list(sample.get("topic_entities"))
    if not topic_entities:
        return []

    current_entity = topic_entities[0]
    path: List[Action] = []
    # 推理时同样只编码一次局部图。
    graph_tensors = build_graph_tensors(
        sample=sample,
        entity2id=entity2id,
        relation2id=relation2id,
        add_reverse=add_reverse,
        device=device,
    )
    node_repr = model.encode_graph(graph_tensors)

    for _ in range(max_hop):
        # 当前实体没有出边也没关系，candidate_actions 至少包含 STOP。
        candidate_actions = get_candidate_actions(
            sample=sample,
            current_entity=current_entity,
            add_reverse=add_reverse,
        )
        logits = model.score_actions_from_encoded(
            question=str(sample.get("question", "")),
            current_entity=current_entity,
            candidate_actions=candidate_actions,
            graph_tensors=graph_tensors,
            node_repr=node_repr,
            relation2id=relation2id,
            device=device,
        )
        best_idx = int(torch.argmax(logits).item())
        best_action = candidate_actions[best_idx]
        if best_action == STOP_ACTION:
            break
        # 普通动作格式为 (head, relation, tail)，跳转到 tail。
        path.append(best_action)
        current_entity = best_action[2]

    return path


def run_greedy_eval(
    model: SelfRAG,
    samples: Sequence[Dict[str, Any]],
    entity2id: Dict[str, int],
    relation2id: Dict[str, int],
    max_hop: int,
    device: Union[str, torch.device],
    add_reverse: bool,
    num_examples: int,
) -> None:
    """
    随机抽样评估 num_examples 个样本，打印模型的 greedy 路径和最终停留实体，以及它们是否命中 gold answer_entities。

    """
    if num_examples <= 0 or not samples:
        return
    eval_samples = random.sample(list(samples), k=min(num_examples, len(samples)))
    for sample in eval_samples:
        try:
            path = greedy_search(
                model=model,
                sample=sample,
                entity2id=entity2id,
                relation2id=relation2id,
                max_hop=max_hop,
                device=device,
                add_reverse=add_reverse,
            )
        except KeyError as exc:
            print(f"greedy_eval skipped sample_id={sample.get('id', '')}: {exc}")
            continue

        answer_entities = normalize_string_list(sample.get("answer_entities"))
        predicted_end = path[-1][2] if path else (
            normalize_string_list(sample.get("topic_entities")) or [""]
        )[0]
        # 简单判断最终停留实体是否属于 gold answer_entities。
        hit = predicted_end in set(answer_entities)
        print("greedy_eval")
        print(f"  question: {sample.get('question', '')}")
        print(f"  gold answer_entities: {answer_entities}")
        print(f"  predicted path: {[list(edge) for edge in path]}")
        print(f"  predicted end entity: {predicted_end}")
        print(f"  hit answer_entities: {hit}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SelfRAG warm-up policy.")
    parser.add_argument(
        "--train_file",
        default="/home/being/code/xudu/selfrag/datasets/webqsp/processed/warmup_data.parquet",
        help="Warm-up data file. Supports jsonl, json, and parquet.",
    )
    parser.add_argument(
        "--save_path",
        default=DEFAULT_CHECKPOINT_DIR,
        help=(
            "Checkpoint directory or .pt path. The final file name is always "
            "train_warmup_{timestamp}.pt."
        ),
    )
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_gnn_layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--add_reverse", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_hop", type=int, default=3)
    parser.add_argument("--eval_examples", type=int, default=3)
    parser.add_argument("--query_vocab_size", type=int, default=50000)
    parser.add_argument(
        "--log_every",
        type=int,
        default=10,
        help="Update tqdm postfix every N visited samples.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional debug limit for the number of loaded samples.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    # Example:
    # python selfrag/workflow/train_warmup.py \
    #   --train_file /home/being/code/xudu/selfrag/datasets/webqsp/processed/warmup_data.parquet \
    #   --save_path /home/being/code/xudu/selfrag/checkpoints/selfrag_warmup.pt \
    #   --hidden_dim 128 \
    #   --num_gnn_layers 2 \
    #   --lr 1e-4 \
    #   --epochs 5 \
    #   --add_reverse \
    #   --device cuda
    train(parse_args())
