from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm

from utils.rl_generator import LocalQwenGenerator
from utils.rl_utils import (
    RLTrainDataset,
    answer_score,
    build_graph_tensors,
    compute_kl_for_step_infos,
    compute_reward,
    get_gold_answers,
    get_topic_entities,
    has_nonempty_subgraph,
    linearize_paths,
    load_selfrag_models,
    normalize_string_list,
    safe_mean,
    sample_path_set,
    set_seed,
    tensor_mean,
)



def load_baseline_cache(path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """
    加载 baseline cache。

    baseline 是 M(question) 的答案分数，不依赖当前路径策略
    """
    if not path:
        return {}
    cache_path = Path(path)
    if not cache_path.exists():
        return {}
    with cache_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("baseline_cache_file must contain a JSON object.")
    return data


def save_baseline_cache(path: Optional[str], cache: Dict[str, Dict[str, Any]]) -> None:
    """保存 baseline cache 到磁盘。"""
    if not path:
        return
    cache_path = Path(path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def get_baseline_score(
    sample: Dict[str, Any],
    gold_answers: List[str],
    generator: LocalQwenGenerator,
    cache: Dict[str, Dict[str, Any]],
    reward_metric: str,
) -> float:
    """计算一个样本的 baseline score。

    use_baseline=True 时 reward = path_score - baseline_score。
    baseline_answer 不带evidence，因此它衡量“生成器裸答”的水平；RL 奖励就变成路径 evidence 带来的增益。
    """
    sample_id = str(sample.get("id", ""))
    if sample_id in cache and reward_metric in cache[sample_id]:
        return float(cache[sample_id][reward_metric])

    # baseline 调用不构建梯度，LocalQwenGenerator 内部也处于 inference_mode。
    answer = generator.generate_answer(str(sample.get("question", "")), evidence=None)
    score = answer_score(answer, gold_answers, reward_metric)
    cache[sample_id] = {
        **cache.get(sample_id, {}),
        "answer": answer,
        reward_metric: score,
    }
    return float(score)


def save_checkpoint(
    save_path: Path,
    current_model: torch.nn.Module,
    entity2id: Dict[str, int],
    relation2id: Dict[str, int],
    config: Dict[str, Any],
    args: argparse.Namespace,
    global_step: Optional[int] = None,
) -> None:
    """
    保存RL checkpoint。
    """
    path = Path(save_path)
    if global_step is not None:
        # 中间 checkpoint 在同一时间戳文件名后追加 step，方便和最终模型对应。
        path = path.with_name(f"{path.stem}_step{global_step}{path.suffix}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": current_model.state_dict(),
            "entity2id": entity2id,
            "relation2id": relation2id,
            "hidden_dim": config["hidden_dim"],
            "num_gnn_layers": config["num_gnn_layers"],
            "query_vocab_size": config.get("query_vocab_size", 50000),
            "add_reverse": config["add_reverse"],
            "stage": "online_rl",
            "args": vars(args),
        },
        path,
    )


def build_timestamped_save_path(save_path: str) -> Path:
    """
    生成 train_rl_{时间戳}.pt 保存路径。
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"train_rl_{timestamp}.pt"
    path = Path(save_path)
    if path.suffix == ".pt":
        return path.parent / filename
    return path / filename


def build_generator(args: argparse.Namespace) -> LocalQwenGenerator:
    """根据命令行参数构造冻结生成器。"""
    return LocalQwenGenerator(
        backend=args.generator_backend,
        model_path=args.generator_model_path,
        base_url=args.generator_base_url,
        model_name=args.generator_model_name,
        api_key=args.generator_api_key,
        max_new_tokens=args.generator_max_new_tokens,
        temperature=args.generator_temperature,
        top_p=args.generator_top_p,
        torch_dtype=args.generator_torch_dtype,
    )


def _advantages(rewards: List[float], device: torch.device) -> torch.Tensor:
    """组内 advantage normalization。

    同一个样本的多个 rollout 共享问题和 gold answer，reward 尺度更可比。对组内
    reward 标准化可以降低 REINFORCE 方差。如果 reward 完全相同，则退化为
    rewards - mean，避免除零。
    """
    rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
    if rewards_tensor.numel() <= 1:
        return rewards_tensor
    std = rewards_tensor.std(unbiased=False)
    if float(std.detach().cpu()) < 1e-6:
        return rewards_tensor - rewards_tensor.mean()
    return (rewards_tensor - rewards_tensor.mean()) / (std + 1e-6)


def train_online_rl(args: argparse.Namespace) -> None:
    """ RL 主训练循环。"""
    set_seed(args.seed)
    # 设备选择
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu" and args.generator_backend == "hf":
        print("Warning: local 7B generator on CPU will be very slow; GPU is recommended.")

    # RL 阶段读取 warmup_data
    dataset = RLTrainDataset(args.train_file)

    if args.max_samples is not None:
        # 小样本调试：方便先确认采样、生成器调用、reward 和反传链路能跑通。
        dataset.samples = dataset.samples[: args.max_samples]

    # current_model 可训练；ref_model 冻结，只用于 KL 参考分布。
    current_model, ref_model, entity2id, relation2id, config = load_selfrag_models(
        args.warmup_ckpt,
        device=device,
        freeze_gnn=args.freeze_gnn,
    )

    current_model.train()
    # 优化器只接收 requires_grad=True 的参数。freeze_gnn=True 时不会更新 GNN/embedding。
    optimizer = torch.optim.AdamW(
        [p for p in current_model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # 生成器参数固定，reward 来自生成结果的 F1
    generator = build_generator(args)
    baseline_cache = load_baseline_cache(args.baseline_cache_file)
    save_path = build_timestamped_save_path(args.save_path)
    add_reverse = bool(config["add_reverse"])
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        indices = list(range(len(dataset)))
        # 每个 epoch 打乱样本顺序，避免在线采样长期看到固定难度顺序。
        random.shuffle(indices)
        progress = tqdm(indices, desc=f"RL Epoch {epoch}/{args.epochs}", dynamic_ncols=True)

        for sample_idx in progress:
            sample = dataset[sample_idx]
            gold_answers = get_gold_answers(sample)
            topic_entities = get_topic_entities(sample)
            # 没有起点、答案或图边时，无法形成有效在线 RL 样本, 跳过训练
            if not topic_entities or not gold_answers or not has_nonempty_subgraph(sample):
                continue

            # 这些列表保存同一个样本下多个 rollout 的结果，用于组内 advantage 和日志。
            rewards: List[float] = []
            logprobs: List[torch.Tensor] = []
            kl_values: List[torch.Tensor] = []
            raw_scores: List[float] = []
            baseline_scores: List[float] = []
            path_lens: List[float] = []
            stop_flags: List[float] = []
            answer_hits: List[float] = []
            last_answer = ""
            last_evidence = ""

            try:
                for _ in range(args.num_rollouts):
                    # 一个 rollout = 从 topic_entities 出发采样 num_paths 条路径。
                    # path_set["logprob"] 是所有路径动作 logprob 之和，保留梯度。
                    path_set = sample_path_set(
                        model=current_model,
                        sample=sample,
                        entity2id=entity2id,
                        relation2id=relation2id,
                        num_paths=args.num_paths,
                        max_hop=args.max_hop,
                        min_hop=args.min_hop,
                        temperature=args.temperature,
                        action_top_k=args.action_top_k,
                        add_reverse=add_reverse,
                        device=device,
                    )
                    # 把结构化路径转成文本证据，交给模型回答。
                    evidence = linearize_paths(path_set["paths"], args.max_evidence_chars)
                    last_evidence = evidence

                    try:
                        # 生成器调用可能因为服务超时、显存不足等失败；失败时给空答案，
                        generator_answer = generator.generate_answer(
                            str(sample.get("question", "")),
                            evidence=evidence,
                        )
                    except Exception as exc:
                        print(f"Generator call failed for sample {sample.get('id', '')}: {exc}")
                        generator_answer = ""
                    last_answer = generator_answer

                    if args.use_baseline:
                        try:
                            # baseline 是无 evidence 答案分数；缓存后同一样本不会重复生成。
                            baseline_score = get_baseline_score(
                                sample, gold_answers, generator, baseline_cache, args.reward_metric
                            )
                        except Exception as exc:
                            print(f"Baseline call failed for sample {sample.get('id', '')}: {exc}")
                            baseline_score = 0.0
                    else:
                        baseline_score = 0.0

                    # reward 是 Python float，不需要梯度。策略梯度通过 logprob 承载。
                    reward_info = compute_reward(
                        generator_answer=generator_answer,
                        gold_answers=gold_answers,
                        baseline_score=baseline_score,
                        evidence_text=evidence,
                        path_set=path_set,
                        answer_entities=normalize_string_list(sample.get("answer_entities")),
                        reward_metric=args.reward_metric,
                        use_baseline=args.use_baseline,
                        lambda_token=args.lambda_token,
                        lambda_dup=args.lambda_dup,
                        gamma_answer_hit=args.gamma_answer_hit,
                    )
                    rewards.append(reward_info["final_reward"])
                    raw_scores.append(reward_info["raw_score"])
                    baseline_scores.append(baseline_score)
                    logprobs.append(path_set["logprob"])
                    path_lens.append(
                        safe_mean([float(len(path)) for path in path_set.get("paths", [])])
                    )
                    answer_hits.append(reward_info["structure_bonus"])
                    stop_flags.append(
                        float(any(info.get("chosen_action") == "STOP" for info in path_set["step_infos"]))
                    )

                    if path_set["graph_tensors"] is None or path_set["node_repr"] is None:
                        # 空 path_set 没有可计算 KL 的动作分布，返回 0 KL。
                        kl_values.append(torch.zeros((), dtype=torch.float32, device=device))
                        continue
                    with torch.no_grad():
                        # ref_model 冻结；这里预先编码 reference 图表示，KL 函数里再逐步打分。
                        ref_graph_tensors = build_graph_tensors(
                            sample=sample,
                            entity2id=entity2id,
                            relation2id=relation2id,
                            add_reverse=add_reverse,
                            device=device,
                        )
                        ref_node_repr = ref_model.encode_graph(ref_graph_tensors)
                    # KL 对 current_model 有梯度，对 ref_model 无梯度。
                    kl = compute_kl_for_step_infos(
                        current_model=current_model,
                        ref_model=ref_model,
                        sample=sample,
                        step_infos=path_set["step_infos"],
                        relation2id=relation2id,
                        current_graph_tensors=path_set["graph_tensors"],
                        current_node_repr=path_set["node_repr"],
                        ref_graph_tensors=ref_graph_tensors,
                        ref_node_repr=ref_node_repr,
                        device=device,
                    )
                    kl_values.append(kl)

                if not rewards:
                    continue
                if not any(lp.requires_grad for lp in logprobs) and not any(
                    kl.requires_grad for kl in kl_values
                ):
                    # 极端情况下所有 rollout 都是强制 STOP/空路径，没有可训练信号。
                    continue

                advantages = _advantages(rewards, device)
                logprob_tensor = torch.stack(logprobs)
                # REINFORCE: 最大化 advantage * logprob，写成最小化 -advantage * logprob。
                # advantage.detach() 避免把 reward 标准化过程纳入计算图。
                loss_pg = torch.mean(-advantages.detach() * logprob_tensor)
                loss_kl = tensor_mean(kl_values, device)
                loss = loss_pg + args.beta_kl * loss_kl
                # 梯度累积时先除以累积步数，保持等效学习率稳定。
                loss = loss / max(args.gradient_accumulation_steps, 1)
                loss.backward()

                global_step += 1
                if global_step % args.gradient_accumulation_steps == 0:
                    if args.grad_clip > 0:
                        #RL reward 噪声较大，梯度裁剪可以减少偶发大更新。
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in current_model.parameters() if p.requires_grad],
                            args.grad_clip,
                        )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                if global_step % args.log_every == 0:
                    # 日志里 raw_score 是生成答案质量，reward 是扣除 baseline/惩罚后的优化目标。
                    progress.set_postfix(
                        reward=f"{safe_mean(rewards):.4f}",
                        raw=f"{safe_mean(raw_scores):.4f}",
                        kl=f"{float(loss_kl.detach().cpu()):.4f}",
                        loss=f"{float((loss_pg + args.beta_kl * loss_kl).detach().cpu()):.4f}",
                    )
                    print(
                        "\n"
                        f"epoch={epoch} step={global_step} "
                        f"avg_reward={safe_mean(rewards):.4f} "
                        f"avg_raw_score={safe_mean(raw_scores):.4f} "
                        f"avg_baseline_score={safe_mean(baseline_scores):.4f} "
                        f"avg_advantage={float(advantages.mean().detach().cpu()):.4f} "
                        f"loss_pg={float(loss_pg.detach().cpu()):.4f} "
                        f"loss_kl={float(loss_kl.detach().cpu()):.4f} "
                        f"total_loss={float((loss_pg + args.beta_kl * loss_kl).detach().cpu()):.4f} "
                        f"avg_path_len={safe_mean(path_lens):.2f} "
                        f"avg_num_paths={args.num_paths:.2f} "
                        f"avg_kl={float(loss_kl.detach().cpu()):.4f} "
                        f"stop_ratio={safe_mean(stop_flags):.4f} "
                        f"answer_entity_hit_ratio={safe_mean(answer_hits):.4f}\n"
                        f"generator_answer={last_answer[:300]}\n"
                        f"evidence={last_evidence[:500]}"
                    )

                if args.save_every > 0 and global_step % args.save_every == 0:
                    # 开启 save_every，避免生成器运行中断后丢失进度。
                    save_checkpoint(
                        save_path,
                        current_model,
                        entity2id,
                        relation2id,
                        config,
                        args,
                        global_step=global_step,
                    )
                    save_baseline_cache(args.baseline_cache_file, baseline_cache)

            except torch.cuda.OutOfMemoryError:
                # 可能来自本地生成器或路径/rollout 设置过大。清理后继续下一个样本。
                print("CUDA OOM during RL step. Try smaller --num_rollouts/--num_paths or CPU.")
                optimizer.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

    if global_step % args.gradient_accumulation_steps != 0:
        # 如果最后还有未 step 的累积梯度，训练结束前补一次 optimizer.step()。
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in current_model.parameters() if p.requires_grad],
                args.grad_clip,
            )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    # 保存最终模型和 baseline cache。生成器本身不保存，因为它不参与训练。
    save_checkpoint(save_path, current_model, entity2id, relation2id, config, args)
    save_baseline_cache(args.baseline_cache_file, baseline_cache)
    print(f"Saved online RL checkpoint to {save_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    """
    命令行参数定义。
    """
    parser = argparse.ArgumentParser(description="SelfRAG online RL training.")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--warmup_ckpt", type=str, required=True)
    parser.add_argument("--save_path", type=str, default="checkpoints")
    parser.add_argument("--generator_backend", choices=["hf", "openai_api"], default="hf")
    parser.add_argument(
        "--generator_model_path",
        type=str,
        default="/home/being/code/xudu/GraphRAG-R1/models/Qwen2.5-7B-Instruct",
    )
    parser.add_argument("--generator_base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--generator_model_name", type=str, default="Qwen2.5-7B-Instruct")
    parser.add_argument("--generator_api_key", type=str, default="EMPTY")
    parser.add_argument("--generator_max_new_tokens", type=int, default=64)
    parser.add_argument("--generator_temperature", type=float, default=0.0)
    parser.add_argument("--generator_top_p", type=float, default=1.0)
    parser.add_argument("--generator_torch_dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--num_rollouts", type=int, default=4)
    parser.add_argument("--num_paths", type=int, default=3)
    parser.add_argument("--max_hop", type=int, default=3)
    parser.add_argument("--min_hop", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--action_top_k", type=int, default=32)
    parser.add_argument("--beta_kl", type=float, default=0.05)
    parser.add_argument("--lambda_token", type=float, default=0.001)
    parser.add_argument("--lambda_dup", type=float, default=0.05)
    parser.add_argument("--gamma_answer_hit", type=float, default=0.0)
    parser.add_argument("--max_evidence_chars", type=int, default=3000)
    parser.add_argument("--use_baseline", action="store_true")
    parser.add_argument("--baseline_cache_file", type=str, default=None)
    parser.add_argument("--reward_metric", choices=["f1", "em"], default="f1")
    parser.add_argument("--freeze_gnn", action="store_true", default=True)
    parser.add_argument("--no_freeze_gnn", action="store_false", dest="freeze_gnn")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    return parser


if __name__ == "__main__":
    train_online_rl(build_arg_parser().parse_args())
