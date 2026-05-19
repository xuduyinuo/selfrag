from __future__ import annotations

import json
import math
import random
import re
import string
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

try:
    from utils.selfrag import (
        CandidateAction,
        SelfRAG,
        STOP_ACTION,
        build_graph_tensors,
        extract_subgraph,
        normalize_string_list,
    )
except ImportError as exc:
    raise ImportError(
        "Failed to import SelfRAG utilities from utils.selfrag. "
        "Run this script from selfrag/workflow or add that directory to PYTHONPATH."
    ) from exc


Action = Tuple[str, str, str]


class RLTrainDataset(Dataset):
    
    def __init__(self, train_file: str) -> None:
        self.train_file = train_file
        self.samples = self._load_samples(train_file)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]

    @staticmethod
    def _load_samples(path: str) -> List[Dict[str, Any]]:
        """
        读取 jsonl/json/parquet 数据。
        """
        file_path = Path(path)
        suffix = file_path.suffix.lower()
        if suffix in {".jsonl", ".parque"}:
            samples = []
            with file_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        samples.append(json.loads(line))
            return samples
        if suffix == ".json":
            with file_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("JSON train_file must contain a list of samples.")
            return data
        if suffix == ".parquet":
            try:
                df = pd.read_parquet(file_path)
            except Exception:
                df = pd.read_parquet(file_path, engine="fastparquet")
            return df.to_dict(orient="records")
        raise ValueError(f"Unsupported train file format: {path}")


def set_seed(seed: int) -> None:
    """固定随机种子，减少采样和训练曲线的偶然波动。"""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_gold_answers(sample: Dict[str, Any]) -> List[str]:
    """
    从样本中取 gold answer 列表。
    """
    answers = sample.get("answer", sample.get("answers"))
    if answers is None:
        answers = sample.get("answer_entities")
    return normalize_string_list(answers)


def get_topic_entities(sample: Dict[str, Any]) -> List[str]:
    """返回问题的起始实体列表，并复用 warm-up 的字符串列表规范化逻辑。"""
    return normalize_string_list(sample.get("topic_entities"))


def load_selfrag_models(
    warmup_ckpt_path: str,
    device: torch.device,
    freeze_gnn: bool = False,
) -> Tuple[SelfRAG, SelfRAG, Dict[str, int], Dict[str, int], Dict[str, Any]]:
    """加载 current_model 和 reference model。

    current_model 是要继续 RL 训练的策略；ref_model 是冻结的 warm-up 策略，
    用于 KL(current || reference) 约束，防止在线 reward 把策略推离太远。
    两个模型来自同一个 checkpoint，保证初始时 KL 约为 0。
    """
    ckpt = torch.load(warmup_ckpt_path, map_location=device)
    entity2id = ckpt["entity2id"]
    relation2id = ckpt["relation2id"]
    hidden_dim = int(ckpt["hidden_dim"])
    num_gnn_layers = int(ckpt["num_gnn_layers"])
    query_vocab_size = int(ckpt.get("query_vocab_size", 50000))
    add_reverse = bool(ckpt.get("add_reverse", True))

    def make_model() -> SelfRAG:
        # 必须使用 checkpoint 中保存的词表大小和模型超参，否则 state_dict 维度会对不上。
        model = SelfRAG(
            num_entities=len(entity2id),
            num_relations=len(relation2id),
            hidden_dim=hidden_dim,
            num_gnn_layers=num_gnn_layers,
            query_vocab_size=query_vocab_size,
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        return model

    current_model = make_model()
    ref_model = make_model()
    # reference model 始终 eval + 冻结。KL 计算中 ref logits 不需要梯度。
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    if freeze_gnn:
        # 冻结图编码器和实体/关系 embedding，只调整策略头/问题编码器/STOP。
        for name, param in current_model.named_parameters():
            if (
                name.startswith("entity_embedding")
                or name.startswith("relation_embedding")
                or name.startswith("gnn_encoder")
            ):
                param.requires_grad = False

    config = {
        "hidden_dim": hidden_dim,
        "num_gnn_layers": num_gnn_layers,
        "query_vocab_size": query_vocab_size,
        "add_reverse": add_reverse,
    }
    return current_model, ref_model, entity2id, relation2id, config


def get_all_neighbor_actions(
    sample: Dict[str, Any],
    current_entity: str,
    entity2id: Dict[str, int],
    relation2id: Dict[str, int],
    add_reverse: bool = True,
) -> List[Action]:
    """枚举当前实体的一跳邻居动作。

    动作形式是 (current_entity, relation, next_entity)。
    """
    actions: List[Action] = []
    seen = set()
    for h, r, t in extract_subgraph(sample)["triples"]:
        candidates = []
        if h == current_entity:
            candidates.append((h, r, t))
        if add_reverse and t == current_entity:
            candidates.append((t, f"reverse_{r}", h))

        for action in candidates:
            src, rel, dst = action
            # RL 阶段使用 warm-up checkpoint 的固定词表。词表外实体/关系无法查 embedding，
            if src not in entity2id or dst not in entity2id or rel not in relation2id:
                continue
            if action not in seen:
                actions.append(action)
                seen.add(action)
    return actions


def _visited_entities(path: Sequence[Action], start_entity: str) -> set:
    """收集当前路径已访问实体，避免回环。"""
    visited = {start_entity}
    for h, _, t in path:
        visited.add(h)
        visited.add(t)
    return visited


def sample_one_path(
    model: SelfRAG,
    sample: Dict[str, Any],
    start_entity: str,
    entity2id: Dict[str, int],
    relation2id: Dict[str, int],
    graph_tensors: Dict[str, Any],
    node_repr: torch.Tensor,
    max_hop: int,
    min_hop: int,
    temperature: float,
    action_top_k: int,
    add_reverse: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """
    从一个起点采样单条路径。
    REINFORCE 算法
    动作采样本身不可导，但被采样动作的 logprob 来自
    current_model 的 logits，因此 logprob 对 current_model 参数有梯度。训练时使用 -advantage * logprob 更新策略。
    """
    current_entity = start_entity
    path: List[Action] = []
    step_infos: List[Dict[str, Any]] = []
    logprob = torch.zeros((), dtype=torch.float32, device=device)
    stopped = False

    for step in range(max_hop):
        # 先取真实图邻居，再根据 min_hop 决定是否允许 STOP。
        actions: List[CandidateAction] = get_all_neighbor_actions(
            sample, current_entity, entity2id, relation2id, add_reverse
        )
        visited = _visited_entities(path, start_entity)
        # 屏蔽会回到已访问实体的动作，避免短环路消耗 hop 和 evidence 长度。
        actions = [
            action for action in actions
            if not (isinstance(action, tuple) and action[2] in visited)
        ]
        if step >= min_hop:
            actions.append(STOP_ACTION)
        elif not actions:
            # 如果还没到 min_hop 但已经无路可走，只能强制 STOP
            actions = [STOP_ACTION]

        # 使用“已编码好的局部图”打分
        logits = model.score_actions_from_encoded(
            question=str(sample.get("question", "")),
            current_entity=current_entity,
            candidate_actions=actions,
            graph_tensors=graph_tensors,
            node_repr=node_repr,
            relation2id=relation2id,
            device=device,
        )

        kept_actions = actions
        kept_logits = logits
        if action_top_k > 0 and logits.numel() > action_top_k:
            # top-k 限制采样空间
            topk = torch.topk(logits, k=action_top_k)
            kept_logits = topk.values
            kept_actions = [actions[int(i)] for i in topk.indices.detach().cpu().tolist()]

        # 温度缩放增加采样多样性，防止过早收敛到 suboptimal 策略。温度过高会导致随机性过大，过低则接近贪心。
        scaled_logits = kept_logits / max(float(temperature), 1e-6)
        dist = torch.distributions.Categorical(logits=scaled_logits)
        chosen_idx = dist.sample()
        chosen_action = kept_actions[int(chosen_idx.detach().cpu())]
        chosen_logprob = dist.log_prob(chosen_idx)
        logprob = logprob + chosen_logprob

        step_infos.append(
            {
                # KL 阶段会基于 current_entity + candidate_actions 重新 forward，
                # 因而这里保存候选动作集合即可。
                "current_entity": current_entity,
                "candidate_actions": kept_actions,
                "current_logits": kept_logits,
                "chosen_action": chosen_action,
                "chosen_logprob": chosen_logprob,
            }
        )

        if chosen_action == STOP_ACTION:
            stopped = True
            break

        h, r, t = chosen_action
        path.append((h, r, t))
        current_entity = t

    return {
        "path": path,
        "logprob": logprob,
        "step_infos": step_infos,
        "end_entity": current_entity,
        "stopped": stopped,
    }


def sample_path_set(
    model: SelfRAG,
    sample: Dict[str, Any],
    entity2id: Dict[str, int],
    relation2id: Dict[str, int],
    num_paths: int,
    max_hop: int,
    min_hop: int,
    temperature: float,
    action_top_k: int,
    add_reverse: bool,
    device: torch.device,
) -> Dict[str, Any]:
    """为一个样本采样一组路径 path_set。

    一个 rollout 包含 num_paths 条路径。多条路径共享同一次图编码 node_repr，
    """
    graph_tensors = build_graph_tensors(
        sample=sample,
        entity2id=entity2id,
        relation2id=relation2id,
        add_reverse=add_reverse,
        device=device,
    )
    if not graph_tensors["local_entity2idx"]:
        # 空子图返回空 path_set
        return {
            "paths": [],
            "logprob": torch.zeros((), dtype=torch.float32, device=device),
            "step_infos": [],
            "end_entities": [],
            "graph_tensors": graph_tensors,
            "node_repr": None,
        }

    topic_entities = [
        e for e in get_topic_entities(sample)
        if e in entity2id and e in graph_tensors["local_entity2idx"]
    ]
    if not topic_entities:
        # topic entity 必须既在全局词表里，也在当前局部图里，否则无法定位当前节点表示。
        return {
            "paths": [],
            "logprob": torch.zeros((), dtype=torch.float32, device=device),
            "step_infos": [],
            "end_entities": [],
            "graph_tensors": graph_tensors,
            "node_repr": None,
        }

    node_repr = model.encode_graph(graph_tensors)
    paths = []
    step_infos = []
    end_entities = []
    logprob = torch.zeros((), dtype=torch.float32, device=device)
    for i in range(num_paths):
        # 多 topic entity 时轮流作为起点
        start_entity = topic_entities[i % len(topic_entities)]
        result = sample_one_path(
            model=model,
            sample=sample,
            start_entity=start_entity,
            entity2id=entity2id,
            relation2id=relation2id,
            graph_tensors=graph_tensors,
            node_repr=node_repr,
            max_hop=max_hop,
            min_hop=min_hop,
            temperature=temperature,
            action_top_k=action_top_k,
            add_reverse=add_reverse,
            device=device,
        )
        paths.append(result["path"])
        step_infos.extend(result["step_infos"])
        end_entities.append(result["end_entity"])
        logprob = logprob + result["logprob"]

    return {
        "paths": paths,
        "logprob": logprob,
        "step_infos": step_infos,
        "end_entities": end_entities,
        "graph_tensors": graph_tensors,
        "node_repr": node_repr,
    }


def linearize_paths(paths: Sequence[Sequence[Action]], max_chars: int = 3000) -> str:
    """
    把路径集合转成生成器可读的文本证据。

    每条路径一行，保留 reverse_ 关系名。max_chars 用于粗略控制 evidence 长度，
    防止 prompt 太长导致生成器显存/延迟不可控。
    """
    lines = []
    for idx, path in enumerate(paths, start=1):
        if not path:
            continue
        pieces = []
        for hop_idx, (h, r, t) in enumerate(path):
            if hop_idx == 0:
                pieces.append(f"{h} --{r}--> {t}")
            else:
                pieces.append(f"--{r}--> {t}")
        lines.append(f"Path {idx}: {' '.join(pieces)}")
    text = "\n".join(lines) if lines else "No valid path."
    return text[:max_chars]


def normalize_answer(text: str) -> str:
    """答案规范化：小写、去标点、压缩空格。"""
    text = str(text).lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    return " ".join(text.split())


def _split_predicted_answers(text: str) -> List[str]:
    """把模型可能输出的多个答案拆开，评分时取最优匹配。"""
    parts = re.split(r"[,;\n]+", str(text))
    return [part.strip() for part in parts if part.strip()] or [str(text).strip()]


def exact_match_score(prediction: str, gold_answers: Sequence[str]) -> float:
    """EM：任一预测片段和任一 gold answer 完全一致即得 1。"""
    preds = [normalize_answer(p) for p in _split_predicted_answers(prediction)]
    golds = [normalize_answer(g) for g in gold_answers]
    return float(any(pred == gold for pred in preds for gold in golds))


def f1_score(prediction: str, gold_answers: Sequence[str]) -> float:
    """基于 token overlap 的 F1，对多个 gold answers 取最大值。"""
    best = 0.0
    preds = [normalize_answer(p).split() for p in _split_predicted_answers(prediction)]
    for pred_tokens in preds:
        for gold in gold_answers:
            gold_tokens = normalize_answer(gold).split()
            common = set(pred_tokens) & set(gold_tokens)
            if not pred_tokens or not gold_tokens:
                score = float(pred_tokens == gold_tokens)
            elif not common:
                score = 0.0
            else:
                overlap = sum(min(pred_tokens.count(tok), gold_tokens.count(tok)) for tok in common)
                precision = overlap / len(pred_tokens)
                recall = overlap / len(gold_tokens)
                score = 2 * precision * recall / max(precision + recall, 1e-12)
            best = max(best, score)
    return best


def answer_score(prediction: str, gold_answers: Sequence[str], metric: str = "f1") -> float:
    """统一答案评分入口。metric 支持 f1/em。"""
    if metric == "em":
        return exact_match_score(prediction, gold_answers)
    if metric == "f1":
        return f1_score(prediction, gold_answers)
    raise ValueError(f"Unsupported reward metric: {metric}")


def _duplicate_ratio(paths: Sequence[Sequence[Action]]) -> float:
    """
    估计路径集合中的重复程度。

    同时考虑实体/关系重复和整条路径重复。
    """
    items = []
    path_keys = []
    for path in paths:
        path_keys.append(tuple(path))
        for h, r, t in path:
            items.extend([h, r, t])
    total = len(items) + len(path_keys)
    if total == 0:
        return 0.0
    duplicate_count = (len(items) - len(set(items))) + (len(path_keys) - len(set(path_keys)))
    return duplicate_count / max(total, 1)


def compute_reward(
    generator_answer: str,
    gold_answers: Sequence[str],
    baseline_score: float,
    evidence_text: str,
    path_set: Dict[str, Any],
    answer_entities: Sequence[str],
    reward_metric: str,
    use_baseline: bool,
    lambda_token: float,
    lambda_dup: float,
    gamma_answer_hit: float,
) -> Dict[str, float]:
    """
    计算最终 reward。

    final_reward = answer_reward - token_penalty - dup_penalty + structure_bonus

    """
    raw_score = answer_score(generator_answer, gold_answers, reward_metric)
    answer_reward = raw_score - baseline_score if use_baseline else raw_score
    token_count = len(evidence_text.split())
    dup_ratio = _duplicate_ratio(path_set.get("paths", []))
    answer_entity_set = set(answer_entities)
    answer_hit = float(any(end in answer_entity_set for end in path_set.get("end_entities", [])))
    final_reward = (
        answer_reward
        - lambda_token * token_count
        - lambda_dup * dup_ratio
        + gamma_answer_hit * answer_hit
    )
    return {
        "final_reward": float(final_reward),
        "raw_score": float(raw_score),
        "token_cost": float(token_count),
        "dup_cost": float(dup_ratio),
        "structure_bonus": float(answer_hit),
    }


def compute_kl_for_step_infos(
    current_model: SelfRAG,
    ref_model: SelfRAG,
    sample: Dict[str, Any],
    step_infos: Sequence[Dict[str, Any]],
    relation2id: Dict[str, int],
    current_graph_tensors: Dict[str, Any],
    current_node_repr: torch.Tensor,
    ref_graph_tensors: Dict[str, Any],
    ref_node_repr: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """计算 KL(current_policy || reference_policy)。

    采样时保存的 logits 只对应当时的 forward。这里重新用 current_model forward，
    让 KL 项对当前参数有梯度；ref_model forward 包在 no_grad 中，只作为固定参考。
    """
    if not step_infos:
        return torch.zeros((), dtype=torch.float32, device=device)

    kl_values = []
    question = str(sample.get("question", ""))
    for info in step_infos:
        current_entity = info["current_entity"]
        candidate_actions = info["candidate_actions"]
        # current_logits 需要梯度，因为 KL 会作为 loss 的一部分反向传播到 current_model。
        current_logits = current_model.score_actions_from_encoded(
            question=question,
            current_entity=current_entity,
            candidate_actions=candidate_actions,
            graph_tensors=current_graph_tensors,
            node_repr=current_node_repr,
            relation2id=relation2id,
            device=device,
        )
        with torch.no_grad():
            # reference 分布固定，不更新参数。
            ref_logits = ref_model.score_actions_from_encoded(
                question=question,
                current_entity=current_entity,
                candidate_actions=candidate_actions,
                graph_tensors=ref_graph_tensors,
                node_repr=ref_node_repr,
                relation2id=relation2id,
                device=device,
            )
        current_log_probs = F.log_softmax(current_logits, dim=-1)
        current_probs = current_log_probs.exp()
        ref_log_probs = F.log_softmax(ref_logits, dim=-1)
        # KL(p || q) = sum p(a) * (log p(a) - log q(a))。
        kl_values.append(torch.sum(current_probs * (current_log_probs - ref_log_probs)))

    return torch.stack(kl_values).mean()


def safe_mean(values: Sequence[float]) -> float:
    """空列表安全均值，主要用于日志。"""
    return float(sum(values) / len(values)) if values else 0.0


def tensor_mean(values: Sequence[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Tensor 列表均值；空列表返回设备上的 0 标量。"""
    if not values:
        return torch.zeros((), dtype=torch.float32, device=device)
    return torch.stack(values).mean()


def has_nonempty_subgraph(sample: Dict[str, Any]) -> bool:
    """判断样本是否有可检索子图。"""
    return bool(extract_subgraph(sample)["triples"])
