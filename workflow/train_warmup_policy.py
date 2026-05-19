import argparse
import json
import os
import random
import re
from typing import Dict, List, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# 一个 action 用三元组表示：(head_entity, relation, tail_entity)
Action = Tuple[str, str, str]


def set_seed(seed: int = 42):
    # 固定 Python 随机种子，保证负采样和 train/dev 切分尽量可复现。
    random.seed(seed)
    # 固定 PyTorch CPU 随机种子。
    torch.manual_seed(seed)
    # 固定 PyTorch CUDA 随机种子；无 GPU 时调用也不会影响 CPU 运行。
    torch.cuda.manual_seed_all(seed)


def simple_tokenize(text: str) -> List[str]:
    # 统一转小写，降低同一个词因为大小写不同被分成多个 id 的概率。
    text = text.lower()
    # 用一个简单正则切分英文、数字和下划线 token。
    return re.findall(r"[a-zA-Z0-9_]+", text)


def action_to_tuple(action) -> Action:
    # 如果已经是 tuple，直接返回，方便内部代码复用。
    if isinstance(action, tuple):
        return action
    # JSON 读出来的 action 通常是 list，这里转成 tuple，便于后续放入 set 做匹配。
    if isinstance(action, list) and len(action) == 3:
        return tuple(action)
    # 其他格式都不是合法 action，直接报错暴露数据问题。
    raise ValueError(f"Invalid action format: {action}")


def load_action_steps(path: str) -> List[Dict[str, Any]]:
    """
    读取你当前的 json 格式：
    [
      {
        "id": "...",
        "question": "...",
        "action_supervision": [
          {
            "question": "...",
            "et": "...",
            "candidate_actions": [...],
            "positive_action": [...]
          }
        ]
      }
    ]
    """
    # 读取 action supervision 数据文件。
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # steps 中每个元素对应一个可训练的决策步，而不是一个完整问题样本。
    steps = []
    for sample in data:
        # 保留 sample_id，便于后续排查某个训练步来自哪个原始样本。
        sample_id = sample.get("id", "")
        for step in sample.get("action_supervision", []):
            # 候选动作全部转为 tuple，保证后续集合运算和 mask 判断稳定。
            candidate_actions = [
                action_to_tuple(a) for a in step["candidate_actions"]
            ]

            # 兼容 positive_action 和 positive_actions 两种格式
            if "positive_actions" in step:
                # 多个正动作的情况：每个正动作都可以被模型视为正确答案。
                positive_actions = [
                    action_to_tuple(a) for a in step["positive_actions"]
                ]
            else:
                # 单个正动作的情况：包装成 list，统一后续处理逻辑。
                positive_actions = [
                    action_to_tuple(step["positive_action"])
                ]

            # 过滤异常样本：正动作必须出现在候选动作中
            candidate_set = set(candidate_actions)
            positive_actions = [a for a in positive_actions if a in candidate_set]

            # 没有候选动作或没有有效正动作时，这一步无法训练，跳过。
            if len(candidate_actions) == 0 or len(positive_actions) == 0:
                continue

            # 保存训练所需字段；不存在的辅助字段使用默认值。
            steps.append({
                "sample_id": sample_id,
                "question": step["question"],
                "q_entity": step.get("q_entity", []),
                "a_entity": step.get("a_entity", []),
                "e0": step.get("e0", None),
                "et": step["et"],
                "hop": step.get("hop", 0),
                "path_id": step.get("path_id", 0),
                "candidate_actions": candidate_actions,
                "positive_actions": positive_actions,
            })

    return steps


def build_vocabs(steps: List[Dict[str, Any]]):
    # 构建问题词表、实体表、关系表；0 用作 padding，1 用作未知 token。
    word2id = {"<pad>": 0, "<unk>": 1}
    entity2id = {"<pad>": 0, "<unk>": 1}
    relation2id = {"<pad>": 0, "<unk>": 1}

    def add_word(w):
        # 新词按出现顺序分配递增 id。
        if w not in word2id:
            word2id[w] = len(word2id)

    def add_entity(e):
        # 新实体按出现顺序分配递增 id。
        if e not in entity2id:
            entity2id[e] = len(entity2id)

    def add_relation(r):
        # 新关系按出现顺序分配递增 id。
        if r not in relation2id:
            relation2id[r] = len(relation2id)

    for step in steps:
        # 把问题文本中的 token 加入词表。
        for w in simple_tokenize(step["question"]):
            add_word(w)

        # 当前所在实体 et 也需要进入实体表。
        add_entity(step["et"])

        # 候选动作中的 head/relation/tail 都需要进入对应词表。
        for h, r, t in step["candidate_actions"]:
            add_entity(h)
            add_relation(r)
            add_entity(t)

        # 正动作理论上已包含在候选动作中；这里再加入一次是为了容错。
        for h, r, t in step["positive_actions"]:
            add_entity(h)
            add_relation(r)
            add_entity(t)

    return word2id, entity2id, relation2id


def encode_question(question: str, word2id: Dict[str, int], max_len: int = 32):
    # 将问题文本 token 转成 id，词表中没有的 token 使用 <unk>。
    ids = [word2id.get(w, word2id["<unk>"]) for w in simple_tokenize(question)]
    # 截断过长问题，避免 batch 中序列过长。
    ids = ids[:max_len]
    # 空问题至少保留一个 <unk>，避免后续出现 0 长度 tensor。
    if len(ids) == 0:
        ids = [word2id["<unk>"]]
    return ids


class ActionStepDataset(Dataset):
    def __init__(
        self,
        steps: List[Dict[str, Any]],
        word2id: Dict[str, int],
        entity2id: Dict[str, int],
        relation2id: Dict[str, int],
        max_question_len: int = 32,
        max_candidates: int = 128,
        train: bool = True,
    ):
        self.steps = steps
        self.word2id = word2id
        self.entity2id = entity2id
        self.relation2id = relation2id
        self.max_question_len = max_question_len
        self.max_candidates = max_candidates
        self.train = train

    def __len__(self):
        # Dataset 长度就是可训练决策步数量。
        return len(self.steps)

    def __getitem__(self, idx):
        # 取出一个决策步样本。
        step = self.steps[idx]

        # 编码问题文本为 token id 序列。
        question_ids = encode_question(
            step["question"],
            self.word2id,
            self.max_question_len
        )

        # 当前实体 et 转成实体 id；未登录实体使用 <unk>。
        et_id = self.entity2id.get(step["et"], self.entity2id["<unk>"])

        # 拷贝候选动作和正动作，避免在采样时修改原始 step。
        candidate_actions = list(step["candidate_actions"])
        positive_actions = list(step["positive_actions"])

        # 训练时做负采样，避免第一跳候选动作过多
        if self.train and self.max_candidates > 0 and len(candidate_actions) > self.max_candidates:
            # 正动作必须保留，负动作才可以被下采样。
            positive_set = set(positive_actions)
            negatives = [a for a in candidate_actions if a not in positive_set]

            # 先保留全部正动作，再用负动作补足 max_candidates。
            keep_pos = list(positive_set)
            num_neg = max(0, self.max_candidates - len(keep_pos))
            sampled_neg = random.sample(negatives, min(num_neg, len(negatives)))

            # 将正负动作合并并打乱，避免模型利用位置偏差。
            candidate_actions = keep_pos + sampled_neg
            random.shuffle(candidate_actions)

        # action_ids 保存编码后的 action 三元组，positive_mask 标记哪些候选是正确动作。
        action_ids = []
        positive_mask = []

        # 用 set 加速判断某个候选动作是否为正动作。
        positive_set = set(positive_actions)

        for h, r, t in candidate_actions:
            # 分别把 head、relation、tail 转成 id。
            h_id = self.entity2id.get(h, self.entity2id["<unk>"])
            r_id = self.relation2id.get(r, self.relation2id["<unk>"])
            t_id = self.entity2id.get(t, self.entity2id["<unk>"])

            # action 用 [head_id, relation_id, tail_id] 表示。
            action_ids.append([h_id, r_id, t_id])
            # 正动作位置为 1，负动作位置为 0。
            positive_mask.append(1.0 if (h, r, t) in positive_set else 0.0)

        # 返回单个样本；raw_step 只用于调试和追踪，不参与模型计算。
        return {
            "question_ids": torch.tensor(question_ids, dtype=torch.long),
            "et_id": torch.tensor(et_id, dtype=torch.long),
            "action_ids": torch.tensor(action_ids, dtype=torch.long),
            "positive_mask": torch.tensor(positive_mask, dtype=torch.float),
            "num_candidates": len(candidate_actions),
            "raw_step": step,
        }


def collate_fn(batch):
    # 一个 batch 中问题长度和候选动作数量可能不同，需要动态 padding。
    batch_size = len(batch)

    # 找到本 batch 最大问题长度和最大候选动作数。
    max_q_len = max(x["question_ids"].size(0) for x in batch)
    max_cands = max(x["action_ids"].size(0) for x in batch)

    # 初始化问题 id 和问题 mask；padding 位置保持为 0。
    question_ids = torch.zeros(batch_size, max_q_len, dtype=torch.long)
    question_mask = torch.zeros(batch_size, max_q_len, dtype=torch.float)

    # 当前实体 id，每个样本一个。
    et_ids = torch.zeros(batch_size, dtype=torch.long)

    # 初始化候选动作、候选 mask、正动作 mask。
    action_ids = torch.zeros(batch_size, max_cands, 3, dtype=torch.long)
    action_mask = torch.zeros(batch_size, max_cands, dtype=torch.float)
    positive_mask = torch.zeros(batch_size, max_cands, dtype=torch.float)

    # 保留原始 step，方便评估或 debug 时定位样本。
    raw_steps = []

    for i, item in enumerate(batch):
        # 当前样本的真实问题长度和真实候选动作数。
        q_len = item["question_ids"].size(0)
        c_len = item["action_ids"].size(0)

        # 拷贝问题 id，并将真实 token 位置的 mask 置为 1。
        question_ids[i, :q_len] = item["question_ids"]
        question_mask[i, :q_len] = 1.0

        # 拷贝当前实体 id。
        et_ids[i] = item["et_id"]

        # 拷贝候选动作 id、候选 mask 和正动作 mask。
        action_ids[i, :c_len] = item["action_ids"]
        action_mask[i, :c_len] = 1.0
        positive_mask[i, :c_len] = item["positive_mask"]

        raw_steps.append(item["raw_step"])

    # 返回模型训练所需的 batch tensor。
    return {
        "question_ids": question_ids,
        "question_mask": question_mask,
        "et_ids": et_ids,
        "action_ids": action_ids,
        "action_mask": action_mask,
        "positive_mask": positive_mask,
        "raw_steps": raw_steps,
    }


class WarmupPolicy(nn.Module):
    def __init__(
        self,
        num_words: int,
        num_entities: int,
        num_relations: int,
        dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        # 问题 token、实体、关系分别使用独立 embedding 表。
        self.word_emb = nn.Embedding(num_words, dim, padding_idx=0)
        self.entity_emb = nn.Embedding(num_entities, dim, padding_idx=0)
        self.relation_emb = nn.Embedding(num_relations, dim, padding_idx=0)

        # 输入包括：
        # question embedding
        # current entity embedding
        # action head embedding
        # action relation embedding
        # action tail embedding
        input_dim = dim * 5

        # 对每个候选 action 打分，输出一个标量 score。
        self.scorer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode_question(self, question_ids, question_mask):
        """
        question_ids: [B, Q]
        question_mask: [B, Q]
        """
        # 将问题 token id 映射为 embedding。
        emb = self.word_emb(question_ids)  # [B, Q, D]
        # mask 扩展到 embedding 维度，便于屏蔽 padding token。
        mask = question_mask.unsqueeze(-1)  # [B, Q, 1]

        # padding token 的 embedding 不参与平均。
        emb = emb * mask
        # 统计每个问题的有效 token 数，clamp 防止除零。
        denom = mask.sum(dim=1).clamp(min=1.0)

        # 使用 masked mean pooling 得到问题向量。
        q_emb = emb.sum(dim=1) / denom
        return q_emb

    def forward(self, question_ids, question_mask, et_ids, action_ids, action_mask):
        """
        action_ids: [B, C, 3]
        action_mask: [B, C]
        """
        # B 是 batch size，C 是每个样本 padding 后的候选动作数。
        B, C, _ = action_ids.size()

        # 编码问题和当前实体。
        q_emb = self.encode_question(question_ids, question_mask)  # [B, D]
        et_emb = self.entity_emb(et_ids)  # [B, D]

        # 拆出 action 三元组的 head、relation、tail id。
        h_ids = action_ids[:, :, 0]
        r_ids = action_ids[:, :, 1]
        t_ids = action_ids[:, :, 2]

        # 分别查 embedding，得到每个候选动作的表示。
        h_emb = self.entity_emb(h_ids)      # [B, C, D]
        r_emb = self.relation_emb(r_ids)    # [B, C, D]
        t_emb = self.entity_emb(t_ids)      # [B, C, D]

        # 问题向量和当前实体向量需要复制到每个候选动作位置。
        q_expand = q_emb.unsqueeze(1).expand(B, C, -1)
        et_expand = et_emb.unsqueeze(1).expand(B, C, -1)

        # 拼接上下文和动作表示，作为 scorer 的输入。
        x = torch.cat(
            [q_expand, et_expand, h_emb, r_emb, t_emb],
            dim=-1
        )

        # 对每个候选动作计算一个分数。
        scores = self.scorer(x).squeeze(-1)  # [B, C]

        # padding 的候选动作置为极小值
        scores = scores.masked_fill(action_mask == 0, -1e9)

        return scores


def multi_positive_loss(scores, positive_mask, action_mask):
    """
    scores: [B, C]
    positive_mask: [B, C], 多个正确动作位置为 1
    action_mask: [B, C]
    """
    # 对候选动作维度做 softmax，得到每个候选动作的 log probability。
    log_probs = F.log_softmax(scores, dim=-1)

    # 只保留正动作位置
    pos_log_probs = log_probs.masked_fill(positive_mask == 0, -1e9)

    # -log sum p(pos)
    # 如果一个样本有多个正动作，只要模型把概率分配给任意正动作，都可以降低 loss。
    loss = -torch.logsumexp(pos_log_probs, dim=-1)

    # 防止异常样本
    # 理论上数据加载阶段已经过滤掉无正动作样本，这里再做一层保护。
    valid = (positive_mask.sum(dim=-1) > 0).float()
    loss = (loss * valid).sum() / valid.sum().clamp(min=1.0)

    return loss


@torch.no_grad()
def evaluate(model, dataloader, device):
    # 评估阶段关闭 dropout 等训练行为。
    model.eval()

    # total 统计样本数，hit1 统计 top-1 是否命中，mrr_total 累加 reciprocal rank。
    total = 0
    hit1 = 0
    mrr_total = 0.0

    for batch in dataloader:
        # 将 batch 中参与计算的 tensor 移动到目标设备。
        question_ids = batch["question_ids"].to(device)
        question_mask = batch["question_mask"].to(device)
        et_ids = batch["et_ids"].to(device)
        action_ids = batch["action_ids"].to(device)
        action_mask = batch["action_mask"].to(device)
        positive_mask = batch["positive_mask"].to(device)

        # 前向计算候选动作分数。
        scores = model(
            question_ids=question_ids,
            question_mask=question_mask,
            et_ids=et_ids,
            action_ids=action_ids,
            action_mask=action_mask,
        )

        # 取分数最高的候选动作作为 top-1 预测。
        pred = scores.argmax(dim=-1)

        for i in range(scores.size(0)):
            total += 1

            # 如果 top-1 预测落在正动作 mask 上，则 hit@1 命中。
            if positive_mask[i, pred[i]].item() > 0:
                hit1 += 1

            # MRR
            # 对候选动作按分数从高到低排序，找到第一个正动作的排名。
            valid_scores = scores[i]
            sorted_idx = torch.argsort(valid_scores, descending=True)

            rank = None
            for r, idx in enumerate(sorted_idx.tolist(), start=1):
                # 跳过 padding 出来的候选动作。
                if action_mask[i, idx].item() == 0:
                    continue
                # 第一个正动作的排名用于计算 reciprocal rank。
                if positive_mask[i, idx].item() > 0:
                    rank = r
                    break

            # 找到正动作才累加 MRR。
            if rank is not None:
                mrr_total += 1.0 / rank

    # 返回平均 hit@1、MRR 和参与评估的样本数。
    return {
        "hit@1": hit1 / max(total, 1),
        "mrr": mrr_total / max(total, 1),
        "total": total,
    }


def split_train_dev(steps, dev_ratio=0.2, seed=42):
    # 使用局部 Random 实例打乱 steps，避免影响全局随机状态。
    random.Random(seed).shuffle(steps)
    # 按比例切出 dev 集。
    n_dev = int(len(steps) * dev_ratio)
    dev_steps = steps[:n_dev]
    train_steps = steps[n_dev:]

    # 数据量太小时，避免 train 为空。
    if len(train_steps) == 0:
        train_steps = steps
        dev_steps = steps

    # dev_ratio 过小导致 dev 为空时，使用 train 作为 dev，保证评估流程可运行。
    if len(dev_steps) == 0:
        dev_steps = train_steps

    return train_steps, dev_steps


def save_vocab(vocab: Dict[str, int], path: str):
    # 保存词表，便于后续推理或加载 checkpoint 时复用同一套 id 映射。
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def main():
    # 定义命令行参数。
    parser = argparse.ArgumentParser()

    # 输入数据路径和输出目录。
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="./outputs/warmup_policy")

    # 训练超参数。
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)

    # 输入长度和候选动作数量控制。
    parser.add_argument("--max-question-len", type=int, default=32)
    parser.add_argument("--max-candidates", type=int, default=128)

    # 数据切分和随机种子。
    parser.add_argument("--dev-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    # 解析命令行参数。
    args = parser.parse_args()

    # 固定随机种子。
    set_seed(args.seed)

    # 创建输出目录，用于保存词表和最优模型。
    os.makedirs(args.output_dir, exist_ok=True)

    # 优先使用 GPU；没有 GPU 时使用 CPU。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载并展开 action supervision 数据。
    steps = load_action_steps(args.data_path)
    print(f"Loaded action steps: {len(steps)}")

    # 如果没有任何有效训练步，直接停止并提示数据问题。
    if len(steps) == 0:
        raise RuntimeError("No valid action supervision steps found.")

    # 切分 train/dev。
    train_steps, dev_steps = split_train_dev(
        steps,
        dev_ratio=args.dev_ratio,
        seed=args.seed
    )

    print(f"Train steps: {len(train_steps)}")
    print(f"Dev steps:   {len(dev_steps)}")

    # 基于训练集构建问题词表、实体表和关系表。
    word2id, entity2id, relation2id = build_vocabs(train_steps)

    print(f"Words:     {len(word2id)}")
    print(f"Entities:  {len(entity2id)}")
    print(f"Relations: {len(relation2id)}")

    # 保存词表，确保训练后的模型可以用同样 id 映射做推理。
    save_vocab(word2id, os.path.join(args.output_dir, "word2id.json"))
    save_vocab(entity2id, os.path.join(args.output_dir, "entity2id.json"))
    save_vocab(relation2id, os.path.join(args.output_dir, "relation2id.json"))

    # 构建训练集 Dataset；训练阶段启用候选动作负采样。
    train_dataset = ActionStepDataset(
        train_steps,
        word2id,
        entity2id,
        relation2id,
        max_question_len=args.max_question_len,
        max_candidates=args.max_candidates,
        train=True,
    )

    # 构建验证集 Dataset；验证阶段保留完整候选动作。
    dev_dataset = ActionStepDataset(
        dev_steps,
        word2id,
        entity2id,
        relation2id,
        max_question_len=args.max_question_len,
        max_candidates=0,  # dev 阶段使用完整 candidate_actions
        train=False,
    )

    # 训练 DataLoader：shuffle=True 保证每个 epoch 样本顺序不同。
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )

    # 验证 DataLoader：不打乱，便于复现实验结果。
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    # 初始化 warmup policy 模型。
    model = WarmupPolicy(
        num_words=len(word2id),
        num_entities=len(entity2id),
        num_relations=len(relation2id),
        dim=args.dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)

    # 使用 AdamW 优化器训练全部模型参数。
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # 记录当前最好的 dev hit@1，用于保存最优 checkpoint。
    best_hit1 = -1.0

    for epoch in range(1, args.epochs + 1):
        # 进入训练模式，启用 dropout。
        model.train()

        # 统计当前 epoch 的平均 loss。
        total_loss = 0.0
        total_batches = 0

        for batch in train_loader:
            # 将 batch tensor 移动到训练设备。
            question_ids = batch["question_ids"].to(device)
            question_mask = batch["question_mask"].to(device)
            et_ids = batch["et_ids"].to(device)
            action_ids = batch["action_ids"].to(device)
            action_mask = batch["action_mask"].to(device)
            positive_mask = batch["positive_mask"].to(device)

            # 前向计算每个候选动作的分数。
            scores = model(
                question_ids=question_ids,
                question_mask=question_mask,
                et_ids=et_ids,
                action_ids=action_ids,
                action_mask=action_mask,
            )

            # 根据多个正动作的监督信号计算 loss。
            loss = multi_positive_loss(
                scores=scores,
                positive_mask=positive_mask,
                action_mask=action_mask,
            )

            # 标准训练三步：清梯度、反向传播、参数更新。
            optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪，减少梯度爆炸风险。
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # 累加 loss，后面计算 epoch 平均值。
            total_loss += loss.item()
            total_batches += 1

        # 计算当前 epoch 的平均训练 loss。
        avg_loss = total_loss / max(total_batches, 1)
        # 在 dev 集上评估当前模型。
        dev_metrics = evaluate(model, dev_loader, device)

        # 打印当前 epoch 的训练和验证指标。
        print(
            f"Epoch {epoch:03d} | "
            f"loss={avg_loss:.4f} | "
            f"dev_hit@1={dev_metrics['hit@1']:.4f} | "
            f"dev_mrr={dev_metrics['mrr']:.4f} | "
            f"dev_total={dev_metrics['total']}"
        )

        # 如果当前模型 dev hit@1 最好，则保存 checkpoint。
        if dev_metrics["hit@1"] > best_hit1:
            best_hit1 = dev_metrics["hit@1"]

            # checkpoint 中保存模型参数、命令行参数、词表和最佳指标。
            ckpt_path = os.path.join(args.output_dir, "best_model.pt")
            torch.save({
                "model_state_dict": model.state_dict(),
                "args": vars(args),
                "word2id": word2id,
                "entity2id": entity2id,
                "relation2id": relation2id,
                "best_hit1": best_hit1,
            }, ckpt_path)

            print(f"Saved best model to {ckpt_path}")

    # 训练结束后输出最佳 dev hit@1。
    print("Training finished.")
    print(f"Best dev hit@1: {best_hit1:.4f}")


if __name__ == "__main__":
    main()
