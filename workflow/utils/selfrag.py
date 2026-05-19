from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# 普通图动作统一表示为三元组：
#   (head_entity, relation, tail_entity)
#
# STOP 动作单独用字符串 "STOP" 表示。
Action = Tuple[str, str, str]
CandidateAction = Union[Action, str]
STOP_ACTION = "STOP"
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SEMANTIC_SIMILARITY_WEIGHT = 0.1


def simple_tokenize(text: str) -> List[str]:
    # 使用英文/数字/下划线分词
    return re.findall(r"[A-Za-z0-9_]+", str(text).lower())


def stable_hash_token(token: str, vocab_size: int) -> int:
    # 用 md5 做稳定哈希，保证同一个 token 每次都映射到同一个 embedding 槽位。
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(digest, 16) % vocab_size


def parse_maybe_list(value: Any) -> List[Any]:
    """
    把各种来源的“列表状字段”规范化成 Python list。
    """
    if value is None:
        return []
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple, dict, str)):
        # pyarrow/numpy 的数组先转成普通 Python 容器，后续逻辑更稳定。
        value = value.tolist()
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            # 优先尝试把字符串形式的 JSON list 还原成 list。
            return parse_maybe_list(json.loads(stripped))
        except Exception:
            # 如果不是 JSON 字符串，就把它当成一个普通单值。
            return [stripped]
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def normalize_triples(value: Any) -> List[Action]:
    """
    规范化三元组列表，返回去重后的 (head, relation, tail)
    """
    triples: List[Action] = []
    seen = set()
    for item in parse_maybe_list(value):
        if hasattr(item, "tolist") and not isinstance(item, (list, tuple, dict, str)):
            item = item.tolist()
        if isinstance(item, str):
            try:
                # 兼容单条 triple 被保存成 '["h","r","t"]' 的情况。
                item = json.loads(item)
            except Exception:
                continue
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            continue
        h, r, t = item
        if h is None or r is None or t is None:
            continue
        triple = (str(h).strip(), str(r).strip(), str(t).strip())
        if all(triple) and triple not in seen:
            triples.append(triple)
            seen.add(triple)
    return triples


def normalize_string_list(value: Any) -> List[str]:
    """规范化字符串列表，并按首次出现顺序去重。"""
    items: List[str] = []
    seen = set()
    for item in parse_maybe_list(value):
        if item is None:
            continue
        text = str(item).strip()
        if text and text not in seen:
            items.append(text)
            seen.add(text)
    return items


def normalize_expert_action(value: Any) -> Optional[CandidateAction]:
    """
    把监督动作统一成内部 CandidateAction 格式
    处理stop动作
    """
    if value is None:
        return None
    if isinstance(value, str):
        return STOP_ACTION if value == STOP_ACTION else None
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple, dict, str)):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if len(value) == 1 and str(value[0]) == STOP_ACTION:
            return STOP_ACTION
        if len(value) == 3:
            h, r, t = value
            return (str(h).strip(), str(r).strip(), str(t).strip())
    return None


def candidate_to_string(action: CandidateAction) -> str:
    # 只用于 warning 日志，避免直接打印 tuple/list 时格式不统一。
    if action == STOP_ACTION:
        return STOP_ACTION
    h, r, t = action
    return f"[{h}, {r}, {t}]"


def relation_to_text(relation: str) -> str:
    """把关系 id 字符串转成文本编码器处理的形式。"""
    text = str(relation)
    if text.startswith("reverse_"):
        text = text[len("reverse_") :]
    return text.replace("_", " ").replace(".", " ")


def action_to_semantic_text(action: CandidateAction) -> str:
    """
    构造用于语义相似度的动作文本。

    选择下一步时，真正需要和问题对齐的是“走哪条关系、到哪个实体”
    使用 relation + tail entity 来构造动作文本，避免 current entity 的干扰。
    """
    if action == STOP_ACTION:
        return ""
    _, relation, next_entity = action
    return f"{relation_to_text(relation)} {next_entity}"


def extract_subgraph(sample: Dict[str, Any]) -> Dict[str, Any]:
    """抽取单条样本中的局部子图。

    标准数据格式是：
        sample["subgraph"]["nodes" / "relations" / "triples"]

    pandas + fastparquet 读取 struct 字段展开：
        sample["subgraph.nodes"]
        sample["subgraph.relations"]
        sample["subgraph.triples"]

    统一转换为字典格式
    """
    subgraph = sample.get("subgraph")
    if isinstance(subgraph, dict):
        nodes = normalize_string_list(subgraph.get("nodes"))
        relations = normalize_string_list(subgraph.get("relations"))
        triples = normalize_triples(subgraph.get("triples"))
    else:
        nodes = normalize_string_list(sample.get("subgraph.nodes"))
        relations = normalize_string_list(sample.get("subgraph.relations"))
        triples = normalize_triples(sample.get("subgraph.triples"))

    if not nodes:
        # 如果 nodes 字段缺失，就从 triples 的 head/tail 恢复节点集合。
        # 节点顺序按首次出现保留，便于局部节点编号稳定。
        nodes = []
        seen_nodes = set()
        for h, _, t in triples:
            for entity in (h, t):
                if entity not in seen_nodes:
                    nodes.append(entity)
                    seen_nodes.add(entity)
    if not relations:
        # 同理，如果 relations 字段缺失，就从 triples 的 relation 恢复。
        relations = []
        seen_relations = set()
        for _, r, _ in triples:
            if r not in seen_relations:
                relations.append(r)
                seen_relations.add(r)

    return {"nodes": nodes, "relations": relations, "triples": triples}



def add_to_vocab(vocab: Dict[str, int], item: str) -> None:
    # 按首次出现顺序分配 id。
    if item and item not in vocab:
        vocab[item] = len(vocab)


def iter_label_actions(sample: Dict[str, Any]) -> Iterable[CandidateAction]:
    # 单独统计监督动作分布
    for label in parse_maybe_list(sample.get("action_labels")):
        if not isinstance(label, dict):
            continue
        action = normalize_expert_action(
            label.get("expert_action", label.get("action"))
        )
        if action is not None:
            yield action


def build_vocab(
    samples: Sequence[Dict[str, Any]],
    add_reverse: bool = False,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """构建全局 entity2id 和 relation2id。

    词表来自四类位置：
    1. subgraph.nodes / subgraph.triples 中出现的实体
    2. topic_entities / answer_entities
    3. subgraph.relations / subgraph.triples 中出现的关系
    4. action_labels 中的 current_entity 和 expert_action/action

    加入反向关系
    """
    entity2id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    relation2id = {PAD_TOKEN: 0, UNK_TOKEN: 1}

    for sample in samples:
        subgraph = extract_subgraph(sample)
        # 先加入显式节点，保证孤立 topic entity 也能拥有 embedding。
        for entity in subgraph["nodes"]:
            add_to_vocab(entity2id, entity)
        for entity in normalize_string_list(sample.get("topic_entities")):
            add_to_vocab(entity2id, entity)
        for entity in normalize_string_list(sample.get("answer_entities")):
            add_to_vocab(entity2id, entity)

        # 加入显式关系字段，并在需要时加入对应反向关系。
        for relation in subgraph["relations"]:
            add_to_vocab(relation2id, relation)
            if add_reverse:
                add_to_vocab(relation2id, f"reverse_{relation}")

        # 加入 triples 里出现的实体和关系，确保都在词表里
        for h, r, t in subgraph["triples"]:
            add_to_vocab(entity2id, h)
            add_to_vocab(entity2id, t)
            add_to_vocab(relation2id, r)
            if add_reverse:
                add_to_vocab(relation2id, f"reverse_{r}")

        # 添加监督动作中的实体和关系，确保它们也在词表里。
        for label in parse_maybe_list(sample.get("action_labels")):
            if not isinstance(label, dict):
                continue
            current = label.get("current_entity")
            if current is not None:
                add_to_vocab(entity2id, str(current).strip())
            action = normalize_expert_action(
                label.get("expert_action", label.get("action"))
            )
            if isinstance(action, tuple):
                h, r, t = action
                add_to_vocab(entity2id, h)
                add_to_vocab(relation2id, r)
                add_to_vocab(entity2id, t)

    return entity2id, relation2id


def require_entity_id(entity2id: Dict[str, int], entity: str) -> int:
    # 实体不在词表里通常是数据问题，直接报错暴露出来，方便修正数据。
    if entity not in entity2id:
        raise KeyError(f"Entity is not in entity2id: {entity}")
    return entity2id[entity]


def require_relation_id(relation2id: Dict[str, int], relation: str) -> int:
    # 关系不在词表里通常是数据问题，直接报错暴露出来，方便修正数据。
    if relation not in relation2id:
        raise KeyError(f"Relation is not in relation2id: {relation}")
    return relation2id[relation]


def build_graph_tensors(
    sample: Dict[str, Any],
    entity2id: Dict[str, int],
    relation2id: Dict[str, int],
    add_reverse: bool = False,
    device: Union[str, torch.device] = "cuda",
) -> Dict[str, Any]:
    """构建单样本局部图张量。

    edge_index 使用局部节点编号，node_ids 保存局部节点对应的全局 entity id。
    这样 GNN 只在当前样本子图上计算，同时仍然共享全局实体 embedding。
    """
    subgraph = extract_subgraph(sample)
    nodes = list(subgraph["nodes"])
    
    for h, _, t in subgraph["triples"]:
        if h not in nodes:
            nodes.append(h)
        if t not in nodes:
            nodes.append(t)

    # local_entity2idx 是当前子图内部的连续节点编号，用于 edge_index。
    # node_ids 则是这些局部节点对应的全局 entity id，用于查 entity_embedding。
    local_entity2idx = {entity: idx for idx, entity in enumerate(nodes)}
    node_ids = [require_entity_id(entity2id, entity) for entity in nodes]

    edges: List[Tuple[int, int]] = []
    edge_types: List[int] = []
    for h, r, t in subgraph["triples"]:
        # 显式检查实体和关系是否在词表中，数据问题会带着具体名字报出来。
        require_entity_id(entity2id, h)
        require_entity_id(entity2id, t)
        # 正向边：h --r--> t
        edges.append((local_entity2idx[h], local_entity2idx[t]))
        edge_types.append(require_relation_id(relation2id, r))

        if add_reverse:
            # 反向边：t --reverse_r--> h
            reverse_r = f"reverse_{r}"
            edges.append((local_entity2idx[t], local_entity2idx[h]))
            edge_types.append(require_relation_id(relation2id, reverse_r))

    if edges:
       
        #   第 0 行是 source 节点局部 id
        #   第 1 行是 target 节点局部 id
        edge_index = torch.tensor(edges, dtype=torch.long, device=device).t().contiguous()
        edge_type = torch.tensor(edge_types, dtype=torch.long, device=device)
    else:
        # 空图，后续 GNN 会跳过 message passing，只保留节点初始 embedding。
        edge_index = torch.empty(2, 0, dtype=torch.long, device=device)
        edge_type = torch.empty(0, dtype=torch.long, device=device)

    return {
        "node_ids": torch.tensor(node_ids, dtype=torch.long, device=device),
        "edge_index": edge_index,
        "edge_type": edge_type,
        "local_entity2idx": local_entity2idx,
    }


def get_candidate_actions(
    sample: Dict[str, Any],
    current_entity: str,
    add_reverse: bool = False,
) -> List[CandidateAction]:
    """动态枚举当前实体可选动作。

    候选动作来自当前样本 subgraph.triples：
    - 正向：所有 head == current_entity 的边
    - 反向：如果 add_reverse=True，所有 tail == current_entity 的边也可作为反向动作
    - STOP：永远追加在候选列表最后，确保无出边实体也有合法动作
    """
    candidates: List[CandidateAction] = []
    seen = set()
    for h, r, t in extract_subgraph(sample)["triples"]:
        if h == current_entity:
            action = (h, r, t)
            if action not in seen:
                candidates.append(action)
                seen.add(action)
        if add_reverse and t == current_entity:
            action = (t, f"reverse_{r}", h)
            if action not in seen:
                candidates.append(action)
                seen.add(action)

    # 添加STOP动作 否则无法学习“停止”。
    candidates.append(STOP_ACTION)
    return candidates


def find_action_index(
    candidate_actions: Sequence[CandidateAction],
    expert_action: Any,
) -> Optional[int]:
    """返回 expert_action 在候选动作中的下标。

    找不到时返回 None。
    """
    normalized = normalize_expert_action(expert_action)
    if normalized is None:
        return None
    for idx, action in enumerate(candidate_actions):
        if action == normalized:
            return idx
    return None


class SimpleQueryEncoder(nn.Module):
    """轻量问题编码器：稳定哈希 token id，然后 embedding 平均池化。"""

    def __init__(self, hidden_dim: int, vocab_size: int = 50000) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.word_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, question: str, device: Union[str, torch.device]) -> torch.Tensor:
        tokens = simple_tokenize(question)
        if not tokens:
            tokens = [UNK_TOKEN]
        # 不维护显式 word2id，直接用稳定哈希投到固定大小 embedding 表。
        # 优点是脚本简单、checkpoint 也不需要额外保存问题词表。
        token_ids = [
            stable_hash_token(token, self.vocab_size)
            for token in tokens[:64]
        ]
        ids = torch.tensor(token_ids, dtype=torch.long, device=device)
        # 平均池化得到一个 question-level 表示，再过一个小 MLP 增加非线性。
        return self.proj(self.word_embedding(ids).mean(dim=0))


class SimpleGNNEncoder(nn.Module):
    """
    message passing GNN

    对每条边 h --r--> t，message = MLP([h_h, h_r])，再按目标节点 t 求和聚合。
    """

    def __init__(self, hidden_dim: int, num_layers: int) -> None:
        super().__init__()
        self.num_layers = num_layers
        # 每一层都有独立 message MLP 和 update MLP。
        # message MLP: 根据源节点表示和边关系表示生成消息。
        self.message_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(num_layers)
            ]
        )
        # update MLP: 根据旧节点表示和聚合消息生成新节点表示。
        self.update_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(num_layers)
            ]
        )
        # 残差 + LayerNorm
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])

    def forward(
        self,
        node_emb: torch.Tensor,
        relation_embedding: nn.Embedding,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        # h 的形状：[num_nodes, hidden_dim]
        h = node_emb
        if h.size(0) == 0:
            return h

        for message_mlp, update_mlp, norm in zip(
            self.message_mlps, self.update_mlps, self.norms
        ):
            if edge_index.numel() == 0:
                # 没有边时，聚合消息全为 0，节点仍会通过 update MLP 和残差更新。
                agg = torch.zeros_like(h)
            else:
                src = edge_index[0]
                dst = edge_index[1]
                # src_h: 每条边的源节点表示。
                src_h = h[src]
                # rel_h: 每条边类型对应的关系 embedding。
                rel_h = relation_embedding(edge_type)
                # message: [num_edges, hidden_dim]
                messages = message_mlp(torch.cat([src_h, rel_h], dim=-1))
                agg = torch.zeros_like(h)
                # 按目标节点 dst 求和聚合消息。
                agg.index_add_(0, dst, messages)

            # 节点更新使用 [旧节点表示, 聚合消息]，再加残差和 LayerNorm。
            updated = update_mlp(torch.cat([h, agg], dim=-1))
            h = norm(h + updated)

        return h


class PolicyScorer(nn.Module):
    """对候选动作打分的策略头。

    每个动作 a = (current_entity, relation, next_entity) 的特征为：
        [h_question, h_current, h_relation, h_next]

    输出 logits，后续用 CrossEntropyLoss 监督 expert_action。
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2 if hidden_dim >= 2 else 1),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2 if hidden_dim >= 2 else 1, 1),
        )

    def forward(
        self,
        query_repr: torch.Tensor,
        current_repr: torch.Tensor,
        relation_repr: torch.Tensor,
        next_repr: torch.Tensor,
    ) -> torch.Tensor:
        # query_repr/current_repr 是当前状态共享的，扩展到每个候选动作一份。
        query_expand = query_repr.unsqueeze(0).expand(relation_repr.size(0), -1)
        current_expand = current_repr.unsqueeze(0).expand(relation_repr.size(0), -1)
        features = torch.cat(
            [query_expand, current_expand, relation_repr, next_repr],
            dim=-1,
        )
        # 返回形状：[num_candidate_actions]
        return self.mlp(features).squeeze(-1)


class SelfRAG(nn.Module):
    """SelfRAG warm-up 阶段的最小可运行模型。

    组件：
    - entity_embedding / relation_embedding：全局实体和关系表
    - query_encoder：轻量问题编码器
    - gnn_encoder：对单样本局部子图做 message passing
    - policy_scorer：给当前状态下的候选动作打分
    - stop_embedding：STOP 动作的专属关系表示
    """

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        hidden_dim: int,
        num_gnn_layers: int,
        query_vocab_size: int = 50000,
    ) -> None:
        super().__init__()
        self.semantic_weight = SEMANTIC_SIMILARITY_WEIGHT
        # 全局实体 embedding。每个样本会用 node_ids 从这里取出局部图节点初始表示。
        self.entity_embedding = nn.Embedding(num_entities, hidden_dim)
        # 全局关系 embedding。包括普通关系，以及 add_reverse=True 时的 reverse_* 关系。
        self.relation_embedding = nn.Embedding(num_relations, hidden_dim)
        self.query_encoder = SimpleQueryEncoder(hidden_dim, query_vocab_size)
        self.gnn_encoder = SimpleGNNEncoder(hidden_dim, num_gnn_layers)
        self.policy_scorer = PolicyScorer(hidden_dim)
        # STOP 不在真实图关系表里，因此单独学习一个向量。
        self.stop_embedding = nn.Parameter(torch.randn(hidden_dim) * 0.02)

    def encode_graph(self, graph_tensors: Dict[str, Any]) -> torch.Tensor:
        # node_ids 是局部节点对应的全局 entity id，输出 node_emb 形状为 [num_nodes, hidden_dim]。
        node_emb = self.entity_embedding(graph_tensors["node_ids"])
        return self.gnn_encoder(
            node_emb=node_emb,
            relation_embedding=self.relation_embedding,
            edge_index=graph_tensors["edge_index"],
            edge_type=graph_tensors["edge_type"],
        )

    def score_actions_from_encoded(
        self,
        question: str,
        current_entity: str,
        candidate_actions: Sequence[CandidateAction],
        graph_tensors: Dict[str, Any],
        node_repr: torch.Tensor,
        relation2id: Dict[str, int],
        device: Union[str, torch.device],
    ) -> torch.Tensor:
        """在已编码好的局部图上，对当前状态候选动作打分。

        该函数接收 node_repr，避免同一个样本的多个 action_labels 反复跑 GNN。
        训练循环中每个 sample 只 encode_graph 一次，再多次调用这里。
        """
        local_entity2idx = graph_tensors["local_entity2idx"]
        if current_entity not in local_entity2idx:
            raise KeyError(f"current_entity is not in the sample subgraph: {current_entity}")

        query_repr = self.query_encoder(question, device=device)
        current_repr = node_repr[local_entity2idx[current_entity]]
        relation_reprs = []
        next_reprs = []

        for action in candidate_actions:
            if action == STOP_ACTION:
                # STOP 的 next_repr 复用 current_repr，表示“停在当前实体”。
                # STOP 的 relation_repr 使用可学习 stop_embedding。
                relation_reprs.append(self.stop_embedding)
                next_reprs.append(current_repr)
                continue

            _, relation, next_entity = action
            if relation not in relation2id:
                raise KeyError(f"Candidate relation is not in relation2id: {relation}")
            if next_entity not in local_entity2idx:
                raise KeyError(f"Candidate next entity is not in subgraph nodes: {next_entity}")
            relation_id = torch.tensor(
                relation2id[relation],
                dtype=torch.long,
                device=device,
            )
            # 普通动作使用关系 embedding + GNN 编码后的 next_entity 表示。
            relation_reprs.append(self.relation_embedding(relation_id))
            next_reprs.append(node_repr[local_entity2idx[next_entity]])

        # 将不同候选动作的 relation/next 表示堆叠成 batch，交给 PolicyScorer 一次打分。
        relation_tensor = torch.stack(relation_reprs, dim=0)
        next_tensor = torch.stack(next_reprs, dim=0)
        logits = self.policy_scorer(query_repr, current_repr, relation_tensor, next_tensor)
        if self.semantic_weight > 0:
            semantic_scores = self.semantic_action_scores(
                query_repr=query_repr,
                candidate_actions=candidate_actions,
                device=device,
            )
            logits = logits + self.semantic_weight * semantic_scores
        return logits

    def semantic_action_scores(
        self,
        query_repr: torch.Tensor,
        candidate_actions: Sequence[CandidateAction],
        device: Union[str, torch.device],
    ) -> torch.Tensor:
        """计算问题与候选动作文本的 cosine 相似度"""
        scores = []
        zero = query_repr.new_zeros(())
        for action in candidate_actions:
            text = action_to_semantic_text(action)
            if not text:
                scores.append(zero)
                continue
            action_repr = self.query_encoder(text, device=device)
            scores.append(F.cosine_similarity(query_repr, action_repr, dim=0))
        return torch.stack(scores, dim=0)

    def score_actions(
        self,
        question: str,
        sample: Dict[str, Any],
        current_entity: str,
        candidate_actions: Sequence[CandidateAction],
        graph_tensors: Dict[str, Any],
        relation2id: Dict[str, int],
        device: Union[str, torch.device],
    ) -> torch.Tensor:
        """对当前状态候选动作打分的主函数。"""
        del sample
        node_repr = self.encode_graph(graph_tensors)
        return self.score_actions_from_encoded(
            question=question,
            current_entity=current_entity,
            candidate_actions=candidate_actions,
            graph_tensors=graph_tensors,
            node_repr=node_repr,
            relation2id=relation2id,
            device=device,
        )
