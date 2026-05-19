import argparse
import ast
import json
from pathlib import Path
from collections import defaultdict
from typing import Any, DefaultDict, Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


# 三元组类型约定：
#   (head_entity, relation, tail_entity)
# 后续所有图构建、路径搜索和动作标签生成都围绕这个格式展开。
Triple = Tuple[str, str, str]

# 默认输入：已经抽取好 query subgraph 的 WebQSP train parquet。
# 默认输出：本脚本生成的 warmup_data.parquet。
DEFAULT_INPUT_PATH = (
    "/home/being/code/xudu/selfrag/datasets/webqsp/processed/"
    "webqsp_train_subgraph.parquet"
)
DEFAULT_OUTPUT_PATH = (
    "/home/being/code/xudu/selfrag/datasets/webqsp/processed/"
    "warmup_data.parquet"
)
DEFAULT_FALLBACK_TRAIN_DIR = "/home/being/code/xudu/selfrag/datasets/webqsp/train"

# 输出 parquet 的 schema 必须预先固定，尤其是嵌套字段。
#
# 目标 JSON 风格格式中，action 有两种形态：
#   1. 普通动作：["head", "relation", "tail"]
#   2. 停止动作："STOP"
#
# 但是 Arrow/Parquet 的同一列不能同时存 list 和 string 两种类型。
# 因此这里统一把 action 写成 list<string>：
#   普通动作保持为 [head, relation, tail]
#   停止动作编码为 ["STOP"]
# 这样读写 parquet 时 schema 稳定，不会因为混合类型报错。
#
# subgraph 固定保存三类局部图信息：
#   nodes: 局部图节点
#   relations: 局部图关系，按最终 triples 中首次出现顺序去重
#   triples: 局部图三元组
OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("question", pa.string()),
        pa.field("topic_entities", pa.list_(pa.string())),
        pa.field("answer_entities", pa.list_(pa.string())),
        pa.field(
            "subgraph",
            pa.struct(
                [
                    pa.field("nodes", pa.list_(pa.string())),
                    pa.field("relations", pa.list_(pa.string())),
                    pa.field("triples", pa.list_(pa.list_(pa.string()))),
                ]
            ),
        ),
        pa.field("gold_paths", pa.list_(pa.list_(pa.list_(pa.string())))),
        pa.field(
            "action_labels",
            pa.list_(
                pa.struct(
                    [
                        pa.field("current_entity", pa.string()),
                        pa.field("partial_path", pa.list_(pa.list_(pa.string()))),
                        pa.field("action", pa.list_(pa.string())),
                    ]
                )
            ),
        ),
    ]
)


def parse_maybe_list(value: Any) -> List[Any]:
    """把各种“看起来像列表”的输入统一转换为 Python list。

    数据从不同格式读出来时，同一个字段可能有多种表现：
    - 原生 list / tuple / set
    - pandas / numpy / pyarrow 的 array，通常带有 tolist()
    - 字符串形式的列表，例如 "['Justin Bieber']"
    - 普通字符串，例如 "Justin Bieber"

    这个函数把这些情况收敛成 list，方便后续实体、三元组字段复用同一套规范化逻辑。
    """
    if value is None:
        return []

    # pandas 读取 parquet 后，嵌套列经常会变成 numpy.ndarray 或 pyarrow array；
    # 这些对象有 tolist()，先转回 Python 容器，后续逻辑就简单很多。
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple, dict, str)):
        value = value.tolist()

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            # 优先支持 Python 字面量字符串，例如 "['a', 'b']"。
            parsed = ast.literal_eval(stripped)
        except Exception:
            try:
                # 再兼容 JSON 字符串，例如 '["a", "b"]'。
                parsed = json.loads(stripped)
            except Exception:
                # 如果既不是 Python list 字符串也不是 JSON 字符串，
                # 就把它当成单个值。
                return [stripped]
        return parse_maybe_list(parsed)

    if isinstance(value, (list, tuple, set)):
        return list(value)

    return [value]


def normalize_entities(value: Any) -> List[str]:
    """规范化实体列表，并按照首次出现顺序去重。

    输入字段主要来自 q_entity、a_entity、subgraph_nodes。
    返回值保证：
    - 每个实体都是去掉首尾空白后的字符串
    - 空值会被丢弃
    - 重复实体只保留第一次出现的位置
    """
    entities: List[str] = []
    seen = set()
    for item in parse_maybe_list(value):
        if item is None:
            continue
        entity = str(item).strip()
        if entity and entity not in seen:
            entities.append(entity)
            seen.add(entity)
    return entities


def normalize_triples(value: Any) -> List[Triple]:
    """规范化三元组列表，只保留合法且不重复的 (head, relation, tail)。

    subgraph_triples / graph 字段可能包含：
    - 原生嵌套列表：[[h, r, t], ...]
    - numpy/pyarrow array
    - 字符串化后的三元组

    这里会逐条解析并过滤掉不满足长度为 3 的项、空项和重复项。
    """
    triples: List[Triple] = []
    seen = set()

    for item in parse_maybe_list(value):
        if hasattr(item, "tolist") and not isinstance(item, (list, tuple, dict, str)):
            item = item.tolist()
        if isinstance(item, str):
            try:
                item = ast.literal_eval(item)
            except Exception:
                try:
                    item = json.loads(item)
                except Exception:
                    continue
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            continue

        head, relation, tail = item
        if head is None or relation is None or tail is None:
            continue

        triple = (str(head).strip(), str(relation).strip(), str(tail).strip())
        if all(triple) and triple not in seen:
            triples.append(triple)
            seen.add(triple)

    return triples


def build_graph(triples: Sequence[Triple]) -> nx.MultiDiGraph:
    """用 NetworkX MultiDiGraph 构建有向多重图。

    选择 MultiDiGraph 的原因是：同一对实体之间可能存在多条不同关系。
    例如 A --r1--> B 和 A --r2--> B 都应该保留，不能被普通 DiGraph 覆盖。
    """
    graph = nx.MultiDiGraph()
    for head, relation, tail in triples:
        graph.add_edge(head, tail, relation=relation)
    return graph


def triples_to_nodes(triples: Sequence[Triple]) -> List[str]:
    """从三元组中抽取节点列表，作为 subgraph_nodes 缺失时的兜底。

    节点顺序按三元组中首次出现的顺序保留，便于输出尽量稳定。
    """
    nodes: List[str] = []
    seen = set()
    for head, _, tail in triples:
        for node in (head, tail):
            if node and node not in seen:
                nodes.append(node)
                seen.add(node)
    return nodes


def triples_to_relations(triples: Sequence[Triple]) -> List[str]:
    """从局部图三元组中抽取关系列表，并按照首次出现顺序去重。

    这里不直接依赖输入 parquet 里的 subgraph_relations 字段，
    而是从 process_sample 最终保留下来的 triples 推导，确保
    subgraph.relations 与 subgraph.triples 始终一致。
    """
    relations: List[str] = []
    seen = set()
    for _, relation, _ in triples:
        if relation and relation not in seen:
            relations.append(relation)
            seen.add(relation)
    return relations


def build_adjacency(triples: Sequence[Triple]) -> Dict[str, List[Triple]]:
    """构建邻接表：head_entity -> 从该实体出发的所有三元组。

    路径搜索时如果每一步都扫描全量 triples，会在大子图上非常慢。
    邻接表把“当前实体可走哪些边”提前建好，DFS 时可以直接取出边列表。
    """
    adjacency: DefaultDict[str, List[Triple]] = defaultdict(list)
    for triple in triples:
        adjacency[triple[0]].append(triple)
    return dict(adjacency)


def find_gold_paths(
    graph: nx.MultiDiGraph,
    triples: Sequence[Triple],
    topic_entities: Sequence[str],
    answer_entities: Sequence[str],
    max_hops: int,
    max_paths_per_pair: int,
) -> List[List[List[str]]]:
    """搜索从主题实体到答案实体的有向 gold path。

    返回格式：
        [
          [
            [head, relation, tail],
            [head, relation, tail],
          ],
          ...
        ]

    搜索策略：
    - 对每个 topic_entity / answer_entity 组合分别找路径
    - 只沿三元组方向从 head 走向 tail
    - 最大跳数由 max_hops 控制
    - 每个实体对最多保留 max_paths_per_pair 条路径，避免高出度节点导致数据爆炸
    - 用 visited_nodes 避免在局部图里绕环，但允许最后一步走到目标答案实体

    graph 参数用于快速判断实体是否在图中；实际 DFS 走边时使用 adjacency，
    这样既满足“用 networkx 建图”的要求，也避免频繁扫描全图边。
    """
    adjacency = build_adjacency(triples)
    gold_paths: List[List[List[str]]] = []
    seen_paths = set()

    for topic_entity in topic_entities:
        # 主题实体不在子图里，必然找不到从它出发的路径。
        if topic_entity not in graph:
            continue
        for answer_entity in answer_entities:
            # 答案实体不在子图里，也无法形成监督路径。
            if answer_entity not in graph:
                continue
            paths_for_pair = 0

            def dfs(
                current: str,
                path: List[Triple],
                visited_nodes: set,
                remaining_hops: int,
            ) -> None:
                nonlocal paths_for_pair
                # 控制单个 topic/answer 组合的路径数量上限。
                if paths_for_pair >= max_paths_per_pair:
                    return

                # 走到答案实体且路径非空，说明找到一条完整监督路径。
                if current == answer_entity and path:
                    key = tuple(path)
                    if key not in seen_paths:
                        gold_paths.append([list(edge) for edge in path])
                        seen_paths.add(key)
                        paths_for_pair += 1
                    return

                # 跳数用完仍未到达答案，停止继续扩展。
                if remaining_hops == 0:
                    return

                for edge in adjacency.get(current, []):
                    tail = edge[2]
                    # 避免简单路径里重复访问中间节点，从而减少环路；
                    # 如果 tail 正好是答案实体，则允许闭合到目标。
                    if tail in visited_nodes and tail != answer_entity:
                        continue

                    # 标准 DFS 回溯：加入当前边 -> 递归 -> 撤销当前边。
                    path.append(edge)
                    visited_nodes.add(tail)
                    dfs(tail, path, visited_nodes, remaining_hops - 1)
                    visited_nodes.discard(tail)
                    path.pop()

            dfs(topic_entity, [], {topic_entity}, max_hops)

    return gold_paths


def build_action_labels(gold_paths: Sequence[Sequence[Sequence[str]]]) -> List[Dict[str, Any]]:
    """把 gold paths 展开成逐步动作监督标签。

    对路径：
        A --r1--> B --r2--> C

    生成动作：
        1. current_entity=A, partial_path=[], action=[A, r1, B]
        2. current_entity=B, partial_path=[[A, r1, B]], action=[B, r2, C]
        3. current_entity=C, partial_path=[[A, r1, B], [B, r2, C]], action=["STOP"]

    这些标签用于 warmup 阶段训练模型：
    - 在当前实体 current_entity
    - 基于已经走过的 partial_path
    - 预测下一步应该选择哪条边，或者在答案处停止

    注意：为适配 parquet schema，STOP 被保存成 ["STOP"]，而不是字符串 "STOP"。
    """
    labels: List[Dict[str, Any]] = []
    seen = set()

    for path in gold_paths:
        partial_path: List[List[str]] = []
        for edge in path:
            if len(edge) != 3:
                continue
            # 非终止动作：当前实体就是这条边的 head，action 是完整三元组。
            label = {
                "current_entity": edge[0],
                "partial_path": [list(item) for item in partial_path],
                "action": list(edge),
            }
            key = json.dumps(label, ensure_ascii=False, sort_keys=True)
            if key not in seen:
                labels.append(label)
                seen.add(key)
            partial_path.append(list(edge))

        if path:
            # 每条完整 gold path 结束后，都补一个 STOP 动作，表示已经到达答案实体。
            stop_label = {
                "current_entity": path[-1][2],
                "partial_path": [list(item) for item in partial_path],
                "action": ["STOP"],
            }
            key = json.dumps(stop_label, ensure_ascii=False, sort_keys=True)
            if key not in seen:
                labels.append(stop_label)
                seen.add(key)

    return labels


def process_sample(
    sample: Dict[str, Any],
    max_hops: int,
    max_paths_per_pair: int,
) -> Dict[str, Any]:
    """处理单条样本，输出 warmup_data 的一行记录。

    输入样本字段来自 processed/webqsp_train_subgraph.parquet：
    - id
    - question
    - q_entity
    - a_entity
    - subgraph_nodes
    - subgraph_triples
    - subgraph_relations 不直接读取；输出关系由最终 triples 推导

    输出字段对应用户要求的格式：
    - topic_entities 对应原始 q_entity
    - answer_entities 对应原始 a_entity
    - subgraph.nodes 保存局部图节点
    - subgraph.relations 保存局部图关系
    - subgraph.triples 保存局部图三元组
    - gold_paths 保存从主题实体到答案实体的路径
    - action_labels 保存路径展开后的动作级监督
    """
    triples = normalize_triples(sample.get("subgraph_triples"))
    topic_entities = normalize_entities(sample.get("q_entity"))
    answer_entities = normalize_entities(sample.get("a_entity"))

    nodes = normalize_entities(sample.get("subgraph_nodes"))
    if not triples and sample.get("graph") is not None:
        # 某些 parquet reader 读嵌套的 subgraph_triples 时会失败或读成 None。
        # 此时 iter_samples 会把原始 train parquet 中的 graph 字段按 id 补进来。
        # 这里再用 subgraph_nodes 过滤原始 graph，只保留局部图内部的边。
        raw_triples = normalize_triples(sample.get("graph"))
        node_set = set(nodes)
        triples = [
            triple
            for triple in raw_triples
            if not node_set or (triple[0] in node_set and triple[2] in node_set)
        ]
    if not nodes:
        # 如果输入没有 subgraph_nodes，就从三元组头尾实体中恢复节点集合。
        nodes = triples_to_nodes(triples)
    # relations 从当前样本最终使用的 triples 中提取，保证和局部图边集合一致。
    relations = triples_to_relations(triples)

    graph = build_graph(triples)
    gold_paths = find_gold_paths(
        graph=graph,
        triples=triples,
        topic_entities=topic_entities,
        answer_entities=answer_entities,
        max_hops=max_hops,
        max_paths_per_pair=max_paths_per_pair,
    )

    return {
        "id": str(sample.get("id") or ""),
        "question": str(sample.get("question") or ""),
        "topic_entities": topic_entities,
        "answer_entities": answer_entities,
        "subgraph": {
            "nodes": nodes,
            "relations": relations,
            "triples": [list(triple) for triple in triples],
        },
        "gold_paths": gold_paths,
        "action_labels": build_action_labels(gold_paths),
    }


def load_fallback_graphs(train_dir: Optional[str]) -> Dict[str, Any]:
    """加载原始训练集 graph 字段，作为 processed parquet 嵌套列读取失败时的兜底。

    背景：
    当前环境中 pyarrow 读取 webqsp_train_subgraph.parquet 的嵌套列可能报
    "Repetition level histogram size mismatch"；fastparquet 虽然能读行，
    但 subgraph_triples 可能变成 None。

    兜底方案：
    - 从 datasets/webqsp/train/*.parquet 中读取 id 和 graph
    - 建立 id -> graph 的映射
    - 后续 process_sample 再按 subgraph_nodes 把原始 graph 过滤回局部图 triples，
      并从过滤后的 triples 重新推导 subgraph.relations
    """
    if not train_dir:
        return {}

    path = Path(train_dir)
    if not path.is_dir():
        return {}

    graph_by_id: Dict[str, Any] = {}
    for parquet_path in sorted(path.glob("*.parquet")):
        # 原始 train parquet 的 graph 字段保存完整候选图，通常能被 pandas/pyarrow 正常读出。
        df = pd.read_parquet(parquet_path, columns=["id", "graph"])
        for row in df.itertuples(index=False):
            graph_by_id[str(row.id)] = row.graph
    return graph_by_id


def iter_samples(
    input_path: str,
    limit: Optional[int],
    input_batch_size: int,
    fallback_train_dir: Optional[str],
) -> Iterable[Dict[str, Any]]:
    """流式读取输入样本，支持 parquet / jsonl / json。

    parquet 读取优先级：
    1. 先用 pyarrow 的 ParquetFile.iter_batches 分批读取，内存占用更小
    2. 如果 pyarrow 因嵌套列兼容问题失败，再用 fastparquet 兜底读取
    3. 如果 fastparquet 读出的 subgraph_triples 有缺失，则加载原始 train graph

    limit 用于调试时只处理前 N 条样本。
    """
    path = Path(input_path)
    columns = [
        "id",
        "question",
        "q_entity",
        "a_entity",
        "subgraph_nodes",
        "subgraph_triples",
    ]

    if path.suffix.lower() == ".parquet":
        try:
            num_yielded = 0
            parquet_file = pq.ParquetFile(path)
            # 分批读取，避免把大 parquet 一次性全部加载到内存中。
            for batch in parquet_file.iter_batches(batch_size=input_batch_size, columns=columns):
                table = pa.Table.from_batches([batch])
                for row in table.to_pylist():
                    if limit is not None and num_yielded >= limit:
                        return
                    yield row
                    num_yielded += 1
            return
        except Exception:
            # pyarrow 对某些历史 parquet writer 产生的深层嵌套 LIST 列不兼容；
            # 这里尝试 fastparquet 作为第二读取方案。
            try:
                df = pd.read_parquet(path, columns=columns, engine="fastparquet")
            except Exception as fastparquet_exc:
                raise RuntimeError(
                    "Failed to read parquet input with pyarrow. A fastparquet "
                    "fallback was attempted but is unavailable or also failed. "
                    "Install fastparquet or regenerate the source parquet with "
                    "a pyarrow-compatible writer."
                ) from fastparquet_exc

        if "subgraph_triples" in df.columns and df["subgraph_triples"].isna().any():
            # fastparquet 可能能读出行和普通 list 列，但把更深层的 triples 列读成 None。
            # 这时把原始 graph 按 id 拼回 df，后续处理时再过滤成子图 triples，
            # 并由过滤后的 triples 生成子图 relations。
            graph_by_id = load_fallback_graphs(fallback_train_dir)
            if graph_by_id:
                df = df.copy()
                df["graph"] = df["id"].astype(str).map(graph_by_id)

        if limit is not None:
            df = df.head(limit)
        yield from df.to_dict(orient="records")
        return

    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        # JSONL/NDJSON：一行一个样本，适合大文件流式读取。
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if limit is not None and idx >= limit:
                    break
                if line.strip():
                    yield json.loads(line)
        return

    if path.suffix.lower() == ".json":
        # JSON：假设文件整体是 list[dict] 或可切片的样本列表。
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        rows = data[:limit] if limit is not None else data
        yield from rows
        return

    raise ValueError(f"Unsupported input file type: {path}")


def infer_total(input_path: str, limit: Optional[int]) -> Optional[int]:
    """推断输入样本总数，用于 tqdm 进度条显示。

    parquet 可以直接从 metadata 读出行数，不需要扫描数据内容。
    JSON/JSONL 这里不额外统计，避免为了进度条多读一次文件。
    """
    total: Optional[int] = None
    if Path(input_path).suffix.lower() == ".parquet":
        try:
            total = pq.ParquetFile(input_path).metadata.num_rows
        except Exception:
            total = None
    if total is not None and limit is not None:
        return min(total, limit)
    return total


class StreamingParquetWriter:
    """分批写出 parquet 的简单封装。

    处理样本时可能产生很大的 subgraph/gold_paths/action_labels 字段。
    如果把所有输出记录攒到内存最后再写，容易造成内存压力。
    因此这里用 ParquetWriter 分批写 row group。
    """

    def __init__(self, output_path: str) -> None:
        self.path = Path(output_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # zstd 压缩通常对嵌套文本字段有不错压缩率，同时读写速度也比较稳。
        self.writer: Optional[pq.ParquetWriter] = pq.ParquetWriter(
            where=self.path,
            schema=OUTPUT_SCHEMA,
            compression="zstd",
        )

    def write_batch(self, records: Sequence[Dict[str, Any]]) -> None:
        """把一批 Python dict 按固定 schema 转成 Arrow table 并写入 parquet。"""
        if not records:
            return
        table = pa.Table.from_pylist(list(records), schema=OUTPUT_SCHEMA)
        assert self.writer is not None
        self.writer.write_table(table)

    def close(self) -> None:
        """关闭底层 ParquetWriter，确保文件 footer 正确写入。"""
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def __enter__(self) -> "StreamingParquetWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    默认不传参数时，会读取 WebQSP processed 子图 parquet，
    并把 warmup_data.parquet 写到同一个 processed 目录下。
    """
    parser = argparse.ArgumentParser(
        description="Build warmup graph-path data from WebQSP subgraph parquet."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Input parquet/json/jsonl file.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output parquet file.")
    parser.add_argument(
        "--fallback-train-dir",
        default=DEFAULT_FALLBACK_TRAIN_DIR,
        help=(
            "Original train parquet directory used to recover graph triples if "
            "the processed parquet nested triple column cannot be read."
        ),
    )
    parser.add_argument("--max-hops", type=int, default=3, help="Max directed path length.")
    parser.add_argument(
        "--max-paths-per-pair",
        type=int,
        default=50,
        help="Max paths for each topic_entity/answer_entity pair.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Output write batch size.")
    parser.add_argument(
        "--input-batch-size",
        type=int,
        default=16,
        help="Input parquet read batch size.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional debug sample limit.")
    return parser.parse_args()


def main() -> None:
    """脚本入口：读取样本 -> 处理路径和动作标签 -> 分批写出 parquet。"""
    args = parse_args()

    # records 是当前待写出的缓存批次，不是全量数据。
    records: List[Dict[str, Any]] = []
    num_samples = 0
    num_paths = 0
    num_actions = 0

    with StreamingParquetWriter(args.output) as writer:
        for sample in tqdm(
            iter_samples(
                args.input,
                args.limit,
                args.input_batch_size,
                args.fallback_train_dir,
            ),
            desc="Build warmup data",
            total=infer_total(args.input, args.limit),
        ):
            record = process_sample(
                sample=sample,
                max_hops=args.max_hops,
                max_paths_per_pair=args.max_paths_per_pair,
            )
            records.append(record)
            num_samples += 1
            num_paths += len(record["gold_paths"])
            num_actions += len(record["action_labels"])

            if len(records) >= args.batch_size:
                # 达到 batch_size 就写一次，控制内存占用。
                writer.write_batch(records)
                records.clear()

        # 写出最后不足一个 batch 的尾部记录。
        writer.write_batch(records)

    # 打印整体统计，便于快速检查路径覆盖率和动作标签规模。
    print(f"Saved {num_samples} samples to {args.output}")
    print(f"Gold paths: {num_paths}")
    print(f"Action labels: {num_actions}")


if __name__ == "__main__":
    main()
