import argparse
import ast
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


Triple = Tuple[str, str, str]

# 默认输入是已经抽好的 WebQSP 局部图；默认输出是本阶段要生成的
# 路径监督 + 动作级监督数据。
DEFAULT_INPUT_PATH = (
    "/home/being/code/xudu/selfrag/datasets/webqsp/processed/"
    "webqsp_train_subgraph.parquet"
)
DEFAULT_OUTPUT_PATH = (
    "/home/being/code/xudu/selfrag/datasets/webqsp/processed/"
    "webqsp_train_sft_paths.parquet"
)

OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("question", pa.string()),
        pa.field("q_entity", pa.list_(pa.string())),
        pa.field("a_entity", pa.list_(pa.string())),
        # positive_paths:
        #   list[path] -> list[triple] -> list[str(head/relation/tail)]
        pa.field("positive_paths", pa.list_(pa.list_(pa.list_(pa.string())))),
        pa.field(
            "action_supervision",
            pa.list_(
                pa.struct(
                    [
                        pa.field("question", pa.string()),
                        pa.field("q_entity", pa.list_(pa.string())),
                        pa.field("a_entity", pa.list_(pa.string())),
                        pa.field("e0", pa.string()),
                        pa.field("et", pa.string()),
                        pa.field("hop", pa.int64()),
                        pa.field("path_id", pa.int64()),
                        pa.field("candidate_actions", pa.list_(pa.list_(pa.string()))),
                        pa.field("positive_action", pa.list_(pa.string())),
                    ]
                )
            ),
        ),
    ]
)


def parse_maybe_list(value: Any) -> List[Any]:
    """把 parquet/json 里可能出现的 list-like 字段统一转成 Python list。

    数据在不同存储格式下可能会变成：
    - 原生 list / tuple / set
    - numpy/pyarrow 的 array，带有 tolist()
    - 字符串形式的列表，例如 "['Justin Bieber']"
    - 普通字符串，例如 "Justin Bieber"

    后续实体和三元组规范化都基于这个函数，避免在每处重复处理格式差异。
    """
    if value is None:
        return []

    # pandas 读取 parquet 后，嵌套列常会是 numpy/pyarrow array。
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple, dict, str)):
        value = value.tolist()

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed = ast.literal_eval(stripped)
        except Exception:
            try:
                parsed = json.loads(stripped)
            except Exception:
                # 不是列表字符串时，把它视为单个实体/值。
                return [stripped]
        return parse_maybe_list(parsed)

    if isinstance(value, (list, tuple, set)):
        return list(value)

    return [value]


def normalize_entities(value: Any) -> List[str]:
    """规范化 q_entity / a_entity，并保持原始顺序去重。"""
    entities: List[str] = []
    seen = set()
    for item in parse_maybe_list(value):
        if item is None:
            continue
        ent = str(item).strip()
        if ent and ent not in seen:
            entities.append(ent)
            seen.add(ent)
    return entities


def normalize_triples(value: Any) -> List[Triple]:
    """规范化 subgraph_triples，只保留合法的 (head, relation, tail)。"""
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

        # 每条三元组会被解释为一条有向边：
        #   head --relation--> tail
        h, r, t = item
        if h is None or r is None or t is None:
            continue

        triple = (str(h).strip(), str(r).strip(), str(t).strip())
        if all(triple) and triple not in seen:
            triples.append(triple)
            seen.add(triple)

    return triples


def build_multidigraph(triples: Sequence[Triple]) -> nx.MultiDiGraph:
    """从三元组构建有向多重图。

    使用 MultiDiGraph 是因为同一对实体之间可能存在多种关系，不能用普通
    DiGraph 把边覆盖掉。
    """
    graph = nx.MultiDiGraph()
    for h, relation, t in triples:
        graph.add_edge(h, t, relation=relation)
    return graph


def build_adjacency(triples: Sequence[Triple]) -> Dict[str, List[Triple]]:
    """构建动作空间 A(s_t)：每个 head 节点对应所有可选出边。"""
    adjacency: DefaultDict[str, List[Triple]] = defaultdict(list)
    for triple in triples:
        adjacency[triple[0]].append(triple)
    return dict(adjacency)


def find_positive_paths(
    graph: nx.MultiDiGraph,
    triples: Sequence[Triple],
    q_entities: Sequence[str],
    a_entities: Sequence[str],
    max_hops: int = 3,
    max_paths_per_pair: int = 50,
) -> List[List[List[str]]]:
    """搜索从任意 q_entity 到任意 a_entity 的有向正路径。

    返回格式是：
    [
      [
        [head, relation, tail],
        [head, relation, tail],
      ],
      ...
    ]

    max_hops 默认设为 3，对应当前训练假设中 T <= L，且局部图来自多跳扩展。
    """
    adjacency = build_adjacency(triples)
    answer_set = set(a_entities)
    paths: List[List[List[str]]] = []
    seen_paths = set()

    def dfs(
        current: str,
        target: str,
        path: List[Triple],
        visited_nodes: set,
        remaining_hops: int,
    ) -> None:
        # 控制每个实体对的路径数量，避免高出度节点导致输出爆炸。
        if len(paths_for_pair) >= max_paths_per_pair:
            return

        # 找到答案实体且路径非空时，记录一条完整正路径。
        if current == target and path:
            key = tuple(path)
            if key not in seen_paths:
                paths_for_pair.append(path.copy())
                seen_paths.add(key)
            return
        if remaining_hops == 0:
            return

        for edge in adjacency.get(current, []):
            _, _, tail = edge
            # 避免在局部图里绕环；允许 tail == target，这样能正常闭合到答案。
            if tail in visited_nodes and tail != target:
                continue

            # DFS 进入下一跳；回溯时恢复 path 和 visited_nodes。
            path.append(edge)
            visited_nodes.add(tail)
            dfs(tail, target, path, visited_nodes, remaining_hops - 1)
            visited_nodes.discard(tail)
            path.pop()

    for q_entity in q_entities:
        # q/a 不在图中时不可能产生路径，直接跳过。
        if q_entity not in graph:
            continue
        for a_entity in answer_set:
            if a_entity not in graph:
                continue
            paths_for_pair: List[List[Triple]] = []
            dfs(q_entity, a_entity, [], {q_entity}, max_hops)
            paths.extend([[list(edge) for edge in path] for path in paths_for_pair])

    return paths


def build_action_supervision(
    question: str,
    q_entities: Sequence[str],
    a_entities: Sequence[str],
    positive_paths: Sequence[Sequence[Sequence[str]]],
    adjacency: Dict[str, List[Triple]],
) -> List[Dict[str, Any]]:
    """把路径监督展开为动作级监督。

    对一条正路径：
      e0 --r0--> e1 --r1--> e2

    会生成两个训练点：
      1. 当前节点 et=e0，候选动作 A(st)=e0 的所有出边，正确动作 a_t+=r0
      2. 当前节点 et=e1，候选动作 A(st)=e1 的所有出边，正确动作 a_t+=r1

    这正好对应：
      问题 q、主题实体 e0、当前节点 et、候选动作 A(st)、正确动作 a_t+
    """
    records: List[Dict[str, Any]] = []

    for path_id, path in enumerate(positive_paths):
        if not path:
            continue
        e0 = path[0][0]
        for hop, edge in enumerate(path):
            current_node = edge[0]
            # A(s_t)：当前节点的所有出边。训练时模型需要从这里选中 positive_action。
            candidates = [list(candidate) for candidate in adjacency.get(current_node, [])]
            records.append(
                {
                    "question": question,
                    "q_entity": list(q_entities),
                    "a_entity": list(a_entities),
                    "e0": e0,
                    "et": current_node,
                    "hop": hop,
                    "path_id": path_id,
                    "candidate_actions": candidates,
                    "positive_action": list(edge),
                }
            )

    return records


def process_sample(
    sample: Dict[str, Any],
    max_hops: int = 3,
    max_paths_per_pair: int = 50,
) -> Dict[str, Any]:
    """处理单条样本：规范化字段、建图、找正路径、展开动作监督。"""
    sample_id = sample.get("id")
    question = str(sample.get("question") or "")
    q_entities = normalize_entities(sample.get("q_entity"))
    a_entities = normalize_entities(sample.get("a_entity"))
    triples = normalize_triples(sample.get("subgraph_triples"))

    graph = build_multidigraph(triples)

    # 正路径是样本级监督：从主题实体走到答案实体的三元组序列。
    positive_paths = find_positive_paths(
        graph=graph,
        triples=triples,
        q_entities=q_entities,
        a_entities=a_entities,
        max_hops=max_hops,
        max_paths_per_pair=max_paths_per_pair,
    )

    # 邻接表是动作空间：给动作级 SFT 生成每个状态下的候选动作。
    adjacency = build_adjacency(triples)
    action_supervision = build_action_supervision(
        question=question,
        q_entities=q_entities,
        a_entities=a_entities,
        positive_paths=positive_paths,
        adjacency=adjacency,
    )

    return {
        "id": sample_id,
        "question": question,
        "q_entity": q_entities,
        "a_entity": a_entities,
        "positive_paths": positive_paths,
        "action_supervision": action_supervision,
    }


def iter_samples(
    input_path: str,
    limit: Optional[int] = None,
    input_batch_size: int = 16,
) -> Iterable[Dict[str, Any]]:
    """按输入文件类型读取样本。

    支持 parquet / json / jsonl，便于在 parquet 兼容性不稳定时先转成 JSONL
    再运行同一套路径抽取逻辑。
    """
    path = Path(input_path)
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        rows = data[:limit] if limit is not None else data
        yield from rows
        return

    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if limit is not None and idx >= limit:
                    break
                if line.strip():
                    yield json.loads(line)
        return

    if path.suffix.lower() == ".parquet":
        # 只读取本阶段需要的列，避免把无关的大字段读进内存。
        columns = ["id", "question", "q_entity", "a_entity", "subgraph_triples"]
        try:
            num_yielded = 0
            parquet_file = pq.ParquetFile(path)
            for record_batch in parquet_file.iter_batches(
                batch_size=input_batch_size,
                columns=columns,
            ):
                table = pa.Table.from_batches([record_batch])
                for row in table.to_pylist():
                    if limit is not None and num_yielded >= limit:
                        return
                    yield row
                    num_yielded += 1
            return
        except Exception as pyarrow_exc:
            # 某些 parquet 文件在 pyarrow 版本不匹配时会读失败；
            # 如果环境装了 fastparquet，就再尝试一次。
            try:
                df = pd.read_parquet(path, columns=columns, engine="fastparquet")
            except Exception as fastparquet_exc:
                raise RuntimeError(
                    "Failed to read parquet input with both pyarrow and "
                    "fastparquet. If this file was produced by a different "
                    "parquet writer version, install a compatible reader or "
                    "convert it to JSON/JSONL first and pass that file with "
                    "--input."
                ) from fastparquet_exc
        if limit is not None:
            df = df.head(limit)
        yield from df.to_dict(orient="records")
        return

    raise ValueError(f"Unsupported input file type: {path}")


def infer_total_samples(input_path: str, limit: Optional[int] = None) -> Optional[int]:
    """尽量推断 tqdm 的 total，让流式处理时也能显示百分比进度。

    parquet 的总行数可以从 metadata 读取，不需要把数据加载进内存。
    JSON/JSONL 在这里不额外扫描文件，避免为了进度条增加一次大文件读取。
    """
    path = Path(input_path)
    total: Optional[int] = None

    if path.suffix.lower() == ".parquet":
        try:
            total = pq.ParquetFile(path).metadata.num_rows
        except Exception:
            total = None

    if total is not None and limit is not None:
        return min(total, limit)
    return total


class StreamingParquetWriter:
    """分批写出 parquet，避免把全量训练数据留在内存里。"""

    def __init__(self, output_path: str) -> None:
        self.path = Path(output_path)
        if self.path.suffix.lower() != ".parquet":
            raise ValueError(f"Output path must be a .parquet file: {self.path}")

        self.path.parent.mkdir(parents=True, exist_ok=True)

        # ParquetWriter 支持多次 write_table，每次写一个 row group；
        # 这就是“一边生成一边保存”的核心。
        self.parquet_writer: Optional[pq.ParquetWriter] = pq.ParquetWriter(
            where=self.path,
            schema=OUTPUT_SCHEMA,
            compression="zstd",
        )

    def write_batch(self, records: Sequence[Dict[str, Any]]) -> None:
        if not records:
            return

        table = pa.Table.from_pylist(list(records), schema=OUTPUT_SCHEMA)
        assert self.parquet_writer is not None
        self.parquet_writer.write_table(table)

    def close(self) -> None:
        if self.parquet_writer is not None:
            self.parquet_writer.close()
            self.parquet_writer = None

    def __enter__(self) -> "StreamingParquetWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def parse_args() -> argparse.Namespace:
    """命令行参数：默认直接处理 WebQSP train subgraph parquet。"""
    parser = argparse.ArgumentParser(
        description=(
            "Build positive graph paths and action-level SFT supervision from "
            "WebQSP subgraph samples."
        )
    )
    parser.add_argument("--input", default=DEFAULT_INPUT_PATH, help="Input parquet/json/jsonl file.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Output parquet file.")
    parser.add_argument("--max-hops", type=int, default=3, help="Max directed path length.")
    parser.add_argument(
        "--max-paths-per-pair",
        type=int,
        default=50,
        help="Max positive paths for each q_entity/a_entity pair.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of processed samples to buffer before writing one output batch.",
    )
    parser.add_argument(
        "--input-batch-size",
        type=int,
        default=16,
        help="Number of parquet rows to read at a time when streaming parquet input.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit for debugging.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 不再把所有样本和所有输出一次性攒进内存；每处理 batch_size 条就写一次。
    batch: List[Dict[str, Any]] = []
    num_samples = 0
    num_paths = 0
    num_actions = 0
    total_samples = infer_total_samples(args.input, limit=args.limit)

    with StreamingParquetWriter(args.output) as writer:
        for sample in tqdm(
            iter_samples(
                args.input,
                limit=args.limit,
                input_batch_size=args.input_batch_size,
            ),
            desc="Build SFT data",
            total=total_samples,
        ):
            record = process_sample(
                sample=sample,
                max_hops=args.max_hops,
                max_paths_per_pair=args.max_paths_per_pair,
            )
            batch.append(record)
            num_samples += 1
            num_paths += len(record["positive_paths"])
            num_actions += len(record["action_supervision"])

            if len(batch) >= args.batch_size:
                writer.write_batch(batch)
                batch.clear()

        writer.write_batch(batch)

    # 打印整体统计，便于快速判断路径覆盖率和动作监督规模。
    print(f"Saved {num_samples} samples to {args.output}")
    print(f"Positive paths: {num_paths}")
    print(f"Action supervision records: {num_actions}")


if __name__ == "__main__":
    main()
