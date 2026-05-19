import json
import ast
import argparse
from typing import Any, Dict, List, Tuple, Set, Optional

import pandas as pd
import networkx as nx
import os

# tqdm 可视化进度条
from tqdm import tqdm


Triple = Tuple[str, str, str]


def normalize_graph_triples(raw_graph: Any) -> List[Triple]:
    """
    将样本中的 graph 字段统一转换为 List[Tuple[head, relation, tail]]。

    支持几种常见情况：
    1. graph 已经是 list，例如 [[h, r, t], ...]
    2. graph 是字符串形式的 list，例如 "[['h','r','t'], ...]"
    3. graph 为空或格式异常时返回空列表
    """
    if raw_graph is None:
        return []

    if isinstance(raw_graph, str):
        try:
            raw_graph = ast.literal_eval(raw_graph)
        except Exception:
            try:
                raw_graph = json.loads(raw_graph)
            except Exception:
                return []

    # parquet 常把 object 列读成 numpy.ndarray，统一转成 Python list 再处理。
    if hasattr(raw_graph, "tolist") and not isinstance(raw_graph, (list, tuple, dict, str)):
        try:
            raw_graph = raw_graph.tolist()
        except Exception:
            return []

    triples: List[Triple] = []

    if not isinstance(raw_graph, list):
        return triples

    for item in raw_graph:
        if hasattr(item, "tolist") and not isinstance(item, (list, tuple, dict, str)):
            try:
                item = item.tolist()
            except Exception:
                continue

        if not isinstance(item, (list, tuple)) or len(item) != 3:
            continue

        h, r, t = item

        if h is None or r is None or t is None:
            continue

        h = str(h).strip()
        r = str(r).strip()
        t = str(t).strip()

        if h and r and t:
            triples.append((h, r, t))

    return triples


def build_multidigraph(triples: List[Triple]) -> nx.MultiDiGraph:
    """
    使用 NetworkX 将三元组构造成有向多重图。

    使用 MultiDiGraph 的原因：
    - 同一对实体之间可能存在多种关系；
    - 同一 head-tail 之间的多条边不能被覆盖。
    """
    graph = nx.MultiDiGraph()

    for h, r, t in triples:
        graph.add_node(h)
        graph.add_node(t)
        graph.add_edge(h, t, relation=r)

    return graph


def k_hop_nodes_directed(
    graph: nx.MultiDiGraph,
    source: str,
    k: int,
    direction: str = "both",
) -> Set[str]:
    """
    提取 source 的 k-hop 邻域节点。

    direction:
    - "out": 只沿出边扩展，适合严格从 topic entity 出发的路径检索；
    - "in": 只沿入边扩展；
    - "both": 同时考虑入边和出边，更适合 Freebase/WebQSP 这类图，
      因为很多有效证据路径可能在样本中以反向边形式出现。
    """
    if source not in graph:
        return set()

    visited: Set[str] = {source}
    frontier: Set[str] = {source}

    for _ in range(k):
        next_frontier: Set[str] = set()

        for node in frontier:
            if direction in {"out", "both"}:
                next_frontier.update(graph.successors(node))

            if direction in {"in", "both"}:
                next_frontier.update(graph.predecessors(node))

        next_frontier -= visited
        visited.update(next_frontier)
        frontier = next_frontier

        if not frontier:
            break

    return visited


def extract_query_subgraph(
    triples: List[Triple],
    q_entities: List[str],
    k: int = 3,
    direction: str = "both",
    keep_isolated_query_entities: bool = True,
) -> Dict[str, Any]:
    """
    按照 PathMind 第一阶段的 Query Subgraph Extraction 提取查询相关子图。

    输入：
    - triples: 当前样本提供的候选三元组图；
    - q_entities: 查询主题实体；
    - k: k-hop 邻域范围；
    - direction: k-hop 扩展方向；
    - keep_isolated_query_entities: 如果 q_entity 不在 graph 中，是否保留为孤立节点。

    输出：
    - nodes: 子图节点集合；
    - triples: 子图三元组集合；
    - relations: 子图关系集合；
    - num_nodes / num_triples / num_relations: 统计信息。
    """
    graph = build_multidigraph(triples)

    subgraph_nodes: Set[str] = set()

    for ent in q_entities:
        ent = str(ent).strip()
        if not ent:
            continue

        nodes = k_hop_nodes_directed(
            graph=graph,
            source=ent,
            k=k,
            direction=direction,
        )
        subgraph_nodes.update(nodes)

        if keep_isolated_query_entities and ent not in graph:
            subgraph_nodes.add(ent)

    # 提取两端节点都在 Eq 中的边，构造 Tq
    subgraph_triples: List[Triple] = []

    for h, r, t in triples:
        if h in subgraph_nodes and t in subgraph_nodes:
            subgraph_triples.append((h, r, t))

    subgraph_relations = sorted({r for _, r, _ in subgraph_triples})

    return {
        "nodes": sorted(subgraph_nodes),
        "relations": subgraph_relations,
        "triples": subgraph_triples,
        "num_nodes": len(subgraph_nodes),
        "num_relations": len(subgraph_relations),
        "num_triples": len(subgraph_triples),
    }


def process_one_sample(
    sample: Dict[str, Any],
    k: int = 3,
    direction: str = "both",
) -> Dict[str, Any]:
    """
    对单条 RoG/WebQSP 样本提取 query subgraph。
    """
    sample_id = sample.get("id")
    question = sample.get("question")
    q_entities = sample.get("q_entity", [])
    a_entities = sample.get("a_entity", [])
    answers = sample.get("answer", [])

    if isinstance(q_entities, str):
        try:
            q_entities = ast.literal_eval(q_entities)
        except Exception:
            q_entities = [q_entities]

    triples = normalize_graph_triples(sample.get("graph"))

    subgraph = extract_query_subgraph(
        triples=triples,
        q_entities=q_entities,
        k=k,
        direction=direction,
    )

    return {
        "id": sample_id,
        "question": question,
        "answer": answers,
        "q_entity": q_entities,
        "a_entity": a_entities,
        "subgraph_nodes": subgraph["nodes"],
        "subgraph_relations": subgraph["relations"],
        "subgraph_triples": subgraph["triples"],
        "num_subgraph_nodes": subgraph["num_nodes"],
        "num_subgraph_relations": subgraph["num_relations"],
        "num_subgraph_triples": subgraph["num_triples"],
    }


def process_json_file(
    input_path: str,
    output_path: Optional[str] = None,
    k: int = 3,
    direction: str = "both",
) -> List[Dict[str, Any]]:
    """
    处理你当前给的 10 条 JSON 样本。
    """
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results: List[Dict[str, Any]] = []
    for sample in tqdm(data, desc="Process JSON samples"):
        results.append(process_one_sample(sample, k=k, direction=direction))

    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    return results


def process_train_dir(
    train_dir: str,
    output_path: Optional[str] = None,
    k: int = 3,
    direction: str = "both",
) -> pd.DataFrame:
    """
    处理一个数据集的 `train` 目录，目录下可能包含多个数据文件（parquet/json/jsonl/txt 等）。

    行为说明：
    - 按文件类型读取样本，将每个样本通过 `process_one_sample` 处理后合并为一个 DataFrame；
    - 支持的文件类型：`.parquet`、`.json`（文件为 list 或单个 dict）、`.jsonl`/`.ndjson`/`.txt`（按行 JSON 或 Python 字面量）；
    - 遇到未识别类型则跳过；如果目录不存在或没有样本，则返回空的 DataFrame；
    - 如果指定 `output_path` 且处理结果非空，则保存为 parquet 文件。

    参数：
    - `train_dir`: train 目录的路径，例如 `/path/to/datasets/your_dataset/train`；
    - `output_path`: 可选，保存合并后结果的 parquet 路径；
    - `k`, `direction`: 传递给子图提取的参数。
    """
    train_dir = str(train_dir)
    if not os.path.isdir(train_dir):
        # 目录不存在，返回空 DataFrame
        return pd.DataFrame()


    # 仅处理目录下的 parquet 文件：按文件名排序，逐个读取并处理每行样本
    parquet_files = [
        os.path.join(train_dir, fname)
        for fname in sorted(os.listdir(train_dir))
        if fname.lower().endswith(".parquet")
    ]

    processed_rows: List[Dict[str, Any]] = []

    for path in tqdm(parquet_files, desc="Parquet files"):
        try:
            df = pd.read_parquet(path)
        except Exception as e:
            # 无法读取则跳过该文件
            print(f"Failed to read parquet: {path}, error: {type(e).__name__}: {e}")
            continue

        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Rows in {os.path.basename(path)}"):
            sample = row.to_dict()
            processed_rows.append(process_one_sample(sample, k=k, direction=direction))

    out_df = pd.DataFrame(processed_rows)

    if output_path is not None and not out_df.empty:
        try:
            # 确保输出目录存在
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            out_df.to_parquet(output_path, index=False)
            print(f"Successfully saved {len(out_df)} rows to: {output_path}")
        except Exception as e:
            print(f"Error saving parquet to {output_path}: {type(e).__name__}: {e}")
            raise

    return out_df


def process_dataset_train_dir(
    datasets_root: str,
    dataset_name: str,
    output_path: Optional[str] = None,
    k: int = 3,
    direction: str = "both",
) -> pd.DataFrame:
    """
    辅助函数：给定 `datasets` 根目录和数据集名，处理该数据集下的 `train` 子目录。

    示例：
        process_dataset_train_dir('/path/to/datasets', 'my_dataset')
        等价于处理 '/path/to/datasets/my_dataset/train'

    输出策略：
    - 若未传 `output_path`，默认输出到
      '/path/to/datasets/<dataset_name>/processed/<dataset_name>_train_subgraph.parquet'；
    - 若传入的是相对路径（例如仅文件名），会自动放到 `processed` 目录下；
    - 若传入的是绝对路径，则按给定绝对路径保存；
    - 对应输出目录不存在时会自动创建。
    """
    datasets_root = str(datasets_root)
    dataset_name = str(dataset_name)

    train_dir = os.path.join(datasets_root, dataset_name, "train")

    processed_dir = os.path.join(datasets_root, dataset_name, "processed")
    os.makedirs(processed_dir, exist_ok=True)

    if output_path is None:
        resolved_output_path = os.path.join(
            processed_dir,
            f"{dataset_name}_train_subgraph.parquet",
        )
    elif os.path.isabs(output_path):
        resolved_output_path = output_path
        os.makedirs(os.path.dirname(resolved_output_path), exist_ok=True)
    else:
        resolved_output_path = os.path.join(processed_dir, output_path)

    return process_train_dir(
        train_dir,
        output_path=resolved_output_path,
        k=k,
        direction=direction,
    )


def process_parquet_file(
    input_path: str,
    output_path: str,
    k: int = 3,
    direction: str = "both",
) -> pd.DataFrame:
    """
    处理最终 RoG-WebQSP parquet 数据。

    假设 parquet 中每行字段包括：
    - id
    - question
    - answer
    - q_entity
    - a_entity
    - graph

    如果字段名不同，可以在这里改。
    """
    df = pd.read_parquet(input_path)

    processed_rows: List[Dict[str, Any]] = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Process parquet rows"):
        sample = row.to_dict()
        processed = process_one_sample(
            sample=sample,
            k=k,
            direction=direction,
        )
        processed_rows.append(processed)

    out_df = pd.DataFrame(processed_rows)
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out_df.to_parquet(output_path, index=False)
    print(f"Successfully saved {len(out_df)} rows to: {output_path}")

    return out_df


if __name__ == "__main__":
    # 示例 1：处理当前 10 条 JSON 样本
    # json_results = process_json_file(
    #     input_path="/home/being/code/xudu/zidingyi/test_data_10rows.json",
    #     output_path="test_data_10rows_subgraph.json",
    #     k=3,
    #     direction="both",
    # )

    # print("Processed JSON samples:", len(json_results))
    # print("First sample subgraph stats:")
    # print({
    #     "id": json_results[0]["id"],
    #     "num_nodes": json_results[0]["num_subgraph_nodes"],
    #     "num_relations": json_results[0]["num_subgraph_relations"],
    #     "num_triples": json_results[0]["num_subgraph_triples"],
    # })

    # 示例 2：处理 RoG-WebQSP parquet
    # out_df = process_parquet_file(
    #     input_path="rog_webqsp_train.parquet",
    #     output_path="rog_webqsp_train_subgraph.parquet",
    #     k=3,
    #     direction="both",
    # )
    # print(out_df.head())

    # 示例 3：使用命令行参数处理 datasets/<dataset_name>/train 目录下的 parquet 文件
    # 目录策略：输出写入 datasets/<dataset_name>/processed/，若目录不存在会自动创建
    parser = argparse.ArgumentParser(
        description="Extract query subgraphs from parquet files under datasets/<dataset_name>/train"
    )
    parser.add_argument(
        "--datasets-root",
        type=str,
        default="/home/being/code/xudu/selfrag/datasets",
        help="datasets 根目录",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        required=True,
        help="数据集名称（例如 webqsp）",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="输出路径。为空时默认写到 datasets/<dataset_name>/processed/<dataset_name>_train_subgraph.parquet；"
             "若只给文件名，则写到 processed 目录下。",
    )
    parser.add_argument("--k", type=int, default=3, help="k-hop 范围")
    parser.add_argument(
        "--direction",
        type=str,
        default="both",
        choices=["in", "out", "both"],
        help="图扩展方向",
    )

    args = parser.parse_args()

    df = process_dataset_train_dir(
        datasets_root=args.datasets_root,
        dataset_name=args.dataset_name,
        output_path=args.output_path,
        k=args.k,
        direction=args.direction,
    )
    print("Processed rows:", len(df))