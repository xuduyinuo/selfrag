from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
from torch.utils.data import Dataset


DEFAULT_CHECKPOINT_DIR = "/home/being/code/xudu/selfrag/checkpoints"


def set_seed(seed: int) -> None:
    # 固定随机种子。
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_timestamped_save_path(save_path: Optional[str]) -> Path:
    """生成带时间戳的 warm-up checkpoint 路径。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"train_warmup_{timestamp}.pt"
    if not save_path:
        return Path(DEFAULT_CHECKPOINT_DIR) / filename

    path = Path(save_path)
    if path.suffix == ".pt":
        return path.parent / filename
    return path / filename


class WarmupDataset(Dataset):
    """按“问题样本”读取 warmup_data 数据。"""

    def __init__(self, train_file: str) -> None:
        self.train_file = train_file
        self.samples = self._load_samples(train_file)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.samples[index]

    @staticmethod
    def _load_samples(path: str) -> List[Dict[str, Any]]:
        # 支持 jsonl/json/parquet 三种格式。
        file_path = Path(path)
        suffix = file_path.suffix.lower()
        if suffix in {".jsonl", ".ndjson"}:
            samples = []
            with file_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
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
