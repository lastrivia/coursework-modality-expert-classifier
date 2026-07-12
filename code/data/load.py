from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, TensorDataset


N_LABELS = 18
IMAGE_DIM = 768
BERT_DIM = 768
CLIP_DIM = 768
LLM_DIM = 54
LLM_INDEX = 6
LABEL_INDEX = 7


def list_column(table, name: str, dim: int):
    values = np.asarray(table[name].combine_chunks().values, dtype=np.float32)
    return values.reshape(table.num_rows, dim)


def read_parquet(path: Path, include_id: bool = False):
    table = pq.read_table(path)
    vae_text = list_column(table, "vae_text", BERT_DIM + CLIP_DIM)
    tensors = [
        list_column(table, "image", IMAGE_DIM),
        list_column(table, "text_bert", BERT_DIM),
        list_column(table, "text_clip", CLIP_DIM),
        list_column(table, "vae_image", IMAGE_DIM),
        vae_text[:, :BERT_DIM],
        vae_text[:, BERT_DIM:],
        list_column(table, "llm_score", LLM_DIM),
        list_column(table, "label", N_LABELS),
        table["has_image"].to_numpy(zero_copy_only=False).astype(np.float32),
        table["has_text"].to_numpy(zero_copy_only=False).astype(np.float32),
        table["has_llm"].to_numpy(zero_copy_only=False).astype(np.float32),
        table["has_vae"].to_numpy(zero_copy_only=False).astype(np.float32),
    ]
    tensors = [torch.from_numpy(x.copy()).float() for x in tensors]
    if include_id:
        ids = table["example_id"].to_numpy(zero_copy_only=False).astype(np.int64)
        tensors = [torch.from_numpy(ids)] + tensors
    return TensorDataset(*tensors)


def concat_datasets(datasets: list[TensorDataset]):
    columns = zip(*(dataset.tensors for dataset in datasets))
    return TensorDataset(*[torch.cat(items, dim=0) for items in columns])


def load_folds(dataset_dir: Path, folds: list[int], batch_size: int, shuffle: bool):
    dataset = concat_datasets([read_parquet(dataset_dir / f"train_{fold}.parquet") for fold in folds])
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def load_file(path: Path, batch_size: int, shuffle: bool = False, include_id: bool = False):
    return DataLoader(read_parquet(path, include_id=include_id), batch_size=batch_size, shuffle=shuffle)
