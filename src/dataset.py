"""Name That LLM Step 5 数据集与 Head+Tail 动态填充模块（保留文本原貌）。"""

from typing import Sequence

import torch
from torch.utils.data import Dataset


def encode_head_tail(text: str, tokenizer, max_length: int) -> list[int]:
    """保留大小写与标点；超长文本采用 Head+Tail 拼接以保住开头与结尾风格。"""
    if max_length < 8:
        raise ValueError(f"max_length 过小: {max_length}")

    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    if cls_id is None or sep_id is None:
        raise ValueError("tokenizer 缺少 cls/bos 或 sep/eos 特殊标记 ID")

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    budget = max_length - 2

    if len(token_ids) > budget:
        head_len = budget // 2
        tail_len = budget - head_len
        token_ids = token_ids[:head_len] + token_ids[-tail_len:]

    return [int(cls_id), *token_ids, int(sep_id)]


class TextClassificationDataset(Dataset):
    """预编码文本分类数据集。"""

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer,
        max_length: int = 512,
        labels: Sequence[int] | None = None,
    ) -> None:
        if labels is not None and len(texts) != len(labels):
            raise ValueError(f"texts 与 labels 长度不一致: {len(texts)} vs {len(labels)}")
        self.encodings = [encode_head_tail(t, tokenizer, max_length) for t in texts]
        self.labels = list(labels) if labels is not None else None

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int) -> dict:
        item = {"input_ids": self.encodings[idx]}
        if self.labels is not None:
            item["label"] = self.labels[idx]
        return item


class DynamicPaddingCollator:
    """按 batch 内实际最大长度动态 padding，降低无效显存与计算开销。"""

    def __init__(self, pad_token_id: int) -> None:
        if pad_token_id is None:
            raise ValueError("tokenizer.pad_token_id 不能为 None")
        self.pad_token_id = int(pad_token_id)

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        batch_size = len(batch)

        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

        for i, item in enumerate(batch):
            seq = item["input_ids"]
            seq_len = len(seq)
            input_ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :seq_len] = 1

        out = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "label" in batch[0]:
            out["labels"] = torch.tensor([x["label"] for x in batch], dtype=torch.long)
        return out
