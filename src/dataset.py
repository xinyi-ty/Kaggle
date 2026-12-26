"""Name That LLM Step 5/8 数据集与 Head+Tail 动态填充模块（保留文本原貌）。"""

import math
import random
from typing import Sequence

import torch
from torch.utils.data import Dataset, Sampler


def encode_head_tail(
    text: str,
    tokenizer,
    max_length: int,
    newline_token: str | None = None,
) -> list[int]:
    """保留大小写与标点；超长文本采用 Head+Tail 拼接以保住开头与结尾风格。"""
    if max_length < 8:
        raise ValueError(f"max_length 过小: {max_length}")

    if newline_token is not None:
        text = text.replace("\n", newline_token)

    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    if cls_id is None and sep_id is None:
        raise ValueError("tokenizer 缺少 cls/bos 与 sep/eos 特殊标记 ID")

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    prefix = [int(cls_id)] if cls_id is not None else []
    suffix = [int(sep_id)] if sep_id is not None else []
    budget = max_length - len(prefix) - len(suffix)

    if len(token_ids) > budget:
        head_len = budget // 2
        tail_len = budget - head_len
        token_ids = token_ids[:head_len] + token_ids[-tail_len:]

    return [*prefix, *token_ids, *suffix]


class TextClassificationDataset(Dataset):
    """文本分类数据集（支持预编码与按需惰性编码）。"""

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer,
        max_length: int = 512,
        labels: Sequence[int] | None = None,
        newline_token: str | None = None,
        lazy: bool = False,
    ) -> None:
        if labels is not None and len(texts) != len(labels):
            raise ValueError(f"texts 与 labels 长度不一致: {len(texts)} vs {len(labels)}")
        self.labels = list(labels) if labels is not None else None
        self.lazy = lazy
        if lazy:
            self.texts = list(texts)
            self.tokenizer = tokenizer
            self.max_length = int(max_length)
            self.newline_token = newline_token
            self.encodings = None
        else:
            self.texts = None
            self.encodings = [
                encode_head_tail(t, tokenizer, max_length, newline_token=newline_token)
                for t in texts
            ]

    def __len__(self) -> int:
        return len(self.texts) if self.lazy else len(self.encodings)

    def __getitem__(self, idx: int) -> dict:
        input_ids = (
            encode_head_tail(
                self.texts[idx],
                self.tokenizer,
                self.max_length,
                newline_token=self.newline_token,
            )
            if self.lazy
            else self.encodings[idx]
        )
        item = {"input_ids": input_ids}
        if self.labels is not None:
            item["label"] = self.labels[idx]
        return item


class LengthBucketBatchSampler(Sampler[list[int]]):
    """先在兆批内按字符长度分桶排序，再随机打乱 batch 顺序以加速长序列训练。"""

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        seed: int = 42,
        bucket_mult: int = 50,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size 必须 >= 1: {batch_size}")
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.bucket_mult = int(bucket_mult)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """设置当前 epoch 以生成可复现的 batch 乱序。"""
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)

        mega_size = self.batch_size * self.bucket_mult
        batches: list[list[int]] = []
        for start in range(0, len(indices), mega_size):
            mega = indices[start : start + mega_size]
            mega.sort(key=self.lengths.__getitem__, reverse=True)
            for b_start in range(0, len(mega), self.batch_size):
                batches.append(mega[b_start : b_start + self.batch_size])

        rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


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
