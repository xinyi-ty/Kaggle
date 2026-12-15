"""Name That LLM 写作风格统计特征提取模块（保留文本原始大小写与标点）。"""

import re
from typing import Iterable

import numpy as np

PUNCTUATION_MARKS: tuple[str, ...] = (
    ".", ",", ";", ":", "!", "?",
    "\u2014", "\u2013", "-", "(", ")", "\u2026",
    "'", '"', "\u2019", "\u201c", "\u2018", "\u201d", "*",
)

STYLE_FEATURE_NAMES: tuple[str, ...] = (
    "log_word_count",
    "log_char_count",
    "mean_word_len",
    "std_word_len",
    "type_token_ratio",
    "upper_ratio",
    "digit_ratio",
    "non_ascii_ratio",
    "log_newline_count",
    "log_double_newline_count",
    "log_bold_count",
    "log_list_line_count",
    "log_heading_line_count",
    *(f"punct_{i}_{repr(mark)}" for i, mark in enumerate(PUNCTUATION_MARKS)),
)

_WORD_RE = re.compile(r"\b\w+\b")
_LIST_LINE_RE = re.compile(r"(?m)^\s*(?:[-*]|\d+[.)])\s+")
_HEADING_LINE_RE = re.compile(r"(?m)^\s*#{1,6}\s+")


def extract_style_features(texts: Iterable[str]) -> np.ndarray:
    """将原始文本转换为 32 维 float32 写作风格特征矩阵。"""
    text_list = list(texts)
    if not text_list:
        raise ValueError("输入文本序列为空，无法提取文风特征")

    rows: list[list[float]] = []
    for text in text_list:
        if not isinstance(text, str):
            raise TypeError(f"文本元素必须为 str，实际为 {type(text).__name__}")

        char_len = len(text)
        denom_char = max(char_len, 1)

        words = _WORD_RE.findall(text)
        word_count = len(words)
        if word_count > 0:
            word_lens = [len(w) for w in words]
            mean_wlen = float(np.mean(word_lens))
            std_wlen = float(np.std(word_lens))
            ttr = len({w.lower() for w in words}) / word_count
        else:
            mean_wlen = 0.0
            std_wlen = 0.0
            ttr = 0.0

        upper_ratio = sum(ch.isupper() for ch in text) / denom_char
        digit_ratio = sum(ch.isdigit() for ch in text) / denom_char
        non_ascii_ratio = sum(ord(ch) > 127 for ch in text) / denom_char

        nl_count = text.count("\n")
        dbl_nl_count = text.count("\n\n")
        bold_count = text.count("**")
        list_count = len(_LIST_LINE_RE.findall(text))
        heading_count = len(_HEADING_LINE_RE.findall(text))

        punct_feats = [
            float(np.log1p(1000.0 * text.count(mark) / denom_char))
            for mark in PUNCTUATION_MARKS
        ]

        rows.append([
            float(np.log1p(word_count)),
            float(np.log1p(char_len)),
            mean_wlen,
            std_wlen,
            ttr,
            upper_ratio,
            digit_ratio,
            non_ascii_ratio,
            float(np.log1p(nl_count)),
            float(np.log1p(dbl_nl_count)),
            float(np.log1p(bold_count)),
            float(np.log1p(list_count)),
            float(np.log1p(heading_count)),
            *punct_feats,
        ])

    arr = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("文风特征矩阵包含 NaN 或 Inf")
    return arr
