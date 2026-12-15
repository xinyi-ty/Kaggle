"""Name That LLM 写作风格统计特征提取模块（支持 v1 32 维与 v2 50 维）。"""

import re
from typing import Callable, Iterable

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

STYLE_FEATURE_NAMES_V2_EXTRA: tuple[str, ...] = (
    "log_sentence_count",
    "mean_sentence_words",
    "std_sentence_words",
    "max_to_mean_sentence_ratio",
    "log_paragraph_count",
    "first_para_char_ratio",
    "last_para_char_ratio",
    "ordered_list_ratio",
    "log_backtick_rate",
    "contraction_rate_per_100w",
    "expanded_phrase_rate_per_100w",
    "ai_transition_rate_per_100w",
    "first_person_rate_per_100w",
    "qmark_exclam_sentence_ratio",
    "log_bold_colon_inside",
    "log_bold_colon_outside",
    "log_spaced_emdash_rate",
    "log_tight_emdash_rate",
)

STYLE_FEATURE_NAMES_V2: tuple[str, ...] = STYLE_FEATURE_NAMES + STYLE_FEATURE_NAMES_V2_EXTRA

_WORD_RE = re.compile(r"\b\w+\b")
_LIST_LINE_RE = re.compile(r"(?m)^\s*(?:[-*]|\d+[.)])\s+")
_ORDERED_LIST_LINE_RE = re.compile(r"(?m)^\s*\d+[.)]\s+")
_HEADING_LINE_RE = re.compile(r"(?m)^\s*#{1,6}\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_CONTRACTION_RE = re.compile(
    r"\b(?:don['’]t|doesn['’]t|didn['’]t|can['’]t|won['’]t|isn['’]t|aren['’]t|"
    r"wasn['’]t|weren['’]t|it['’]s|that['’]s|there['’]s|what['’]s|"
    r"i['’]m|you['’]re|we['’]re|they['’]re|i['’]ve|we['’]ve|you['’]ve|they['’]ve|"
    r"i['’]ll|we['’]ll|you['’]ll|they['’]ll|wouldn['’]t|couldn['’]t|shouldn['’]t)\b",
    re.IGNORECASE,
)
_EXPANDED_RE = re.compile(
    r"\b(?:do not|does not|did not|cannot|will not|is not|are not|was not|were not|"
    r"it is|that is|there is|what is|i am|you are|we are|they are|"
    r"i have|we have|you have|they have|would not|could not|should not)\b",
    re.IGNORECASE,
)
_AI_TRANSITIONS = frozenset({
    "however", "moreover", "furthermore", "notably", "overall",
    "additionally", "importantly", "essentially", "ultimately",
})
_FIRST_PERSON = frozenset({"i", "me", "my", "we", "us", "our"})
_BOLD_COLON_INSIDE_RE = re.compile(r"\*\*[^*\n]+:\*\*")
_BOLD_COLON_OUTSIDE_RE = re.compile(r"\*\*[^*\n]+\*\*:")


def extract_style_features(texts: Iterable[str]) -> np.ndarray:
    """将原始文本转换为 32 维 float32 基础写作风格特征矩阵（v1）。"""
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


def extract_style_features_v2(texts: Iterable[str]) -> np.ndarray:
    """在 v1 基础上追加 18 维句长节律、段落排版、缩略与口癖特征（共 50 维）。"""
    text_list = list(texts)
    v1_arr = extract_style_features(text_list)

    extra_rows: list[list[float]] = []
    for text in text_list:
        denom_char = max(len(text), 1)
        words = _WORD_RE.findall(text)
        denom_words_100 = max(len(words), 1) / 100.0

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        sent_lens = [len(_WORD_RE.findall(s)) for s in sentences] or [0]
        mean_slen = float(np.mean(sent_lens))
        std_slen = float(np.std(sent_lens))
        max_to_mean_slen = float(max(sent_lens) / max(mean_slen, 1.0))
        q_ex_sents = sum(1 for s in sentences if s.endswith(("?", "!"))) / max(len(sentences), 1)

        paras = [p.strip() for p in text.split("\n\n") if p.strip()] or [text]
        first_para_ratio = len(paras[0]) / denom_char
        last_para_ratio = len(paras[-1]) / denom_char

        total_list = len(_LIST_LINE_RE.findall(text))
        ordered_list = len(_ORDERED_LIST_LINE_RE.findall(text))
        ordered_list_ratio = ordered_list / max(total_list, 1)

        words_lower = [w.lower() for w in words]
        ai_trans_cnt = sum(1 for w in words_lower if w in _AI_TRANSITIONS)
        first_person_cnt = sum(1 for w in words_lower if w in _FIRST_PERSON)

        contraction_cnt = len(_CONTRACTION_RE.findall(text))
        expanded_cnt = len(_EXPANDED_RE.findall(text))

        spaced_emdash = text.count(" \u2014 ")
        tight_emdash = max(text.count("\u2014") - spaced_emdash, 0)

        extra_rows.append([
            float(np.log1p(len(sentences))),
            mean_slen,
            std_slen,
            max_to_mean_slen,
            float(np.log1p(len(paras))),
            first_para_ratio,
            last_para_ratio,
            ordered_list_ratio,
            float(np.log1p(1000.0 * text.count("`") / denom_char)),
            contraction_cnt / denom_words_100,
            expanded_cnt / denom_words_100,
            ai_trans_cnt / denom_words_100,
            first_person_cnt / denom_words_100,
            q_ex_sents,
            float(np.log1p(len(_BOLD_COLON_INSIDE_RE.findall(text)))),
            float(np.log1p(len(_BOLD_COLON_OUTSIDE_RE.findall(text)))),
            float(np.log1p(1000.0 * spaced_emdash / denom_char)),
            float(np.log1p(1000.0 * tight_emdash / denom_char)),
        ])

    extra_arr = np.asarray(extra_rows, dtype=np.float32)
    out = np.hstack([v1_arr, extra_arr]).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("v2 文风特征矩阵包含 NaN 或 Inf")
    return out


def get_style_extractor(version: str) -> Callable[[Iterable[str]], np.ndarray]:
    """根据版本标识返回对应的文风特征提取函数。"""
    if version == "v1":
        return extract_style_features
    if version == "v2":
        return extract_style_features_v2
    raise ValueError(f"不支持的文风特征版本: {version}")


def get_style_feature_names(version: str) -> tuple[str, ...]:
    """根据版本标识返回对应的特征名元组。"""
    if version == "v1":
        return STYLE_FEATURE_NAMES
    if version == "v2":
        return STYLE_FEATURE_NAMES_V2
    raise ValueError(f"不支持的文风特征版本: {version}")
