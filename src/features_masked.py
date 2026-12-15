"""Name That LLM Text Distortion（文本遮蔽）风格分词器（零外部下载依赖）。"""

import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

FUNCTION_WORDS: frozenset[str] = frozenset(
    ENGLISH_STOP_WORDS
    | {
        "because",
        "although",
        "though",
        "yet",
        "let",
        "really",
        "like",
        "s",
        "t",
        "ve",
        "ll",
        "don",
        "re",
        "m",
        "d",
    }
)

TOKEN_PATTERN = re.compile(r"\n|[^\W\d_]+|\d+|[^\w\s]|_")

MASKED_PARAMS = {
    "ngram_range": (1, 4),
    "min_df": 2,
    "max_features": 40_000,
    "lowercase": False,
    "sublinear_tf": True,
    "dtype": np.float32,
}


def masked_style_tokens(text: str) -> list[str]:
    """保留功能词、标点与换行，将实词替换为大小写/词长标记以剥离话题词。"""
    tokens = ["<START>"]
    for token in TOKEN_PATTERN.findall(text):
        lower = token.lower()
        if token.isalpha():
            if lower in FUNCTION_WORDS:
                tokens.append(lower)
            elif token.isupper():
                tokens.append("<UPPER>")
            elif token.istitle():
                tokens.append("<TITLE>")
            else:
                tokens.append(f"<W{min(len(token) // 3, 3)}>")
        elif token.isdigit():
            tokens.append("<NUMBER>")
        elif token == "\n":
            tokens.append("<NL>")
        else:
            tokens.append(token)
    tokens.append("<END>")
    return tokens
