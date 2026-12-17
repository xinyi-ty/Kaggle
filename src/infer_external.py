"""Name That LLM Exp 6.4/7：外部语料前置（单/双路）+ 联合 5 折离线推理脚本（零 pickle）。"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, hstack
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from features_masked import masked_style_tokens
from features_style import get_style_extractor
from infer import _transform_tfidf, _validate_submission
from metrics import ALL_MODELS


def _load_bundle(vocab_path: Path, weights_path: Path, metadata: dict) -> dict:
    """加载纯 json+npz 模型组件（兼容单路与双路外部特征）。"""
    for p in (vocab_path, weights_path):
        if not p.is_file():
            raise FileNotFoundError(f"缺少产物文件: {p}")

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    weights = np.load(weights_path)
    wp, cp, mp = metadata["word_params"], metadata["char_params"], metadata["mask_params"]

    return {
        "word_cv": CountVectorizer(vocabulary=vocab["word_vocab"], ngram_range=tuple(wp["ngram_range"]), lowercase=bool(wp["lowercase"]), token_pattern=wp["token_pattern"]),
        "word_idf_diag": diags(weights["word_idf"], offsets=0, format="csr"),
        "word_sublinear": bool(wp["sublinear_tf"]),
        "char_cv": CountVectorizer(vocabulary=vocab["char_vocab"], analyzer=cp["analyzer"], ngram_range=tuple(cp["ngram_range"]), lowercase=bool(cp["lowercase"])),
        "char_idf_diag": diags(weights["char_idf"], offsets=0, format="csr"),
        "char_sublinear": bool(cp["sublinear_tf"]),
        "mask_cv": CountVectorizer(vocabulary=vocab["mask_vocab"], tokenizer=masked_style_tokens, token_pattern=None, ngram_range=tuple(mp["ngram_range"]), lowercase=bool(mp["lowercase"])),
        "mask_idf_diag": diags(weights["mask_idf"], offsets=0, format="csr"),
        "mask_sublinear": bool(mp["sublinear_tf"]),
        "style_mean": weights["style_mean"],
        "style_scale": weights["style_scale"],
        "pool_mean": weights["pool_mean"] if "pool_mean" in weights else None,
        "pool_scale": weights["pool_scale"] if "pool_scale" in weights else None,
        "pool_svc_mean": weights["pool_svc_mean"] if "pool_svc_mean" in weights else None,
        "pool_svc_scale": weights["pool_svc_scale"] if "pool_svc_scale" in weights else None,
        "coef": weights["coef"],
        "intercept": weights["intercept"],
        "svc_coef": weights["svc_coef"] if "svc_coef" in weights else None,
        "svc_intercept": weights["svc_intercept"] if "svc_intercept" in weights else None,
    }


def predict_ext_all_scores(
    test_df: pd.DataFrame,
    pool_dir: Path,
    ext_dir: Path,
    batch_size: int = 2000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[str], str]:
    """一次计算同时返回联合 5 折分数、外部 SGD 分数与可选外部 SVC 分数。"""
    pool_meta = json.loads((pool_dir / "metadata.json").read_text(encoding="utf-8"))
    ext_meta = json.loads((ext_dir / "metadata.json").read_text(encoding="utf-8"))

    if pool_meta["classes"] != list(ALL_MODELS) or ext_meta["classes"] != list(ALL_MODELS):
        raise ValueError("classes 与 ALL_MODELS 不一致")

    dual_pool = bool(ext_meta.get("dual_pool_models", False))
    if dual_pool != bool(pool_meta.get("dual_pool_models", False)):
        raise ValueError("pool_dir 与 ext_dir 的 dual_pool_models 配置不一致")

    pool_bundle = _load_bundle(pool_dir / "vocab.json", pool_dir / "weights.npz", pool_meta)
    n_folds = int(ext_meta["n_folds"])
    ext_bundles = [_load_bundle(ext_dir / f"fold_{f}_vocab.json", ext_dir / f"fold_{f}_weights.npz", ext_meta) for f in range(n_folds)]

    style_fn = get_style_extractor("v2")
    pw = pool_meta["weights"]
    ew = ext_meta["weights"]
    branch_scale = ew["pool"] / math.sqrt(2.0) if dual_pool else ew["pool"]

    n_samples = len(test_df)
    avg_ext_scores = np.zeros((n_samples, len(ALL_MODELS)), dtype=np.float64)
    sgd_zero_scores = np.zeros((n_samples, len(ALL_MODELS)), dtype=np.float64)
    svc_zero_scores = np.zeros((n_samples, len(ALL_MODELS)), dtype=np.float64) if dual_pool else None

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch_texts = test_df["text"].iloc[start:end]
        batch_style = style_fn(batch_texts).astype(np.float64)

        x_pool = hstack([
            _transform_tfidf(batch_texts, pool_bundle["word_cv"], pool_bundle["word_idf_diag"], pool_bundle["word_sublinear"]) * pw["word"],
            _transform_tfidf(batch_texts, pool_bundle["char_cv"], pool_bundle["char_idf_diag"], pool_bundle["char_sublinear"]) * pw["char"],
            _transform_tfidf(batch_texts, pool_bundle["mask_cv"], pool_bundle["mask_idf_diag"], pool_bundle["mask_sublinear"]) * pw["mask"],
            csr_matrix(normalize((batch_style - pool_bundle["style_mean"]) / pool_bundle["style_scale"], norm="l2", axis=1) * pw["style"], dtype=np.float32),
        ], format="csr")
        sgd_sc = np.asarray(x_pool @ pool_bundle["coef"].T + pool_bundle["intercept"], dtype=np.float64)
        sgd_zero_scores[start:end] = sgd_sc

        svc_sc = None
        if dual_pool:
            svc_sc = np.asarray(x_pool @ pool_bundle["svc_coef"].T + pool_bundle["svc_intercept"], dtype=np.float64)
            svc_zero_scores[start:end] = svc_sc

        fold_sum = np.zeros((end - start, len(ALL_MODELS)), dtype=np.float64)
        for b in ext_bundles:
            blocks = [
                _transform_tfidf(batch_texts, b["word_cv"], b["word_idf_diag"], b["word_sublinear"]) * ew["word"],
                _transform_tfidf(batch_texts, b["char_cv"], b["char_idf_diag"], b["char_sublinear"]) * ew["char"],
                _transform_tfidf(batch_texts, b["mask_cv"], b["mask_idf_diag"], b["mask_sublinear"]) * ew["mask"],
                csr_matrix(normalize((batch_style - b["style_mean"]) / b["style_scale"], norm="l2", axis=1) * ew["style"], dtype=np.float32),
                csr_matrix(normalize((sgd_sc - b["pool_mean"]) / b["pool_scale"], norm="l2", axis=1) * branch_scale, dtype=np.float32),
            ]
            if dual_pool and svc_sc is not None:
                blocks.append(
                    csr_matrix(normalize((svc_sc - b["pool_svc_mean"]) / b["pool_svc_scale"], norm="l2", axis=1) * branch_scale, dtype=np.float32)
                )
            fold_sum += np.asarray(hstack(blocks, format="csr") @ b["coef"].T + b["intercept"], dtype=np.float64)

        avg_ext_scores[start:end] = fold_sum / n_folds

    info = f"{pool_dir.name} + {ext_dir.name} (dual={dual_pool})"
    return avg_ext_scores, sgd_zero_scores, svc_zero_scores, list(ALL_MODELS), info


def predict_ext_and_zero_scores(
    test_df: pd.DataFrame,
    pool_dir: Path,
    ext_dir: Path,
    batch_size: int = 2000,
) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """兼容旧接口：返回联合 5 折分数与外部 SGD 分数。"""
    ext_scores, sgd_zero_scores, _, classes, info = predict_ext_all_scores(
        test_df, pool_dir, ext_dir, batch_size
    )
    return ext_scores, sgd_zero_scores, classes, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM Exp 6.4/7 离线推理")
    parser.add_argument("--test-path", type=Path, required=True)
    parser.add_argument("--pool-dir", type=Path, default=Path("artifacts/external_pool_v2"))
    parser.add_argument("--ext-dir", type=Path, default=Path("artifacts/tfidf_v3_ext"))
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2000)
    args = parser.parse_args()

    test_df = pd.read_csv(args.test_path, dtype={"id": str, "text": str}, keep_default_na=False)
    avg_scores, _, _, classes, info = predict_ext_all_scores(
        test_df, args.pool_dir, args.ext_dir, args.batch_size
    )
    pred_models = [classes[idx] for idx in np.argmax(avg_scores, axis=1)]

    submission = pd.DataFrame({"id": test_df["id"], "model": pred_models})
    _validate_submission(submission, test_df)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_parquet(args.output_path, index=False)
    print(f"[验货 4] {info} 离线推理 4 项强制校验通过，已生成 {args.output_path}")


if __name__ == "__main__":
    main()
