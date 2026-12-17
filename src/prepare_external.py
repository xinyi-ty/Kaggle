"""Name That LLM Exp 6.4/7：外部公开语料防泄露过滤、扩容双路特征与 5 折官方验真。"""

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

from features_masked import MASKED_PARAMS, masked_style_tokens
from features_style import get_style_extractor, get_style_feature_names
from metrics import (
    ALL_MODELS,
    compute_balanced_accuracy,
    evaluate_predictions,
    format_evaluation_report,
)
from train_tfidf import N_FOLDS, load_folds

POOL_FLAGS = [
    "flag_train_prompt_regen",
    "flag_near_train_prompt",
    "flag_gemini37_routing_risk",
    "flag_kb_proxy",
    "flag_kb_proxy_after_ruling",
]

POOL_WEIGHTS = {"word": 0.65, "char": 1.0, "mask": 0.5, "style": 0.2}
OFFICIAL_WEIGHTS = {"word": 0.6, "char": 1.0, "mask": 0.7, "style": 0.3}


def load_filtered_external_pool(
    pool_path: Path,
    official_df: pd.DataFrame,
    max_per_class: int = 1000,
) -> pd.DataFrame:
    """执行 4 道防泄露铁闸：风险标记过滤、官方去重、自身去重、18 类抽样。"""
    if not pool_path.is_file():
        raise FileNotFoundError(f"外部语料文件不存在: {pool_path}")

    required_cols = ["model", "text", *POOL_FLAGS]
    pool = pd.read_parquet(pool_path, columns=required_cols)
    missing = set(required_cols) - set(pool.columns)
    if missing:
        raise ValueError(f"外部语料缺少必需列: {sorted(missing)}")

    raw_rows = len(pool)
    eligible = pool["model"].isin(ALL_MODELS) & pool["text"].notna()
    eligible &= ~pool[POOL_FLAGS].fillna(False).any(axis=1)
    pool = pool.loc[eligible, ["model", "text"]].copy()
    pool["text"] = pool["text"].astype(str)

    pool["normalized"] = pool["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    official_norm = set(
        official_df["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    )
    pool = pool[pool["normalized"].ne("") & ~pool["normalized"].isin(official_norm)]
    pool = pool.drop_duplicates("normalized")

    if set(pool["model"]) != set(ALL_MODELS):
        missing_models = sorted(set(ALL_MODELS) - set(pool["model"]))
        raise ValueError(f"过滤后外部语料未覆盖全部 18 类，缺少: {missing_models}")

    sampled = [
        rows.sample(n=min(len(rows), max_per_class), random_state=42)
        for _, rows in pool.groupby("model", sort=True)
    ]
    sampled_df = pd.concat(sampled, ignore_index=True).loc[:, ["model", "text"]]
    print(
        f"[铁闸校验通过] 外部语料原始={raw_rows:,} -> 过滤去重后={len(pool):,} -> "
        f"抽样后={len(sampled_df):,} (max_per_class={max_per_class})"
    )
    return sampled_df


def _save_portable_model(
    out_dir: Path,
    vocab_name: str,
    weights_name: str,
    word_vec: TfidfVectorizer,
    char_vec: TfidfVectorizer,
    mask_vec: TfidfVectorizer,
    style_scaler: StandardScaler,
    clf,
    extra_weights: dict[str, np.ndarray] | None = None,
) -> None:
    """将词表与线性权重保存为纯 json + npz 格式（零 pickle 依赖）。"""
    vocab_payload = {
        "word_vocab": {k: int(v) for k, v in word_vec.vocabulary_.items()},
        "char_vocab": {k: int(v) for k, v in char_vec.vocabulary_.items()},
        "mask_vocab": {k: int(v) for k, v in mask_vec.vocabulary_.items()},
    }
    weights_payload = {
        "word_idf": word_vec.idf_.astype(np.float64),
        "char_idf": char_vec.idf_.astype(np.float64),
        "mask_idf": mask_vec.idf_.astype(np.float64),
        "style_mean": style_scaler.mean_.astype(np.float64),
        "style_scale": style_scaler.scale_.astype(np.float64),
        "coef": clf.coef_.astype(np.float32),
        "intercept": clf.intercept_.astype(np.float64),
    }
    if extra_weights:
        weights_payload.update(extra_weights)

    (out_dir / vocab_name).write_text(
        json.dumps(vocab_payload, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez_compressed(out_dir / weights_name, **weights_payload)


def _qwen_recall(y_true: pd.Series, preds: list[str]) -> float:
    """计算最少样本类 qwen3.8-max 的 Recall。"""
    mask = (y_true == "qwen3.8-max").to_numpy()
    pred_arr = np.asarray(preds, dtype=object)
    return float(np.mean(pred_arr[mask] == "qwen3.8-max"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM Exp 6.4/7 外部语料验真")
    parser.add_argument("--exp-name", type=str, default="exp7")
    parser.add_argument("--pool-path", type=Path, default=Path("data/ntl_open_pool.parquet"))
    parser.add_argument("--folds-path", type=Path, default=Path("data/train_folds.csv"))
    parser.add_argument("--max-per-class", type=int, default=1000)
    parser.add_argument("--pool-min-df", type=int, default=3)
    parser.add_argument("--pool-word-max", type=int, default=50_000)
    parser.add_argument("--pool-char-max", type=int, default=80_000)
    parser.add_argument("--pool-mask-max", type=int, default=40_000)
    parser.add_argument("--dual-pool-models", action="store_true")
    parser.add_argument("--w-pool", type=float, default=0.7)
    parser.add_argument("--pool-dir", type=Path, default=Path("artifacts/external_pool_v2"))
    parser.add_argument("--ext-dir", type=Path, default=Path("artifacts/tfidf_v3_ext"))
    parser.add_argument("--oof-zero", type=Path, default=None)
    parser.add_argument("--oof-svc-zero", type=Path, default=None)
    parser.add_argument("--oof-ext", type=Path, default=None)
    parser.add_argument("--save-artifacts", action="store_true")
    parser.add_argument("--verbose-report", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    official_df = load_folds(args.folds_path)
    pool_df = load_filtered_external_pool(args.pool_path, official_df, args.max_per_class)
    style_fn = get_style_extractor("v2")
    style_names = get_style_feature_names("v2")

    # === 阶段 1：仅用外部语料训练前置风格分类器 ===
    pool_word_params = {
        "ngram_range": (1, 2), "min_df": args.pool_min_df, "max_features": args.pool_word_max,
        "lowercase": False, "sublinear_tf": True, "token_pattern": r"(?u)\b\w+\b", "dtype": np.float32,
    }
    pool_char_params = {
        "analyzer": "char", "ngram_range": (3, 5), "min_df": args.pool_min_df, "max_features": args.pool_char_max,
        "lowercase": False, "sublinear_tf": True, "dtype": np.float32,
    }
    pool_mask_params = {
        **MASKED_PARAMS,
        "min_df": args.pool_min_df,
        "max_features": args.pool_mask_max,
    }

    p_word = TfidfVectorizer(**pool_word_params)
    p_char = TfidfVectorizer(**pool_char_params)
    p_mask = TfidfVectorizer(tokenizer=masked_style_tokens, token_pattern=None, **pool_mask_params)
    p_scaler = StandardScaler()

    pool_texts = pool_df["text"]
    pool_y = pool_df["model"].to_numpy()
    x_pool = hstack([
        p_word.fit_transform(pool_texts) * POOL_WEIGHTS["word"],
        p_char.fit_transform(pool_texts) * POOL_WEIGHTS["char"],
        p_mask.fit_transform(pool_texts) * POOL_WEIGHTS["mask"],
        csr_matrix(
            normalize(p_scaler.fit_transform(style_fn(pool_texts)), norm="l2", axis=1) * POOL_WEIGHTS["style"],
            dtype=np.float32,
        ),
    ], format="csr")
    del pool_df, pool_texts
    gc.collect()

    x_off_for_pool = hstack([
        p_word.transform(official_df["text"]) * POOL_WEIGHTS["word"],
        p_char.transform(official_df["text"]) * POOL_WEIGHTS["char"],
        p_mask.transform(official_df["text"]) * POOL_WEIGHTS["mask"],
        csr_matrix(
            normalize(p_scaler.transform(style_fn(official_df["text"])), norm="l2", axis=1) * POOL_WEIGHTS["style"],
            dtype=np.float32,
        ),
    ], format="csr")

    t_feat = time.time() - t0
    pool_sgd = SGDClassifier(
        loss="log_loss", alpha=3e-5, max_iter=40, class_weight="balanced", random_state=42, n_jobs=4
    )
    pool_sgd.fit(x_pool, pool_y)
    if list(pool_sgd.classes_) != list(ALL_MODELS):
        raise ValueError("外部 SGD 分类器 classes_ 与 ALL_MODELS 不一致")

    sgd_scores = pool_sgd.decision_function(x_off_for_pool)
    sgd_preds = [ALL_MODELS[i] for i in np.argmax(sgd_scores, axis=1)]
    sgd_zero_ba = compute_balanced_accuracy(official_df["model"], sgd_preds)
    sgd_qwen = _qwen_recall(official_df["model"], sgd_preds)
    print(f"[阶段 1-SGD] Zero-Shot BA={sgd_zero_ba:.6f} | qwen={sgd_qwen:.4f} | 特征耗时={t_feat:.1f}s")

    pool_svc = None
    svc_scores = None
    svc_zero_ba = None
    if args.dual_pool_models:
        t_svc0 = time.time()
        pool_svc = LinearSVC(
            C=0.5, dual="auto", tol=1e-3, max_iter=2000, class_weight="balanced", random_state=42
        )
        pool_svc.fit(x_pool, pool_y)
        if list(pool_svc.classes_) != list(ALL_MODELS):
            raise ValueError("外部 SVC 分类器 classes_ 与 ALL_MODELS 不一致")
        svc_scores = pool_svc.decision_function(x_off_for_pool)
        svc_preds = [ALL_MODELS[i] for i in np.argmax(svc_scores, axis=1)]
        svc_zero_ba = compute_balanced_accuracy(official_df["model"], svc_preds)
        svc_qwen = _qwen_recall(official_df["model"], svc_preds)
        print(
            f"[阶段 1-SVC] Zero-Shot BA={svc_zero_ba:.6f} | qwen={svc_qwen:.4f} | "
            f"SVC耗时={time.time() - t_svc0:.1f}s"
        )

    del x_pool, pool_y, x_off_for_pool
    gc.collect()

    if args.oof_zero is not None:
        args.oof_zero.parent.mkdir(parents=True, exist_ok=True)
        z_df = official_df[["id", "prompt_id", "fold", "model"]].copy()
        z_df["pred_model"] = sgd_preds
        for idx, m in enumerate(ALL_MODELS):
            z_df[f"prob_{m}"] = sgd_scores[:, idx]
        z_df.to_csv(args.oof_zero, index=False)

    if args.oof_svc_zero is not None and svc_scores is not None:
        args.oof_svc_zero.parent.mkdir(parents=True, exist_ok=True)
        zs_df = official_df[["id", "prompt_id", "fold", "model"]].copy()
        zs_df["pred_model"] = [ALL_MODELS[i] for i in np.argmax(svc_scores, axis=1)]
        for idx, m in enumerate(ALL_MODELS):
            zs_df[f"prob_{m}"] = svc_scores[:, idx]
        zs_df.to_csv(args.oof_svc_zero, index=False)

    if args.save_artifacts:
        args.pool_dir.mkdir(parents=True, exist_ok=True)
        extra_pool = None
        if pool_svc is not None:
            extra_pool = {
                "svc_coef": pool_svc.coef_.astype(np.float32),
                "svc_intercept": pool_svc.intercept_.astype(np.float64),
            }
        _save_portable_model(
            args.pool_dir, "vocab.json", "weights.npz",
            p_word, p_char, p_mask, p_scaler, pool_sgd, extra_weights=extra_pool,
        )
        pool_meta = {
            "format": "external_pool_npz_json_v2",
            "dual_pool_models": bool(args.dual_pool_models),
            "classes": list(ALL_MODELS),
            "weights": POOL_WEIGHTS,
            "style_version": "v2",
            "style_feature_names": list(style_names),
            "word_params": {k: str(v) if k == "dtype" else v for k, v in pool_word_params.items()},
            "char_params": {k: str(v) if k == "dtype" else v for k, v in pool_char_params.items()},
            "mask_params": {k: str(v) if k == "dtype" else v for k, v in pool_mask_params.items()},
            "sgd_zero_shot_ba": sgd_zero_ba,
            "svc_zero_shot_ba": svc_zero_ba,
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        }
        (args.pool_dir / "metadata.json").write_text(json.dumps(pool_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # === 阶段 2：官方 5 折联合验真 ===
    off_word_params = {
        "ngram_range": (1, 2), "min_df": 2, "max_features": 40_000,
        "lowercase": False, "sublinear_tf": True, "token_pattern": r"(?u)\b\w+\b", "dtype": np.float32,
    }
    off_char_params = {
        "analyzer": "char", "ngram_range": (2, 5), "min_df": 2, "max_features": 80_000,
        "lowercase": False, "sublinear_tf": True, "dtype": np.float32,
    }
    off_mask_params = dict(MASKED_PARAMS)

    oof_scores = np.zeros((len(official_df), len(ALL_MODELS)), dtype=np.float64)
    oof_preds = np.empty(len(official_df), dtype=object)
    val_scores: list[float] = []

    if args.save_artifacts:
        args.ext_dir.mkdir(parents=True, exist_ok=True)

    branch_scale = args.w_pool / math.sqrt(2.0) if args.dual_pool_models else args.w_pool

    for fold in range(N_FOLDS):
        val_mask = (official_df["fold"] == fold).to_numpy()
        fit_df = official_df.loc[~val_mask]
        val_df = official_df.loc[val_mask]
        if set(fit_df["prompt_id"]) & set(val_df["prompt_id"]):
            raise ValueError(f"Fold {fold} 存在 prompt_id 泄露")

        w_vec = TfidfVectorizer(**off_word_params)
        c_vec = TfidfVectorizer(**off_char_params)
        m_vec = TfidfVectorizer(tokenizer=masked_style_tokens, token_pattern=None, **off_mask_params)
        s_scaler = StandardScaler()
        sgd_scaler = StandardScaler()

        fit_blocks = [
            w_vec.fit_transform(fit_df["text"]) * OFFICIAL_WEIGHTS["word"],
            c_vec.fit_transform(fit_df["text"]) * OFFICIAL_WEIGHTS["char"],
            m_vec.fit_transform(fit_df["text"]) * OFFICIAL_WEIGHTS["mask"],
            csr_matrix(normalize(s_scaler.fit_transform(style_fn(fit_df["text"])), norm="l2", axis=1) * OFFICIAL_WEIGHTS["style"], dtype=np.float32),
            csr_matrix(normalize(sgd_scaler.fit_transform(sgd_scores[~val_mask]), norm="l2", axis=1) * branch_scale, dtype=np.float32),
        ]
        val_blocks = [
            w_vec.transform(val_df["text"]) * OFFICIAL_WEIGHTS["word"],
            c_vec.transform(val_df["text"]) * OFFICIAL_WEIGHTS["char"],
            m_vec.transform(val_df["text"]) * OFFICIAL_WEIGHTS["mask"],
            csr_matrix(normalize(s_scaler.transform(style_fn(val_df["text"])), norm="l2", axis=1) * OFFICIAL_WEIGHTS["style"], dtype=np.float32),
            csr_matrix(normalize(sgd_scaler.transform(sgd_scores[val_mask]), norm="l2", axis=1) * branch_scale, dtype=np.float32),
        ]

        extra_fold = {
            "pool_mean": sgd_scaler.mean_.astype(np.float64),
            "pool_scale": sgd_scaler.scale_.astype(np.float64),
        }
        if svc_scores is not None:
            svc_scaler = StandardScaler()
            fit_blocks.append(
                csr_matrix(normalize(svc_scaler.fit_transform(svc_scores[~val_mask]), norm="l2", axis=1) * branch_scale, dtype=np.float32)
            )
            val_blocks.append(
                csr_matrix(normalize(svc_scaler.transform(svc_scores[val_mask]), norm="l2", axis=1) * branch_scale, dtype=np.float32)
            )
            extra_fold["pool_svc_mean"] = svc_scaler.mean_.astype(np.float64)
            extra_fold["pool_svc_scale"] = svc_scaler.scale_.astype(np.float64)

        x_fit = hstack(fit_blocks, format="csr")
        x_val = hstack(val_blocks, format="csr")

        clf = LinearSVC(C=0.5, max_iter=3000, random_state=42)
        clf.fit(x_fit, fit_df["model"])
        if list(clf.classes_) != list(ALL_MODELS):
            raise ValueError("联合分类器 classes_ 顺序不一致")

        val_sc = clf.decision_function(x_val)
        val_pr = clf.classes_[np.argmax(val_sc, axis=1)]
        val_ba = compute_balanced_accuracy(val_df["model"], val_pr)
        val_scores.append(val_ba)
        oof_scores[val_mask] = val_sc
        oof_preds[val_mask] = val_pr

        if args.save_artifacts:
            _save_portable_model(
                args.ext_dir, f"fold_{fold}_vocab.json", f"fold_{fold}_weights.npz",
                w_vec, c_vec, m_vec, s_scaler, clf, extra_weights=extra_fold,
            )

    report = evaluate_predictions(official_df["model"], oof_preds)
    qwen_rec = report["per_model_recall"]["qwen3.8-max"]
    fold_str = " ".join(f"f{i}={s:.4f}" for i, s in enumerate(val_scores))
    print(
        f"[SUMMARY] exp={args.exp_name} | max_cls={args.max_per_class} | "
        f"vocab=({args.pool_word_max},{args.pool_char_max},{args.pool_mask_max}) | "
        f"min_df={args.pool_min_df} | dual={args.dual_pool_models} | w_pool={args.w_pool} | "
        f"OOF_BA={report['balanced_accuracy']:.6f} | qwen={qwen_rec:.4f} | "
        f"VendorAcc={report['vendor_accuracy']:.4f} | {fold_str} | total={time.time() - t0:.1f}s"
    )
    if args.verbose_report:
        print(format_evaluation_report(report))

    if args.oof_ext is not None:
        args.oof_ext.parent.mkdir(parents=True, exist_ok=True)
        ext_df = official_df[["id", "prompt_id", "fold", "model"]].copy()
        ext_df["pred_model"] = oof_preds
        for idx, m in enumerate(ALL_MODELS):
            ext_df[f"prob_{m}"] = oof_scores[:, idx]
        ext_df.to_csv(args.oof_ext, index=False)

    if args.save_artifacts:
        ext_meta = {
            "format": "tfidf_v3_ext_npz_json_v1",
            "dual_pool_models": bool(args.dual_pool_models),
            "n_folds": N_FOLDS,
            "classes": list(ALL_MODELS),
            "weights": {**OFFICIAL_WEIGHTS, "pool": args.w_pool},
            "style_version": "v2",
            "word_params": {k: str(v) if k == "dtype" else v for k, v in off_word_params.items()},
            "char_params": {k: str(v) if k == "dtype" else v for k, v in off_char_params.items()},
            "mask_params": {k: str(v) if k == "dtype" else v for k, v in off_mask_params.items()},
            "oof_balanced_accuracy": report["balanced_accuracy"],
        }
        (args.ext_dir / "metadata.json").write_text(json.dumps(ext_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已保存产物至 {args.pool_dir} 与 {args.ext_dir}")


if __name__ == "__main__":
    main()
