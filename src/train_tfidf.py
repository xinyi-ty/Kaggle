"""Name That LLM Step 3/4 参数化训练脚本（零泄露 5 折 + 纯 npz+json 导出）。"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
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

N_FOLDS = 5
REQUIRED_COLUMNS = {"id", "prompt_id", "text", "model", "fold"}


def load_folds(folds_path: Path) -> pd.DataFrame:
    """读取并严格校验固定 5 折切分文件。"""
    if not folds_path.is_file():
        raise FileNotFoundError(f"切分文件不存在: {folds_path}")

    df = pd.read_csv(
        folds_path,
        dtype={"id": str, "prompt_id": str, "text": str, "model": str},
        keep_default_na=False,
    )
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"切分文件缺少必需列: {sorted(missing)}")
    if df.empty:
        raise ValueError("切分文件为空")
    for col in ("id", "prompt_id", "model"):
        if df[col].eq("").any():
            raise ValueError(f"列 '{col}' 存在空值")
    if df["id"].duplicated().any():
        raise ValueError("列 'id' 存在重复记录")
    if set(df["fold"].unique()) != set(range(N_FOLDS)):
        raise ValueError(f"fold 取值异常: {sorted(df['fold'].unique().tolist())}")
    if int(df.groupby("prompt_id")["fold"].nunique().max()) != 1:
        raise ValueError("检测到 prompt_id 跨折泄露")

    unknown_models = set(df["model"]) - set(ALL_MODELS)
    if unknown_models:
        raise ValueError(f"存在未知模型标签: {sorted(unknown_models)}")
    return df


def _build_classifier(model_type: str, c_value: float):
    """构建指定类型的线性分类器并指明输出分数模式。"""
    if model_type == "logreg":
        return LogisticRegression(
            alpha=1.0 / c_value,
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
        ), "proba"
    if model_type == "linsvc":
        return LinearSVC(C=c_value, max_iter=3000, random_state=42), "decision"
    if model_type == "sgd_huber":
        return SGDClassifier(
            loss="modified_huber",
            alpha=1e-4 / c_value,
            max_iter=1000,
            tol=1e-3,
            random_state=42,
        ), "proba"
    if model_type == "ridge":
        return RidgeClassifier(alpha=1.0 / c_value, random_state=42), "decision"
    raise ValueError(f"不支持的模型类型: {model_type}")


def _save_fold_portable(
    artifact_dir: Path,
    fold: int,
    word_vec: TfidfVectorizer,
    char_vec: TfidfVectorizer,
    mask_vec: TfidfVectorizer | None,
    style_scaler: StandardScaler,
    clf,
) -> None:
    """将单折词表与模型权重导出为跨版本兼容的纯 json + npz 格式。"""
    vocab_payload = {
        "word_vocab": {k: int(v) for k, v in word_vec.vocabulary_.items()},
        "char_vocab": {k: int(v) for k, v in char_vec.vocabulary_.items()},
    }
    weights_payload = {
        "word_idf": word_vec.idf_.astype(np.float64),
        "char_idf": char_vec.idf_.astype(np.float64),
        "style_mean": style_scaler.mean_.astype(np.float64),
        "style_scale": style_scaler.scale_.astype(np.float64),
        "coef": clf.coef_.astype(np.float32),
        "intercept": clf.intercept_.astype(np.float64),
    }
    if mask_vec is not None:
        vocab_payload["mask_vocab"] = {k: int(v) for k, v in mask_vec.vocabulary_.items()}
        weights_payload["mask_idf"] = mask_vec.idf_.astype(np.float64)

    (artifact_dir / f"fold_{fold}_vocab.json").write_text(
        json.dumps(vocab_payload, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez_compressed(artifact_dir / f"fold_{fold}_weights.npz", **weights_payload)


def run_experiment(args: argparse.Namespace) -> None:
    """执行 5 折零泄露训练与验证，按需落盘产物。"""
    df = load_folds(args.folds_path)
    style_fn = get_style_extractor(args.style_version)
    style_names = get_style_feature_names(args.style_version)

    word_params = {
        "ngram_range": (1, 2),
        "min_df": args.min_df,
        "max_df": args.max_df,
        "max_features": 40_000,
        "lowercase": False,
        "sublinear_tf": True,
        "token_pattern": r"(?u)\b\w+\b",
        "dtype": np.float32,
    }
    char_params = {
        "analyzer": "char",
        "ngram_range": (2, 5),
        "min_df": args.min_df,
        "max_df": args.max_df,
        "max_features": 80_000,
        "lowercase": False,
        "sublinear_tf": True,
        "dtype": np.float32,
    }
    mask_params = {
        **MASKED_PARAMS,
        "min_df": args.min_df,
        "max_df": args.max_df,
    }

    oof_scores = np.zeros((len(df), len(ALL_MODELS)), dtype=np.float64)
    oof_preds = np.empty(len(df), dtype=object)
    train_scores: list[float] = []
    val_scores: list[float] = []
    feature_dim = 0
    score_mode = ""

    if args.save_artifacts:
        args.artifact_dir.mkdir(parents=True, exist_ok=True)
    if args.oof_path is not None:
        args.oof_path.parent.mkdir(parents=True, exist_ok=True)

    for fold in range(N_FOLDS):
        val_mask = (df["fold"] == fold).to_numpy()
        fit_df = df.loc[~val_mask]
        val_df = df.loc[val_mask]

        if set(fit_df["prompt_id"]) & set(val_df["prompt_id"]):
            raise ValueError(f"Fold {fold} 存在 prompt_id 泄露")

        word_vec = TfidfVectorizer(**word_params)
        char_vec = TfidfVectorizer(**char_params)
        style_scaler = StandardScaler()

        fit_blocks = [
            word_vec.fit_transform(fit_df["text"]) * args.w_word,
            char_vec.fit_transform(fit_df["text"]) * args.w_char,
        ]
        val_blocks = [
            word_vec.transform(val_df["text"]) * args.w_word,
            char_vec.transform(val_df["text"]) * args.w_char,
        ]

        mask_vec = None
        if args.use_masked:
            mask_vec = TfidfVectorizer(
                tokenizer=masked_style_tokens,
                token_pattern=None,
                **mask_params,
            )
            fit_blocks.append(mask_vec.fit_transform(fit_df["text"]) * args.w_mask)
            val_blocks.append(mask_vec.transform(val_df["text"]) * args.w_mask)

        x_style_fit = normalize(style_scaler.fit_transform(style_fn(fit_df["text"])), norm="l2", axis=1) * args.w_style
        x_style_val = normalize(style_scaler.transform(style_fn(val_df["text"])), norm="l2", axis=1) * args.w_style
        fit_blocks.append(csr_matrix(x_style_fit, dtype=np.float32))
        val_blocks.append(csr_matrix(x_style_val, dtype=np.float32))

        x_fit = hstack(fit_blocks, format="csr")
        x_val = hstack(val_blocks, format="csr")
        if fold == 0:
            feature_dim = int(x_fit.shape[1])

        clf, score_mode = _build_classifier(args.model_type, args.c_value)
        clf.fit(x_fit, fit_df["model"])
        if list(clf.classes_) != list(ALL_MODELS):
            raise ValueError("分类器 classes_ 与 ALL_MODELS 顺序不一致")

        fit_pred = clf.predict(x_fit)
        val_raw_scores = clf.predict_proba(x_val) if score_mode == "proba" else clf.decision_function(x_val)
        val_pred = clf.classes_[np.argmax(val_raw_scores, axis=1)]

        tr_ba = compute_balanced_accuracy(fit_df["model"], fit_pred)
        va_ba = compute_balanced_accuracy(val_df["model"], val_pred)
        train_scores.append(tr_ba)
        val_scores.append(va_ba)

        oof_scores[val_mask] = val_raw_scores
        oof_preds[val_mask] = val_pred

        if args.save_artifacts:
            _save_fold_portable(args.artifact_dir, fold, word_vec, char_vec, mask_vec, style_scaler, clf)

    report = evaluate_predictions(df["model"], oof_preds)
    fold_str = " ".join(f"f{i}={s:.4f}" for i, s in enumerate(val_scores))
    print(
        f"[SUMMARY] exp={args.exp_name} | model={args.model_type}(C={args.c_value}) | "
        f"masked={args.use_masked} | style={args.style_version} | min_df={args.min_df} | "
        f"TrainBA={np.mean(train_scores):.4f} | OOF_BA={report['balanced_accuracy']:.6f} | "
        f"VendorAcc={report['vendor_accuracy']:.4f} | IntraErr={report['intra_vendor_error_rate']:.4f} | {fold_str}"
    )

    if args.verbose_report:
        print(format_evaluation_report(report))

    if args.oof_path is not None:
        oof_df = pd.DataFrame({
            "id": df["id"],
            "prompt_id": df["prompt_id"],
            "fold": df["fold"],
            "model": df["model"],
            "pred_model": oof_preds,
        })
        for idx, model_name in enumerate(ALL_MODELS):
            oof_df[f"prob_{model_name}"] = oof_scores[:, idx]
        oof_df.to_csv(args.oof_path, index=False)

    if args.save_artifacts:
        metadata = {
            "format": "portable_npz_json_v2",
            "exp_name": args.exp_name,
            "n_folds": N_FOLDS,
            "classes": list(ALL_MODELS),
            "model_type": args.model_type,
            "c_value": args.c_value,
            "score_mode": score_mode,
            "style_version": args.style_version,
            "use_masked": bool(args.use_masked),
            "feature_dim_fold0": feature_dim,
            "weights": {
                "word": args.w_word,
                "char": args.w_char,
                "mask": args.w_mask,
                "style": args.w_style,
            },
            "style_feature_names": list(style_names),
            "word_params": {k: str(v) if k == "dtype" else v for k, v in word_params.items()},
            "char_params": {k: str(v) if k == "dtype" else v for k, v in char_params.items()},
            "mask_params": {k: str(v) if k == "dtype" else v for k, v in mask_params.items()} if args.use_masked else None,
            "oof_balanced_accuracy": report["balanced_accuracy"],
            "versions": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
            },
        }
        (args.artifact_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"已保存产物至 {args.artifact_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM Step 3/4 参数化训练脚本")
    parser.add_argument("--exp-name", type=str, default="tfidf_exp")
    parser.add_argument("--folds-path", type=Path, default=Path("data/train_folds.csv"))
    parser.add_argument("--model-type", choices=("logreg", "linsvc", "sgd_huber", "ridge"), default="logreg")
    parser.add_argument("--c-value", type=float, default=2.0)
    parser.add_argument("--use-masked", action="store_true")
    parser.add_argument("--style-version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--max-df", type=float, default=1.0)
    parser.add_argument("--w-word", type=float, default=0.6)
    parser.add_argument("--w-char", type=float, default=1.0)
    parser.add_argument("--w-mask", type=float, default=0.5)
    parser.add_argument("--w-style", type=float, default=0.3)
    parser.add_argument("--save-artifacts", action="store_true")
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/tfidf_v2"))
    parser.add_argument("--oof-path", type=Path, default=None)
    parser.add_argument("--verbose-report", action="store_true")
    args = parser.parse_args()

    run_experiment(args)


if __name__ == "__main__":
    main()
