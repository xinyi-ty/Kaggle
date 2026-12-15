"""Name That LLM Step 3：5 折零泄露 TF-IDF + 文风基线训练脚本（纯 npz+json 持久化）。"""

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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

from features_style import STYLE_FEATURE_NAMES, extract_style_features
from metrics import (
    ALL_MODELS,
    compute_balanced_accuracy,
    evaluate_predictions,
    format_evaluation_report,
)

N_FOLDS = 5
REQUIRED_COLUMNS = {"id", "prompt_id", "text", "model", "fold"}

WORD_PARAMS = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 40_000,
    "lowercase": False,
    "sublinear_tf": True,
    "token_pattern": r"(?u)\b\w+\b",
    "dtype": np.float32,
}

CHAR_PARAMS = {
    "analyzer": "char",
    "ngram_range": (2, 5),
    "min_df": 2,
    "max_features": 80_000,
    "lowercase": False,
    "sublinear_tf": True,
    "dtype": np.float32,
}

WEIGHTS = {"word": 0.6, "char": 1.0, "style": 0.3}

CLF_PARAMS = {
    "C": 2.0,
    "max_iter": 1000,
    "solver": "lbfgs",
    "random_state": 42,
}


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


def _mean_row_l2_norm(matrix) -> float:
    """计算稀疏或稠密矩阵的平均行 L2 范数。"""
    if scipy.sparse.issparse(matrix):
        sq_norms = matrix.multiply(matrix).sum(axis=1)
        return float(np.sqrt(np.asarray(sq_norms).ravel()).mean())
    return float(np.linalg.norm(matrix, axis=1).mean())


def _print_vocab_inspection(char_vec: TfidfVectorizer) -> None:
    """打印 Char TF-IDF 词表中包含关键标点与换行的前 20 个特征。"""
    targets = ("\u2014", "\u2019", "'", "\n")
    tokens = char_vec.get_feature_names_out()
    print("\n[验货 1] Char TF-IDF 词表标点与换行抽样:")
    for ch in targets:
        hits = [repr(str(tok)) for tok in tokens if ch in tok][:20]
        print(f"  包含 {repr(ch)} ({len(hits)} 项示例): {', '.join(hits)}")


def _build_matrix_fit(fit_texts: pd.Series):
    """在折内训练集上独立 fit 三路特征并拼接为 CSR 矩阵。"""
    word_vec = TfidfVectorizer(**WORD_PARAMS)
    char_vec = TfidfVectorizer(**CHAR_PARAMS)
    style_scaler = StandardScaler()

    x_word = word_vec.fit_transform(fit_texts) * WEIGHTS["word"]
    x_char = char_vec.fit_transform(fit_texts) * WEIGHTS["char"]

    x_style_raw = extract_style_features(fit_texts)
    x_style_scaled = style_scaler.fit_transform(x_style_raw)
    x_style_norm = normalize(x_style_scaled, norm="l2", axis=1) * WEIGHTS["style"]

    x_all = hstack([x_word, x_char, csr_matrix(x_style_norm, dtype=np.float32)], format="csr")
    return x_all, word_vec, char_vec, style_scaler, (x_word, x_char, x_style_norm)


def _build_matrix_transform(texts: pd.Series, word_vec, char_vec, style_scaler) -> csr_matrix:
    """使用折内已学习的转换器变换验证或测试文本。"""
    x_word = word_vec.transform(texts) * WEIGHTS["word"]
    x_char = char_vec.transform(texts) * WEIGHTS["char"]
    x_style_scaled = style_scaler.transform(extract_style_features(texts))
    x_style_norm = normalize(x_style_scaled, norm="l2", axis=1) * WEIGHTS["style"]
    return hstack([x_word, x_char, csr_matrix(x_style_norm, dtype=np.float32)], format="csr")


def _save_fold_portable(
    artifact_dir: Path,
    fold: int,
    word_vec: TfidfVectorizer,
    char_vec: TfidfVectorizer,
    style_scaler: StandardScaler,
    clf: LogisticRegression,
) -> None:
    """将单折词表与模型权重导出为跨版本兼容的纯 json + npz 格式。"""
    vocab_payload = {
        "word_vocab": {k: int(v) for k, v in word_vec.vocabulary_.items()},
        "char_vocab": {k: int(v) for k, v in char_vec.vocabulary_.items()},
    }
    (artifact_dir / f"fold_{fold}_vocab.json").write_text(
        json.dumps(vocab_payload, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez_compressed(
        artifact_dir / f"fold_{fold}_weights.npz",
        word_idf=word_vec.idf_.astype(np.float64),
        char_idf=char_vec.idf_.astype(np.float64),
        style_mean=style_scaler.mean_.astype(np.float64),
        style_scale=style_scaler.scale_.astype(np.float64),
        coef=clf.coef_.astype(np.float32),
        intercept=clf.intercept_.astype(np.float64),
    )


def train(folds_path: Path, artifact_dir: Path, oof_path: Path) -> None:
    """执行 5 折交叉验证训练、验货日志输出与产物落盘。"""
    df = load_folds(folds_path)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    oof_path.parent.mkdir(parents=True, exist_ok=True)

    oof_probs = np.zeros((len(df), len(ALL_MODELS)), dtype=np.float64)
    oof_preds = np.empty(len(df), dtype=object)
    train_scores: list[float] = []
    val_scores: list[float] = []

    print("=" * 72)
    print("开始 Step 3：5 折 TF-IDF + 文风统计基线训练")
    print("=" * 72)

    for fold in range(N_FOLDS):
        val_mask = (df["fold"] == fold).to_numpy()
        fit_df = df.loc[~val_mask]
        val_df = df.loc[val_mask]

        overlap = set(fit_df["prompt_id"]) & set(val_df["prompt_id"])
        if overlap:
            raise ValueError(f"Fold {fold} 存在 prompt_id 泄露: {len(overlap)} 个")

        x_fit, word_vec, char_vec, style_scaler, branches = _build_matrix_fit(fit_df["text"])
        x_val = _build_matrix_transform(val_df["text"], word_vec, char_vec, style_scaler)

        if fold == 0:
            _print_vocab_inspection(char_vec)
            x_w, x_c, x_s = branches
            nnz_ratio = x_fit.nnz / (x_fit.shape[0] * x_fit.shape[1])
            print("\n[验货 2] Fold 0 特征量级体检（加权后平均行 L2 范数 & 最终 CSR）:")
            print(f"  Word  平均行 L2: {_mean_row_l2_norm(x_w):.4f} (dim={x_w.shape[1]})")
            print(f"  Char  平均行 L2: {_mean_row_l2_norm(x_c):.4f} (dim={x_c.shape[1]})")
            print(f"  Style 平均行 L2: {_mean_row_l2_norm(x_s):.4f} (dim={x_s.shape[1]})")
            print(f"  拼接后 CSR 维度: {x_fit.shape}, 非零比例: {nnz_ratio:.4%}\n")

        clf = LogisticRegression(**CLF_PARAMS)
        clf.fit(x_fit, fit_df["model"])

        if list(clf.classes_) != list(ALL_MODELS):
            raise ValueError("分类器 classes_ 与 ALL_MODELS 顺序不一致")

        fit_pred = clf.predict(x_fit)
        val_prob = clf.predict_proba(x_val)
        val_pred = clf.classes_[np.argmax(val_prob, axis=1)]

        tr_ba = compute_balanced_accuracy(fit_df["model"], fit_pred)
        va_ba = compute_balanced_accuracy(val_df["model"], val_pred)
        train_scores.append(tr_ba)
        val_scores.append(va_ba)

        oof_probs[val_mask] = val_prob
        oof_preds[val_mask] = val_pred

        print(f"Fold {fold}: Train BA = {tr_ba:.6f} | Val BA = {va_ba:.6f}")
        _save_fold_portable(artifact_dir, fold, word_vec, char_vec, style_scaler, clf)

    print("\n[验货 3] 5 折汇总诊断:")
    print(f"平均 Train BA = {np.mean(train_scores):.6f} | 平均 Val BA = {np.mean(val_scores):.6f}")
    report = evaluate_predictions(df["model"], oof_preds)
    print(format_evaluation_report(report))

    oof_df = pd.DataFrame({
        "id": df["id"],
        "prompt_id": df["prompt_id"],
        "fold": df["fold"],
        "model": df["model"],
        "pred_model": oof_preds,
    })
    for idx, model_name in enumerate(ALL_MODELS):
        oof_df[f"prob_{model_name}"] = oof_probs[:, idx]
    oof_df.to_csv(oof_path, index=False)

    metadata = {
        "format": "portable_npz_json_v1",
        "n_folds": N_FOLDS,
        "classes": list(ALL_MODELS),
        "weights": WEIGHTS,
        "style_feature_names": list(STYLE_FEATURE_NAMES),
        "word_params": {k: str(v) if k == "dtype" else v for k, v in WORD_PARAMS.items()},
        "char_params": {k: str(v) if k == "dtype" else v for k, v in CHAR_PARAMS.items()},
        "clf_params": CLF_PARAMS,
        "oof_balanced_accuracy": report["balanced_accuracy"],
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    (artifact_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n已保存 OOF 至 {oof_path}")
    print(f"已保存 5 折纯 npz+json 产物与 metadata.json 至 {artifact_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Step 3 TF-IDF + 文风基线")
    parser.add_argument("--folds-path", type=Path, default=Path("data/train_folds.csv"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/tfidf_v1"))
    parser.add_argument("--oof-path", type=Path, default=Path("outputs/oof_tfidf_v1.csv"))
    args = parser.parse_args()

    train(args.folds_path, args.artifact_dir, args.oof_path)


if __name__ == "__main__":
    main()
