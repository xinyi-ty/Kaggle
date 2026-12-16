"""Name That LLM Step 3/4 离线推理脚本（零 pickle 依赖，纯 npz+json 加载）。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags, hstack
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from features_masked import masked_style_tokens
from features_style import get_style_extractor
from metrics import ALL_MODELS


def _validate_submission(submission: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """执行提交文件生成的 4 项强制断言校验。"""
    if len(submission) != len(test_df):
        raise ValueError(f"行数不匹配: submission={len(submission)}, test={len(test_df)}")
    if not (submission["id"].to_numpy() == test_df["id"].to_numpy()).all():
        raise ValueError("submission 与 test 的 id 顺序或集合不一致")
    if (
        submission["id"].isna().any()
        or submission["id"].eq("").any()
        or submission["id"].duplicated().any()
        or submission["model"].isna().any()
    ):
        raise ValueError("submission 存在缺失值、空 id 或重复 id")
    invalid_labels = set(submission["model"]) - set(ALL_MODELS)
    if invalid_labels:
        raise ValueError(f"submission 存在非法模型标签: {sorted(invalid_labels)}")


def _transform_tfidf(
    texts: pd.Series,
    count_vec: CountVectorizer,
    idf_diag: csr_matrix,
    sublinear_tf: bool,
) -> csr_matrix:
    """使用 CountVectorizer + 持久化 IDF 矩阵等价复现 TfidfVectorizer.transform。"""
    x = count_vec.transform(texts).astype(np.float64)
    if sublinear_tf and x.nnz > 0:
        x.data = 1.0 + np.log(x.data)
    x = x @ idf_diag
    x = normalize(x, norm="l2", axis=1, copy=False)
    return x.astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """数值稳定的按行 Softmax。"""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / exp_vals.sum(axis=1, keepdims=True)


def _load_fold_portable(artifact_dir: Path, fold: int, metadata: dict) -> dict:
    """从纯 json + npz 重建单折推理所需组件。"""
    vocab_path = artifact_dir / f"fold_{fold}_vocab.json"
    weights_path = artifact_dir / f"fold_{fold}_weights.npz"
    for p in (vocab_path, weights_path):
        if not p.is_file():
            raise FileNotFoundError(f"缺少折产物文件: {p}")

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    weights = np.load(weights_path)

    wp = metadata["word_params"]
    cp = metadata["char_params"]

    word_cv = CountVectorizer(
        vocabulary=vocab["word_vocab"],
        ngram_range=tuple(wp["ngram_range"]),
        lowercase=bool(wp["lowercase"]),
        token_pattern=wp["token_pattern"],
    )
    char_cv = CountVectorizer(
        vocabulary=vocab["char_vocab"],
        analyzer=cp["analyzer"],
        ngram_range=tuple(cp["ngram_range"]),
        lowercase=bool(cp["lowercase"]),
    )

    word_idf = weights["word_idf"]
    char_idf = weights["char_idf"]

    bundle = {
        "word_cv": word_cv,
        "word_idf_diag": diags(word_idf, offsets=0, shape=(len(word_idf), len(word_idf)), format="csr"),
        "word_sublinear": bool(wp["sublinear_tf"]),
        "char_cv": char_cv,
        "char_idf_diag": diags(char_idf, offsets=0, shape=(len(char_idf), len(char_idf)), format="csr"),
        "char_sublinear": bool(cp["sublinear_tf"]),
        "mask_cv": None,
        "mask_idf_diag": None,
        "mask_sublinear": False,
        "style_mean": weights["style_mean"],
        "style_scale": weights["style_scale"],
        "coef": weights["coef"],
        "intercept": weights["intercept"],
    }

    if metadata.get("use_masked", False):
        mp = metadata["mask_params"]
        mask_idf = weights["mask_idf"]
        bundle["mask_cv"] = CountVectorizer(
            vocabulary=vocab["mask_vocab"],
            tokenizer=masked_style_tokens,
            token_pattern=None,
            ngram_range=tuple(mp["ngram_range"]),
            lowercase=bool(mp["lowercase"]),
        )
        bundle["mask_idf_diag"] = diags(mask_idf, offsets=0, shape=(len(mask_idf), len(mask_idf)), format="csr")
        bundle["mask_sublinear"] = bool(mp["sublinear_tf"])

    return bundle


def predict_scores(
    test_df: pd.DataFrame,
    artifact_dir: Path,
    batch_size: int = 2000,
) -> tuple[np.ndarray, list[str], str]:
    """加载 5 折离线产物并对测试集分批计算 18 维平均分数矩阵。"""
    meta_path = artifact_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"缺少元数据文件: {meta_path}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    fmt = metadata.get("format")
    if fmt not in ("portable_npz_json_v1", "portable_npz_json_v2"):
        raise ValueError(f"不支持的产物格式: {fmt}")

    classes = metadata["classes"]
    if classes != list(ALL_MODELS):
        raise ValueError("metadata.json 中的 classes 与 ALL_MODELS 不一致")

    n_folds = int(metadata["n_folds"])
    branch_weights = metadata["weights"]
    style_version = metadata.get("style_version", "v1")
    score_mode = metadata.get("score_mode", "proba")
    style_fn = get_style_extractor(style_version)

    bundles = [_load_fold_portable(artifact_dir, fold, metadata) for fold in range(n_folds)]

    n_samples = len(test_df)
    avg_scores = np.zeros((n_samples, len(classes)), dtype=np.float64)

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch_texts = test_df["text"].iloc[start:end]
        batch_style_raw = style_fn(batch_texts).astype(np.float64)

        batch_score_sum = np.zeros((end - start, len(classes)), dtype=np.float64)
        for fold_idx, bundle in enumerate(bundles):
            blocks = [
                _transform_tfidf(
                    batch_texts,
                    bundle["word_cv"],
                    bundle["word_idf_diag"],
                    bundle["word_sublinear"],
                ) * branch_weights["word"],
                _transform_tfidf(
                    batch_texts,
                    bundle["char_cv"],
                    bundle["char_idf_diag"],
                    bundle["char_sublinear"],
                ) * branch_weights["char"],
            ]
            if bundle["mask_cv"] is not None:
                blocks.append(
                    _transform_tfidf(
                        batch_texts,
                        bundle["mask_cv"],
                        bundle["mask_idf_diag"],
                        bundle["mask_sublinear"],
                    ) * branch_weights["mask"]
                )

            x_style_scaled = (batch_style_raw - bundle["style_mean"]) / bundle["style_scale"]
            x_style = normalize(x_style_scaled, norm="l2", axis=1) * branch_weights["style"]
            blocks.append(csr_matrix(x_style, dtype=np.float32))

            x_batch = hstack(blocks, format="csr")
            if x_batch.shape[1] != bundle["coef"].shape[1]:
                raise ValueError(
                    f"Fold {fold_idx} 特征维度不匹配: x_batch={x_batch.shape[1]}, coef={bundle['coef'].shape[1]}"
                )

            raw_logits = np.asarray(x_batch @ bundle["coef"].T + bundle["intercept"], dtype=np.float64)
            batch_score_sum += _softmax(raw_logits) if score_mode == "proba" else raw_logits

        avg_scores[start:end] = batch_score_sum / n_folds

    return avg_scores, classes, f"style={style_version}, score_mode={score_mode}"


def run_inference(
    test_path: Path,
    artifact_dir: Path,
    output_path: Path,
    batch_size: int = 2000,
) -> pd.DataFrame:
    """加载 5 折离线产物并对测试集做分批平均推理并生成提交文件。"""
    if not test_path.is_file():
        raise FileNotFoundError(f"测试集文件不存在: {test_path}")

    test_df = pd.read_csv(test_path, dtype={"id": str, "text": str}, keep_default_na=False)
    for col in ("id", "text"):
        if col not in test_df.columns:
            raise ValueError(f"测试集缺少列 '{col}'")
    if test_df.empty:
        raise ValueError("测试集为空")
    if test_df["id"].eq("").any() or test_df["id"].duplicated().any():
        raise ValueError("测试集 id 存在空值或重复")

    avg_scores, classes, info = predict_scores(test_df, artifact_dir, batch_size=batch_size)
    pred_indices = np.argmax(avg_scores, axis=1)
    pred_models = [classes[idx] for idx in pred_indices]

    submission = pd.DataFrame({
        "id": test_df["id"],
        "model": pred_models,
    })
    _validate_submission(submission, test_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_parquet(output_path, index=False)

    print(f"[验货 4] 离线推理 4 项强制校验全部通过 ({info})")
    print(f"已生成 {output_path}，共 {len(submission)} 行")
    print(submission.head(3).to_string(index=False))
    return submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM Step 3/4 离线推理脚本")
    parser.add_argument("--test-path", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2000)
    args = parser.parse_args()

    run_inference(
        test_path=args.test_path,
        artifact_dir=args.artifact_dir,
        output_path=args.output_path,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
