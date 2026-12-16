"""Name That LLM 双模型离线融合推理脚本（tfidf_v2 + deberta-v3-base）。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from infer import _validate_submission, predict_scores
from infer_encoder import predict_logits
from metrics import ALL_MODELS


def _row_zscore(scores: np.ndarray) -> np.ndarray:
    """按样本行做 Z-score 标准化，对齐异构模型分数尺度。"""
    mean = scores.mean(axis=1, keepdims=True)
    std = np.maximum(scores.std(axis=1, keepdims=True), 1e-6)
    return (scores - mean) / std


def run_blend_inference(
    test_path: Path,
    tfidf_dir: Path,
    encoder_dir: Path,
    output_path: Path,
    w_encoder: float = 0.4,
    tfidf_batch_size: int = 2000,
    encoder_batch_size: int = 16,
) -> pd.DataFrame:
    """离线加载双模型产物，行标准化加权融合并生成 submission.parquet。"""
    if not test_path.is_file():
        raise FileNotFoundError(f"测试集文件不存在: {test_path}")
    if not 0.0 <= w_encoder <= 1.0:
        raise ValueError(f"w_encoder 必须在 [0, 1] 之间: {w_encoder}")

    test_df = pd.read_csv(test_path, dtype={"id": str, "text": str}, keep_default_na=False)
    for col in ("id", "text"):
        if col not in test_df.columns:
            raise ValueError(f"测试集缺少列 '{col}'")
    if test_df.empty:
        raise ValueError("测试集为空")
    if test_df["id"].eq("").any() or test_df["id"].duplicated().any():
        raise ValueError("测试集 id 存在空值或重复")

    tfidf_scores, tfidf_classes, tfidf_info = predict_scores(
        test_df, tfidf_dir, batch_size=tfidf_batch_size
    )
    enc_logits, enc_classes, enc_info = predict_logits(
        test_df, encoder_dir, batch_size=encoder_batch_size
    )

    if tfidf_classes != list(ALL_MODELS) or enc_classes != list(ALL_MODELS):
        raise ValueError("双模型类别顺序与 ALL_MODELS 不一致")

    blended = (1.0 - w_encoder) * _row_zscore(tfidf_scores) + w_encoder * _row_zscore(enc_logits)
    pred_models = [ALL_MODELS[idx] for idx in np.argmax(blended, axis=1)]

    submission = pd.DataFrame({"id": test_df["id"], "model": pred_models})
    _validate_submission(submission, test_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_parquet(output_path, index=False)

    print(f"[验货 4] 双模型融合离线推理 4 项强制校验全部通过 (w_encoder={w_encoder})")
    print(f"  TF-IDF:  {tfidf_info}")
    print(f"  Encoder: {enc_info}")
    print(f"已生成 {output_path}，共 {len(submission)} 行")
    print(submission.head(3).to_string(index=False))
    return submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM 双模型融合离线推理脚本")
    parser.add_argument("--test-path", type=Path, required=True)
    parser.add_argument("--tfidf-dir", type=Path, required=True)
    parser.add_argument("--encoder-dir", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--w-encoder", type=float, default=0.4)
    parser.add_argument("--tfidf-batch-size", type=int, default=2000)
    parser.add_argument("--encoder-batch-size", type=int, default=16)
    args = parser.parse_args()

    run_blend_inference(
        test_path=args.test_path,
        tfidf_dir=args.tfidf_dir,
        encoder_dir=args.encoder_dir,
        output_path=args.output_path,
        w_encoder=args.w_encoder,
        tfidf_batch_size=args.tfidf_batch_size,
        encoder_batch_size=args.encoder_batch_size,
    )


if __name__ == "__main__":
    main()
