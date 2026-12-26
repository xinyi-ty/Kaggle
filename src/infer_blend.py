"""Name That LLM Step 6 多模型融合离线推理脚本（支持纯 npz Stacking 与 Blending）。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from infer import _validate_submission, predict_scores
from infer_encoder import predict_logits
from infer_external import predict_ext_all_scores
from infer_llm_lora import predict_llm_logits
from metrics import ALL_MODELS
from postprocess_cluster import postprocess_predictions


def _row_zscore(scores: np.ndarray) -> np.ndarray:
    """按样本行做 Z-score 标准化，对齐异构模型分数尺度。"""
    mean = scores.mean(axis=1, keepdims=True)
    std = np.maximum(scores.std(axis=1, keepdims=True), 1e-6)
    return (scores - mean) / std


def _softmax(logits: np.ndarray) -> np.ndarray:
    """按行稳定 Softmax。"""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def run_blend_inference(
    test_path: Path,
    artifacts_root: Path,
    encoder_dir: Path,
    config_path: Path,
    output_path: Path,
    tfidf_batch_size: int = 2000,
    encoder_batch_size: int = 16,
    modernbert_dir: Path | None = None,
    postprocess_config_path: Path | None = None,
    llm_base_dir: Path | None = None,
    llm_adapter_dir: Path | None = None,
    llm_batch_size: int = 8,
) -> pd.DataFrame:
    """依据 blend_config.json 离线加载多模型产物并生成 submission.parquet。"""
    if not test_path.is_file():
        raise FileNotFoundError(f"测试集文件不存在: {test_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"缺少融合配置文件: {config_path}")

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg["classes"] != list(ALL_MODELS):
        raise ValueError("blend_config.json 中的 classes 与 ALL_MODELS 不一致")

    test_df = pd.read_csv(test_path, dtype={"id": str, "text": str}, keep_default_na=False)
    for col in ("id", "text"):
        if col not in test_df.columns:
            raise ValueError(f"测试集缺少列 '{col}'")
    if test_df.empty:
        raise ValueError("测试集为空")
    if test_df["id"].eq("").any() or test_df["id"].duplicated().any():
        raise ValueError("测试集 id 存在空值或重复")

    model_names: list[str] = cfg["models"]
    ext_cache: dict[str, np.ndarray] = {}
    if any(k in model_names for k in ("tfidf_v2_ext", "tfidf_v3_ext", "ext_zero", "ext_svc_zero")):
        use_v3 = (artifacts_root / "external_pool_v2").is_dir() and (artifacts_root / "tfidf_v3_ext").is_dir()
        pool_dir = artifacts_root / ("external_pool_v2" if use_v3 else "external_pool_v1")
        ext_dir = artifacts_root / ("tfidf_v3_ext" if use_v3 else "tfidf_v2_ext")
        ext_scores, sgd_zero_scores, svc_zero_scores, ext_classes, ext_info = predict_ext_all_scores(
            test_df, pool_dir, ext_dir, batch_size=tfidf_batch_size
        )
        if ext_classes != list(ALL_MODELS):
            raise ValueError("外部模型类别顺序与 ALL_MODELS 不一致")
        ext_cache["tfidf_v2_ext"] = ext_scores
        ext_cache["tfidf_v3_ext"] = ext_scores
        ext_cache["ext_zero"] = sgd_zero_scores
        if svc_zero_scores is not None:
            ext_cache["ext_svc_zero"] = svc_zero_scores
        print(f"  [ExtPool] {ext_info}")

    z_mats: list[np.ndarray] = []
    for m_name in model_names:
        if m_name in ext_cache:
            scores = ext_cache[m_name]
        elif m_name in ("deberta", "modernbert"):
            target_dir = (
                encoder_dir
                if m_name == "deberta"
                else (modernbert_dir or (artifacts_root / "encoder_modernbert_large"))
            )
            scores, classes, info = predict_logits(
                test_df, target_dir, batch_size=encoder_batch_size
            )
            if classes != list(ALL_MODELS):
                raise ValueError(f"模型 {m_name} 类别顺序与 ALL_MODELS 不一致")
            print(f"  [Encoder] {m_name}: {info}")
        elif m_name == "llm":
            if llm_base_dir is None:
                raise ValueError("blend_config.json 包含 llm，但未提供 --llm-base-dir")
            target_adapter_dir = llm_adapter_dir or (artifacts_root / "llm_qwen25_7b")
            scores, classes, info = predict_llm_logits(
                test_df, llm_base_dir, target_adapter_dir, batch_size=llm_batch_size
            )
            if classes != list(ALL_MODELS):
                raise ValueError(f"模型 {m_name} 类别顺序与 ALL_MODELS 不一致")
            print(f"  [LLM    ] {m_name}: {info}")
        else:
            model_dir = artifacts_root / m_name
            if not model_dir.is_dir():
                raise FileNotFoundError(f"缺少传统模型产物目录: {model_dir}")
            scores, classes, info = predict_scores(
                test_df, model_dir, batch_size=tfidf_batch_size
            )
            if classes != list(ALL_MODELS):
                raise ValueError(f"模型 {m_name} 类别顺序与 ALL_MODELS 不一致")
            print(f"  [Linear ] {m_name}: {info}")

        z_mats.append(_row_zscore(scores))

    params = cfg["params"]
    meta_file = cfg.get("meta_weights_file")
    if meta_file is not None:
        meta_path = config_path.parent / meta_file
        if not meta_path.is_file():
            raise FileNotFoundError(f"缺少 Stacking 元模型权重: {meta_path}")
        meta = np.load(meta_path)
        coefs = meta["coefs"]
        intercepts = meta["intercepts"]
        x_meta = np.hstack(z_mats)
        if x_meta.shape[1] != coefs.shape[2]:
            raise ValueError(f"Stacking 特征维度不匹配: x={x_meta.shape[1]}, coef={coefs.shape[2]}")

        mode = params["mode"]
        score_sum = np.zeros((len(test_df), len(ALL_MODELS)), dtype=np.float64)
        for f in range(coefs.shape[0]):
            logits = x_meta @ coefs[f].T + intercepts[f]
            score_sum += _softmax(logits) if mode == "stacking_lr" else logits
        final_scores = score_sum / coefs.shape[0]
    else:
        weights = params["weights"]
        final_scores = sum(w * zm for w, zm in zip(weights, z_mats))

    if postprocess_config_path is not None:
        if not postprocess_config_path.is_file():
            raise FileNotFoundError(f"缺少后处理配置文件: {postprocess_config_path}")
        pp_cfg = json.loads(postprocess_config_path.read_text(encoding="utf-8"))
        final_scores, pp_stats = postprocess_predictions(
            test_df["text"].tolist(), final_scores, pp_cfg
        )
        print(
            f"  [PostProc] clusters={pp_stats['n_clusters_applied']}, "
            f"samples={pp_stats['n_samples_applied']}, coverage={pp_stats['coverage']:.1%}"
        )

    pred_models = [ALL_MODELS[idx] for idx in np.argmax(final_scores, axis=1)]
    submission = pd.DataFrame({"id": test_df["id"], "model": pred_models})
    _validate_submission(submission, test_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_parquet(output_path, index=False)

    print(f"[验货 4] Step 6 融合离线推理 4 项强制校验全部通过 (winner={cfg['winner_name']})")
    print(f"已生成 {output_path}，共 {len(submission)} 行")
    print(submission.head(3).to_string(index=False))
    return submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM Step 6 离线融合推理脚本")
    parser.add_argument("--test-path", type=Path, required=True)
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--encoder-dir", type=Path, required=True)
    parser.add_argument("--modernbert-dir", type=Path, default=None)
    parser.add_argument("--llm-base-dir", type=Path, default=None)
    parser.add_argument("--llm-adapter-dir", type=Path, default=None)
    parser.add_argument("--postprocess-config", type=Path, default=None)
    parser.add_argument("--config-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--tfidf-batch-size", type=int, default=2000)
    parser.add_argument("--encoder-batch-size", type=int, default=16)
    parser.add_argument("--llm-batch-size", type=int, default=8)
    args = parser.parse_args()

    run_blend_inference(
        test_path=args.test_path,
        artifacts_root=args.artifacts_root,
        encoder_dir=args.encoder_dir,
        config_path=args.config_path,
        output_path=args.output_path,
        tfidf_batch_size=args.tfidf_batch_size,
        encoder_batch_size=args.encoder_batch_size,
        modernbert_dir=args.modernbert_dir,
        postprocess_config_path=args.postprocess_config,
        llm_base_dir=args.llm_base_dir,
        llm_adapter_dir=args.llm_adapter_dir,
        llm_batch_size=args.llm_batch_size,
    )


if __name__ == "__main__":
    main()
