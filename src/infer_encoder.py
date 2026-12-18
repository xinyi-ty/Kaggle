"""Name That LLM Step 5 Encoder-only 离线推理脚本（强制 local_files_only=True）。"""

import argparse
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "hf"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import DynamicPaddingCollator, TextClassificationDataset
from metrics import ALL_MODELS
from model_encoder import EncoderClassifier, resolve_attn_impl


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


def _select_infer_dtype(device: torch.device, model_type: str) -> torch.dtype:
    """自动选择兼顾 RTX 4060 与 Kaggle T4 的安全推理精度。"""
    if device.type != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    # 非 bf16 的老卡（如 T4）跑 DeBERTa-v2 用 fp32 防溢出，其余模型用 fp16
    return torch.float32 if "deberta" in model_type.lower() else torch.float16


@torch.inference_mode()
def predict_logits(
    test_df: pd.DataFrame,
    artifact_dir: Path,
    batch_size: int = 16,
    folds: list[int] | None = None,
) -> tuple[np.ndarray, list[str], str]:
    """强制离线加载配置、Tokenizer 与各折权重，返回 5 折平均原始 logits。"""
    meta_path = artifact_dir / "metadata.json"
    config_dir = artifact_dir / "backbone_config"
    tok_dir = artifact_dir / "tokenizer"
    for p in (meta_path, config_dir, tok_dir):
        if not p.exists():
            raise FileNotFoundError(f"离线产物缺失: {p}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("format") != "encoder_safetensors_v1":
        raise ValueError(f"不支持的产物格式: {metadata.get('format')}")

    classes = metadata["classes"]
    if classes != list(ALL_MODELS):
        raise ValueError("metadata.json 中的 classes 与 ALL_MODELS 不一致")

    max_length = int(metadata["max_length"])
    model_type = metadata.get("model_type", "")
    use_fast = (
        bool(metadata["use_fast"])
        if "use_fast" in metadata
        else ("deberta" not in model_type.lower())
    )
    newline_token = metadata.get("newline_token")
    attn_impl = resolve_attn_impl(model_type, metadata.get("attn_impl"))

    target_folds = folds if folds is not None else list(range(int(metadata["n_folds"])))
    weight_paths = [artifact_dir / f"fold_{f}.safetensors" for f in target_folds]
    for wp in weight_paths:
        if not wp.is_file():
            raise FileNotFoundError(f"缺少折权重文件: {wp}")

    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True, use_fast=use_fast)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    orig_texts = test_df["text"].tolist()
    sorted_indices = sorted(range(len(orig_texts)), key=lambda idx: len(orig_texts[idx]))
    sorted_texts = [orig_texts[idx] for idx in sorted_indices]

    ds = TextClassificationDataset(
        sorted_texts, tokenizer, max_length=max_length, newline_token=newline_token
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=DynamicPaddingCollator(tokenizer.pad_token_id),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    infer_dtype = _select_infer_dtype(device, model_type)

    logit_sum_sorted = np.zeros((len(sorted_texts), len(classes)), dtype=np.float64)
    for wp in weight_paths:
        model = EncoderClassifier(
            num_classes=len(classes), config_dir=config_dir, attn_implementation=attn_impl
        )
        state = load_file(str(wp), device="cpu")
        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()

        fold_logits: list[np.ndarray] = []
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=infer_dtype, enabled=(device.type == "cuda" and infer_dtype != torch.float32)):
                logits = model(input_ids, attention_mask)
            fold_logits.append(logits.float().cpu().numpy())

        logit_sum_sorted += np.concatenate(fold_logits, axis=0)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    avg_logits_sorted = logit_sum_sorted / len(weight_paths)
    avg_logits_orig = np.empty_like(avg_logits_sorted)
    for sorted_pos, orig_pos in enumerate(sorted_indices):
        avg_logits_orig[orig_pos] = avg_logits_sorted[sorted_pos]

    info = f"folds={target_folds}, device={device}, dtype={infer_dtype}, local_files_only=True"
    return avg_logits_orig, classes, info


@torch.inference_mode()
def run_inference(
    test_path: Path,
    artifact_dir: Path,
    output_path: Path,
    batch_size: int = 16,
    folds: list[int] | None = None,
) -> pd.DataFrame:
    """强制离线加载各折权重并按长度排序推理，输出 submission.parquet。"""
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

    avg_logits, classes, info = predict_logits(test_df, artifact_dir, batch_size=batch_size, folds=folds)
    pred_models = [classes[idx] for idx in np.argmax(avg_logits, axis=1)]
    submission = pd.DataFrame({"id": test_df["id"], "model": pred_models})
    _validate_submission(submission, test_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_parquet(output_path, index=False)

    print(f"[验货 4] Encoder 离线推理 4 项强制校验全部通过 ({info})")
    print(f"已生成 {output_path}，共 {len(submission)} 行")
    print(submission.head(3).to_string(index=False))
    return submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM Step 5 Encoder 离线推理脚本")
    parser.add_argument("--test-path", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--folds", nargs="+", type=int, default=None)
    args = parser.parse_args()

    run_inference(
        test_path=args.test_path,
        artifact_dir=args.artifact_dir,
        output_path=args.output_path,
        batch_size=args.batch_size,
        folds=args.folds,
    )


if __name__ == "__main__":
    main()
