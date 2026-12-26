"""Name That LLM Step 9：7B LLM LoRA 离线推理脚本（基座单次加载 + T4x2 模型并行）。"""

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
from infer_encoder import _validate_submission
from metrics import ALL_MODELS
from model_llm_lora import LLMClassifier


def _select_llm_infer_dtype(device: torch.device) -> torch.dtype:
    """Ampere/Ada 用 bf16，Kaggle T4 等老卡用 fp16（零量化损失）。"""
    if device.type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


@torch.inference_mode()
def predict_llm_logits(
    test_df: pd.DataFrame,
    base_model_dir: Path,
    adapter_dir: Path,
    batch_size: int = 8,
    folds: list[int] | None = None,
    load_in_4bit: bool = False,
    device_map: str = "auto",
) -> tuple[np.ndarray, list[str], str]:
    """强制离线加载 1 次 7B 基座，热切换各折 Adapter 并按长度排序推理。"""
    meta_path = adapter_dir / "metadata.json"
    tok_dir = adapter_dir / "tokenizer"
    for p in (base_model_dir, meta_path, tok_dir):
        if not p.exists():
            raise FileNotFoundError(f"LLM 离线产物缺失: {p}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("format") != "llm_lora_safetensors_v1":
        raise ValueError(f"不支持的 LLM 产物格式: {metadata.get('format')}")
    classes = metadata["classes"]
    if classes != list(ALL_MODELS):
        raise ValueError("metadata.json 中的 classes 与 ALL_MODELS 不一致")

    max_length = int(metadata["max_length"])
    target_folds = folds if folds is not None else list(range(int(metadata["n_folds"])))
    adapter_paths = [adapter_dir / f"fold_{f}_adapter.safetensors" for f in target_folds]
    for ap in adapter_paths:
        if not ap.is_file():
            raise FileNotFoundError(f"缺少折 Adapter 文件: {ap}")

    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    orig_texts = test_df["text"].tolist()
    sorted_indices = sorted(range(len(orig_texts)), key=lambda idx: len(orig_texts[idx]))
    sorted_texts = [orig_texts[idx] for idx in sorted_indices]

    ds = TextClassificationDataset(sorted_texts, tokenizer, max_length=max_length)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=DynamicPaddingCollator(tokenizer.pad_token_id),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    infer_dtype = _select_llm_infer_dtype(device)
    use_device_map = device_map if (device.type == "cuda" and torch.cuda.device_count() > 1) else None

    model = LLMClassifier(
        num_classes=len(classes),
        model_name_or_path=base_model_dir,
        lora_r=int(metadata["lora_r"]),
        lora_alpha=int(metadata["lora_alpha"]),
        lora_dropout=0.0,
        target_modules=metadata["target_modules"],
        torch_dtype=infer_dtype,
        load_in_4bit=load_in_4bit,
        device_map=use_device_map,
        local_files_only=True,
    )
    if use_device_map is not None:
        model.classifier.to(device)
        model.dropouts.to(device)
    elif load_in_4bit:
        model.classifier.to(device)
        model.dropouts.to(device)
    else:
        model.to(device)
    model.eval()

    logit_sum_sorted = np.zeros((len(sorted_texts), len(classes)), dtype=np.float64)
    for ap in adapter_paths:
        model.load_adapter_state_dict(load_file(str(ap), device="cpu"))
        fold_logits: list[np.ndarray] = []
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            logits = model(input_ids, attention_mask)
            fold_logits.append(logits.float().cpu().numpy())
        logit_sum_sorted += np.concatenate(fold_logits, axis=0)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    avg_logits_sorted = logit_sum_sorted / len(adapter_paths)
    avg_logits_orig = np.empty_like(avg_logits_sorted)
    for sorted_pos, orig_pos in enumerate(sorted_indices):
        avg_logits_orig[orig_pos] = avg_logits_sorted[sorted_pos]

    info = (
        f"folds={target_folds}, device={device}, n_gpus={torch.cuda.device_count() if device.type == 'cuda' else 0}, "
        f"dtype={infer_dtype}, 4bit={load_in_4bit}, local_files_only=True"
    )
    return avg_logits_orig, classes, info


@torch.inference_mode()
def run_inference(
    test_path: Path,
    base_model_dir: Path,
    adapter_dir: Path,
    output_path: Path,
    batch_size: int = 8,
    folds: list[int] | None = None,
    load_in_4bit: bool = False,
) -> pd.DataFrame:
    """强制离线加载 LLM 基座与各折 Adapter，输出并校验 submission.parquet。"""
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

    avg_logits, classes, info = predict_llm_logits(
        test_df, base_model_dir, adapter_dir, batch_size=batch_size, folds=folds, load_in_4bit=load_in_4bit
    )
    pred_models = [classes[idx] for idx in np.argmax(avg_logits, axis=1)]
    submission = pd.DataFrame({"id": test_df["id"], "model": pred_models})
    _validate_submission(submission, test_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_parquet(output_path, index=False)

    print(f"[验货 4] LLM LoRA 离线推理 4 项强制校验全部通过 ({info})")
    print(f"已生成 {output_path}，共 {len(submission)} 行")
    print(submission.head(3).to_string(index=False))
    return submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM Step 9 LLM LoRA 离线推理脚本")
    parser.add_argument("--test-path", type=Path, required=True)
    parser.add_argument("--base-model-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--folds", nargs="+", type=int, default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    run_inference(
        test_path=args.test_path,
        base_model_dir=args.base_model_dir,
        adapter_dir=args.adapter_dir,
        output_path=args.output_path,
        batch_size=args.batch_size,
        folds=args.folds,
        load_in_4bit=args.load_in_4bit,
    )


if __name__ == "__main__":
    main()
