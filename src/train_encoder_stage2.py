"""Name That LLM Step 8 Stage-2：官方 5 折防遗忘精调脚本（LLRD + 0.5-Epoch 验证 + Step 0 锚点）。"""

import argparse
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

# 必须在导入 transformers 前锁死缓存目录到工作区，严禁写入 C 盘默认位置
PROJECT_ROOT = Path(__file__).resolve().parents[1]
HF_CACHE_DIR = PROJECT_ROOT / ".cache" / "hf"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import DynamicPaddingCollator, TextClassificationDataset
from metrics import ALL_MODELS
from model_encoder import EncoderClassifier, resolve_attn_impl
from train_encoder import (
    MODEL_TO_IDX,
    N_FOLDS,
    _merge_oof_if_complete,
    evaluate_fold,
    load_folds,
    set_seed,
)

LAYER_PATTERN = re.compile(r"(?:layers|encoder\.layer)\.(\d+)\.")


def _is_no_decay(param_name: str) -> bool:
    """判断参数是否免除权重衰减（bias / LayerNorm / RMSNorm）。"""
    lower = param_name.lower()
    return (
        param_name.endswith(".bias")
        or "layernorm" in lower
        or lower.endswith(".norm.weight")
        or lower.endswith("_norm.weight")
    )


def _build_llrd_optimizer_and_scheduler(
    model: EncoderClassifier,
    total_steps: int,
    lr: float,
    head_lr: float,
    weight_decay: float,
    llrd: float,
):
    """构建分层学习率衰减（LLRD）AdamW 与 10% Warmup + Cosine 调度器。"""
    num_layers = int(getattr(model.config, "num_hidden_layers", 12))
    grouped: dict[tuple[float, float], list[torch.nn.Parameter]] = defaultdict(list)

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if _is_no_decay(name) else weight_decay
        if name.startswith("classifier."):
            param_lr = head_lr
        else:
            match = LAYER_PATTERN.search(name)
            if match:
                layer_idx = int(match.group(1))
                param_lr = lr * (llrd ** (num_layers - layer_idx))
            elif "embeddings" in name or "tok_embeddings" in name:
                param_lr = lr * (llrd ** (num_layers + 1))
            else:
                param_lr = lr
        grouped[(param_lr, wd)].append(param)

    param_groups = [
        {"params": params, "lr": p_lr, "weight_decay": p_wd}
        for (p_lr, p_wd), params in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    ]
    optimizer = torch.optim.AdamW(param_groups)
    warmup_steps = max(int(total_steps * 0.1), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def _save_fp16_weights(model: EncoderClassifier, weight_path: Path) -> None:
    """仅保存 fp16 推理权重 (save_total_limit=1)。"""
    fp16_state = {
        k: v.detach().to("cpu", dtype=torch.float16)
        for k, v in model.state_dict().items()
    }
    save_file(fp16_state, str(weight_path))


def train_stage2_fold(
    fold: int,
    df: pd.DataFrame,
    tokenizer,
    stage1_dir: Path,
    stage1_meta: dict,
    max_length: int,
    args: argparse.Namespace,
    device: torch.device,
    use_bf16: bool,
) -> pd.DataFrame:
    """单折 Stage-2 精调：从 Stage-1 权重出发，先测 Step 0 锚点再每 0.5 epoch 验证。"""
    val_mask = (df["fold"] == fold).to_numpy()
    fit_df = df.loc[~val_mask].reset_index(drop=True)
    val_df = df.loc[val_mask].reset_index(drop=True)

    if set(fit_df["prompt_id"]) & set(val_df["prompt_id"]):
        raise ValueError(f"Fold {fold} 存在 prompt_id 泄露")

    newline_token = stage1_meta.get("newline_token")
    attn_impl = resolve_attn_impl(
        stage1_meta["model_type"],
        stage1_meta.get("attn_impl"),
    )

    fit_labels = [MODEL_TO_IDX[m] for m in fit_df["model"]]
    val_labels = [MODEL_TO_IDX[m] for m in val_df["model"]]

    train_ds = TextClassificationDataset(
        fit_df["text"].tolist(), tokenizer, max_length, fit_labels, newline_token=newline_token
    )
    val_ds = TextClassificationDataset(
        val_df["text"].tolist(), tokenizer, max_length, val_labels, newline_token=newline_token
    )
    collator = DynamicPaddingCollator(tokenizer.pad_token_id)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collator)

    model = EncoderClassifier(
        num_classes=len(ALL_MODELS),
        config_dir=stage1_dir / "backbone_config",
        attn_implementation=attn_impl,
    )
    stage1_state = load_file(str(stage1_dir / "stage1_best.safetensors"), device="cpu")
    model.load_state_dict(stage1_state, strict=True)
    model.enable_gradient_checkpointing()
    model.to(device)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    optimizer, scheduler = _build_llrd_optimizer_and_scheduler(
        model, total_steps, args.lr, args.head_lr, args.weight_decay, args.llrd
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    weight_path = args.artifact_dir / f"fold_{fold}.safetensors"
    t0 = time.time()

    # Step 0 锚点：记录 Stage-1 权重在当前验证折上的 Zero-Shot BA 并先落盘保底
    anchor_ba, anchor_logits = evaluate_fold(model, val_loader, device, use_bf16)
    best_ba = anchor_ba
    best_logits = anchor_logits
    _save_fp16_weights(model, weight_path)

    print(
        f"\n--- Fold {fold} 开始 Stage-2 (train={len(fit_df)}, val={len(val_df)}, "
        f"Step0 AnchorBA={anchor_ba:.6f}) ---"
    )
    eval_every = max(len(train_loader) // max(args.eval_per_epoch, 1), 1)

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        window_steps = 0

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels) / args.grad_accum

            if not torch.isfinite(loss):
                raise ValueError(f"Fold {fold} Epoch {epoch} Step {step} 出现非有限 loss: {loss.item()}")

            loss.backward()
            running_loss += float(loss.item()) * args.grad_accum
            window_steps += 1

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % eval_every == 0 or step == len(train_loader):
                val_ba, val_logits = evaluate_fold(model, val_loader, device, use_bf16)
                avg_loss = running_loss / max(window_steps, 1)
                running_loss = 0.0
                window_steps = 0
                mark = ""
                if val_ba > best_ba:
                    best_ba = val_ba
                    best_logits = val_logits
                    _save_fp16_weights(model, weight_path)
                    mark = " *BEST*"
                print(
                    f"  Epoch {epoch}/{args.epochs} Step {step}/{len(train_loader)}: "
                    f"TrainLoss={avg_loss:.4f} | ValBA={val_ba:.6f}{mark}"
                )
                model.train()

    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    print(
        f"Fold {fold} 完成: AnchorBA={anchor_ba:.6f} -> BestValBA={best_ba:.6f} "
        f"(Delta={best_ba - anchor_ba:+.6f}) | 峰值显存={peak_mem_mb:.1f} MiB | "
        f"耗时={time.time() - t0:.1f}s | 权重大小={weight_path.stat().st_size / (1024**2):.1f} MiB"
    )

    pred_indices = np.argmax(best_logits, axis=1)
    fold_oof = pd.DataFrame({
        "id": val_df["id"],
        "prompt_id": val_df["prompt_id"],
        "fold": val_df["fold"],
        "model": val_df["model"],
        "pred_model": [ALL_MODELS[i] for i in pred_indices],
    })
    for idx, model_name in enumerate(ALL_MODELS):
        fold_oof[f"logit_{model_name}"] = best_logits[:, idx]

    fold_oof.to_csv(args.artifact_dir / f"oof_fold_{fold}.csv", index=False)

    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return fold_oof


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM Step 8 Stage-2 官方 5 折精调")
    parser.add_argument("--stage1-dir", type=Path, required=True)
    parser.add_argument("--folds-path", type=Path, default=Path("data/train_folds.csv"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/encoder_modernbert_large"))
    parser.add_argument("--oof-path", type=Path, default=Path("outputs/oof_encoder_modernbert_large.csv"))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--eval-per-epoch", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8e-6)
    parser.add_argument("--head-lr", type=float, default=5e-5)
    parser.add_argument("--llrd", type=float, default=0.95)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta_path = args.stage1_dir / "stage1_meta.json"
    cfg_dir = args.stage1_dir / "backbone_config"
    tok_dir = args.stage1_dir / "tokenizer"
    ckpt_path = args.stage1_dir / "stage1_best.safetensors"
    for p in (meta_path, cfg_dir, tok_dir, ckpt_path):
        if not p.exists():
            raise FileNotFoundError(f"Stage-1 必需产物缺失: {p}")

    stage1_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if stage1_meta.get("format") != "encoder_stage1_v1":
        raise ValueError(f"不支持的 Stage-1 元数据格式: {stage1_meta.get('format')}")
    if stage1_meta["classes"] != list(ALL_MODELS):
        raise ValueError("Stage-1 classes 与 ALL_MODELS 不一致")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    max_length = args.max_length if args.max_length > 0 else int(stage1_meta["max_length"])
    use_fast = bool(stage1_meta["use_fast"])

    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True, use_fast=use_fast)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    df = load_folds(args.folds_path)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)

    # 复制配置与 Tokenizer 到 Stage-2 产物目录，确保后续离线打包独立自洽
    out_cfg_dir = args.artifact_dir / "backbone_config"
    out_tok_dir = args.artifact_dir / "tokenizer"
    out_cfg_dir.mkdir(parents=True, exist_ok=True)
    out_tok_dir.mkdir(parents=True, exist_ok=True)
    for src_file in cfg_dir.iterdir():
        if src_file.is_file():
            (out_cfg_dir / src_file.name).write_bytes(src_file.read_bytes())
    for src_file in tok_dir.iterdir():
        if src_file.is_file():
            (out_tok_dir / src_file.name).write_bytes(src_file.read_bytes())

    metadata = {
        "format": "encoder_safetensors_v1",
        "model_name": stage1_meta["model_name"],
        "model_type": stage1_meta["model_type"],
        "classes": list(ALL_MODELS),
        "n_folds": N_FOLDS,
        "max_length": max_length,
        "use_fast": use_fast,
        "newline_token": stage1_meta.get("newline_token"),
        "attn_impl": stage1_meta.get("attn_impl"),
        "stage1_dir": str(args.stage1_dir),
        "llrd": args.llrd,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
        },
    }
    (args.artifact_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"设备: {device} | bf16={use_bf16} | model={stage1_meta['model_name']} | "
        f"max_length={max_length} | lr={args.lr} | llrd={args.llrd}"
    )

    for fold in args.folds:
        train_stage2_fold(fold, df, tokenizer, args.stage1_dir, stage1_meta, max_length, args, device, use_bf16)

    _merge_oof_if_complete(df, args)


if __name__ == "__main__":
    main()
