"""Name That LLM Step 9 Stage-1：7B LLM 外部防泄露语料 LoRA / QLoRA 预微调脚本。"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# 必须在导入 transformers 前锁死缓存目录到工作区，严禁写入 C 盘默认位置
PROJECT_ROOT = Path(__file__).resolve().parents[1]
HF_CACHE_DIR = PROJECT_ROOT / ".cache" / "hf"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import DynamicPaddingCollator, LengthBucketBatchSampler, TextClassificationDataset
from metrics import ALL_MODELS, evaluate_predictions, format_evaluation_report
from model_llm_lora import DEFAULT_LORA_TARGETS, LLMClassifier
from prepare_external import load_filtered_external_pool
from train_encoder import (
    MODEL_TO_IDX,
    _inspect_tokenizer,
    evaluate_fold,
    load_folds,
    set_seed,
)


def build_lora_optimizer_and_scheduler(
    model: LLMClassifier,
    total_steps: int,
    lr: float,
    head_lr: float,
    weight_decay: float,
):
    """仅将 LoRA 与分类头参数放入 AdamW + 10% Warmup + Cosine 衰减调度器。"""
    lora_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("classifier."):
            head_params.append(param)
        else:
            lora_params.append(param)

    if not lora_params or not head_params:
        raise RuntimeError(f"可训练参数异常: lora={len(lora_params)}, head={len(head_params)}")

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
        ]
    )
    warmup_steps = max(int(total_steps * 0.1), 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM Step 9 Stage-1 7B LLM LoRA 预微调")
    parser.add_argument("--pool-path", type=Path, default=Path("data/ntl_open_pool.parquet"))
    parser.add_argument("--folds-path", type=Path, default=Path("data/train_folds.csv"))
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-7B")
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/stage1_llm_qwen25_7b"))
    parser.add_argument("--max-per-class", type=int, default=5000)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--eval-per-epoch", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-official-zeroshot", action="store_true")
    parser.add_argument("--max-official-eval", type=int, default=0)
    args = parser.parse_args()

    if not (0.0 < args.val_ratio < 0.5):
        raise ValueError(f"--val-ratio 必须在 (0, 0.5) 之间: {args.val_ratio}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model_dtype = torch.bfloat16 if use_bf16 else torch.float32

    official_df = load_folds(args.folds_path)
    pool_df = load_filtered_external_pool(args.pool_path, official_df, args.max_per_class)

    fit_df, ext_val_df = train_test_split(
        pool_df,
        test_size=args.val_ratio,
        stratify=pool_df["model"],
        random_state=args.seed,
    )
    fit_df = fit_df.reset_index(drop=True)
    ext_val_df = ext_val_df.reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    _inspect_tokenizer(tokenizer)

    print(
        f"设备: {device} | bf16={use_bf16} | 4bit={args.load_in_4bit} | "
        f"model={args.model_name} | ext_train={len(fit_df):,} | ext_val={len(ext_val_df):,}"
    )

    model = LLMClassifier(
        num_classes=len(ALL_MODELS),
        model_name_or_path=args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=DEFAULT_LORA_TARGETS,
        torch_dtype=model_dtype,
        load_in_4bit=args.load_in_4bit,
    )
    model.enable_gradient_checkpointing()
    if args.load_in_4bit:
        model.classifier.to(device)
        model.dropouts.to(device)
    else:
        model.to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"LoRA 已注入 {model.lora_replaced_count} 个线性层 | "
        f"可训练参数={trainable_params:,} / {total_params:,} ({trainable_params / total_params:.2%})"
    )

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(args.artifact_dir / "tokenizer")

    fit_texts = fit_df["text"].tolist()
    val_texts = ext_val_df["text"].tolist()
    fit_labels = [MODEL_TO_IDX[m] for m in fit_df["model"]]
    val_labels = [MODEL_TO_IDX[m] for m in ext_val_df["model"]]

    train_ds = TextClassificationDataset(fit_texts, tokenizer, args.max_length, fit_labels, lazy=True)
    val_ds = TextClassificationDataset(val_texts, tokenizer, args.max_length, val_labels, lazy=True)
    collator = DynamicPaddingCollator(tokenizer.pad_token_id)

    batch_sampler = LengthBucketBatchSampler(
        [len(t) for t in fit_texts], batch_size=args.batch_size, seed=args.seed
    )
    train_loader = DataLoader(train_ds, batch_sampler=batch_sampler, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collator)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    optimizer, scheduler = build_lora_optimizer_and_scheduler(
        model, total_steps, args.lr, args.head_lr, args.weight_decay
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    adapter_path = args.artifact_dir / "stage1_adapter.safetensors"
    eval_every = max(len(train_loader) // max(args.eval_per_epoch, 1), 1)
    best_ext_ba = -1.0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        batch_sampler.set_epoch(epoch)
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
                raise ValueError(f"Stage-1 Epoch {epoch} Step {step} 出现非有限 loss: {loss.item()}")

            loss.backward()
            running_loss += float(loss.item()) * args.grad_accum
            window_steps += 1

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % eval_every == 0 or step == len(train_loader):
                ext_ba, _ = evaluate_fold(model, val_loader, device, use_bf16)
                avg_loss = running_loss / max(window_steps, 1)
                running_loss = 0.0
                window_steps = 0
                mark = ""
                if ext_ba > best_ext_ba:
                    best_ext_ba = ext_ba
                    save_file(model.extract_adapter_state_dict(), str(adapter_path))
                    mark = " *BEST*"
                print(
                    f"  Epoch {epoch}/{args.epochs} Step {step}/{len(train_loader)}: "
                    f"TrainLoss={avg_loss:.4f} | ExtValBA={ext_ba:.6f}{mark}"
                )
                model.train()

    if not adapter_path.is_file():
        raise RuntimeError("Stage-1 未保存任何有效 Adapter 权重")

    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    print(
        f"\nStage-1 完成: BestExtValBA={best_ext_ba:.6f} | 峰值显存={peak_mem_mb:.1f} MiB | "
        f"耗时={time.time() - t0:.1f}s | Adapter大小={adapter_path.stat().st_size / (1024**2):.1f} MiB"
    )

    official_zeroshot_ba = None
    if not args.skip_official_zeroshot:
        eval_df = official_df if args.max_official_eval <= 0 else official_df.head(args.max_official_eval)
        model.load_adapter_state_dict(load_file(str(adapter_path), device="cpu"))
        off_labels = [MODEL_TO_IDX[m] for m in eval_df["model"]]
        off_ds = TextClassificationDataset(
            eval_df["text"].tolist(), tokenizer, args.max_length, off_labels, lazy=True
        )
        off_loader = DataLoader(off_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collator)
        official_zeroshot_ba, off_logits = evaluate_fold(model, off_loader, device, use_bf16)
        off_preds = [ALL_MODELS[i] for i in np.argmax(off_logits, axis=1)]
        print(f"\n[Stage-1 官方体检] Zero-Shot BA (n={len(eval_df)}) = {official_zeroshot_ba:.6f}")
        if args.max_official_eval <= 0:
            print(format_evaluation_report(evaluate_predictions(eval_df["model"], off_preds)))

    stage1_meta = {
        "format": "llm_lora_stage1_v1",
        "model_name": args.model_name,
        "model_type": model.config.model_type,
        "classes": list(ALL_MODELS),
        "max_length": args.max_length,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": list(DEFAULT_LORA_TARGETS),
        "load_in_4bit": args.load_in_4bit,
        "max_per_class": args.max_per_class,
        "best_ext_val_ba": round(float(best_ext_ba), 6),
        "official_zeroshot_ba": (
            round(float(official_zeroshot_ba), 6) if official_zeroshot_ba is not None else None
        ),
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
        },
    }
    (args.artifact_dir / "stage1_meta.json").write_text(
        json.dumps(stage1_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
