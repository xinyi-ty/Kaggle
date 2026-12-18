"""Name That LLM Step 8 Stage-1：外部防泄露语料预微调脚本（仅保存最优 fp16 推理权重）。"""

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
from transformers import AutoConfig, AutoTokenizer

from dataset import DynamicPaddingCollator, LengthBucketBatchSampler, TextClassificationDataset
from metrics import ALL_MODELS, evaluate_predictions, format_evaluation_report
from model_encoder import EncoderClassifier, resolve_attn_impl
from prepare_external import load_filtered_external_pool
from train_encoder import (
    MODEL_TO_IDX,
    _build_optimizer_and_scheduler,
    _inspect_tokenizer,
    evaluate_fold,
    load_folds,
    set_seed,
)


def _resolve_use_fast(use_fast_arg: str, model_name: str) -> bool:
    """解析 Tokenizer 是否启用 Fast 实现（DeBERTa 默认 False，ModernBERT 等必须 True）。"""
    val = use_fast_arg.strip().lower()
    if val == "auto":
        return "deberta" not in model_name.lower()
    if val in ("true", "1", "yes"):
        return True
    if val in ("false", "0", "no"):
        return False
    raise ValueError(f"不支持的 --use-fast 取值: {use_fast_arg}")


def _save_fp16_weights(model: EncoderClassifier, weight_path: Path) -> None:
    """仅保存 fp16 推理权重 (save_total_limit=1)，绝不存优化器状态。"""
    fp16_state = {
        k: v.detach().to("cpu", dtype=torch.float16)
        for k, v in model.state_dict().items()
    }
    save_file(fp16_state, str(weight_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM Step 8 Stage-1 外部语料预微调")
    parser.add_argument("--pool-path", type=Path, default=Path("data/ntl_open_pool.parquet"))
    parser.add_argument("--folds-path", type=Path, default=Path("data/train_folds.csv"))
    parser.add_argument("--model-name", type=str, default="answerdotai/ModernBERT-large")
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/stage1_modernbert_large"))
    parser.add_argument("--max-per-class", type=int, default=5000)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--eval-per-epoch", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--newline-token", type=str, default=None)
    parser.add_argument("--use-fast", type=str, default="auto")
    parser.add_argument("--attn-impl", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-official-zeroshot", action="store_true")
    parser.add_argument("--max-official-eval", type=int, default=0)
    args = parser.parse_args()

    if not (0.0 < args.val_ratio < 0.5):
        raise ValueError(f"--val-ratio 必须在 (0, 0.5) 之间: {args.val_ratio}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fast = _resolve_use_fast(args.use_fast, args.model_name)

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

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=use_fast)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.newline_token is not None:
        tokenizer.add_special_tokens({"additional_special_tokens": [args.newline_token]})

    _inspect_tokenizer(tokenizer)
    if args.newline_token is not None:
        sample = "Line1\nLine2\n\nEnd"
        print(f"[验货 2b] 显式换行映射抽样 ({args.newline_token}): {tokenizer.tokenize(sample.replace(chr(10), args.newline_token))}")

    probe_cfg = AutoConfig.from_pretrained(args.model_name)
    attn_impl = resolve_attn_impl(probe_cfg.model_type, args.attn_impl)
    print(
        f"设备: {device} | bf16={use_bf16} | model={args.model_name} | "
        f"use_fast={use_fast} | attn_impl={attn_impl} | "
        f"ext_train={len(fit_df):,} | ext_val={len(ext_val_df):,}"
    )

    model = EncoderClassifier(
        num_classes=len(ALL_MODELS),
        model_name_or_path=args.model_name,
        attn_implementation=attn_impl,
        vocab_size=len(tokenizer),
    )
    model.enable_gradient_checkpointing()
    model.to(device)

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(args.artifact_dir / "backbone_config")
    tokenizer.save_pretrained(args.artifact_dir / "tokenizer")

    fit_labels = [MODEL_TO_IDX[m] for m in fit_df["model"]]
    val_labels = [MODEL_TO_IDX[m] for m in ext_val_df["model"]]

    fit_texts = fit_df["text"].tolist()
    val_texts = ext_val_df["text"].tolist()
    train_ds = TextClassificationDataset(
        fit_texts, tokenizer, args.max_length, fit_labels, newline_token=args.newline_token, lazy=True
    )
    val_ds = TextClassificationDataset(
        val_texts, tokenizer, args.max_length, val_labels, newline_token=args.newline_token, lazy=True
    )
    collator = DynamicPaddingCollator(tokenizer.pad_token_id)

    batch_sampler = LengthBucketBatchSampler(
        [len(t) for t in fit_texts], batch_size=args.batch_size, seed=args.seed
    )
    train_loader = DataLoader(train_ds, batch_sampler=batch_sampler, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collator)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    optimizer, scheduler = _build_optimizer_and_scheduler(
        model, total_steps, args.lr, args.head_lr, args.weight_decay
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    weight_path = args.artifact_dir / "stage1_best.safetensors"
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
                    _save_fp16_weights(model, weight_path)
                    mark = " *BEST*"
                print(
                    f"  Epoch {epoch}/{args.epochs} Step {step}/{len(train_loader)}: "
                    f"TrainLoss={avg_loss:.4f} | ExtValBA={ext_ba:.6f}{mark}"
                )
                model.train()

    if not weight_path.is_file():
        raise RuntimeError("Stage-1 未保存任何有效权重")

    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    print(
        f"\nStage-1 训练完成: BestExtValBA={best_ext_ba:.6f} | 峰值显存={peak_mem_mb:.1f} MiB | "
        f"耗时={time.time() - t0:.1f}s | 权重大小={weight_path.stat().st_size / (1024**2):.1f} MiB"
    )

    official_zeroshot_ba = None
    if not args.skip_official_zeroshot:
        eval_df = official_df if args.max_official_eval <= 0 else official_df.head(args.max_official_eval)
        state = load_file(str(weight_path), device="cpu")
        model.load_state_dict(state, strict=True)
        off_labels = [MODEL_TO_IDX[m] for m in eval_df["model"]]
        off_ds = TextClassificationDataset(
            eval_df["text"].tolist(), tokenizer, args.max_length, off_labels,
            newline_token=args.newline_token, lazy=True,
        )
        off_loader = DataLoader(off_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collator)
        official_zeroshot_ba, off_logits = evaluate_fold(model, off_loader, device, use_bf16)
        off_preds = [ALL_MODELS[i] for i in np.argmax(off_logits, axis=1)]
        print(f"\n[Stage-1 官方体检] Zero-Shot BA (n={len(eval_df)}) = {official_zeroshot_ba:.6f}")
        if args.max_official_eval <= 0:
            print(format_evaluation_report(evaluate_predictions(eval_df["model"], off_preds)))

    stage1_meta = {
        "format": "encoder_stage1_v1",
        "model_name": args.model_name,
        "model_type": model.config.model_type,
        "classes": list(ALL_MODELS),
        "max_length": args.max_length,
        "use_fast": use_fast,
        "newline_token": args.newline_token,
        "attn_impl": attn_impl,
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
