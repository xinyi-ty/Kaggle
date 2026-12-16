"""Name That LLM Step 5 RTX 4060 适配的 Encoder-only 5 折微调脚本。"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

# 必须在导入 transformers 前锁死缓存目录到工作区，严禁写入 C 盘默认位置
PROJECT_ROOT = Path(__file__).resolve().parents[1]
HF_CACHE_DIR = PROJECT_ROOT / ".cache" / "hf"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoTokenizer

from dataset import DynamicPaddingCollator, TextClassificationDataset
from metrics import (
    ALL_MODELS,
    compute_balanced_accuracy,
    evaluate_predictions,
    format_evaluation_report,
)
from model_encoder import EncoderClassifier

N_FOLDS = 5
MODEL_TO_IDX = {name: i for i, name in enumerate(ALL_MODELS)}


def set_seed(seed: int = 42) -> None:
    """固定随机种子以确保实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_folds(folds_path: Path) -> pd.DataFrame:
    """读取并严格校验固定 5 折切分文件。"""
    if not folds_path.is_file():
        raise FileNotFoundError(f"切分文件不存在: {folds_path}")
    df = pd.read_csv(
        folds_path,
        dtype={"id": str, "prompt_id": str, "text": str, "model": str},
        keep_default_na=False,
    )
    required = {"id", "prompt_id", "text", "model", "fold"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"切分文件缺少列: {sorted(missing)}")
    if set(df["fold"].unique()) != set(range(N_FOLDS)):
        raise ValueError("fold 列取值异常")
    if int(df.groupby("prompt_id")["fold"].nunique().max()) != 1:
        raise ValueError("检测到 prompt_id 跨折泄露")
    unknown = set(df["model"]) - set(ALL_MODELS)
    if unknown:
        raise ValueError(f"存在未知模型标签: {sorted(unknown)}")
    return df


def _inspect_tokenizer(tokenizer) -> None:
    """验货：检查 Tokenizer 对大小写、换行与关键标点的保留情况。"""
    sample = "AI uses em-dash—and curly ’quote’ vs 'straight'\nNext line."
    tokens = tokenizer.tokenize(sample)
    print(f"\n[验货 1] HF_HOME = {os.environ['HF_HOME']}")
    print(f"[验货 2] Tokenizer 原貌抽样: {tokens}\n")


def _build_optimizer_and_scheduler(
    model: EncoderClassifier,
    total_steps: int,
    lr: float,
    head_lr: float,
    weight_decay: float,
):
    """构建差异化学习率 AdamW 与 10% Warmup + Cosine 衰减调度器。"""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    backbone_decay, backbone_nodecay, head_params = [], [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("classifier."):
            head_params.append(param)
        elif any(nd in name for nd in no_decay):
            backbone_nodecay.append(param)
        else:
            backbone_decay.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_decay, "lr": lr, "weight_decay": weight_decay},
            {"params": backbone_nodecay, "lr": lr, "weight_decay": 0.0},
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


@torch.inference_mode()
def evaluate_fold(
    model: EncoderClassifier,
    val_loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
) -> tuple[float, np.ndarray]:
    """在验证折上计算 Balanced Accuracy 与 18 维原始 logits。"""
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids, attention_mask)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(batch["labels"].numpy())

    logits_arr = np.concatenate(all_logits, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)

    y_true = [ALL_MODELS[i] for i in labels_arr]
    y_pred = [ALL_MODELS[i] for i in np.argmax(logits_arr, axis=1)]
    ba = compute_balanced_accuracy(y_true, y_pred)
    return ba, logits_arr


def train_single_fold(
    fold: int,
    df: pd.DataFrame,
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
    use_bf16: bool,
) -> pd.DataFrame:
    """训练单个折并仅保存最佳 fp16 推理权重 (save_total_limit=1)。"""
    val_mask = (df["fold"] == fold).to_numpy()
    fit_df = df.loc[~val_mask].reset_index(drop=True)
    val_df = df.loc[val_mask].reset_index(drop=True)

    if set(fit_df["prompt_id"]) & set(val_df["prompt_id"]):
        raise ValueError(f"Fold {fold} 存在 prompt_id 泄露")

    fit_labels = [MODEL_TO_IDX[m] for m in fit_df["model"]]
    val_labels = [MODEL_TO_IDX[m] for m in val_df["model"]]

    train_ds = TextClassificationDataset(fit_df["text"].tolist(), tokenizer, args.max_length, fit_labels)
    val_ds = TextClassificationDataset(val_df["text"].tolist(), tokenizer, args.max_length, val_labels)
    collator = DynamicPaddingCollator(tokenizer.pad_token_id)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collator)

    model = EncoderClassifier(num_classes=len(ALL_MODELS), model_name_or_path=args.model_name)
    model.enable_gradient_checkpointing()
    model.to(device)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    optimizer, scheduler = _build_optimizer_and_scheduler(
        model, total_steps, args.lr, args.head_lr, args.weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_ba = -1.0
    best_logits = None
    weight_path = args.artifact_dir / f"fold_{fold}.safetensors"
    t0 = time.time()

    print(f"\n--- Fold {fold} 开始训练 (train={len(fit_df)}, val={len(val_df)}) ---")
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels) / args.grad_accum

            if not torch.isfinite(loss):
                raise ValueError(f"Fold {fold} Epoch {epoch} 出现非有限 loss: {loss.item()}")

            loss.backward()
            running_loss += float(loss.item()) * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = running_loss / len(train_loader)
        val_ba, val_logits = evaluate_fold(model, val_loader, device, use_bf16)
        mark = ""
        if val_ba > best_ba:
            best_ba = val_ba
            best_logits = val_logits
            # 仅保存 fp16 推理权重 (save_total_limit=1)，绝不存优化器状态
            fp16_state = {k: v.detach().to("cpu", dtype=torch.float16) for k, v in model.state_dict().items()}
            save_file(fp16_state, str(weight_path))
            mark = " *BEST*"
        print(f"  Epoch {epoch}/{args.epochs}: TrainLoss={avg_loss:.4f} | ValBA={val_ba:.6f}{mark}")

    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    elapsed = time.time() - t0
    print(
        f"Fold {fold} 完成: BestValBA={best_ba:.6f} | 峰值显存={peak_mem_mb:.1f} MiB | "
        f"耗时={elapsed:.1f}s | 权重大小={weight_path.stat().st_size / (1024**2):.1f} MiB"
    )

    if best_logits is None:
        raise RuntimeError(f"Fold {fold} 未保存任何权重")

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

    fold_oof_path = args.artifact_dir / f"oof_fold_{fold}.csv"
    fold_oof.to_csv(fold_oof_path, index=False)

    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return fold_oof


def _merge_oof_if_complete(df: pd.DataFrame, args: argparse.Namespace) -> None:
    """当全部 5 折 OOF 分片就绪时自动汇总完整 OOF 并打印诊断报告。"""
    shard_paths = [args.artifact_dir / f"oof_fold_{f}.csv" for f in range(N_FOLDS)]
    if not all(p.is_file() for p in shard_paths):
        missing = [f for f, p in enumerate(shard_paths) if not p.is_file()]
        print(f"\n当前已完成部分折，尚缺 Fold {missing}，待全部 5 折完成后将自动汇总完整 OOF。")
        return

    oof_df = pd.concat([pd.read_csv(p, dtype={"id": str, "prompt_id": str}) for p in shard_paths], ignore_index=True)
    oof_df = df[["id"]].merge(oof_df, on="id", how="left")
    if len(oof_df) != len(df) or oof_df["pred_model"].isna().any():
        raise ValueError("合并后的 OOF 行数或 id 不完整")

    args.oof_path.parent.mkdir(parents=True, exist_ok=True)
    oof_df.to_csv(args.oof_path, index=False)

    report = evaluate_predictions(oof_df["model"], oof_df["pred_model"])
    print("\n" + format_evaluation_report(report))
    print(f"\n已汇总完整 5 折 OOF 至 {args.oof_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM Step 5 Encoder 微调")
    parser.add_argument("--folds-path", type=Path, default=Path("data/train_folds.csv"))
    parser.add_argument("--model-name", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts/encoder_deberta_v3_base"))
    parser.add_argument("--oof-path", type=Path, default=Path("outputs/oof_encoder_deberta_v3_base.csv"))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"设备: {device} | bf16={use_bf16} | model={args.model_name}")

    df = load_folds(args.folds_path)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    _inspect_tokenizer(tokenizer)

    # 保存离线推理所需的配置与 Tokenizer（不含权重）
    config = AutoConfig.from_pretrained(args.model_name)
    config.save_pretrained(args.artifact_dir / "backbone_config")
    tokenizer.save_pretrained(args.artifact_dir / "tokenizer")

    metadata = {
        "format": "encoder_safetensors_v1",
        "model_name": args.model_name,
        "model_type": config.model_type,
        "classes": list(ALL_MODELS),
        "n_folds": N_FOLDS,
        "max_length": args.max_length,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
        },
    }
    (args.artifact_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for fold in args.folds:
        train_single_fold(fold, df, tokenizer, args, device, use_bf16)

    _merge_oof_if_complete(df, args)


if __name__ == "__main__":
    main()
