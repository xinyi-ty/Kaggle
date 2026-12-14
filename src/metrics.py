"""Name That LLM 官方指标与厂商分组诊断评估模块。"""

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

MODEL_TO_VENDOR: dict[str, str] = {
    "gpt-5.5": "OpenAI",
    "gpt-5.6-terra": "OpenAI",
    "gpt-5.6-luna": "OpenAI",
    "gpt-5.6-sol": "OpenAI",
    "gpt-6-astra": "OpenAI",
    "claude-opus-4-6": "Anthropic",
    "claude-opus-4-8": "Anthropic",
    "claude-opus-5": "Anthropic",
    "claude-sonnet-5": "Anthropic",
    "claude-fable-5": "Anthropic",
    "gemini-3.1-pro-preview": "Google",
    "gemini-3.6-flash": "Google",
    "gemini-3.7-flash": "Google",
    "gemini-3.8-flash": "Google",
    "glm-5.3": "Zhipu",
    "glm-5.3-flash": "Zhipu",
    "qwen3.8-max": "Alibaba",
    "kimi-k3": "Moonshot",
}

ALL_MODELS = tuple(sorted(MODEL_TO_VENDOR))
ALL_VENDORS = ("OpenAI", "Anthropic", "Google", "Zhipu", "Alibaba", "Moonshot")


def _validate_labels(y_true: Iterable[str], y_pred: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
    """校验真实标签与预测标签的长度、非空性及模型名合法性。"""
    true_arr = np.asarray(list(y_true), dtype=object)
    pred_arr = np.asarray(list(y_pred), dtype=object)

    if true_arr.size == 0:
        raise ValueError("评估样本为空")
    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"y_true 与 y_pred 形状不一致: {true_arr.shape} vs {pred_arr.shape}")

    unknown_true = set(true_arr) - MODEL_TO_VENDOR.keys()
    if unknown_true:
        raise ValueError(f"y_true 存在未知模型标签: {sorted(unknown_true)}")

    unknown_pred = set(pred_arr) - MODEL_TO_VENDOR.keys()
    if unknown_pred:
        raise ValueError(f"y_pred 存在未知模型标签: {sorted(unknown_pred)}")

    return true_arr, pred_arr


def compute_balanced_accuracy(y_true: Iterable[str], y_pred: Iterable[str]) -> float:
    """计算官方 Balanced Accuracy（18 类平均召回率）。"""
    true_arr, pred_arr = _validate_labels(y_true, y_pred)
    return float(balanced_accuracy_score(true_arr, pred_arr))


def evaluate_predictions(y_true: Iterable[str], y_pred: Iterable[str]) -> dict:
    """计算总体 Balanced Accuracy、18 模型各自 Recall 及 6 大厂商分组指标。"""
    true_arr, pred_arr = _validate_labels(y_true, y_pred)

    missing_models = set(ALL_MODELS) - set(true_arr)
    if missing_models:
        raise ValueError(f"y_true 未覆盖全部 18 个模型，缺少: {sorted(missing_models)}")

    per_model_recall: dict[str, float] = {}
    for model_name in ALL_MODELS:
        mask = true_arr == model_name
        per_model_recall[model_name] = float(np.mean(pred_arr[mask] == model_name))

    overall_ba = float(balanced_accuracy_score(true_arr, pred_arr))

    true_vendors = np.asarray([MODEL_TO_VENDOR[m] for m in true_arr], dtype=object)
    pred_vendors = np.asarray([MODEL_TO_VENDOR[m] for m in pred_arr], dtype=object)

    vendor_accuracy = float(np.mean(true_vendors == pred_vendors))

    error_mask = true_arr != pred_arr
    total_errors = int(np.sum(error_mask))
    intra_vendor_mask = error_mask & (true_vendors == pred_vendors)
    intra_vendor_errors = int(np.sum(intra_vendor_mask))
    intra_vendor_error_rate = float(intra_vendor_errors / total_errors) if total_errors > 0 else 0.0

    per_vendor_stats: dict[str, dict[str, float | int]] = {}
    for vendor in ALL_VENDORS:
        v_mask = true_vendors == vendor
        v_samples = int(np.sum(v_mask))
        v_recall = float(np.mean(pred_vendors[v_mask] == vendor)) if v_samples > 0 else 0.0
        v_total_err = int(np.sum(v_mask & error_mask))
        v_intra_err = int(np.sum(v_mask & intra_vendor_mask))
        per_vendor_stats[vendor] = {
            "samples": v_samples,
            "vendor_recall": v_recall,
            "total_errors": v_total_err,
            "intra_vendor_errors": v_intra_err,
            "cross_vendor_errors": v_total_err - v_intra_err,
        }

    return {
        "balanced_accuracy": overall_ba,
        "per_model_recall": per_model_recall,
        "vendor_accuracy": vendor_accuracy,
        "total_errors": total_errors,
        "intra_vendor_errors": intra_vendor_errors,
        "intra_vendor_error_rate": intra_vendor_error_rate,
        "per_vendor_stats": per_vendor_stats,
    }


def format_evaluation_report(result: dict) -> str:
    """将评估结果格式化为可读文本报告。"""
    lines = [
        "=" * 72,
        f"总体 Balanced Accuracy: {result['balanced_accuracy']:.6f}",
        f"6 大厂商跨厂准确率:     {result['vendor_accuracy']:.6f}",
        (
            f"厂内错误占比:           {result['intra_vendor_error_rate']:.4%} "
            f"({result['intra_vendor_errors']}/{result['total_errors']})"
        ),
        "\n[18 个模型各自 Recall]",
    ]
    for model_name, recall in sorted(result["per_model_recall"].items(), key=lambda x: x[1]):
        vendor = MODEL_TO_VENDOR[model_name]
        lines.append(f"  {model_name:<24} ({vendor:<9}) Recall = {recall:.4f}")

    lines.append("\n[6 大厂商分组诊断]")
    for vendor, stats in result["per_vendor_stats"].items():
        lines.append(
            f"  {vendor:<10} 样本={stats['samples']:<4} "
            f"跨厂Recall={stats['vendor_recall']:.4f} "
            f"总错={stats['total_errors']:<4} "
            f"厂内错={stats['intra_vendor_errors']:<4} "
            f"跨厂错={stats['cross_vendor_errors']}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="评估模型预测结果 CSV")
    parser.add_argument("--pred-file", type=Path, required=True, help="包含真实标签与预测标签的 CSV 文件")
    parser.add_argument("--true-col", type=str, default="model", help="真实标签列名（默认: model）")
    parser.add_argument("--pred-col", type=str, default="pred_model", help="预测标签列名（默认: pred_model）")
    args = parser.parse_args()

    if not args.pred_file.is_file():
        raise FileNotFoundError(f"预测结果文件不存在: {args.pred_file}")

    df = pd.read_csv(args.pred_file, dtype=str, keep_default_na=False)
    for col in (args.true_col, args.pred_col):
        if col not in df.columns:
            raise ValueError(f"预测文件缺少列 '{col}'")

    result = evaluate_predictions(df[args.true_col], df[args.pred_col])
    print(format_evaluation_report(result))


if __name__ == "__main__":
    main()
