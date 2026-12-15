"""Name That LLM Step 4 误差分析与同 Prompt 原文对照工具。"""

import argparse
from pathlib import Path

import pandas as pd

from metrics import MODEL_TO_VENDOR


def run_error_analysis(
    oof_path: Path,
    folds_path: Path,
    pair: tuple[str, str] | None = None,
    sample_n: int = 3,
) -> None:
    """分析 OOF 混淆对、预测偏置、置信度分布及可选同 prompt 原文对比。"""
    if not oof_path.is_file():
        raise FileNotFoundError(f"OOF 文件不存在: {oof_path}")

    df = pd.read_csv(oof_path, dtype={"id": str, "prompt_id": str, "model": str, "pred_model": str})
    for col in ("id", "prompt_id", "model", "pred_model"):
        if col not in df.columns:
            raise ValueError(f"OOF 文件缺少列 '{col}'")

    ok_mask = df["model"] == df["pred_model"]
    wrong = df.loc[~ok_mask].copy()

    print("=" * 72)
    print(f"OOF 误差分析: {oof_path} (总样本={len(df)}, 错误={len(wrong)})")
    print("=" * 72)

    print("\n[1] Top 15 混淆模型对:")
    pair_counts = wrong.groupby(["model", "pred_model"]).size().sort_values(ascending=False).head(15)
    for (true_m, pred_m), cnt in pair_counts.items():
        same_vendor = "厂内" if MODEL_TO_VENDOR[true_m] == MODEL_TO_VENDOR[pred_m] else "跨厂"
        print(f"  {true_m:<24} -> {pred_m:<24} [{same_vendor}] {cnt}")

    print("\n[2] 18 类预测次数偏置 (真实次数 vs 预测次数):")
    true_cnts = df["model"].value_counts()
    pred_cnts = df["pred_model"].value_counts()
    for m in sorted(MODEL_TO_VENDOR):
        t_c = int(true_cnts.get(m, 0))
        p_c = int(pred_cnts.get(m, 0))
        print(f"  {m:<24} 真实={t_c:<4} 预测={p_c:<4} 差值={p_c - t_c:+d}")

    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    if prob_cols:
        max_scores = df[prob_cols].max(axis=1)
        print(
            f"\n[3] 最高分/置信度均值: "
            f"正确={max_scores[ok_mask].mean():.4f} | 错误={max_scores[~ok_mask].mean():.4f}"
        )

    if pair is not None:
        m_true, m_pred = pair
        if not folds_path.is_file():
            raise FileNotFoundError(f"切分文件不存在: {folds_path}")
        raw_df = pd.read_csv(
            folds_path,
            usecols=["id", "prompt_id", "model", "text"],
            dtype=str,
            keep_default_na=False,
        )
        sub_err = wrong[(wrong["model"] == m_true) & (wrong["pred_model"] == m_pred)]
        print(f"\n[4] 同 prompt 原文对比 ({m_true} 被误判为 {m_pred}, 共 {len(sub_err)} 条):")
        for _, row in sub_err.head(sample_n).iterrows():
            pid = row["prompt_id"]
            true_text = raw_df.loc[(raw_df["prompt_id"] == pid) & (raw_df["model"] == m_true), "text"].iloc[0]
            pred_text = raw_df.loc[(raw_df["prompt_id"] == pid) & (raw_df["model"] == m_pred), "text"].iloc[0]
            print("-" * 72)
            print(f"prompt_id={pid}")
            print(f"[{m_true} (真实, len={len(true_text)})]: {true_text[:260].replace(chr(10), ' / ')}")
            print(f"[{m_pred} (误判目标, len={len(pred_text)})]: {pred_text[:260].replace(chr(10), ' / ')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM OOF 误差分析")
    parser.add_argument("--oof-path", type=Path, default=Path("outputs/oof_tfidf_v1.csv"))
    parser.add_argument("--folds-path", type=Path, default=Path("data/train_folds.csv"))
    parser.add_argument("--pair", nargs=2, metavar=("TRUE_MODEL", "PRED_MODEL"), default=None)
    parser.add_argument("--sample-n", type=int, default=3)
    args = parser.parse_args()

    pair = (args.pair[0], args.pair[1]) if args.pair else None
    run_error_analysis(args.oof_path, args.folds_path, pair=pair, sample_n=args.sample_n)


if __name__ == "__main__":
    main()
