"""Name That LLM 文本数据体检脚本。"""

import argparse
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"id", "prompt_id", "text", "model"}

PUNCTUATION_RULES = {
    "em_dash(—)": ("\u2014",),
    "curly_quote(’/“)": ("\u2019", "\u201c"),
    "straight_quote('/\")": ("'", '"'),
    "semicolon(;)": (";",),
    "colon(:)": (":",),
}


def load_and_validate_train(data_path: Path) -> pd.DataFrame:
    """读取训练数据并执行严格完整性校验，保留文本原始大小写与标点。"""
    if not data_path.is_file():
        raise FileNotFoundError(f"训练数据文件不存在: {data_path}")

    df = pd.read_csv(
        data_path,
        dtype={"id": str, "prompt_id": str, "text": str, "model": str},
        keep_default_na=False,
    )

    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"训练数据缺少必需列: {sorted(missing_cols)}")

    if df.empty:
        raise ValueError("训练数据为空")

    for col in ("id", "prompt_id", "model"):
        if df[col].eq("").any():
            raise ValueError(f"列 '{col}' 存在空值")

    if df["id"].duplicated().any():
        dup_count = int(df["id"].duplicated().sum())
        raise ValueError(f"列 'id' 存在 {dup_count} 条重复记录")

    return df


def print_eda_report(df: pd.DataFrame) -> None:
    """输出基础统计、文本长度分布与关键标点指纹报告。"""
    print("=" * 72)
    print("Name That LLM 数据体检报告")
    print("=" * 72)
    print(f"总行数: {len(df)}")
    print(f"唯一 prompt_id 数量: {df['prompt_id'].nunique()}")
    print(f"唯一 model 数量: {df['model'].nunique()}")

    prompt_model_counts = df.groupby("prompt_id")["model"].nunique().value_counts().sort_index()
    print("\n[1] 每个 prompt_id 对应的模型数分布:")
    for model_cnt, prompt_cnt in prompt_model_counts.items():
        print(f"  - {model_cnt} 个模型: {prompt_cnt} 个 prompt")

    print("\n[2] 18 个 model 的样本计数:")
    model_counts = df["model"].value_counts().sort_index()
    for model_name, count in model_counts.items():
        print(f"  {model_name:<24} {count}")

    stats = pd.DataFrame({
        "model": df["model"],
        "word_count": df["text"].str.split().str.len(),
        "char_count": df["text"].str.len(),
    })
    length_summary = stats.groupby("model", sort=True).agg(
        word_mean=("word_count", "mean"),
        word_median=("word_count", "median"),
        char_mean=("char_count", "mean"),
        char_median=("char_count", "median"),
    )
    print("\n[3] 文本词数/字符数分布（按 model 分组）:")
    print(length_summary.round(1).to_string())

    punct_df = pd.DataFrame({"model": df["model"]})
    for label, chars in PUNCTUATION_RULES.items():
        mask = df["text"].apply(lambda text, targets=chars: any(ch in text for ch in targets))
        punct_df[label] = mask.astype(float) * 100.0

    punct_summary = punct_df.groupby("model", sort=True).mean()
    print("\n[4] 关键标点指纹统计表（包含该标点的文本占比 %）:")
    print(punct_summary.round(1).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM 数据体检脚本")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/train.csv"),
        help="训练数据路径（默认: data/train.csv）",
    )
    args = parser.parse_args()

    df = load_and_validate_train(args.data)
    print_eda_report(df)


if __name__ == "__main__":
    main()
