"""按 prompt_id 切分 5 折 GroupKFold 并落盘为 data/train_folds.csv。"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold

N_SPLITS = 5
RANDOM_SEED = 42
REQUIRED_COLUMNS = {"id", "prompt_id", "text", "model"}


def make_folds(input_path: Path, output_path: Path) -> pd.DataFrame:
    """读取训练数据并按 prompt_id 生成固定 5 折 GroupKFold 切分。"""
    if not input_path.is_file():
        raise FileNotFoundError(f"训练数据文件不存在: {input_path}")

    df = pd.read_csv(
        input_path,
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
        raise ValueError("列 'id' 存在重复记录")

    splitter = GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    folds = pd.Series(-1, index=df.index, dtype="int64")
    for fold, (_, val_idx) in enumerate(splitter.split(df, df["model"], groups=df["prompt_id"])):
        folds.iloc[val_idx] = fold

    if (folds < 0).any() or set(folds.unique()) != set(range(N_SPLITS)):
        raise ValueError("折号分配异常，未覆盖全部 0-4 折")

    df = df.copy()
    df["fold"] = folds

    max_folds_per_prompt = int(df.groupby("prompt_id")["fold"].nunique().max())
    if max_folds_per_prompt != 1:
        raise ValueError(f"检测到 prompt_id 跨折泄露: max_folds_per_prompt={max_folds_per_prompt}")

    if len(df) != len(folds):
        raise ValueError("切分后行数与原始数据不一致")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="生成固定 5 折 GroupKFold 切分文件")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/train.csv"),
        help="输入训练数据路径（默认: data/train.csv）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/train_folds.csv"),
        help="输出切分文件路径（默认: data/train_folds.csv）",
    )
    args = parser.parse_args()

    df = make_folds(args.input, args.output)
    print(f"已生成 {args.output}，共 {len(df)} 行，{N_SPLITS} 折（random_state={RANDOM_SEED}）")
    for fold in range(N_SPLITS):
        fold_df = df[df["fold"] == fold]
        cls_counts = fold_df["model"].value_counts()
        print(
            f"  Fold {fold}: 样本 {len(fold_df)} 条, "
            f"prompt {fold_df['prompt_id'].nunique()} 个, "
            f"单类样本数 [{cls_counts.min()}, {cls_counts.max()}]"
        )


if __name__ == "__main__":
    main()
