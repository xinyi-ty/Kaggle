"""Name That LLM Step 10：无监督 Prompt 盲聚类与 Sinkhorn 后处理严格验真脚本。"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from metrics import (
    ALL_MODELS,
    compute_balanced_accuracy,
    evaluate_predictions,
    format_evaluation_report,
)
from postprocess_cluster import (
    apply_damped_sinkhorn,
    apply_hungarian_hard,
    cluster_texts_sparse_knn,
)

N_FOLDS = 5
SIM_THRESHOLDS = (0.10, 0.13, 0.16, 0.19, 0.22, 0.25, 0.28, 0.32)
TEMPS = (0.5, 0.8, 1.0, 1.5)
ALPHAS = (0.3, 0.5, 0.7, 0.9, 1.0)
UPGRADE_MIN_WINS = 4
UPGRADE_MIN_DELTA = 0.003


def _score_probs(y_true: np.ndarray, folds: np.ndarray, probs: np.ndarray) -> tuple[float, list[float]]:
    """计算总体及逐折 Balanced Accuracy。"""
    preds = np.asarray([ALL_MODELS[i] for i in np.argmax(probs, axis=1)], dtype=object)
    overall = compute_balanced_accuracy(y_true, preds)
    per_fold = [
        compute_balanced_accuracy(y_true[folds == f], preds[folds == f])
        for f in range(N_FOLDS)
    ]
    return overall, per_fold


def _cluster_purity_and_coverage(
    cluster_ids: np.ndarray,
    true_prompts: np.ndarray,
    min_size: int = 10,
    max_size: int = 24,
) -> tuple[float, float, int, float]:
    """计算 ARI、护栏内簇加权纯度、生效簇数与样本覆盖率。"""
    ari = float(adjusted_rand_score(true_prompts, cluster_ids))
    unique_ids, counts = np.unique(cluster_ids, return_counts=True)
    applied_total = 0
    pure_hits = 0
    n_applied = 0
    for cid, cnt in zip(unique_ids, counts):
        if min_size <= cnt <= max_size:
            idxs = np.flatnonzero(cluster_ids == cid)
            top_freq = Counter(true_prompts[idxs]).most_common(1)[0][1]
            pure_hits += top_freq
            applied_total += int(cnt)
            n_applied += 1
    purity = pure_hits / applied_total if applied_total > 0 else 0.0
    coverage = applied_total / max(len(cluster_ids), 1)
    return ari, purity, n_applied, coverage


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM Step 10 后处理严格盲测与压力测试")
    parser.add_argument("--folds-path", type=Path, default=Path("data/train_folds.csv"))
    parser.add_argument("--oof-path", type=Path, default=Path("outputs/oof_final_blend.csv"))
    parser.add_argument("--out-config", type=Path, default=Path("artifacts/postprocess_config.json"))
    parser.add_argument("--out-oof", type=Path, default=Path("outputs/oof_final_postprocessed.csv"))
    parser.add_argument("--min-size", type=int, default=10)
    parser.add_argument("--max-size", type=int, default=24)
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--n-iters", type=int, default=20)
    args = parser.parse_args()

    for p in (args.folds_path, args.oof_path):
        if not p.is_file():
            raise FileNotFoundError(f"必需文件不存在: {p}")

    folds_df = pd.read_csv(
        args.folds_path,
        dtype={"id": str, "prompt_id": str, "text": str, "model": str},
        keep_default_na=False,
    )
    oof_df = pd.read_csv(
        args.oof_path,
        dtype={"id": str, "prompt_id": str, "model": str},
        keep_default_na=False,
    )
    if len(folds_df) != len(oof_df):
        raise ValueError(f"行数不一致: folds={len(folds_df)} vs oof={len(oof_df)}")

    merged = folds_df[["id", "prompt_id", "fold", "model", "text"]].merge(
        oof_df, on="id", how="left", suffixes=("", "_oof")
    )
    if (
        merged["model_oof"].isna().any()
        or not (merged["model"] == merged["model_oof"]).all()
        or not (merged["prompt_id"] == merged["prompt_id_oof"]).all()
        or not (merged["fold"] == merged["fold_oof"]).all()
    ):
        raise ValueError("train_folds.csv 与 oof_final_blend.csv 的 id/model/prompt_id/fold 对齐校验失败")

    prob_cols = [f"prob_{m}" for m in ALL_MODELS]
    if not all(c in merged.columns for c in prob_cols):
        raise ValueError("OOF 文件缺少完整的 18 个 prob_ 列")

    probs = merged[prob_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(probs).all():
        raise ValueError("OOF 概率矩阵存在 NaN 或 Inf")

    texts = merged["text"].tolist()
    y_true = merged["model"].to_numpy(dtype=object)
    folds = merged["fold"].to_numpy(dtype=np.int64)
    true_prompts = merged["prompt_id"].to_numpy(dtype=object)

    base_overall, base_folds = _score_probs(y_true, folds, probs)
    print("=" * 96)
    print(
        f"基线逐条预测: OOF={base_overall:.6f} | "
        + " ".join(f"f{i}={s:.4f}" for i, s in enumerate(base_folds))
    )

    # 1. Oracle 理论上界（仅供诊断参考，绝非真实 CV）
    _, oracle_ids = np.unique(true_prompts, return_inverse=True)
    ora_sk_soft, _ = apply_damped_sinkhorn(probs, oracle_ids, temp=1.0, alpha=0.5, min_size=10, max_size=24)
    ora_sk_full, _ = apply_damped_sinkhorn(probs, oracle_ids, temp=1.0, alpha=1.0, min_size=10, max_size=24)
    ora_hung = apply_hungarian_hard(probs, oracle_ids, min_size=10, max_size=18)
    print("-" * 96)
    print("[检查 1] Oracle 真实 prompt_id 理论上界（仅供参考，非真实 CV）:")
    print(f"  Oracle Damped-Sinkhorn(a=0.5): OOF={_score_probs(y_true, folds, ora_sk_soft)[0]:.6f}")
    print(f"  Oracle Full-Sinkhorn  (a=1.0): OOF={_score_probs(y_true, folds, ora_sk_full)[0]:.6f}")
    print(f"  Oracle Hard-Hungarian        : OOF={_score_probs(y_true, folds, ora_hung)[0]:.6f}")

    # 2. 盲聚类纯度体检（单折 ~540 条 vs 全集 2,699 条）
    print("-" * 96)
    print("[检查 2] 无监督盲聚类纯度体检（完全隐藏 prompt_id）:")
    fold_clusters: dict[float, list[np.ndarray]] = {}
    for th in SIM_THRESHOLDS:
        per_fold_cids = []
        fold_aris, fold_purs, fold_covs = [], [], []
        for f in range(N_FOLDS):
            mask = folds == f
            f_texts = [texts[i] for i in np.flatnonzero(mask)]
            cids = cluster_texts_sparse_knn(
                f_texts, sim_threshold=th, k=args.k, min_size=args.min_size
            )
            per_fold_cids.append(cids)
            ari, pur, _, cov = _cluster_purity_and_coverage(
                cids, true_prompts[mask], min_size=args.min_size, max_size=args.max_size
            )
            fold_aris.append(ari)
            fold_purs.append(pur)
            fold_covs.append(cov)
        fold_clusters[th] = per_fold_cids

        full_cids = cluster_texts_sparse_knn(
            texts, sim_threshold=th, k=args.k, min_size=args.min_size
        )
        f_ari, f_pur, f_n, f_cov = _cluster_purity_and_coverage(
            full_cids, true_prompts, min_size=args.min_size, max_size=args.max_size
        )
        print(
            f"  th={th:.2f} | 单折均值(ARI={np.mean(fold_aris):.4f}, Purity={np.mean(fold_purs):.4f}, Cov={np.mean(fold_covs):.1%}) "
            f"| 全集(ARI={f_ari:.4f}, Purity={f_pur:.4f}, Clust={f_n}, Cov={f_cov:.1%})"
        )

    # 3. 严格折内 5 折盲测
    print("-" * 96)
    print("[检查 3] 严格 5 折折内寻优盲测（4 折选超参 -> 第 5 折盲测）:")
    fold_indices = [np.flatnonzero(folds == f) for f in range(N_FOLDS)]
    # 预计算所有候选组合在每一折上的调整后概率与得分，避免重复做 Sinkhorn
    cache_scores: dict[tuple[float, float, float, int], float] = {}
    cache_probs: dict[tuple[float, float, float, int], np.ndarray] = {}
    for th in SIM_THRESHOLDS:
        for temp in TEMPS:
            for alpha in ALPHAS:
                for f in range(N_FOLDS):
                    idxs = fold_indices[f]
                    adj_p, _ = apply_damped_sinkhorn(
                        probs[idxs],
                        fold_clusters[th][f],
                        temp=temp,
                        alpha=alpha,
                        n_iters=args.n_iters,
                        min_size=args.min_size,
                        max_size=args.max_size,
                    )
                    preds = [ALL_MODELS[i] for i in np.argmax(adj_p, axis=1)]
                    cache_scores[(th, temp, alpha, f)] = compute_balanced_accuracy(y_true[idxs], preds)
                    cache_probs[(th, temp, alpha, f)] = adj_p

    cv_probs = np.empty_like(probs)
    hung_blind_probs = np.empty_like(probs)
    chosen_params: list[tuple[float, float, float]] = []

    for val_f in range(N_FOLDS):
        best_tr = -1.0
        best_cfg = (0.22, 1.0, 0.5)
        for th in SIM_THRESHOLDS:
            for temp in TEMPS:
                for alpha in ALPHAS:
                    tr_mean = float(np.mean([
                        cache_scores[(th, temp, alpha, tr_f)]
                        for tr_f in range(N_FOLDS) if tr_f != val_f
                    ]))
                    if tr_mean > best_tr:
                        best_tr = tr_mean
                        best_cfg = (th, temp, alpha)
        chosen_params.append(best_cfg)
        th, temp, alpha = best_cfg
        idxs = fold_indices[val_f]
        cv_probs[idxs] = cache_probs[(th, temp, alpha, val_f)]
        hung_blind_probs[idxs] = apply_hungarian_hard(
            probs[idxs], fold_clusters[th][val_f], min_size=args.min_size, max_size=18
        )

    cv_overall, cv_folds = _score_probs(y_true, folds, cv_probs)
    wins = sum(a > b for a, b in zip(cv_folds, base_folds))
    delta = cv_overall - base_overall
    hung_overall, hung_folds = _score_probs(y_true, folds, hung_blind_probs)

    print(f"  逐折选定 (th, temp, alpha): {chosen_params}")
    print(
        f"  盲聚类 Damped-Sinkhorn: OOF={cv_overall:.6f} | Δ={delta:+.6f} | Wins={wins}/5 | "
        + " ".join(f"f{i}={s:.4f}" for i, s in enumerate(cv_folds))
    )
    print(
        f"  盲聚类 Hard-Hungarian : OOF={hung_overall:.6f} | Δ={hung_overall - base_overall:+.6f} | "
        + " ".join(f"f{i}={s:.4f}" for i, s in enumerate(hung_folds))
    )

    # 4. 破坏性压力测试（随机丢弃 15% 与 25% 样本）
    print("-" * 96)
    print("[检查 4] 残缺数据破坏性压力测试（模拟隐藏测试集不全是 18 条/题）:")
    stress_summary: dict[str, dict[str, float]] = {}
    for drop_rate in (0.15, 0.25):
        raw_scores, sk_scores, hg_scores = [], [], []
        for seed in (42, 43, 44):
            rng = np.random.default_rng(seed)
            for f in range(N_FOLDS):
                idxs = fold_indices[f]
                keep_n = max(int(round(len(idxs) * (1.0 - drop_rate))), 1)
                kept = np.sort(rng.choice(idxs, size=keep_n, replace=False))
                k_texts = [texts[i] for i in kept]
                k_y = y_true[kept]
                k_p = probs[kept]
                th, temp, alpha = chosen_params[f]
                cids = cluster_texts_sparse_knn(k_texts, sim_threshold=th, k=args.k, min_size=args.min_size)
                sk_p, _ = apply_damped_sinkhorn(
                    k_p, cids, temp=temp, alpha=alpha, n_iters=args.n_iters,
                    min_size=args.min_size, max_size=args.max_size,
                )
                hg_p = apply_hungarian_hard(k_p, cids, min_size=args.min_size, max_size=18)

                raw_scores.append(compute_balanced_accuracy(k_y, [ALL_MODELS[i] for i in np.argmax(k_p, axis=1)]))
                sk_scores.append(compute_balanced_accuracy(k_y, [ALL_MODELS[i] for i in np.argmax(sk_p, axis=1)]))
                hg_scores.append(compute_balanced_accuracy(k_y, [ALL_MODELS[i] for i in np.argmax(hg_p, axis=1)]))

        raw_m = float(np.mean(raw_scores))
        sk_m = float(np.mean(sk_scores))
        hg_m = float(np.mean(hg_scores))
        stress_summary[f"drop_{int(drop_rate * 100)}"] = {
            "raw_ba": round(raw_m, 6),
            "sinkhorn_ba": round(sk_m, 6),
            "sinkhorn_delta": round(sk_m - raw_m, 6),
            "hungarian_ba": round(hg_m, 6),
            "hungarian_delta": round(hg_m - raw_m, 6),
        }
        print(
            f"  随机删 {int(drop_rate * 100)}% | Raw={raw_m:.6f} | "
            f"Damped-Sinkhorn={sk_m:.6f} (Δ={sk_m - raw_m:+.6f}) | "
            f"Hard-Hungarian={hg_m:.6f} (Δ={hg_m - raw_m:+.6f})"
        )

    # 诊断报告
    cv_preds = np.asarray([ALL_MODELS[i] for i in np.argmax(cv_probs, axis=1)], dtype=object)
    report = evaluate_predictions(y_true, cv_preds)
    print("\n" + format_evaluation_report(report))

    passed = (
        wins >= UPGRADE_MIN_WINS
        and delta >= UPGRADE_MIN_DELTA
        and stress_summary["drop_15"]["sinkhorn_delta"] >= 0.0
    )
    print("-" * 96)
    print(f"验收铁闸结论: {'通过（允许接入离线推理）' if passed else '未通过（不建议启用）'}")

    if passed:
        cons_th = float(np.median([p[0] for p in chosen_params]))
        cons_temp = float(np.median([p[1] for p in chosen_params]))
        cons_alpha = float(np.median([p[2] for p in chosen_params]))

        args.out_config.parent.mkdir(parents=True, exist_ok=True)
        cfg = {
            "format": "postprocess_sparse_knn_sinkhorn_v1",
            "sim_threshold": cons_th,
            "temp": cons_temp,
            "alpha": cons_alpha,
            "k": args.k,
            "n_iters": args.n_iters,
            "min_size": args.min_size,
            "max_size": args.max_size,
            "max_features": 50000,
            "min_df": 2,
            "base_oof_balanced_accuracy": round(base_overall, 6),
            "cv_oof_balanced_accuracy": round(cv_overall, 6),
            "cv_delta": round(delta, 6),
            "cv_wins": wins,
            "stress_test": stress_summary,
        }
        args.out_config.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

        out_df = merged[["id", "prompt_id", "fold", "model"]].copy()
        out_df["pred_model"] = cv_preds
        for idx, m_name in enumerate(ALL_MODELS):
            out_df[f"prob_{m_name}"] = cv_probs[:, idx]
        args.out_oof.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(args.out_oof, index=False)

        print(f"已保存后处理配置至 {args.out_config} (th={cons_th}, temp={cons_temp}, alpha={cons_alpha})")
        print(f"已保存后处理 OOF 至 {args.out_oof}")


if __name__ == "__main__":
    main()
