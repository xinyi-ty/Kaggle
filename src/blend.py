"""Name That LLM Step 6 严格 5 折折内融合、校准与后处理验真脚本。"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeClassifier

from metrics import (
    ALL_MODELS,
    compute_balanced_accuracy,
    evaluate_predictions,
    format_evaluation_report,
)

N_FOLDS = 5
UPGRADE_MIN_WINS = 4
UPGRADE_MIN_DELTA = 0.003


def _row_zscore(scores: np.ndarray) -> np.ndarray:
    """按样本行做 Z-score 标准化。"""
    mean = scores.mean(axis=1, keepdims=True)
    std = np.maximum(scores.std(axis=1, keepdims=True), 1e-6)
    return (scores - mean) / std


def _softmax(logits: np.ndarray) -> np.ndarray:
    """按行稳定 Softmax。"""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def _load_oof_matrix(oof_path: Path, ref_df: pd.DataFrame) -> np.ndarray:
    """读取 OOF CSV，按 ref_df['id'] 严格对齐并返回 (N, 18) 分数矩阵。"""
    if not oof_path.is_file():
        raise FileNotFoundError(f"OOF 文件不存在: {oof_path}")
    df = pd.read_csv(oof_path, dtype={"id": str, "model": str})
    if len(df) != len(ref_df):
        raise ValueError(f"{oof_path} 行数与参考集不一致: {len(df)} vs {len(ref_df)}")

    merged = ref_df[["id", "model"]].merge(df, on="id", how="left", suffixes=("", "_oof"))
    if merged["model_oof"].isna().any() or not (merged["model"] == merged["model_oof"]).all():
        raise ValueError(f"{oof_path} 的 id 或真实标签与 train_folds.csv 不一致")

    if all(f"prob_{m}" in merged.columns for m in ALL_MODELS):
        cols = [f"prob_{m}" for m in ALL_MODELS]
    elif all(f"logit_{m}" in merged.columns for m in ALL_MODELS):
        cols = [f"logit_{m}" for m in ALL_MODELS]
    else:
        raise ValueError(f"{oof_path} 缺少完整的 18 个 prob_ 或 logit_ 列")

    mat = merged[cols].to_numpy(dtype=np.float64)
    if not np.isfinite(mat).all():
        raise ValueError(f"{oof_path} 分数矩阵存在 NaN 或 Inf")
    return mat


def _score_folds(y_true: np.ndarray, folds: np.ndarray, scores: np.ndarray) -> tuple[float, list[float]]:
    """计算总体 BA 及逐折 BA。"""
    preds = np.asarray([ALL_MODELS[i] for i in np.argmax(scores, axis=1)], dtype=object)
    overall = compute_balanced_accuracy(y_true, preds)
    per_fold = [
        compute_balanced_accuracy(y_true[folds == f], preds[folds == f])
        for f in range(N_FOLDS)
    ]
    return overall, per_fold


def _simplex_weights(k: int, step: float = 0.1) -> list[tuple[float, ...]]:
    """生成和为 1 的非负权重网格。"""
    units = round(1.0 / step)
    valid = []
    for combo in itertools.product(range(units + 1), repeat=k):
        if sum(combo) == units:
            valid.append(tuple(round(c * step, 4) for c in combo))
    return valid


def _infold_zscore_blend(
    matrices: list[np.ndarray],
    y_true: np.ndarray,
    folds: np.ndarray,
    step: float = 0.1,
) -> tuple[np.ndarray, list[tuple[float, ...]]]:
    """严格折内拟合 Row Z-score Blending 权重并产出 OOF 分数。"""
    z_mats = [_row_zscore(m) for m in matrices]
    grid = _simplex_weights(len(z_mats), step=step)
    oof_out = np.zeros_like(z_mats[0])
    chosen_weights: list[tuple[float, ...]] = []

    for f in range(N_FOLDS):
        tr, va = folds != f, folds == f
        best_w, best_s = None, -1.0
        for w in grid:
            comb = sum(wi * zm[tr] for wi, zm in zip(w, z_mats))
            preds = [ALL_MODELS[i] for i in np.argmax(comb, axis=1)]
            sc = compute_balanced_accuracy(y_true[tr], preds)
            if sc > best_s:
                best_s, best_w = sc, w
        chosen_weights.append(best_w)
        oof_out[va] = sum(wi * zm[va] for wi, zm in zip(best_w, z_mats))

    return oof_out, chosen_weights


def _infold_temp_softmax_blend(
    matrices: list[np.ndarray],
    y_true: np.ndarray,
    folds: np.ndarray,
) -> tuple[np.ndarray, list[dict]]:
    """严格折内拟合各模型温度系数与融合权重（对 Row Z-score 做温度 Softmax）。"""
    z_mats = [_row_zscore(m) for m in matrices]
    temps = (0.35, 0.5, 0.75, 1.0, 1.5, 2.0)
    k = len(z_mats)
    w_grid = _simplex_weights(k, step=0.1 if k <= 3 else 0.2)
    t_grid = list(itertools.product(temps, repeat=k))

    oof_out = np.zeros_like(z_mats[0])
    chosen_params: list[dict] = []

    for f in range(N_FOLDS):
        tr, va = folds != f, folds == f
        best_cfg, best_s = None, -1.0
        # 先按温度预计算训练折 Softmax 概率
        for t_tuple in t_grid:
            probs_tr = [_softmax(zm[tr] / t) for zm, t in zip(z_mats, t_tuple)]
            for w in w_grid:
                comb = sum(wi * pt for wi, pt in zip(w, probs_tr))
                preds = [ALL_MODELS[i] for i in np.argmax(comb, axis=1)]
                sc = compute_balanced_accuracy(y_true[tr], preds)
                if sc > best_s:
                    best_s = sc
                    best_cfg = {"temps": t_tuple, "weights": w}
        chosen_params.append(best_cfg)
        oof_out[va] = sum(
            wi * _softmax(zm[va] / t)
            for wi, zm, t in zip(best_cfg["weights"], z_mats, best_cfg["temps"])
        )

    return oof_out, chosen_params


def _infold_stacking(
    matrices: list[np.ndarray],
    y_true: np.ndarray,
    folds: np.ndarray,
    meta_type: str,
    alpha: float,
) -> tuple[np.ndarray, list]:
    """严格折内训练强正则线性元模型 Stacking 并返回每折模型。"""
    x_meta = np.hstack([_row_zscore(m) for m in matrices])
    oof_out = np.zeros_like(matrices[0])
    fold_models = []

    for f in range(N_FOLDS):
        tr, va = folds != f, folds == f
        if meta_type == "logreg":
            clf = LogisticRegression(alpha=alpha, max_iter=1000, solver="lbfgs", random_state=42)
            clf.fit(x_meta[tr], y_true[tr])
            probs = clf.predict_proba(x_meta[va])
        elif meta_type == "ridge":
            clf = RidgeClassifier(alpha=alpha, random_state=42)
            clf.fit(x_meta[tr], y_true[tr])
            probs = clf.decision_function(x_meta[va])
        else:
            raise ValueError(f"不支持的元模型: {meta_type}")

        if list(clf.classes_) != list(ALL_MODELS):
            raise ValueError("元模型 classes_ 顺序异常")
        oof_out[va] = probs
        fold_models.append(clf)

    return oof_out, fold_models


def _infold_prior_smoothing(
    scores: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
) -> tuple[np.ndarray, list[float]]:
    """严格折内验证单参数先验平滑后处理。"""
    probs = _softmax(_row_zscore(scores))
    gammas = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
    oof_out = np.zeros_like(probs)
    chosen_g: list[float] = []

    for f in range(N_FOLDS):
        tr, va = folds != f, folds == f
        col_mean_tr = np.maximum(probs[tr].mean(axis=0, keepdims=True), 1e-6)
        best_g, best_s = 0.0, compute_balanced_accuracy(
            y_true[tr], [ALL_MODELS[i] for i in np.argmax(probs[tr], axis=1)]
        )
        for g in gammas:
            scaled = probs[tr] / (col_mean_tr ** g)
            sc = compute_balanced_accuracy(
                y_true[tr], [ALL_MODELS[i] for i in np.argmax(scaled, axis=1)]
            )
            if sc > best_s:
                best_s, best_g = sc, g
        chosen_g.append(best_g)
        oof_out[va] = probs[va] / (col_mean_tr ** best_g)

    return oof_out, chosen_g


def _report_candidate(
    name: str,
    scores: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    base_folds: list[float] | None,
    base_overall: float | None,
) -> tuple[float, list[float], int, float]:
    """打印候选融合方案对比指标。"""
    overall, per_fold = _score_folds(y_true, folds, scores)
    if base_folds is None or base_overall is None:
        wins, delta = 0, 0.0
    else:
        wins = sum(a > b for a, b in zip(per_fold, base_folds))
        delta = overall - base_overall

    fold_str = " ".join(f"f{i}={s:.4f}" for i, s in enumerate(per_fold))
    print(f"{name:<34} | OOF={overall:.6f} | Δ={delta:+.6f} | Wins={wins}/5 | {fold_str}")
    return overall, per_fold, wins, delta


def main() -> None:
    parser = argparse.ArgumentParser(description="Name That LLM Step 6 多模型融合验真")
    parser.add_argument("--folds-path", type=Path, default=Path("data/train_folds.csv"))
    parser.add_argument("--oof-tfidf", type=Path, default=Path("outputs/oof_tfidf_v2.csv"))
    parser.add_argument("--oof-deberta", type=Path, default=Path("outputs/oof_encoder_deberta_v3_base.csv"))
    parser.add_argument("--oof-ridge", type=Path, default=Path("outputs/oof_ridge_v2.csv"))
    parser.add_argument("--oof-logreg", type=Path, default=Path("outputs/oof_logreg_v2.csv"))
    parser.add_argument("--oof-tfidf-ext", type=Path, default=None)
    parser.add_argument("--oof-ext-zero", type=Path, default=None)
    parser.add_argument("--oof-ext-svc-zero", type=Path, default=None)
    parser.add_argument("--oof-modernbert", type=Path, default=None)
    parser.add_argument("--oof-llm", type=Path, default=None)
    parser.add_argument("--out-oof", type=Path, default=Path("outputs/oof_final_blend.csv"))
    parser.add_argument("--out-config", type=Path, default=Path("artifacts/blend_config.json"))
    args = parser.parse_args()

    ref_df = pd.read_csv(
        args.folds_path,
        dtype={"id": str, "prompt_id": str, "model": str},
        keep_default_na=False,
    )
    y_true = ref_df["model"].to_numpy(dtype=object)
    folds = ref_df["fold"].to_numpy(dtype=np.int64)

    models = {
        "tfidf_v2": _load_oof_matrix(args.oof_tfidf, ref_df),
        "deberta": _load_oof_matrix(args.oof_deberta, ref_df),
        "ridge_v2": _load_oof_matrix(args.oof_ridge, ref_df),
        "logreg_v2": _load_oof_matrix(args.oof_logreg, ref_df),
    }
    if args.oof_tfidf_ext is not None:
        models["tfidf_v2_ext"] = _load_oof_matrix(args.oof_tfidf_ext, ref_df)
    if args.oof_ext_zero is not None:
        models["ext_zero"] = _load_oof_matrix(args.oof_ext_zero, ref_df)
    if args.oof_ext_svc_zero is not None:
        models["ext_svc_zero"] = _load_oof_matrix(args.oof_ext_svc_zero, ref_df)
    if args.oof_modernbert is not None:
        models["modernbert"] = _load_oof_matrix(args.oof_modernbert, ref_df)
    if args.oof_llm is not None:
        models["llm"] = _load_oof_matrix(args.oof_llm, ref_df)

    print("=" * 100)
    print("Step 6 单模与严格 5 折折内融合对比")
    print("=" * 100)
    for k, m in models.items():
        _report_candidate(f"Single: {k}", m, y_true, folds, None, None)

    print("-" * 100)
    # 基准：2 模型 Row Z-score Blending
    base_scores, base_w = _infold_zscore_blend([models["tfidf_v2"], models["deberta"]], y_true, folds, step=0.05)
    base_overall, base_folds, _, _ = _report_candidate(
        "Base: Z-Blend(tfidf+deb)", base_scores, y_true, folds, None, None
    )
    print(f"  [折内选定权重 (tfidf, deb)]: {base_w}")

    candidates: list[dict] = [{
        "name": "zscore_blend_2m",
        "models": ["tfidf_v2", "deberta"],
        "scores": base_scores,
        "overall": base_overall,
        "folds": base_folds,
        "wins": 0,
        "delta": 0.0,
        "params": {"weights": [float(np.mean([w[0] for w in base_w])), float(np.mean([w[1] for w in base_w]))]},
    }]

    # 多模型 Row Z-score Blending
    for label, keys in (
        ("Z-Blend(tfidf+deb+ridge)", ["tfidf_v2", "deberta", "ridge_v2"]),
        ("Z-Blend(tfidf+deb+logreg)", ["tfidf_v2", "deberta", "logreg_v2"]),
        ("Z-Blend(all 4)", ["tfidf_v2", "deberta", "ridge_v2", "logreg_v2"]),
    ):
        sc, ws = _infold_zscore_blend([models[k] for k in keys], y_true, folds, step=0.1)
        ov, fl, wins, delta = _report_candidate(label, sc, y_true, folds, base_folds, base_overall)
        avg_w = [float(np.mean([w[i] for w in ws])) for i in range(len(keys))]
        print(f"  [折内平均权重 {keys}]: {[round(x, 3) for x in avg_w]}")
        candidates.append({
            "name": label,
            "models": keys,
            "scores": sc,
            "overall": ov,
            "folds": fl,
            "wins": wins,
            "delta": delta,
            "params": {"weights": avg_w},
        })

    # Temperature Softmax Blending (2 模型)
    ts_sc, ts_params = _infold_temp_softmax_blend([models["tfidf_v2"], models["deberta"]], y_true, folds)
    ov, fl, wins, delta = _report_candidate("TempSoftmax(tfidf+deb)", ts_sc, y_true, folds, base_folds, base_overall)
    print(f"  [折内 TempSoftmax 参数]: {ts_params}")
    candidates.append({
        "name": "temp_softmax_2m",
        "models": ["tfidf_v2", "deberta"],
        "scores": ts_sc,
        "overall": ov,
        "folds": fl,
        "wins": wins,
        "delta": delta,
        "params": {"fold_params": ts_params},
    })

    # 强正则线性 Stacking
    stack_sets = [
        ("2m", ["tfidf_v2", "deberta"]),
        ("4m", ["tfidf_v2", "deberta", "ridge_v2", "logreg_v2"]),
    ]
    if "tfidf_v2_ext" in models:
        ext_keys = ["tfidf_v2_ext", "deberta", "ridge_v2", "logreg_v2"]
        if "ext_zero" in models:
            ext_keys.append("ext_zero")
        if "ext_svc_zero" in models:
            ext_keys.append("ext_svc_zero")
        stack_sets.append((f"{len(ext_keys)}m_ext", ext_keys))
        if "modernbert" in models:
            stack_sets.append((f"{len(ext_keys) + 1}m_ext_mb", [*ext_keys, "modernbert"]))
            stack_sets.append(("3m_core", ["modernbert", "tfidf_v2_ext", "deberta"]))
            stack_sets.append(("2m_mb_ext", ["modernbert", "tfidf_v2_ext"]))
        if "llm" in models:
            stack_sets.append(("2m_llm_ext", ["llm", "tfidf_v2_ext"]))
            if "modernbert" in models:
                stack_sets.append(("3m_tri", ["llm", "modernbert", "tfidf_v2_ext"]))
                stack_sets.append(("2m_llm_mb", ["llm", "modernbert"]))
    elif "modernbert" in models:
        stack_sets.append(("5m_mb", ["tfidf_v2", "deberta", "ridge_v2", "logreg_v2", "modernbert"]))

    for keys_label, keys in stack_sets:
        for alpha in (5.0, 20.0, 50.0, 100.0):
            stk_lr, stk_models = _infold_stacking([models[k] for k in keys], y_true, folds, "logreg", alpha)
            ov, fl, wins, delta = _report_candidate(
                f"Stack-LR({keys_label}, a={alpha})", stk_lr, y_true, folds, base_folds, base_overall
            )
            candidates.append({
                "name": f"stack_lr_{keys_label}_a{alpha}",
                "models": keys,
                "scores": stk_lr,
                "overall": ov,
                "folds": fl,
                "wins": wins,
                "delta": delta,
                "params": {"mode": "stacking_lr", "meta_type": "logreg", "alpha": alpha},
                "meta_models": stk_models,
            })
        for alpha in (50.0, 200.0, 500.0):
            stk_rg, stk_models = _infold_stacking([models[k] for k in keys], y_true, folds, "ridge", alpha)
            ov, fl, wins, delta = _report_candidate(
                f"Stack-Ridge({keys_label}, a={alpha})", stk_rg, y_true, folds, base_folds, base_overall
            )
            candidates.append({
                "name": f"stack_ridge_{keys_label}_a{alpha}",
                "models": keys,
                "scores": stk_rg,
                "overall": ov,
                "folds": fl,
                "wins": wins,
                "delta": delta,
                "params": {"mode": "stacking_ridge", "meta_type": "ridge", "alpha": alpha},
                "meta_models": stk_models,
            })

    # 按 3A 门槛挑选胜出者
    qualified = [c for c in candidates[1:] if c["wins"] >= UPGRADE_MIN_WINS and c["delta"] >= UPGRADE_MIN_DELTA]
    winner = max(qualified, key=lambda c: c["overall"]) if qualified else candidates[0]

    print("-" * 100)
    print(f"按升级门槛 (Wins >= {UPGRADE_MIN_WINS}/5 且 Δ >= +{UPGRADE_MIN_DELTA}) 选定胜出方案: {winner['name']} (OOF={winner['overall']:.6f})")

    # Exp 6.3：在胜出者上测试单参数先验平滑后处理
    pp_sc, pp_gammas = _infold_prior_smoothing(winner["scores"], y_true, folds)
    pp_ov, pp_fl, pp_wins, pp_delta = _report_candidate(
        "Exp 6.3 Prior-Smooth(on winner)", pp_sc, y_true, folds, winner["folds"], winner["overall"]
    )
    print(f"  [折内选定 gamma]: {pp_gammas}")
    use_pp = pp_wins >= UPGRADE_MIN_WINS and pp_delta >= UPGRADE_MIN_DELTA
    final_scores = pp_sc if use_pp else winner["scores"]
    print(f"先验平滑后处理结论: {'保留' if use_pp else '舍弃（未达门槛）'}")

    final_preds = np.asarray([ALL_MODELS[i] for i in np.argmax(final_scores, axis=1)], dtype=object)
    report = evaluate_predictions(y_true, final_preds)
    print("\n" + format_evaluation_report(report))

    args.out_oof.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame({
        "id": ref_df["id"],
        "prompt_id": ref_df["prompt_id"],
        "fold": ref_df["fold"],
        "model": ref_df["model"],
        "pred_model": final_preds,
    })
    for idx, m_name in enumerate(ALL_MODELS):
        out_df[f"prob_{m_name}"] = final_scores[:, idx]
    out_df.to_csv(args.out_oof, index=False)

    args.out_config.parent.mkdir(parents=True, exist_ok=True)
    meta_file = None
    if "meta_models" in winner:
        stem = args.out_config.stem
        suffix = stem.removeprefix("blend_config") if stem.startswith("blend_config") else f"_{stem}"
        meta_file = f"stacking_meta{suffix}.npz"
        coefs = np.stack([m.coef_.astype(np.float64) for m in winner["meta_models"]], axis=0)
        intercepts = np.stack([m.intercept_.astype(np.float64) for m in winner["meta_models"]], axis=0)
        np.savez_compressed(
            args.out_config.parent / meta_file,
            coefs=coefs,
            intercepts=intercepts,
        )

    config_payload = {
        "winner_name": winner["name"],
        "models": winner["models"],
        "params": winner["params"],
        "meta_weights_file": meta_file,
        "use_prior_smoothing": use_pp,
        "oof_balanced_accuracy": report["balanced_accuracy"],
        "vendor_accuracy": report["vendor_accuracy"],
        "intra_vendor_error_rate": report["intra_vendor_error_rate"],
        "classes": list(ALL_MODELS),
    }
    args.out_config.write_text(json.dumps(config_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已保存最终融合 OOF 至 {args.out_oof}")
    print(f"已保存最终融合配置至 {args.out_config}")


if __name__ == "__main__":
    main()
