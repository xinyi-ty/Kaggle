"""Name That LLM Step 10：无监督稀疏 KNN 主题聚类与带阻尼 Log-Sinkhorn 软互斥后处理。"""

import math
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer


def cluster_texts_sparse_knn(
    texts: Sequence[str],
    sim_threshold: float = 0.22,
    k: int = 30,
    max_features: int = 50000,
    min_df: int = 2,
    min_size: int = 10,
) -> np.ndarray:
    """使用主题词级 TF-IDF + 稀疏互近邻图（O(N*k) 内存）盲聚同题文本簇。"""
    n = len(texts)
    if n < min_size:
        return np.arange(n, dtype=np.int64)

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=0.85,
        max_features=max_features,
        stop_words="english",
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    try:
        x = vec.fit_transform(texts)
    except ValueError:
        return np.arange(n, dtype=np.int64)

    if x.shape[1] == 0:
        return np.arange(n, dtype=np.int64)

    rows_idx: list[int] = []
    cols_idx: list[int] = []
    vals: list[float] = []

    chunk_size = 1024
    xt = x.T
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sims = (x[start:end] @ xt).toarray()
        for offset in range(end - start):
            i = start + offset
            row = sims[offset]
            row[i] = 0.0
            cand = np.flatnonzero(row >= sim_threshold)
            if cand.size == 0:
                continue
            if cand.size > k:
                top_pos = np.argpartition(row[cand], -k)[-k:]
                cand = cand[top_pos]
            rows_idx.extend([i] * cand.size)
            cols_idx.extend(cand.tolist())
            vals.extend(row[cand].tolist())

    if not rows_idx:
        return np.arange(n, dtype=np.int64)

    adj = csr_matrix((vals, (rows_idx, cols_idx)), shape=(n, n), dtype=np.float32)
    # 互近邻对称化：必须互为 Top-K 且超过阈值才连边，防止单向桥接把无关题目串成大杂簇
    adj_mutual = adj.minimum(adj.T)
    _, labels = connected_components(adj_mutual, directed=False, return_labels=True)
    return labels.astype(np.int64)


def log_sinkhorn(probs: np.ndarray, temp: float = 1.0, n_iters: int = 20) -> np.ndarray:
    """在对数域执行 Sinkhorn-Knopp 迭代，避免极端概率下溢并输出双随机软分配。"""
    m, c = probs.shape
    log_p = np.log(np.clip(probs, 1e-12, 1.0)) / float(temp)
    target_col = math.log(m / float(c))

    for _ in range(n_iters):
        log_p = log_p - logsumexp(log_p, axis=1, keepdims=True)
        log_p = log_p - logsumexp(log_p, axis=0, keepdims=True) + target_col

    log_p = log_p - logsumexp(log_p, axis=1, keepdims=True)
    return np.exp(log_p)


def apply_damped_sinkhorn(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    temp: float = 1.0,
    alpha: float = 0.5,
    n_iters: int = 20,
    min_size: int = 10,
    max_size: int = 24,
) -> tuple[np.ndarray, dict]:
    """仅对大小处于安全护栏 [min_size, max_size] 内的簇施加阻尼 Sinkhorn。"""
    out = np.asarray(probs, dtype=np.float64).copy()
    n = len(out)
    if len(cluster_ids) != n:
        raise ValueError(f"probs 与 cluster_ids 长度不一致: {n} vs {len(cluster_ids)}")

    unique_ids, counts = np.unique(cluster_ids, return_counts=True)
    n_clusters_applied = 0
    n_samples_applied = 0

    for cid, cnt in zip(unique_ids, counts):
        if cnt < min_size or cnt > max_size:
            continue
        idxs = np.flatnonzero(cluster_ids == cid)
        p_raw = np.clip(out[idxs], 1e-12, None)
        p_raw = p_raw / p_raw.sum(axis=1, keepdims=True)
        p_sk = log_sinkhorn(p_raw, temp=temp, n_iters=n_iters)
        out[idxs] = (1.0 - alpha) * p_raw + alpha * p_sk
        n_clusters_applied += 1
        n_samples_applied += int(cnt)

    stats = {
        "n_clusters_applied": n_clusters_applied,
        "n_samples_applied": n_samples_applied,
        "coverage": n_samples_applied / max(n, 1),
    }
    return out, stats


def apply_hungarian_hard(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    min_size: int = 10,
    max_size: int = 18,
) -> np.ndarray:
    """硬互斥对照基线（仅作对照，对 m <= 18 的簇做线性指派）。"""
    out = np.asarray(probs, dtype=np.float64).copy()
    unique_ids, counts = np.unique(cluster_ids, return_counts=True)

    for cid, cnt in zip(unique_ids, counts):
        if cnt < min_size or cnt > max_size:
            continue
        idxs = np.flatnonzero(cluster_ids == cid)
        cost = -np.log(np.clip(out[idxs], 1e-12, 1.0))
        row_ind, col_ind = linear_sum_assignment(cost)
        assigned = np.zeros_like(out[idxs])
        assigned[row_ind, col_ind] = 1.0
        out[idxs] = assigned

    return out


def postprocess_predictions(
    texts: Sequence[str],
    probs: np.ndarray,
    config: dict,
) -> tuple[np.ndarray, dict]:
    """统一后处理入口：盲聚类 -> 护栏内阻尼 Log-Sinkhorn。"""
    cluster_ids = cluster_texts_sparse_knn(
        texts,
        sim_threshold=float(config["sim_threshold"]),
        k=int(config.get("k", 30)),
        max_features=int(config.get("max_features", 50000)),
        min_df=int(config.get("min_df", 2)),
        min_size=int(config.get("min_size", 10)),
    )
    return apply_damped_sinkhorn(
        probs,
        cluster_ids,
        temp=float(config["temp"]),
        alpha=float(config["alpha"]),
        n_iters=int(config.get("n_iters", 20)),
        min_size=int(config.get("min_size", 10)),
        max_size=int(config.get("max_size", 24)),
    )
