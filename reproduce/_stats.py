"""
reproduce/_stats.py — shared non-parametric, resampling, and equivalence statistics
===================================================================================

Consolidates statistical routines used across JSS and EDT-SoSyM harnesses:
Spearman / partial Spearman rank correlations, Gini dispersion, Holm-Bonferroni
step-down corrections, bootstrap confidence intervals, exact Wilcoxon signed-rank
tests, Hodges-Lehmann estimators, rank-biserial effect sizes, TOST equivalence
tests, Nadeau-Bengio resampled t-tests, sign-flip permutation tests, and exact
Clopper-Pearson binomial intervals.
"""
from __future__ import annotations

import itertools
import math
import statistics
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import beta as beta_dist, rankdata, spearmanr, t as t_dist, wilcoxon


def clean_float(x: Any) -> Optional[float]:
    """Convert *x* to float, returning None on None, non-numeric, or NaN."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def mean_opt(xs: Sequence[Optional[float]]) -> Optional[float]:
    """Arithmetic mean ignoring None entries, or None when empty."""
    vals = [float(x) for x in xs if x is not None]
    return float(np.mean(vals)) if vals else None


def spearman_rho(a: Sequence[float], b: Sequence[float], min_n: int = 3) -> Optional[float]:
    """Spearman rank correlation returning None when undefined or constant."""
    if len(a) != len(b) or len(a) < min_n:
        return None
    if len(set(a)) <= 1 or len(set(b)) <= 1:
        return None
    r = float(spearmanr(a, b).correlation)
    return None if math.isnan(r) else r


def partial_spearman(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> Optional[float]:
    """Pearson correlation of residuals of rank(x) and rank(y) regressed on rank(z)."""
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    design = np.column_stack([np.ones_like(rz), rz])
    res = []
    for r in (rx, ry):
        beta, *_ = np.linalg.lstsq(design, r, rcond=None)
        res.append(r - design @ beta)
    if np.std(res[0]) < 1e-9 or np.std(res[1]) < 1e-9:
        return None
    return float(np.corrcoef(res[0], res[1])[0, 1])


def partial_spearman_dict(
    pred: Mapping[str, float],
    y: Mapping[str, float],
    z: Mapping[str, float],
    keys: Sequence[str],
    min_n: int = 5,
) -> Optional[float]:
    """Partial Spearman over shared *keys* present in *pred*, *y*, and *z*."""
    keep = [k for k in keys if k in y and k in z and k in pred]
    if len(keep) < min_n:
        return None
    return partial_spearman([pred[k] for k in keep], [y[k] for k in keep], [z[k] for k in keep])


def gini(values: Sequence[float]) -> float:
    """Gini dispersion coefficient over non-negative *values*."""
    arr = np.sort(np.asarray([float(v) for v in values if v is not None], dtype=float))
    n = len(arr)
    if n == 0:
        return 0.0
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(idx * arr) / (n * total)) - (n + 1.0) / n)


def attainable_floor(n_folds: int) -> Optional[float]:
    """Smallest two-sided Wilcoxon signed-rank p-value attainable at *n_folds*."""
    return 2.0 / (2 ** n_folds) if n_folds >= 1 else None


def holm_map(ps: Mapping[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values returned as ``{key: p_holm}``."""
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * float(p)))
        out[k] = running
    return out


def holm_in_place(results: List[Dict[str, Any]], p_key: str = "p", out_key: str = "p_holm") -> None:
    """Step-down Holm-Bonferroni mutation over a list of contrast dicts."""
    ordered = sorted(range(len(results)), key=lambda i: results[i][p_key])
    m = len(results)
    running = 0.0
    for rank, idx in enumerate(ordered):
        adj = min(1.0, (m - rank) * float(results[idx][p_key]))
        running = max(running, adj)
        results[idx][out_key] = running


def holm_adjust(pvals: Mapping[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    """Step-down Holm-Bonferroni returning raw_p, holm_p, threshold, and significance."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, Dict[str, Any]] = {}
    rejected_so_far = True
    prev_adj = 0.0
    for idx, (key, p) in enumerate(items):
        thresh = alpha / (m - idx)
        adj = min(1.0, max(prev_adj, float(p) * (m - idx)))
        prev_adj = adj
        sig = rejected_so_far and (float(p) <= thresh)
        if not sig:
            rejected_so_far = False
        out[key] = {
            "raw_p": float(p),
            "holm_p": float(adj),
            "threshold": float(thresh),
            "significant": sig,
        }
    return out


def mean_ci(xs: Sequence[Optional[float]], seed: int = 0, B: int = 2000) -> List[float]:
    """Bootstrap 95% CI around the mean of non-None values in *xs*."""
    x = np.asarray([float(v) for v in xs if v is not None], dtype=float)
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(x, size=len(x), replace=True))) for _ in range(B)]
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def bootstrap_ci(
    values: Sequence[float],
    stat_fn: Optional[Callable[[np.ndarray], float]] = None,
    B: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Bootstrap (1 - alpha) percentile CI using *stat_fn* (defaults to np.mean)."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return (0.0, 0.0)
    if len(arr) == 1:
        return (float(arr[0]), float(arr[0]))
    fn = stat_fn or np.mean
    rng = np.random.default_rng(seed)
    boots = np.array([float(fn(rng.choice(arr, size=len(arr), replace=True))) for _ in range(B)])
    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return (lo, hi)


def bootstrap_delta_ci(
    diff: np.ndarray, alpha: float = 0.05, B: int = 2000, seed: int = 0
) -> List[float]:
    """Non-parametric percentile bootstrap CI for a paired fold-difference vector."""
    arr = np.asarray(diff, dtype=float)
    n = len(arr)
    if n < 2:
        val = float(arr[0]) if n == 1 else 0.0
        return [val, val]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return [float(lo), float(hi)]


def paired_summary(
    a: Sequence[float], b: Sequence[float], seed: int = 0, B: int = 2000
) -> Dict[str, Any]:
    """Paired mean difference, 95% bootstrap CI, win count, and Wilcoxon signed-rank p."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(d, size=len(d), replace=True))) for _ in range(B)]
    try:
        p = float(wilcoxon(a, b).pvalue)
    except ValueError:
        p = 1.0
    return {
        "delta": float(np.mean(d)),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "won": int(np.sum(d > 0)),
        "n": int(len(d)),
        "p": p,
    }


def hodges_lehmann_ci(
    diffs: Sequence[float], alpha: float = 0.05
) -> Tuple[float, Tuple[float, float]]:
    """Hodges-Lehmann median of Walsh averages and exact/normal distribution-free CI."""
    xs = sorted(float(x) for x in diffs)
    n = len(xs)
    if n == 0:
        return float("nan"), (float("nan"), float("nan"))
    walsh = sorted(0.5 * (xs[i] + xs[j]) for i in range(n) for j in range(i, n))
    hl = statistics.median(walsh)
    if n < 5:
        return float(hl), (float(walsh[0]), float(walsh[-1]))
    total = 2 ** n
    if n <= 16:
        max_w = n * (n + 1) // 2
        counts = [0] * (max_w + 1)
        counts[0] = 1
        for r in range(1, n + 1):
            for w in range(max_w, r - 1, -1):
                counts[w] += counts[w - r]
        cum = 0
        k = 0
        for w, c in enumerate(counts):
            cum += c
            if cum / total <= alpha / 2.0:
                k = w + 1
            else:
                break
        lo = walsh[max(0, min(k - 1, len(walsh) - 1))] if k > 0 else walsh[0]
        hi = walsh[max(0, min(len(walsh) - k, len(walsh) - 1))] if k > 0 else walsh[-1]
        return float(hl), (float(lo), float(hi))
    mu = n * (n + 1) / 4.0
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    k = max(1, int(math.floor(mu - 1.96 * sd)))
    return float(hl), (float(walsh[k - 1]), float(walsh[-k]))


def exact_wilcoxon(diffs: Sequence[float], alternative: str = "greater") -> float:
    """Exact Wilcoxon signed-rank p-value (handling all-zero diffs safely)."""
    nz = [float(x) for x in diffs if abs(float(x)) > 1e-12]
    if not nz:
        return 1.0
    res = wilcoxon(nz, alternative=alternative, method="exact")
    return float(res.pvalue)


def tost_wilcoxon_exact(diffs: Sequence[float], delta: float = 0.05) -> float:
    """Two one-sided exact Wilcoxon tests for equivalence within [-delta, +delta]."""
    p_lo = exact_wilcoxon([float(x) + delta for x in diffs], alternative="greater")
    p_hi = exact_wilcoxon([float(x) - delta for x in diffs], alternative="less")
    return max(p_lo, p_hi)


def rank_biserial(diffs: Sequence[float]) -> float:
    """Matched-pairs rank-biserial correlation r = (W+ - W-) / (W+ + W-)."""
    nz = [float(x) for x in diffs if abs(float(x)) > 1e-12]
    if not nz:
        return 0.0
    indexed = sorted(enumerate(nz), key=lambda kv: abs(kv[1]))
    w_pos = w_neg = 0.0
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and abs(abs(indexed[j + 1][1]) - abs(indexed[i][1])) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)
        for k in range(i, j + 1):
            if indexed[k][1] > 0:
                w_pos += avg_rank
            else:
                w_neg += avg_rank
        i = j + 1
    return float((w_pos - w_neg) / (w_pos + w_neg)) if (w_pos + w_neg) > 0 else 0.0


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson confidence interval for k/n."""
    if n <= 0:
        return (0.0, 1.0)
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k}, n={n}")
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def tost_t(
    d: Sequence[float], margin: float, var_factor: Optional[float] = None
) -> Dict[str, Any]:
    """Two one-sided t tests of |mean(d)| < margin; var_factor defaults to 1/n."""
    arr = np.asarray(d, dtype=float)
    n = len(arr)
    vf = 1.0 / n if var_factor is None else var_factor
    se = float(np.sqrt(vf * np.var(arr, ddof=1)))
    m = float(arr.mean())
    df = n - 1
    p_lower = float(1 - t_dist.cdf((m + margin) / se, df))
    p_upper = float(t_dist.cdf((m - margin) / se, df))
    half = float(t_dist.ppf(0.95, df) * se)
    ci90 = [m - half, m + half]
    return {
        "mean": m,
        "se": se,
        "df": df,
        "margin": margin,
        "p": max(p_lower, p_upper),
        "ci90": ci90,
        "equivalence_bound": max(abs(ci90[0]), abs(ci90[1])),
    }


def tost_wilcoxon_dict(d: Sequence[float], margin: float) -> Dict[str, Any]:
    """Two one-sided Wilcoxon signed-rank tests returning ``{'margin', 'p'}``."""
    arr = np.asarray(d, dtype=float)
    p1 = float(wilcoxon(arr + margin, alternative="greater").pvalue)
    p2 = float(wilcoxon(arr - margin, alternative="less").pvalue)
    return {"margin": margin, "p": max(p1, p2)}


def nb_corrected_t(d: Sequence[float], test_train_ratio: float) -> Dict[str, Any]:
    """Nadeau-Bengio corrected resampled t for a mean paired difference."""
    arr = np.asarray(d, dtype=float)
    n = len(arr)
    se = float(np.sqrt((1.0 / n + test_train_ratio) * np.var(arr, ddof=1)))
    tt = float(arr.mean() / se) if se > 0 else float("inf")
    return {
        "mean": float(arr.mean()),
        "t": tt,
        "df": n - 1,
        "ratio": test_train_ratio,
        "p": float(2 * (1 - t_dist.cdf(abs(tt), n - 1))),
    }


def weighted_signflip(d: Sequence[float], w: Sequence[float]) -> Dict[str, Any]:
    """|V_app|-weighted mean difference with an exact two-sided sign-flip p-value."""
    arr_d, arr_w = np.asarray(d, dtype=float), np.asarray(w, dtype=float)
    obs = float((arr_w * arr_d).sum() / arr_w.sum())
    flips = np.array(list(itertools.product((-1.0, 1.0), repeat=len(arr_d))))
    null = (flips * (arr_w * arr_d)).sum(axis=1) / arr_w.sum()
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        i = rng.integers(0, len(arr_d), len(arr_d))
        boots.append(float((arr_w[i] * arr_d[i]).sum() / arr_w[i].sum()))
    return {
        "delta_weighted": obs,
        "p_signflip": float(np.mean(np.abs(null) >= abs(obs) - 1e-12)),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
    }
