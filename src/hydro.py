"""Hydrological statistics: standardized groundwater index, trends, false discovery rate."""
import numpy as np
from scipy import stats


def monthly_means(values: np.ndarray, dates: np.ndarray):
    """(n, weeks) -> (n, months) monthly means and the month starts."""
    months = dates.astype("datetime64[M]")
    um, inv = np.unique(months, return_inverse=True)
    out = np.zeros((values.shape[0], len(um)), "float64")
    cnt = np.bincount(inv, minlength=len(um))
    for j in range(len(um)):
        out[:, j] = values[:, inv == j].mean(axis=1)
    return out, um, cnt


def sgi(monthly: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Standardized Groundwater Index (Bloomfield & Marchant 2013).

    For each well and calendar month, the levels of all years are turned into normal scores
    (rank-based, non-parametric), so SGI = 0 is the median and SGI = -1 a level reached only
    in about 16 % of years in that month.
    """
    cal = months.astype("datetime64[M]").astype(int) % 12
    out = np.full(monthly.shape, np.nan)
    for m in range(12):
        cols = np.flatnonzero(cal == m)
        x = monthly[:, cols]
        ranks = stats.rankdata(x, axis=1)
        out[:, cols] = stats.norm.ppf((ranks - 0.5) / x.shape[1])
    return out


def sen_mk(y: np.ndarray, t: np.ndarray):
    """Theil-Sen slope and Mann-Kendall p-value for one series."""
    ok = np.isfinite(y)
    if ok.sum() < 8:
        return np.nan, np.nan
    slope = stats.theilslopes(y[ok], t[ok])[0]
    p = stats.kendalltau(t[ok], y[ok]).pvalue
    return slope, p


def fdr_bh(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg: which tests stay significant when thousands of wells are tested at once."""
    p = np.asarray(p)
    ok = np.isfinite(p)
    order = np.argsort(p[ok])
    ranked = p[ok][order]
    thr = q * np.arange(1, len(ranked) + 1) / len(ranked)
    passed = np.zeros(ok.sum(), bool)
    if (ranked <= thr).any():
        k = np.max(np.flatnonzero(ranked <= thr))
        passed[order[: k + 1]] = True
    out = np.zeros(len(p), bool)
    out[ok] = passed
    return out
