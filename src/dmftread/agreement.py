"""Agreement statistics for per-radiograph count endpoints (e.g. DMFT).

All functions take plain sequences and return floats or dicts so that results
can be written to JSON directly.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from scipy import stats

ArrayLike = Sequence[float] | np.ndarray


def _pair(a: ArrayLike, b: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("a and b must be 1-D and of equal length")
    if x.size < 3:
        raise ValueError("need at least 3 paired observations")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("values must be finite")
    return x, y


def icc_a1(*raters: ArrayLike) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single measurement.

    McGraw & Wong (1996) ICC(A,1) / Shrout & Fleiss (1979) ICC(2,1).
    Pass two or more equally long sequences (one per rater or method).
    """
    if len(raters) < 2:
        raise ValueError("need at least two raters")
    y = np.column_stack([np.asarray(r, dtype=float) for r in raters])
    n, k = y.shape
    if n < 3:
        raise ValueError("need at least 3 subjects")
    grand = y.mean()
    ssr = k * ((y.mean(axis=1) - grand) ** 2).sum()
    ssc = n * ((y.mean(axis=0) - grand) ** 2).sum()
    sst = ((y - grand) ** 2).sum()
    sse = sst - ssr - ssc
    msr = ssr / (n - 1)
    msc = ssc / (k - 1)
    mse = sse / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    if denom <= 0:
        return float("nan")
    return float((msr - mse) / denom)


def pearson(a: ArrayLike, b: ArrayLike) -> float:
    x, y = _pair(a, b)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def mae(a: ArrayLike, b: ArrayLike) -> float:
    x, y = _pair(a, b)
    return float(np.abs(x - y).mean())


def weighted_kappa_linear(a: ArrayLike, b: ArrayLike) -> float:
    """Linear-weighted Cohen's kappa for integer-valued ratings."""
    x, y = _pair(a, b)
    if not (np.allclose(x, np.round(x)) and np.allclose(y, np.round(y))):
        raise ValueError("weighted kappa needs integer ratings")
    lo = int(min(x.min(), y.min()))
    hi = int(max(x.max(), y.max()))
    k = hi - lo + 1
    if k == 1:
        return float("nan")
    obs = np.zeros((k, k))
    for i, j in zip(x.astype(int) - lo, y.astype(int) - lo, strict=True):
        obs[i, j] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0))
    idx = np.arange(k)
    w = 1 - np.abs(idx[:, None] - idx[None, :]) / (k - 1)
    po = (w * obs).sum()
    pe = (w * exp).sum()
    if pe == 1:
        return float("nan")
    return float((po - pe) / (1 - pe))


def bland_altman(a: ArrayLike, b: ArrayLike) -> dict:
    """Bland-Altman statistics of ``a - b`` (Bland & Altman 1986, 1999).

    Returns the conventional bias and 95% limits of agreement, plus the
    regression-based version in which the bias and the absolute residuals are
    linear in the mean of the two measurements (1999, section 5.2).
    """
    x, y = _pair(a, b)
    d = x - y
    m = (x + y) / 2
    bias = float(d.mean())
    sd = float(d.std(ddof=1))
    out = {
        "bias": bias,
        "sd": sd,
        "loa_low": bias - 1.96 * sd,
        "loa_high": bias + 1.96 * sd,
        "n": int(d.size),
    }
    if np.ptp(m) > 0:
        b1, b0 = np.polyfit(m, d, 1)
        res = d - (b0 + b1 * m)
        c1, c0 = np.polyfit(m, np.abs(res), 1)
        out["regression"] = {
            "bias_intercept": float(b0),
            "bias_slope": float(b1),
            "absres_intercept": float(c0),
            "absres_slope": float(c1),
        }
    return out


def regression_loa(ba: dict, mean_value: float) -> tuple[float, float]:
    """Regression-based 95% limits of agreement at a given mean score."""
    r = ba.get("regression")
    if r is None:
        raise ValueError("no regression fit (means had no spread)")
    centre = r["bias_intercept"] + r["bias_slope"] * mean_value
    spread = max(0.0, r["absres_intercept"] + r["absres_slope"] * mean_value) * math.sqrt(math.pi / 2)
    return centre - 1.96 * spread, centre + 1.96 * spread


def cumulative_agreement(a: ArrayLike, b: ArrayLike, max_units: int = 8) -> dict[int, float]:
    """Fraction of pairs with |a - b| <= N for N = 0..max_units."""
    x, y = _pair(a, b)
    d = np.abs(x - y)
    return {n: float((d <= n + 1e-9).mean()) for n in range(max_units + 1)}


def component_compensation(true_dmf: np.ndarray, est_dmf: np.ndarray, tol: int = 1, big: int = 2) -> dict:
    """How often a small total error hides larger component errors.

    Args:
        true_dmf, est_dmf: arrays of shape (n, 3) with D, M, F per radiograph.
    Returns the share with every component within +-tol and the share in which
    |total error| <= tol although some component is off by >= big.
    """
    t = np.asarray(true_dmf, dtype=float)
    e = np.asarray(est_dmf, dtype=float)
    if t.shape != e.shape or t.ndim != 2 or t.shape[1] != 3:
        raise ValueError("expected two (n, 3) arrays of D, M, F")
    comp_err = np.abs(e - t)
    tot_err = np.abs(e.sum(axis=1) - t.sum(axis=1))
    return {
        "all_components_within_tol": float((comp_err <= tol).all(axis=1).mean()),
        "total_within_tol_hiding_component_error": float(((tot_err <= tol) & (comp_err >= big).any(axis=1)).mean()),
        "n": int(t.shape[0]),
    }


def wilson_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n > 0")
    z = stats.norm.ppf(0.5 + level / 2)
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_ci(
    stat: Callable[..., float],
    *arrays: ArrayLike,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI of ``stat(*arrays)``, resampling rows jointly."""
    arrs = [np.asarray(a) for a in arrays]
    n = len(arrs[0])
    if any(len(a) != n for a in arrs):
        raise ValueError("arrays must have equal length")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = stat(*(a[idx] for a in arrs))
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def spearman_brown(reliability: float, k: float = 2) -> float:
    """Reliability of the mean of k parallel ratings (Spearman-Brown)."""
    if not 0 <= reliability <= 1:
        raise ValueError("reliability must be in [0, 1]")
    if k <= 0:
        raise ValueError("k must be > 0")
    return k * reliability / (1 + (k - 1) * reliability)


def correlation_ceiling(reference_reliability: float, estimator_reliability: float = 1.0) -> float:
    """Largest correlation attainable against an imperfect reference.

    Classical attenuation bound sqrt(rel_ref * rel_est); with a perfectly
    reliable estimator this is sqrt(rel_ref).
    """
    if not (0 <= reference_reliability <= 1 and 0 <= estimator_reliability <= 1):
        raise ValueError("reliabilities must be in [0, 1]")
    return math.sqrt(reference_reliability * estimator_reliability)


def agreement_report(est: ArrayLike, ref: ArrayLike, n_boot: int = 2000, seed: int = 42) -> dict:
    """ICC(2,1), Pearson r, MAE, Bland-Altman and cumulative agreement with CIs."""
    x, y = _pair(est, ref)
    ba = bland_altman(x, y)
    return {
        "n": int(x.size),
        "icc_a1": icc_a1(x, y),
        "icc_a1_ci": bootstrap_ci(icc_a1, x, y, n_boot=n_boot, seed=seed),
        "pearson_r": pearson(x, y),
        "mae": mae(x, y),
        "mae_ci": bootstrap_ci(mae, x, y, n_boot=n_boot, seed=seed),
        "bland_altman": ba,
        "cumulative": cumulative_agreement(x, y),
    }
