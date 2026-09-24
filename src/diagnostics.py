"""
Phase 3 — stationarity & cointegration diagnostics (src/diagnostics.py).

Confirms the two facts the whole framework rests on:
  1. Each log price is I(1): non-stationary in levels (ADF fails to reject),
     stationary in first differences (ADF rejects).
  2. The system has cointegration rank n-1 (Johansen): with n venues and one
     asset there is exactly ONE common stochastic trend — the efficient
     price. If Johansen disagrees, something upstream is wrong (usually the
     USDT conversion or a staleness problem), not the theory.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.vector_ar.vecm import coint_johansen


def adf_table(logs: pd.DataFrame, max_rows: int = 50_000) -> pd.DataFrame:
    """ADF p-values in levels and first differences for each series.

    Expected pattern for I(1): p_level HIGH (fail to reject unit root),
    p_diff ~ 0 (differences stationary).

    PERFORMANCE: adfuller(autolag="AIC") on ~2M rows picks a max lag in the
    hundreds and fits hundreds of huge regressions — effectively hangs. A
    unit root is a property of the process, not of the sampling frequency,
    so the test runs on an evenly spaced subsample of at most `max_rows`
    (~1-minute grid on a 4-week sample). The step used is reported.
    """
    step = max(1, len(logs) // max_rows)
    sub = logs.iloc[::step]
    rows = []
    for c in sub.columns:
        with warnings.catch_warnings():  # statsmodels 0.15 return-type notice, harmless
            warnings.simplefilter("ignore", FutureWarning)
            p_level = adfuller(sub[c].dropna(), regression="c", autolag="AIC")[1]
            p_diff = adfuller(sub[c].diff().dropna(), regression="c", autolag="AIC")[1]
        rows.append(
            {
                "series": c,
                "adf_p_level": p_level,
                "adf_p_diff": p_diff,
                "looks_I1": (p_level > 0.05) and (p_diff < 0.05),
                "sampling_step_s": step,
            }
        )
    return pd.DataFrame(rows)


def johansen_rank(logs: pd.DataFrame, k_ar_diff: int) -> dict:
    """Sequential Johansen trace procedure at the 95% level.

    Test H0: rank <= r for r = 0, 1, ...; the selected rank is the first r
    at which H0 is NOT rejected. det_order=0 includes a constant term,
    matching the VECM's 'co' deterministic (venue spreads can have a small
    non-zero mean from fee/latency differentials).
    """
    x = logs.to_numpy()
    n = x.shape[1]
    # coint_johansen can return eigenvalues with ~1e-17 imaginary parts on
    # near-collinear prices; it then warns when casting to real. Harmless:
    # vecm.fit's own symmetric eigen-solve reproduces these trace stats to 1e-12.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = coint_johansen(x, det_order=0, k_ar_diff=k_ar_diff)

    table = []
    rank = n  # if every H0 is rejected, full rank
    for r in range(n):
        stat, cv95 = float(res.lr1[r]), float(res.cvt[r, 1])
        reject = stat > cv95
        table.append(
            {"H0: rank <=": r, "trace_stat": stat, "crit_95": cv95, "reject": reject}
        )
        if not reject:
            rank = r
            break
    return {"selected_rank": rank, "expected_rank": n - 1,
            "table": pd.DataFrame(table)}


def latency_table(raw_root: Path | None = None) -> pd.DataFrame:
    """Receipt-minus-exchange latency (ms) per venue that timestamps its feed.

    Quantifies the systematic latency asymmetry a single local clock cannot
    see: a venue whose frames arrive consistently later looks mechanically
    like a follower. Report p50/p90/p99 alongside the shares; differences
    well below the sampling interval are absorbed by the grid.
    LIMITATION: Binance spot sends no event time, so its leg's latency is
    unmeasurable here and stays a documented residual caveat.
    """
    from synchronize import DATA_RAW  # local import: avoid cycle at module load

    root = DATA_RAW if raw_root is None else raw_root
    rows = []
    for venue in ("coinbase", "kraken", "kraken_usdtusd"):
        files = sorted((root / venue).rglob("*.parquet"))
        if not files:
            continue
        df = pd.concat(
            (pd.read_parquet(f, columns=["recv_ts_ns", "exch_ts_ns"]) for f in files),
            ignore_index=True,
        ).dropna()
        lat_ms = (df["recv_ts_ns"] - df["exch_ts_ns"]) / 1e6
        rows.append(
            {
                "venue": venue,
                "n": len(lat_ms),
                "lat_ms_p50": lat_ms.quantile(0.50),
                "lat_ms_p90": lat_ms.quantile(0.90),
                "lat_ms_p99": lat_ms.quantile(0.99),
                "neg_frac": float((lat_ms < 0).mean()),  # clock skew indicator
            }
        )
    return pd.DataFrame(rows)


def lead_lag_xcorr(logs: pd.DataFrame, max_lag: int = 10) -> pd.DataFrame:
    """Naive baseline: cross-correlation of 1s returns at leads and lags.

    For each ordered venue pair (i, j), find the lag k maximizing
    corr(r_i[t], r_j[t+k]). peak_lag_s > 0 means venue i's returns tend to
    PRECEDE venue j's — the simplest possible lead-lag evidence, no model.

    Role: the classical benchmark the VECM machinery must agree with
    qualitatively. If Hasbrouck/GG crown a leader that plain cross-
    correlations contradict, distrust the model before trusting the result.
    """
    r = logs.diff().dropna().to_numpy()
    cols = list(logs.columns)
    rows = []
    for i in range(len(cols)):
        for j in range(len(cols)):
            if i == j:
                continue
            best_lag, best_c = 0, -np.inf
            for k in range(-max_lag, max_lag + 1):
                if k >= 0:
                    c = np.corrcoef(r[: len(r) - k or None, i], r[k:, j])[0, 1]
                else:
                    c = np.corrcoef(r[-k:, i], r[: len(r) + k, j])[0, 1]
                if c > best_c:
                    best_c, best_lag = c, k
            rows.append(
                {
                    "i": cols[i].removeprefix("log_"),
                    "j": cols[j].removeprefix("log_"),
                    "peak_lag_s": best_lag,
                    "peak_corr": best_c,
                    "corr_lag0": float(np.corrcoef(r[:, i], r[:, j])[0, 1]),
                }
            )
    return pd.DataFrame(rows)


def noise_table(logs: pd.DataFrame) -> pd.DataFrame:
    """Transitory noise per venue from 1s returns (Roll 1984 logic).

    For a random-walk price observed with i.i.d. noise, the first-order
    autocovariance of returns equals -Var(noise). More negative rho1 means a
    noisier series. Relevant because the component share rewards QUIET
    venues regardless of who leads; Coinbase's trade-triggered feed never
    records quotes that flicker and revert without a trade, which makes it
    mechanically quieter at 1s than the quote-triggered Binance and Kraken
    feeds. LOCF flat stretches (outages) shrink autocovariances toward zero.

    rho1 MIXES TWO OPPOSITE SIGNALS: transitory noise pushes it negative,
    while slow partial adjustment toward other venues (the follower
    signature) pushes it positive. noise_std_bp is therefore a LOWER bound
    on noise, and a positive rho1 means sluggishness dominates at 1s.
    """
    r = logs.diff().dropna()
    rows = []
    for c in r.columns:
        x = r[c].to_numpy()
        x0, x1 = x[1:], x[:-1]
        cov1 = float(np.mean((x0 - x0.mean()) * (x1 - x1.mean())))
        rows.append({
            "venue": c.removeprefix("log_"),
            "ret_std_bp": 1e4 * float(x.std()),
            "rho1": float(np.corrcoef(x0, x1)[0, 1]),
            "noise_std_bp": 1e4 * float(np.sqrt(max(0.0, -cov1))),
            "zero_return_share": float((x == 0).mean()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Offline selftest against the synthetic DGP (known rank n-1 = 2)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import synthetic

    panel = synthetic.simulate_panel(n_obs=20_000)
    logs = panel[list(synthetic.LOG_COLS)]

    adf = adf_table(logs)
    # NOTE ON THE ASSERTION: a TRUE random walk still gets rejected by the
    # ADF test ~5% of the time at the 5% level — that is what "5% size"
    # means. A selftest demanding p_level > 0.05 on simulated walks would
    # therefore fail for ~1 seed in 7 (3 series). Robust criterion instead:
    # differences must be decisively stationary, levels must not be
    # DECISIVELY stationary (p > 0.01). Real-data interpretation belongs to
    # the human reading the table, not a hard threshold.
    assert (adf["adf_p_diff"] < 0.05).all(), f"diffs must be stationary:\n{adf}"
    assert (adf["adf_p_level"] > 0.01).all(), f"levels look too stationary:\n{adf}"

    joh = johansen_rank(logs, k_ar_diff=2)
    assert joh["selected_rank"] == 2, f"expected rank 2, got {joh['selected_rank']}"

    # Independent random walks: no cointegration -> rank 0
    rng = np.random.default_rng(1)
    rw = pd.DataFrame(np.cumsum(rng.normal(size=(20_000, 3)), axis=0),
                      columns=["a", "b", "c"])
    joh0 = johansen_rank(rw, k_ar_diff=2)
    assert joh0["selected_rank"] == 0, f"expected rank 0, got {joh0['selected_rank']}"
    # (a) pure noise: random walk + iid noise sd 1bp -> Roll recovers ~1bp
    rng = np.random.default_rng(5)
    mw = np.cumsum(rng.normal(0, 1e-4, 200_000))
    nz = noise_table(pd.DataFrame({"log_x": mw + rng.normal(0, 1e-4, 200_000)}))
    assert nz["rho1"].iloc[0] < -0.2 and abs(nz["noise_std_bp"].iloc[0] - 1.0) < 0.05, nz
    # (b) partial adjustment: synthetic followers are SMOOTH, rho1 > 0, while
    #     the random-walk leader sits at ~0 — the opposite sign to noise
    nt = noise_table(logs)
    assert abs(nt["rho1"].iloc[0]) < 0.02 and (nt["rho1"].iloc[1:] > 0.03).all(), nt
    print("diagnostics selftest OK — ranks:", joh["selected_rank"], joh0["selected_rank"])
