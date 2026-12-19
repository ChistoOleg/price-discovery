"""
Formal inference (src/inference.py).

Anticipates the standard referee/supervisor critique of the earlier draft
pipeline: regime and session comparisons were descriptive (means with
standard deviations) and the full-sample shares came with no sampling
uncertainty at all. This module adds both.

1. REGIME / SESSION TESTS — OLS of a per-window share on group dummies with
   Newey-West (HAC) standard errors. Windows are non-overlapping, so serial
   dependence is mild but not zero (volatility clusters); a small HAC lag
   covers it. The regression-with-dummies form is exactly a difference in
   means, but it produces a t-statistic and p-value instead of two numbers
   the reader has to eyeball.

2. BLOCK CONFIDENCE INTERVALS — the full sample is split into contiguous,
   non-overlapping blocks; shares are re-estimated per block; a t-interval
   across blocks gives the CI. Contiguous blocks respect the serial
   dependence of the data (a naive i.i.d. bootstrap over rows would not).
   This also doubles as a stability check: a leader whose block estimates
   swing wildly is a different finding from one pinned near a constant.

Caveat carried in the output rather than hidden: per-window and per-block
share estimates contain estimation error, so cross-group differences are
attenuated toward zero (errors-in-variables). A significant difference is
therefore conservative evidence FOR heterogeneity; an insignificant one is
weaker evidence AGAINST it.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import shares as shares_mod
import vecm

log = logging.getLogger("inference")

# Small-sample guards for HAC-based window tests (see regime_difference_test)
MIN_WINDOWS_FOR_HAC = 30
MIN_PER_GROUP = 5


def regime_difference_test(
    df: pd.DataFrame,
    metric: str,
    group_col: str = "vol_regime",
    groups: tuple[str, str] = ("high", "low"),
    hac_lags: int = 2,
    fe_col: str | None = None,
) -> dict:
    """H2-style test: mean(metric | groups[0]) - mean(metric | groups[1]).

    OLS on a dummy with HAC(hac_lags) standard errors and t-distribution
    p-values. HAC standard errors are badly biased downward in small samples:
    on 8 synthetic windows with NO true effect this test produced p < 0.001.
    It therefore refuses (returns NaN) below MIN_WINDOWS_FOR_HAC windows or
    MIN_PER_GROUP windows per group, instead of printing a confident number.

    fe_col adds fixed effects for a period label (e.g. contiguous segments),
    so high and low volatility are compared WITHIN the same period. Needed
    because the expanding-median labels are not balanced over time when
    volatility trends: "high" windows then cluster late in the sample, and a
    plain difference picks up any level shift in the share as a "volatility
    effect".
    """
    sub = df[df[group_col].isin(groups)]
    n0 = int((sub[group_col] == groups[0]).sum())
    n1 = int((sub[group_col] == groups[1]).sum())
    if len(sub) < MIN_WINDOWS_FOR_HAC or min(n0, n1) < MIN_PER_GROUP:
        return {"metric": metric, "diff_high_minus_low": np.nan,
                "hac_se": np.nan, "t": np.nan, "p": np.nan, "n": len(sub)}
    y = sub[metric].to_numpy(dtype=float)
    d = (sub[group_col].to_numpy() == groups[0]).astype(float)
    X = sm.add_constant(d)
    if fe_col is not None:
        levels = sorted(sub[fe_col].dropna().unique())
        fe = np.column_stack([(sub[fe_col] == lv).astype(float) for lv in levels[1:]])
        X = np.column_stack([X, fe])
    res = sm.OLS(y, X).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lags}, use_t=True
    )
    return {
        "metric": metric,
        "diff_high_minus_low": float(res.params[1]),
        "hac_se": float(res.bse[1]),
        "t": float(res.tvalues[1]),
        "p": float(res.pvalues[1]),
        "n": len(sub),
    }


def session_joint_test(df: pd.DataFrame, metric: str, hac_lags: int = 2) -> dict:
    """H3-style test: do mean shares differ across sessions at all?

    OLS on session dummies (first session as base); the reported p-value is
    the HAC-robust Wald test that all session coefficients are jointly zero.
    """
    sub = df[df["session"].notna()]
    sessions = sorted(sub["session"].unique())
    counts = sub["session"].value_counts()
    if (len(sessions) < 2 or len(sub) < MIN_WINDOWS_FOR_HAC
            or counts.min() < MIN_PER_GROUP):
        return {"metric": metric, "p_joint": np.nan, "n": len(sub),
                "sessions": sessions}
    dummies = np.column_stack(
        [(sub["session"] == s).astype(float) for s in sessions[1:]]
    )
    res = sm.OLS(sub[metric].to_numpy(dtype=float), sm.add_constant(dummies)).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lags}, use_t=True
    )
    return {
        "metric": metric,
        "p_joint": float(res.f_pvalue),  # robust Wald under the HAC cov
        "n": len(sub),
        "sessions": sessions,
    }


def block_confidence_intervals(
    logs: pd.DataFrame,
    k_ar_diff: int,
    n_blocks: int = 8,
    conf: float = 0.90,
) -> pd.DataFrame:
    """Per-venue CIs for IS midpoint and GG component share from contiguous
    non-overlapping blocks. Requires enough data per block to fit a VECM;
    blocks that fail numerically are dropped (and counted)."""
    T = len(logs)
    size = T // n_blocks
    if size < 50 * (k_ar_diff + 1):
        raise ValueError(f"blocks too short ({size} rows) for k={k_ar_diff}")

    est_is, est_cs, failed = [], [], 0
    for b in range(n_blocks):
        seg = logs.iloc[b * size : (b + 1) * size]
        try:
            out = vecm.fit(seg, k_ar_diff=k_ar_diff)
            res = shares_mod.information_shares(out)
        except Exception as exc:  # singular block: skip, don't die
            log.warning("block %d skipped: %r", b + 1, exc)
            failed += 1
            continue
        est_is.append(res.is_mid)
        est_cs.append(res.cs)

    k_ok = len(est_is)
    if k_ok < 3:
        raise ValueError(f"only {k_ok} usable blocks — cannot form a CI")
    tcrit = stats.t.ppf(0.5 + conf / 2, df=k_ok - 1)

    rows = []
    for i, name in enumerate(logs.columns):
        for label, arr in (("is_mid", np.array(est_is)), ("cs", np.array(est_cs))):
            m = arr[:, i].mean()
            se = arr[:, i].std(ddof=1) / np.sqrt(k_ok)
            rows.append(
                {
                    "venue": name.removeprefix("log_"),
                    "measure": label,
                    "mean": m,
                    f"ci{int(conf*100)}_lo": m - tcrit * se,
                    f"ci{int(conf*100)}_hi": m + tcrit * se,
                    "n_blocks": k_ok,
                    "blocks_failed": failed,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Structural stability — is the full-sample share a meaningful average?
# ---------------------------------------------------------------------------
# A full-sample VECM assumes constant alpha and Omega over the whole window.
# On a sample whose halves have different leaders it reports an average that
# describes neither half (synthetic demo: two halves at ~100% each -> full
# sample says 47/53). These tests decide whether the full-sample number can
# be the headline or whether the rolling series must be.
#
# Andrews (1993) sup-Wald critical values, one parameter, 15% trimming:
#   10%: 7.17   5%: 8.85   1%: 12.35   (Table I)
# A simulation of the limiting distribution, the supremum over [0.15, 0.85] of
# (B(pi) - pi B(1))^2 / (pi (1 - pi)) with 100,000 draws on an 8,000-step grid,
# gives 7.23 / 8.78 / 12.26, consistent with these.
# The scan below reports sup|t| = sqrt(sup-Wald), so the 5% threshold is
# sqrt(8.85) ~ 2.97 rather than the usual 1.96, because the break date is searched.
ANDREWS_SUPWALD_CV = {"10%": 7.17, "5%": 8.85, "1%": 12.35}


def segment_table(logs: pd.DataFrame, k_ar_diff: int, n_segments: int = 4) -> pd.DataFrame:
    """Descriptive: IS midpoint and GG share per contiguous segment."""
    size = len(logs) // n_segments
    rows = []
    for s in range(n_segments):
        seg = logs.iloc[s * size : (s + 1) * size]
        try:
            res = shares_mod.information_shares(vecm.fit(seg, k_ar_diff=k_ar_diff))
        except Exception as exc:  # singular segment: skip, don't die
            log.warning("segment %d skipped: %r", s + 1, exc)
            continue
        row = {"segment": s + 1, "start": seg.index[0], "end": seg.index[-1]}
        for i, nm in enumerate(logs.columns):
            v = nm.removeprefix("log_")
            row[f"is_mid_{v}"] = float(res.is_mid[i])
            row[f"cs_{v}"] = float(res.cs[i])
        rows.append(row)
    return pd.DataFrame(rows)


def trend_test(df: pd.DataFrame, metric: str, hac_lags: int = 2) -> dict:
    """Drift over the sample: OLS of the rolling share on standardized time,
    HAC SEs. Slope is the change per full sample (time scaled to [0, 1])."""
    y = df[metric].to_numpy(dtype=float)
    t = np.linspace(0.0, 1.0, len(y))
    res = sm.OLS(y, sm.add_constant(t)).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    return {"metric": metric, "slope_per_sample": float(res.params[1]),
            "t": float(res.tvalues[1]), "p": float(res.pvalues[1]), "n": len(y)}


def sup_wald_break_scan(
    df: pd.DataFrame, metric: str, trim: float = 0.15, hac_lags: int = 2
) -> dict:
    """Single unknown-date mean shift in a rolling share series.

    For every candidate split inside the trimmed range, compute the HAC t-stat
    of (mean after - mean before); report the largest |t| and its date.
    Compare sup|t|^2 to ANDREWS_SUPWALD_CV — the date was searched, so the
    standard-normal threshold does not apply.
    """
    y = df[metric].to_numpy(dtype=float)
    n = len(y)
    lo, hi = int(np.floor(trim * n)), int(np.ceil((1 - trim) * n))
    if hi - lo < 2 or lo < 2:
        return {"metric": metric, "sup_t": np.nan, "sup_wald": np.nan,
                "break_index": None, "break_date": None, "n": n}
    best_t, best_j = 0.0, None
    for j in range(lo, hi):
        d = np.zeros(n)
        d[j:] = 1.0
        res = sm.OLS(y, sm.add_constant(d)).fit(
            cov_type="HAC", cov_kwds={"maxlags": hac_lags})
        tj = float(res.tvalues[1])
        if abs(tj) > abs(best_t):
            best_t, best_j = tj, j
    sw = best_t ** 2
    verdict = ("break at 1%" if sw > ANDREWS_SUPWALD_CV["1%"]
               else "break at 5%" if sw > ANDREWS_SUPWALD_CV["5%"]
               else "break at 10%" if sw > ANDREWS_SUPWALD_CV["10%"]
               else "no evidence of a break")
    shift = float(y[best_j:].mean() - y[:best_j].mean())  # economic size
    return {"metric": metric, "sup_t": best_t, "sup_wald": sw, "shift": shift,
            "break_index": best_j, "break_date": df["start"].iloc[best_j],
            "verdict": verdict, "n": n}


# ---------------------------------------------------------------------------
# Offline selftest on the synthetic DGP
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import regimes
    import synthetic

    panel = synthetic.simulate_panel(n_obs=32_000)
    logs = panel[list(synthetic.LOG_COLS)]

    ci = block_confidence_intervals(logs, k_ar_diff=2, n_blocks=8)
    lead = ci[(ci.venue == "binance") & (ci.measure == "is_mid")].iloc[0]
    assert lead["ci90_lo"] > 0.5, f"leader CI should sit high: {lead.to_dict()}"
    assert (ci["ci90_lo"] <= ci["mean"]).all() and (ci["mean"] <= ci["ci90_hi"]).all()

    rng_c = np.random.default_rng(21)
    tiny = regimes.rolling_estimates(panel, window_s=3000, step_s=3000, k_ar_diff=2)
    assert np.isnan(regime_difference_test(tiny, "cs_binance")["t"]), "guard must refuse ~9 windows"
    long_panel = synthetic.simulate_panel(n_obs=120_000, seed=11)
    df = regimes.rolling_estimates(long_panel, window_s=2000, step_s=2000, k_ar_diff=2)
    t1 = regime_difference_test(df, "is_mid_binance")
    t2 = session_joint_test(df, "is_mid_binance")

    # Confound check: label "high" = second half of the sample and add a pure
    # level shift to the metric. The plain test must "find" an effect; with
    # period fixed effects it must disappear.
    conf = df.copy()
    half = len(conf) // 2
    conf["vol_regime"] = ["low"] * half + ["high"] * (len(conf) - half)
    conf.loc[conf.index[:half // 2], "vol_regime"] = "high"   # some overlap
    conf["y"] = np.r_[np.zeros(half), np.ones(len(conf) - half)] + rng_c.normal(0, 0.05, len(conf))
    conf["segment"] = (np.arange(len(conf)) >= half).astype(int)
    plain = regime_difference_test(conf, "y")
    within = regime_difference_test(conf, "y", fe_col="segment")
    assert plain["p"] < 0.01 and within["p"] > 0.05, (plain, within)
    # The DGP has NO true regime effect, so no assertion on p (it is ~uniform
    # under the null; demanding p > 0.05 would fail 1 run in 20 by design —
    # the same lesson as the ADF selftest). Check structure and finiteness.
    assert np.isfinite(t1["t"]) and 0.0 <= t1["p"] <= 1.0 and t1["n"] >= 30
    assert t2["n"] >= 30

    # Structural-break detectors against a KNOWN leader switch at row 30_000
    # of 60_000 (window 3000s -> break expected at window index ~10 of 20).
    brk = synthetic.simulate_panel(n_obs=60_000, leader_switch_at=30_000)
    dfb = regimes.rolling_estimates(brk, window_s=3000, step_s=3000, k_ar_diff=2)
    scan = sup_wald_break_scan(dfb, "is_mid_binance")
    assert scan["sup_wald"] > ANDREWS_SUPWALD_CV["1%"], f"break not detected: {scan}"
    assert abs(scan["break_index"] - 10) <= 1, f"break located at {scan['break_index']}, expected ~10"
    # Stable sample: the same scan must be far weaker (not asserting "no
    # break" — sup-Wald has size too — only that it is clearly separated).
    stable = synthetic.simulate_panel(n_obs=60_000)
    dfs = regimes.rolling_estimates(stable, window_s=3000, step_s=3000, k_ar_diff=2)
    scan_s = sup_wald_break_scan(dfs, "is_mid_binance")
    assert scan_s["sup_wald"] < scan["sup_wald"] / 4
    seg = segment_table(brk[list(synthetic.LOG_COLS)], k_ar_diff=2, n_segments=4)
    assert seg["is_mid_binance"].iloc[0] > 0.9 and seg["is_mid_binance"].iloc[-1] < 0.1
    tr = trend_test(dfb, "is_mid_binance")
    assert tr["slope_per_sample"] < -0.5, f"trend should be strongly negative: {tr}"
    print("inference selftest OK")
    print(f"  break scan: sup|t|={scan['sup_t']:.2f} at window {scan['break_index']} "
          f"({scan['verdict']}); stable sample sup|t|={scan_s['sup_t']:.2f}")
    print(f"  leader IS 90pct CI: [{lead['ci90_lo']:.4f}, {lead['ci90_hi']:.4f}]")
    print(f"  regime diff test: diff={t1['diff_high_minus_low']:.4f} "
          f"t={t1['t']:.2f} p={t1['p']:.3f}")
