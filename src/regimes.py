"""
Regime and session heterogeneity (src/regimes.py).

Turns the one full-sample answer into a time series of answers: the VECM and
both share measures are re-estimated on rolling windows, and each window is
labelled by (a) a volatility regime and (b) the trading session it starts in.

Two design rules:

  * No look-ahead: a window's volatility regime is defined by the previous
    window's realised volatility (rvol_past = rvol.shift(1)), never its own.
    Splitting on contemporaneous volatility would condition on information
    revealed inside the window being explained.

  * No pooling across gaps: windows are estimated separately and their share
    estimates compared across labels. Concatenating non-contiguous high-vol
    segments into one VECM would create dynamics across the joins.

Windows with too little data or too much staleness are skipped, because a
frozen venue looks like a leader and no estimate is better than a corrupted
one.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import shares
import vecm
from synchronize import LOG_COLS

log = logging.getLogger("regimes")

# UTC-hour buckets for the session split (H3). Crypto trades 24/7, so these
# label which regional liquidity is most active, not open/close times.
SESSIONS = {"asia": (0, 8), "europe": (8, 14), "us": (14, 22), "off": (22, 24)}


def session_of(hour: int) -> str:
    for name, (lo, hi) in SESSIONS.items():
        if lo <= hour < hi:
            return name
    return "off"


def rolling_estimates(
    panel: pd.DataFrame,
    window_s: int = 3600,
    step_s: int = 3600,
    k_ar_diff: int = 2,
    min_frac: float = 0.9,
    max_stale_frac: float = 0.2,
) -> pd.DataFrame:
    """One row per successfully estimated window.

    Columns: start, n_obs, stale_frac, rvol, rvol_past, vol_regime, session,
    is_mid_<venue>, cs_<venue>.
    """
    short = [c.removeprefix("log_") for c in LOG_COLS]
    starts = pd.date_range(
        panel.index[0],
        panel.index[-1] - pd.Timedelta(seconds=window_s),
        freq=f"{step_s}s",
    )
    rows, skipped = [], 0
    for st in starts:
        sub = panel.loc[st : st + pd.Timedelta(seconds=window_s - 1)]
        stale_frac = float(sub["stale_any"].mean()) if len(sub) else 1.0
        if len(sub) < min_frac * window_s or stale_frac > max_stale_frac:
            skipped += 1
            continue
        logs = sub[list(LOG_COLS)]
        try:
            out = vecm.fit(logs, k_ar_diff=k_ar_diff)
            res = shares.information_shares(out)
        except Exception as exc:  # singular window etc: skip, don't die
            log.debug("window %s skipped: %r", st, exc)
            skipped += 1
            continue
        row = {
            "start": st,
            "n_obs": len(sub),
            "stale_frac": stale_frac,
            # this window's own realized vol (1s log returns) averaged across
            # venues, so one stale leg cannot distort the state variable;
            # it becomes the next window's regime label via shift(1) below
            "rvol": float(logs.diff().std().mean()),
            "session": session_of(st.hour),
        }
        for i, nm in enumerate(short):
            row[f"is_mid_{nm}"] = float(res.is_mid[i])
            row[f"cs_{nm}"] = float(res.cs[i])
        rows.append(row)

    df = pd.DataFrame(rows)
    log.info("rolling: %d windows estimated, %d skipped", len(df), skipped)
    if df.empty:
        return df

    df["rvol_past"] = df["rvol"].shift(1)  # predetermined state variable
    # Threshold via an expanding median: the high/low label for window t uses
    # only volatilities observed up to t. A full-sample median would leak the
    # future into the threshold; the leak would be mild for descriptive work,
    # but the expanding median keeps the no-look-ahead rule exact. The cost is
    # noisy early labels while the median settles.
    # shift(1) points to the previous estimated window, so across a skipped
    # window the lag is longer than one step. That is acceptable for a
    # slow-moving state variable.
    med = df["rvol_past"].expanding().median()
    df["vol_regime"] = np.where(df["rvol_past"] > med, "high", "low")
    df.loc[df["rvol_past"].isna(), "vol_regime"] = "n/a"  # first window
    return df


def summarize(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Mean shares by volatility regime (H2) and by session (H3)."""
    metric_cols = [c for c in df.columns if c.startswith(("is_mid_", "cs_"))]
    by_vol = (
        df[df["vol_regime"] != "n/a"]
        .groupby("vol_regime")[metric_cols]
        .agg(["mean", "std", "count"])
    )
    by_session = df.groupby("session")[metric_cols].agg(["mean", "std", "count"])
    return {"by_vol_regime": by_vol, "by_session": by_session}


# ---------------------------------------------------------------------------
# Offline selftest on the synthetic DGP
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import synthetic

    logging.basicConfig(level=logging.INFO)
    panel = synthetic.simulate_panel(n_obs=30_000)
    df = rolling_estimates(panel, window_s=3000, step_s=3000, k_ar_diff=2)
    assert len(df) >= 8, f"expected >=8 windows, got {len(df)}"
    assert (df["is_mid_binance"] > 0.5).all(), "leader should dominate every window"
    assert set(df["vol_regime"]) <= {"high", "low", "n/a"}
    s = summarize(df)
    assert "by_vol_regime" in s and "by_session" in s
    print("regimes selftest OK — windows:", len(df),
          "| mean leader IS:", round(df["is_mid_binance"].mean(), 4))
