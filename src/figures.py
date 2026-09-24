"""
Figures (src/figures.py).

Five plots, each built around the measure the headline claim rests on (the
Gonzalo-Granger component share), with the Hasbrouck information share shown
alongside as a range, never as a point:
  01 spreads           the raw phenomenon: cross-venue log-price spreads (bp)
  02 share bars        headline: component shares with 90% block CIs, IS as
                       the full range over Cholesky orderings
  03 rolling shares    component share (top) and IS midpoint (bottom) per window
  04 shares by vol     H2: component share by lagged-volatility regime
  05 shares by session H3: component share by UTC trading session

Every figure carries a caption footer (sample window, n, lag order,
conversion treatment, window length, run tag) set by run_analysis via
set_caption(), so a figure lifted out of context still says what it shows.

Matplotlib only, Agg backend (headless-safe: works under launchd/ssh).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shares import SharesResult
from synchronize import LOG_COLS

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
_SHORT = [c.removeprefix("log_") for c in LOG_COLS]
_CAPTION = ""

# UTC session definitions, stated on the H3 figure (must match regimes.SESSIONS)
_SESSION_NOTE = "Sessions (UTC): asia 00-08, europe 08-14, us 14-22, off 22-24"


def set_caption(text: str) -> None:
    """Metadata footer printed on every subsequent figure."""
    global _CAPTION
    _CAPTION = text


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if _CAPTION:
        fig.text(0.01, 0.01, _CAPTION, fontsize=6.5, color="0.35", ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_spreads(panel: pd.DataFrame, out_dir: Path = FIG_DIR,
                max_points: int = 200_000) -> Path:
    """Log-price spreads vs. the first venue, in basis points. These must
    look mean-reverting, not drifting: the eyeball version of cointegration."""
    base = LOG_COLS[0]
    # Seconds where any venue is stale (outages, and the first seconds after
    # a restart when one feed has resumed and another still carries an
    # hours-old price) are MASKED: otherwise the plot's most prominent
    # features are carried-forward flat lines and resume artefacts.
    spreads = pd.DataFrame(
        {c: 1e4 * (panel[base] - panel[c]) for c in LOG_COLS[1:]}, index=panel.index)
    if "stale_any" in panel:
        spreads[panel["stale_any"].to_numpy()] = np.nan
    n_masked = int(panel["stale_any"].sum()) if "stale_any" in panel else 0
    # ~1M points per line renders slowly and to no visual benefit
    step = max(1, len(spreads) // max_points)
    sub = spreads.iloc[::step]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for c in LOG_COLS[1:]:
        ax.plot(sub.index, sub[c], lw=0.5,
                label=f"{base.removeprefix('log_')} minus {c.removeprefix('log_')}")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("spread (basis points)")
    ax.set_title("Cross-venue log-price spreads"
                 + (f" ({n_masked:,} stale seconds masked)" if n_masked else ""))
    ax.legend(loc="upper right")
    return _save(fig, out_dir / "01_spreads.png")


def fig_share_bars(res: SharesResult, out_dir: Path = FIG_DIR,
                   ci: pd.DataFrame | None = None) -> Path:
    """Component share per venue (bar) with its 90% block CI, and the
    Hasbrouck IS range over all Cholesky orderings (thin line, midpoint dot)."""
    names = [n.removeprefix("log_") for n in res.names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.bar(x - 0.12, res.cs, width=0.36, color="C0",
           label="Gonzalo-Granger component share (full sample)")
    if ci is not None:
        sub = ci[ci["measure"] == "cs"].set_index("venue")
        lo_col = [c for c in sub.columns if c.endswith("_lo")][0]
        hi_col = [c for c in sub.columns if c.endswith("_hi")][0]
        lo = [float(sub.loc[n, lo_col]) for n in names]
        hi = [float(sub.loc[n, hi_col]) for n in names]
        ax.vlines(x - 0.12, lo, hi, color="black", lw=1.4)
        ax.hlines(lo + hi, np.r_[x, x] - 0.18, np.r_[x, x] - 0.06, color="black", lw=1.4)
        ax.plot([], [], color="black", lw=1.4, label="90% CI, 8 contiguous blocks")
    ax.vlines(x + 0.2, res.is_lower, res.is_upper, color="C1", lw=3, alpha=0.8,
              label="Hasbrouck IS: range over all venue orderings")
    ax.plot(x + 0.2, res.is_mid, "o", color="C1", ms=5)
    ax.set_xticks(x, names)
    ax.set_ylabel("share of price discovery (0 to 1)")
    # component shares are not constrained to [0, 1]; never clip a CI silently
    floor = min([0.0] + ([v - 0.05 for v in lo] if ci is not None else [])
                + [float(v) - 0.05 for v in res.cs])
    ax.set_ylim(min(0.0, floor), 1.05)
    if floor < 0:
        ax.axhline(0, color="grey", lw=0.6)
    ax.set_title("Price-discovery shares by venue")
    ax.legend(loc="upper left", fontsize=8)
    return _save(fig, out_dir / "02_share_bars.png")


def fig_rolling(df: pd.DataFrame, out_dir: Path = FIG_DIR,
                break_date=None, break_label: str | None = None) -> Path:
    """Rolling component share (top, the headline measure) and IS midpoint
    (bottom). A break date from the sup-Wald scan is drawn with per-side means."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    # Insert a NaN row wherever consecutive windows are further apart than
    # 1.5 steps (skipped windows, outages), so lines do not bridge the gaps.
    d = df.sort_values("start").reset_index(drop=True)
    gaps = d["start"].diff() > 1.5 * d["start"].diff().median()
    d["_gap"] = False
    if gaps.any():
        # rows carrying only a timestamp: every other column becomes NaN
        fill = pd.DataFrame({"start": d.loc[gaps, "start"] - pd.Timedelta(seconds=1), "_gap": True})
        d = pd.concat([d, fill], ignore_index=True).sort_values("start").reset_index(drop=True)
    d["_gap"] = d["_gap"].astype(bool)
    block = d["_gap"].cumsum()  # contiguous stretches between gaps
    ylim = (-0.1, 1.1)
    for ax, meas, ylab in ((axes[0], "cs", "component share"),
                           (axes[1], "is_mid", "IS midpoint")):
        clipped = 0
        for i, nm in enumerate(_SHORT):
            y = d[f"{meas}_{nm}"]
            clipped += int(((y < ylim[0]) | (y > ylim[1])).sum())
            ax.plot(d["start"], y, marker=".", ms=2.5, lw=0.4, alpha=0.35, color=f"C{i}")
            # smooth each contiguous stretch on its own: never across a gap
            smooth = y.groupby(block).transform(
                lambda v: v.rolling(12, center=True, min_periods=6).median())
            smooth[d["_gap"]] = np.nan
            ax.plot(d["start"], smooth, lw=1.8, color=f"C{i}", label=nm)
        if clipped:
            ax.text(0.01, 0.03, f"{clipped} window estimates outside the axis range not shown",
                    transform=ax.transAxes, fontsize=7, color="0.35")
        if break_date is not None:
            ax.axvline(break_date, color="black", ls="--", lw=1.0,
                       label=break_label or "estimated break")
            left, right = df["start"] < break_date, df["start"] >= break_date
            for nm in _SHORT:
                for mask, a, b in ((left, df["start"].min(), break_date),
                                   (right, break_date, df["start"].max())):
                    if mask.any():
                        ax.hlines(df.loc[mask, f"{meas}_{nm}"].mean(), a, b,
                                  lw=1.2, alpha=0.6, colors="grey")
        ax.set_ylabel(ylab)
        ax.set_ylim(*ylim)
        ax.axhline(0, color="grey", lw=0.5)
    axes[0].legend(loc="upper right", fontsize=8, ncol=4)
    axes[0].set_title("Rolling price-discovery shares: dots = one window, "
                      "lines = 12-window centred median (display only)", fontsize=10)
    axes[1].set_xlabel("window start (UTC)")
    return _save(fig, out_dir / "03_rolling_shares.png")


def _grouped_bars(df: pd.DataFrame, by: str, title: str, path: Path,
                  measure: str = "cs", note: str | None = None) -> Path:
    groups = sorted(g for g in df[by].dropna().unique() if g != "n/a")
    x = np.arange(len(_SHORT))
    width = 0.8 / max(len(groups), 1)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for i, g in enumerate(groups):
        sub = df[df[by] == g]
        means = [sub[f"{measure}_{nm}"].mean() for nm in _SHORT]
        # standard error of the mean across windows, not the raw std
        ses = [np.nan_to_num(sub[f"{measure}_{nm}"].std() / np.sqrt(len(sub))) for nm in _SHORT]
        ax.bar(x + i * width, means, width, yerr=ses, capsize=4, label=f"{g} (n={len(sub)} windows)")
    ax.set_xticks(x + width * (len(groups) - 1) / 2, _SHORT)
    label = "component share" if measure == "cs" else "IS midpoint"
    ax.set_ylabel(f"mean {label} across windows (± 1 s.e.)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    if note:
        ax.text(0.99, 0.97, note, transform=ax.transAxes, ha="right", va="top",
                fontsize=7, color="0.35")
    return _save(fig, path)


def fig_by_vol(df: pd.DataFrame, out_dir: Path = FIG_DIR) -> Path:
    return _grouped_bars(df, "vol_regime",
                         "Component share by volatility regime (H2)",
                         out_dir / "04_shares_by_vol.png",
                         note="Regime = previous window's realized vol vs. expanding median")


def fig_by_session(df: pd.DataFrame, out_dir: Path = FIG_DIR) -> Path:
    return _grouped_bars(df, "session",
                         "Component share by trading session (H3)",
                         out_dir / "05_shares_by_session.png", note=_SESSION_NOTE)


if __name__ == "__main__":
    import tempfile

    import inference
    import regimes
    import shares as shares_mod
    import synthetic
    import vecm as vecm_mod

    assert _SESSION_NOTE.count("-") == 4 and regimes.SESSIONS == {
        "asia": (0, 8), "europe": (8, 14), "us": (14, 22), "off": (22, 24)}, \
        "session note on the H3 figure is out of sync with regimes.SESSIONS"

    panel = synthetic.simulate_panel(n_obs=30_000)
    logs = panel[list(LOG_COLS)]
    out = vecm_mod.fit(logs, k_ar_diff=2)
    res = shares_mod.information_shares(out)
    ci = inference.block_confidence_intervals(logs, k_ar_diff=2, n_blocks=8)
    df = regimes.rolling_estimates(panel, window_s=3000, step_s=3000)
    set_caption("SYNTHETIC selftest caption | k=2 | tag=selftest")

    out_panel = panel.copy()
    out_panel.iloc[10_000:14_000, :3] = out_panel.iloc[9_999, :3].to_numpy()  # LOCF outage
    out_panel.iloc[10_000:14_005, out_panel.columns.get_loc("stale_any")] = True
    gap_df = df.drop(index=df.index[3:5])                                        # skipped windows

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        made_gap = [fig_spreads(out_panel, d / "g"), fig_rolling(gap_df, d / "g")]
        assert all(p.exists() for p in made_gap)
        made = [fig_spreads(panel, d), fig_share_bars(res, d, ci=ci), fig_share_bars(res, d),
                fig_rolling(df, d), fig_rolling(df, d, break_date=df["start"].iloc[4]),
                fig_by_vol(df, d), fig_by_session(df, d)]
        assert all(p.exists() and p.stat().st_size > 5_000 for p in made)
    print("figures selftest OK —", len(made), "figures rendered")
