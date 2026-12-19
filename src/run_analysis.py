"""
Pipeline orchestrator (src/run_analysis.py): the whole analysis in one command.

    python run_analysis.py --synthetic                # full dry run, no data needed
    python run_analysis.py --synthetic --break-demo   # dry run with a leader switch
    python run_analysis.py                            # real data from data/raw/
    python run_analysis.py --lags 60                  # lag-length robustness (30/60/120)
    python run_analysis.py --no-usdt-conversion       # raw BTCUSDT (a bound: peg not stationary)
    python run_analysis.py --usdt-smooth 900          # trailing-median USDT/USD conversion
    python run_analysis.py --window 7200 --stale 5 --tag k60   # tag output files

Flow: build panel -> naive lead-lag baseline -> ADF -> Johansen -> full-sample
VECM -> IS/CS shares + block CIs -> rolling windows -> structural stability
(segments, trend, sup-Wald break scan) -> regime/session tests -> figures.

Headline policy: the full-sample share is only the headline if the rolling
series shows no break at the 5% level. Otherwise the headline is the per-
regime picture (segment table + rolling figure with the break marked), and
the full-sample number is reported as what it is, an average across regimes.

Outputs: results/<tag>_*.csv, figures/<tag>_*.png, data/processed/panel.parquet.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import diagnostics
import figures
import inference
import regimes
import shares
import synchronize
import synthetic
import vecm
from synchronize import LOG_COLS

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

log = logging.getLogger("run")


def shares_frame(res: shares.SharesResult) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "venue": [n.removeprefix("log_") for n in res.names],
            "gg_component_share": res.cs,
            "is_lower": res.is_lower,
            "is_mid": res.is_mid,
            "is_upper": res.is_upper,
            "is_mean_all_orderings": res.is_mean,
        }
    )


def _fmt(x):
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true",
                    help="run on the simulated DGP instead of collected data")
    ap.add_argument("--break-demo", action="store_true",
                    help="(with --synthetic) leader switches mid-sample")
    ap.add_argument("--window", type=int, default=3600,
                    help="rolling window length in seconds (default 3600)")
    ap.add_argument("--maxlags", type=int, default=10,
                    help="max k_ar_diff considered by AIC (default 10)")
    ap.add_argument("--lags", type=int, default=None,
                    help="fix k_ar_diff directly (overrides AIC) — use for the lag sweep")
    ap.add_argument("--stale", type=float, default=5.0,
                    help="staleness threshold in seconds (default 5)")
    ap.add_argument("--no-usdt-conversion", action="store_true",
                    help="use raw BTCUSDT for the Binance leg (robustness run)")
    ap.add_argument("--usdt-smooth", type=int, default=0,
                    help="trailing-median window (s) for the USDT/USD conversion; 0 = off")
    ap.add_argument("--segments", type=int, default=4,
                    help="contiguous segments for the stability table (default 4)")
    ap.add_argument("--tag", type=str, default="main",
                    help="prefix for result/figure files so runs do not overwrite")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = lambda name: RESULTS_DIR / f"{args.tag}_{name}"
    fig_dir = figures.FIG_DIR / args.tag

    # ---- Panel ---------------------------------------------------------
    if args.synthetic:
        n_obs = 60_000 if args.break_demo else 30_000
        log.info("SYNTHETIC MODE — leader = binance by construction%s",
                 ", switching to coinbase mid-sample" if args.break_demo else "")
        panel = synthetic.simulate_panel(
            n_obs=n_obs, leader_switch_at=n_obs // 2 if args.break_demo else None)
    else:
        panel = synchronize.build_panel(stale_after_s=args.stale,
                                        convert_usdt=not args.no_usdt_conversion,
                                        usdt_smooth_s=args.usdt_smooth)
        synchronize.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(synchronize.DATA_PROCESSED / f"{args.tag}_panel.parquet")
    logs = panel[list(LOG_COLS)]
    print(f"\npanel: {len(logs):,} rows  |  stale_any {100*panel['stale_any'].mean():.2f}%")

    # ---- Classical baseline: naive lead-lag cross-correlations ----------
    xc = diagnostics.lead_lag_xcorr(logs, max_lag=10)
    print("\n=== Naive lead-lag baseline (peak_lag_s > 0: i precedes j) ===")
    print(xc.to_string(index=False, float_format=_fmt))
    xc.to_csv(out("lead_lag_baseline.csv"), index=False)

    # ---- Diagnostics ---------------------------------------------------
    adf = diagnostics.adf_table(logs)
    print("\n=== ADF (expect I(1): high p in levels, ~0 in diffs) ===")
    print(adf.to_string(index=False, float_format=_fmt))
    adf.to_csv(out("adf.csv"), index=False)

    k = args.lags if args.lags is not None else vecm.choose_k_ar_diff(logs, maxlags=args.maxlags)
    joh = diagnostics.johansen_rank(logs, k_ar_diff=k)
    print(f"\n=== Johansen (k_ar_diff={k}{' fixed' if args.lags else ' by AIC'}) — "
          f"expected rank {joh['expected_rank']} ===")
    print(joh["table"].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"selected rank: {joh['selected_rank']}")
    if joh["selected_rank"] != joh["expected_rank"]:
        log.warning(
            "Johansen rank %d != expected %d — proceeding with n-1 per the "
            "one-asset theory (note: at millions of rows the test rejects for "
            "economically trivial deviations; read the eigenvalues, not just p)",
            joh["selected_rank"], joh["expected_rank"],
        )

    # ---- Full-sample VECM and shares -----------------------------------
    fit = vecm.fit(logs, k_ar_diff=k)
    res = shares.information_shares(fit)

    # Identifying assumption: one efficient price shared one-for-one, i.e.
    # cointegrating vectors of the form p_i - p_j. Under the Phillips
    # normalisation (top block of beta = I) the last row should be ~ -1.
    last = LOG_COLS[-1].removeprefix("log_")
    slopes = {LOG_COLS[i].removeprefix("log_"): float(fit.beta[-1, i]) for i in range(fit.coint_rank)}
    print(f"\n=== Identification check: cointegrating slopes on log_{last} (expect -1) ===")
    for v, b in slopes.items():
        print(f"  log_{v} - {abs(b):.4f} * log_{last}   (deviation from one-for-one: {b + 1:+.4f})")
    pd.DataFrame([{"venue": v, "slope_on_" + last: b} for v, b in slopes.items()]).to_csv(
        out("cointegrating_slopes.csv"), index=False)
    sf = shares_frame(res)
    print("\n=== Full-sample price-discovery shares ===")
    print(sf.to_string(index=False, float_format=_fmt))
    sf.to_csv(out("shares_full_sample.csv"), index=False)
    width = float((res.is_upper - res.is_lower).mean())
    print(f"mean IS bound width: {width:.4f} "
          f"(wide bounds -> correlated innovations at this grid; see lag/frequency sweeps)")

    ci = None
    try:
        ci = inference.block_confidence_intervals(logs, k_ar_diff=k, n_blocks=8)
        print("\n=== Block-subsample 90% CIs (8 contiguous blocks) ===")
        print(ci.to_string(index=False, float_format=_fmt))
        ci.to_csv(out("shares_block_ci.csv"), index=False)
    except ValueError as e:
        log.warning("block CIs skipped: %s", e)

    # ---- Noise-robust leadership: Putnins (2013) ILS, pairwise -----------
    nt = diagnostics.noise_table(logs)
    print("\n=== Transitory noise per venue (1s returns; more negative rho1 = noisier) ===")
    print(nt.to_string(index=False, float_format=_fmt))
    nt.to_csv(out("noise_table.csv"), index=False)
    il = shares.information_leadership_pairwise(logs, k_ar_diff=k)
    print("\n=== Information leadership share, pairwise (Putnins 2013) ===")
    print("CS rewards quieter venues; ILS combines IS and CS so relative noise")
    print("cancels. Leader identified only if the ILS range excludes 0.5.")
    print(il.to_string(index=False, float_format=_fmt))
    il.to_csv(out("ils_pairwise.csv"), index=False)

    # ---- Rolling windows -----------------------------------------------
    # A window must hold comfortably more rows than the estimator's minimum
    # (10 x (n*k+1)) or every window is skipped and the stability/regime
    # sections silently vanish, which is easy to hit at --lags 60/120.
    n_venues = logs.shape[1]
    min_window = 12 * (n_venues * k + 1) + k
    window_s = args.window
    if window_s < min_window:
        log.warning("--window %d too short for k=%d (needs >= %d rows); "
                    "using %d", window_s, k, min_window, min_window)
        window_s = min_window
    df = regimes.rolling_estimates(
        panel, window_s=window_s, step_s=window_s, k_ar_diff=k
    )
    figures.set_caption(
        f"{'SYNTHETIC ' if args.synthetic else ''}sample {logs.index[0]:%Y-%m-%d %H:%M} to "
        f"{logs.index[-1]:%Y-%m-%d %H:%M} UTC, {len(logs):,} 1s obs | VECM k={k}, rank 2 | "
        f"USDT conversion: "
        + ("none" if args.no_usdt_conversion else
           (f"{args.usdt_smooth}s trailing median" if args.usdt_smooth else "raw quote"))
        + f" | rolling windows {window_s}s | tag={args.tag}"
    )
    made = [figures.fig_spreads(panel, fig_dir), figures.fig_share_bars(res, fig_dir, ci=ci)]
    if len(df) < 4:
        log.warning("only %d rolling windows — stability, H2 and H3 need more data", len(df))
        print("\nfigures written:", *[f"  {p}" for p in made], sep="\n")
        return
    df.to_csv(out("rolling_windows.csv"), index=False)

    # ---- Structural stability: can the full-sample number be the headline?
    print("\n=== Structural stability ===")
    seg = inference.segment_table(logs, k_ar_diff=k, n_segments=args.segments)
    print(f"IS midpoint by contiguous segment ({args.segments} segments):")
    print(seg.drop(columns=["start", "end"]).to_string(index=False, float_format=_fmt))
    seg.to_csv(out("segment_table.csv"), index=False)

    # Tested on both measures, component share first: the headline claim rests
    # on it, so stability has to be shown for it, not only for IS midpoints.
    stab_rows, break_date, break_label = [], None, None
    metrics = [f"{meas}_{c.removeprefix('log_')}" for meas in ("cs", "is_mid") for c in LOG_COLS]
    for m in metrics:
        tr = inference.trend_test(df, m)
        sc = inference.sup_wald_break_scan(df, m)
        stab_rows.append({
            "metric": m, "trend_slope": tr["slope_per_sample"], "trend_t": tr["t"],
            "trend_p": tr["p"], "sup_t": sc["sup_t"], "sup_wald": sc["sup_wald"],
            "shift": sc.get("shift", float("nan")), "break_date": sc["break_date"],
            "verdict": sc.get("verdict", "n/a"),
        })
    st = pd.DataFrame(stab_rows)
    print("\nTrend (HAC) and sup-Wald single-break scan on rolling shares, both measures "
          f"(Andrews 5% cv = {inference.ANDREWS_SUPWALD_CV['5%']}; "
          f"{len(metrics)} series, so ~{1 - 0.95 ** len(metrics):.0%} chance of one false 5% flag):")
    print(st.to_string(index=False, float_format=_fmt))
    st.to_csv(out("stability_tests.csv"), index=False)

    if st["sup_wald"].isna().all():
        print(f"(break scan needs more windows than {len(df)} to form a trimmed split; "
              "it activates automatically on longer samples)")
    broken = st[st["sup_wald"] > inference.ANDREWS_SUPWALD_CV["5%"]]
    if len(broken):
        top = broken.sort_values("sup_wald", ascending=False).iloc[0]
        break_date, break_label = top["break_date"], f"break ({top['metric']})"
        # A break in one venue's level is not a change in who leads. Check the
        # leader's identity per segment on both measures before calling it a
        # regime change.
        short = [c.removeprefix("log_") for c in LOG_COLS]
        leaders = {
            m: {short[int(np.argmax(seg.loc[i, [f"{m}_{v}" for v in short]].to_numpy()))]
                for i in seg.index}
            for m in ("is_mid", "cs")
        }
        n_sig_1pct = int((st["sup_wald"] > inference.ANDREWS_SUPWALD_CV["1%"]).sum())
        if all(len(v) == 1 for v in leaders.values()):
            leader = next(iter(leaders["cs"]))
            print(f"\nHEADLINE POLICY: break detected ({top['metric']} at {break_date}, "
                  f"shift {top['shift']:+.3f}; {len(broken)} of {len(st)} series at 5%, "
                  f"{n_sig_1pct} at 1%), but the LEADER is {leader} in every segment on "
                  "both measures. Headline = segment table, framed as stable leadership "
                  "with a level shift below it; not two regimes.")
        else:
            print(f"\nHEADLINE POLICY: break detected ({top['metric']} at {break_date}) and "
                  f"the leader changes across segments ({leaders}). The full-sample share "
                  "is an AVERAGE ACROSS REGIMES: report segments and the rolling figure.")
    else:
        print("\nHEADLINE POLICY: no break at 5% — the full-sample share is a "
              "meaningful headline; rolling series is supporting evidence.")

    # ---- Regimes and sessions (H2 / H3) ----------------------------------
    summ = regimes.summarize(df)
    print("\n=== Mean shares by volatility regime (H2) ===")
    print(summ["by_vol_regime"].to_string(float_format=_fmt))
    print("\n=== Mean shares by session (H3) ===")
    print(summ["by_session"].to_string(float_format=_fmt))
    # Balance check: expanding-median labels drift if volatility trends.
    df["segment"] = pd.cut(df["start"], bins=args.segments, labels=False)
    bal = df[df["vol_regime"] != "n/a"].groupby("segment")["vol_regime"].apply(
        lambda s: (s == "high").mean())
    print("\nShare of windows labeled high-vol, by contiguous segment "
          "(should be ~0.5 each; drift = volatility trend confounds H2):")
    print("  " + "  ".join(f"seg{int(i) + 1}: {v:.2f}" for i, v in bal.items()))

    tests = []
    for m in metrics:
        r = inference.regime_difference_test(df, m)
        w = inference.regime_difference_test(df, m, fe_col="segment")
        r["diff_within_segment"], r["t_within"], r["p_within"] = (
            w["diff_high_minus_low"], w["t"], w["p"])
        r["p_session_joint"] = inference.session_joint_test(df, m)["p_joint"]
        tests.append(r)
    tf = pd.DataFrame(tests)
    print("\n=== H2/H3 formal tests (HAC SEs, t-dist p-values; '_within' = segment "
          f"fixed effects; {len(metrics)} H2 tests, Bonferroni 5% threshold "
          f"{0.05 / len(metrics):.4f}) ===")
    print(tf.to_string(index=False, float_format=_fmt))
    tf.to_csv(out("h2_h3_tests.csv"), index=False)

    # ---- Figures ----------------------------------------------------------
    made += [figures.fig_rolling(df, fig_dir, break_date=break_date, break_label=break_label),
             figures.fig_by_vol(df, fig_dir), figures.fig_by_session(df, fig_dir)]
    print("\nfigures written:", *[f"  {p}" for p in made], sep="\n")
    print("results written to", RESULTS_DIR, f"(prefix '{args.tag}_')")


if __name__ == "__main__":
    main()
