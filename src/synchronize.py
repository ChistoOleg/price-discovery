"""
Synchronisation (src/synchronize.py).

Raw per-venue tick files -> one aligned panel of log midquotes on a 1-second
UTC grid, with the Binance leg converted from USDT to USD and per-venue
staleness ages.

Method choices:
  * Grid: last observation in each second, then last-observation-carried-
    forward (LOCF) across empty seconds, the standard choice for
    Hasbrouck-style work.
  * Timebase: local receipt time (recv_ts_ns) for every venue, so one clock
    on one machine (see collectors/common.py). Exchange timestamps, where
    they exist, are used for diagnostics only.
  * USDT conversion: Binance quotes BTC/USDT. USD value = BTCUSDT_mid x
    USDTUSD_mid (Kraken's USDT/USD market). The Binance leg's staleness is
    the worse of the two inputs. `convert_usdt=False` skips the conversion
    for the robustness run: if log(USDT/USD) is stationary (a working peg),
    the raw BTCUSDT series is cointegrated with the USD legs anyway, and
    converting only adds Kraken's USDT-market noise to the "Binance" leg.
  * Staleness: age_<venue> = seconds since that venue's last real update.
    LOCF makes a frozen venue look stable, and a price that never moves
    looks like a leader (alpha ~ 0), the main pitfall in this design. Ages
    travel with the panel; rows are not dropped here, because that would
    break the equal spacing the VECM's lags assume.

Memory: raw files hold every tick (tens of millions per venue over the
collection window). Each file is reduced to one row per second before
anything is concatenated, so the peak footprint is one file plus the reduced
series, not the whole tick history.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"

VENUES = ("binance", "coinbase", "kraken")
CONVERSION = "kraken_usdtusd"
LOG_COLS = ("log_binance", "log_coinbase", "log_kraken")

log = logging.getLogger("synchronize")


def _load_mid_by_second(raw_root: Path, venue: str) -> pd.Series:
    """All parquet under <raw_root>/<venue>/ -> midquote per integer second.

    Reduced per file: only the last tick of each second (with its timestamp)
    survives a file, so a second that straddles two files is resolved by a
    final timestamp-ordered pass. Only the columns every venue shares are
    read. Crossed ticks (ask < bid) and non-positive prices are dropped and
    counted; a handful is normal, a flood means a collector bug.
    """
    files = sorted((raw_root / venue).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {raw_root / venue}")

    parts, n_ticks, n_bad = [], 0, 0
    for f in files:
        df = pd.read_parquet(f, columns=["recv_ts_ns", "bid", "ask"])
        good = (df["ask"] >= df["bid"]) & (df["bid"] > 0) & (df["ask"] > 0)
        n_ticks += len(df)
        n_bad += int((~good).sum())
        df = df[good]
        if df.empty:
            continue
        df = df.sort_values("recv_ts_ns")
        sec = (df["recv_ts_ns"] // 1_000_000_000).astype("int64")
        last = df.groupby(sec.to_numpy()).tail(1)  # last tick of each second
        parts.append(
            pd.DataFrame(
                {
                    "sec": (last["recv_ts_ns"] // 1_000_000_000).astype("int64").to_numpy(),
                    "ts": last["recv_ts_ns"].to_numpy(),
                    "mid": ((last["bid"] + last["ask"]) / 2.0).to_numpy(),
                }
            )
        )
    if n_bad:
        log.warning("%s: dropped %d of %d ticks (crossed or non-positive)", venue, n_bad, n_ticks)
    if not parts:
        raise ValueError(f"{venue}: no usable ticks")

    allp = pd.concat(parts, ignore_index=True).sort_values("ts")
    out = allp.groupby("sec")["mid"].last()  # resolves file-boundary seconds
    log.info("%s: %d ticks -> %d one-second observations", venue, n_ticks, len(out))
    return out


def _grid_series(s: pd.Series, grid: np.ndarray):
    """LOCF a per-second series onto the grid; also return age since last
    real update (seconds). NaN before the first observation."""
    upd = s.reindex(grid)
    filled = upd.ffill().to_numpy()
    last_t = pd.Series(np.where(upd.notna(), grid, np.nan), index=grid).ffill().to_numpy()
    return filled, grid - last_t


def build_panel(
    raw_root: Path = DATA_RAW,
    stale_after_s: float = 5.0,
    convert_usdt: bool = True,
    usdt_smooth_s: int = 0,
) -> pd.DataFrame:
    """Aligned panel: LOG_COLS (+ age_<venue>, stale_any) on a 1s UTC grid.

    The grid spans the overlap of all feeds used, since a venue cannot be
    compared where it was not observed.
    """
    mids = {v: _load_mid_by_second(raw_root, v) for v in VENUES}
    conv = _load_mid_by_second(raw_root, CONVERSION) if convert_usdt else None

    used = list(mids.values()) + ([conv] if conv is not None else [])
    start = max(s.index.min() for s in used)
    end = min(s.index.max() for s in used)
    if end <= start:
        raise ValueError("feeds do not overlap in time — check collection window")
    grid = np.arange(start, end + 1, dtype="int64")

    filled, age = {}, {}
    for name, s in mids.items():
        filled[name], age[name] = _grid_series(s, grid)

    if convert_usdt:
        filled["usdtusd"], age["usdtusd"] = _grid_series(conv, grid)
        lr = np.log(filled["usdtusd"])
        log.info("USDT/USD over window: range %.2f bp, std %.2f bp",
                 1e4 * (np.nanmax(lr) - np.nanmin(lr)), 1e4 * np.nanstd(lr))
        rate, age_conv = filled["usdtusd"], age["usdtusd"]
        if usdt_smooth_s > 0:
            rate = (pd.Series(rate).rolling(usdt_smooth_s, min_periods=1)
                    .median().to_numpy())                      # trailing: no look-ahead
            age_conv = np.maximum(0.0, age_conv - usdt_smooth_s)
        binance_usd = filled["binance"] * rate                  # BTC/USDT x USDT/USD
        age_binance = np.maximum(age["binance"], age_conv)      # worse of the two
    else:
        binance_usd = filled["binance"]                           # raw BTC/USDT
        age_binance = age["binance"]

    panel = pd.DataFrame(
        {
            "log_binance": np.log(binance_usd),
            "log_coinbase": np.log(filled["coinbase"]),
            "log_kraken": np.log(filled["kraken"]),
            "age_binance": age_binance,
            "age_coinbase": age["coinbase"],
            "age_kraken": age["kraken"],
        },
        index=pd.to_datetime(grid, unit="s", utc=True),
    )
    panel["stale_any"] = (
        panel[["age_binance", "age_coinbase", "age_kraken"]].max(axis=1) > stale_after_s
    )
    panel = panel.dropna(subset=list(LOG_COLS))  # leading rows before overlap
    log.info(
        "panel: %d rows, %s -> %s, stale_any %.1f%%, usdt_conversion=%s, usdt_smooth_s=%d",
        len(panel), panel.index[0], panel.index[-1],
        100 * panel["stale_any"].mean(), convert_usdt, usdt_smooth_s,
    )
    return panel


# ---------------------------------------------------------------------------
# Offline selftest: fabricate tiny raw directories, check grid + conversion,
# including a second that straddles two files.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        t0 = 1_760_000_000
        specs = {
            "binance": 100_000.0,      # quoted in USDT
            "coinbase": 99_950.0,      # quoted in USD
            "kraken": 99_960.0,        # quoted in USD
            "kraken_usdtusd": 0.9995,  # USD per USDT
        }
        for venue, px in specs.items():
            d = root / venue / "2026-01-01"
            d.mkdir(parents=True)
            ts = np.sort((t0 + rng.uniform(0, 120, size=600)) * 1e9).astype("int64")
            half = px * 5e-6
            df = pd.DataFrame({"recv_ts_ns": ts, "bid": px - half, "ask": px + half})
            # split into two files at an arbitrary tick so a second straddles them
            df.iloc[:317].to_parquet(d / "000000_317.parquet")
            df.iloc[317:].to_parquet(d / "000001_283.parquet")

        panel = build_panel(root, stale_after_s=5.0)
        assert list(panel.columns[:3]) == list(LOG_COLS)
        assert 115 <= len(panel) <= 121, f"unexpected grid length {len(panel)}"
        expect = np.log(100_000.0 * 0.9995)
        assert abs(panel["log_binance"].iloc[-1] - expect) < 1e-4
        assert (panel["age_binance"] >= 0).all()

        # bouncing conversion: alternate 0.9990 / 1.0000 -> trailing median
        # must pull the Binance leg to a single level instead of flickering
        d = root / "kraken_usdtusd" / "2026-01-01"
        for f in d.glob("*.parquet"):
            f.unlink()
        ts = np.arange(t0, t0 + 121, dtype="int64") * 1_000_000_000
        mid = np.where(np.arange(len(ts)) % 3 == 0, 0.9990, 1.0000)
        pd.DataFrame({"recv_ts_ns": ts, "bid": mid - 5e-6, "ask": mid + 5e-6}).to_parquet(d / "x.parquet")
        noisy = build_panel(root)
        smooth = build_panel(root, usdt_smooth_s=30)
        assert noisy["log_binance"].diff().abs().max() > 5e-4, "bounce should show unsmoothed"
        assert smooth["log_binance"].iloc[40:].diff().abs().max() < 1e-9, "smoothing should remove bounce"

        raw = build_panel(root, convert_usdt=False)
        assert abs(raw["log_binance"].iloc[-1] - np.log(100_000.0)) < 1e-4
        print("synchronize selftest OK — rows:", len(panel), "| unconverted + smoothed paths OK")
