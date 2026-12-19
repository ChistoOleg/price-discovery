"""
Synthetic data-generating process (src/synthetic.py).

Simulates the structure the whole project assumes, with a known leader,
so every downstream module can be validated against ground truth before any
live data exists:

    leader:    p_L,t = p_L,t-1 + eta_L,t                    (pure random walk)
    follower:  p_i,t = p_i,t-1 + k_i*(p_L,t-1 - p_i,t-1) + eta_i,t

The leader never error-corrects (its alpha row is ~0); followers chase it at
speeds k_i. Ground truth: cointegration rank 2, Gonzalo-Granger component
share ~ 1 on the leader, Hasbrouck information share leader >> followers.

`leader_switch_at` moves leadership from venue 0 (binance) to venue 1
(coinbase) at that row: a structural break with a known date, used to
validate the stability tests in inference.py. A full-sample VECM on such a
sample reports an average that describes neither half; the rolling series
and the break scan are what recover the truth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOG_COLS = ("log_binance", "log_coinbase", "log_kraken")  # leader first


def simulate_panel(
    n_obs: int = 30_000,
    # Seed 2 gives a typical path (Johansen rank 2, ADF level-p ~ 0.99).
    # Roughly 1 seed in 10 lands in the tests' rejection tails instead,
    # because unit-root and rank tests have size, and a true random walk gets
    # falsely rejected at that rate by design.
    seed: int = 2,
    k2: float = 0.08,
    k3: float = 0.12,
    sigma_leader: float = 8e-5,   # 1s log-return std of the efficient price
    sigma_noise: float = 4e-5,    # follower idiosyncratic noise
    leader_switch_at: int | None = None,
) -> pd.DataFrame:
    """Return a panel shaped like synchronize.build_panel() output
    (log columns + zeroed staleness columns), on a 1-second UTC grid."""
    rng = np.random.default_rng(seed)
    n = 3
    speeds = np.array([0.10, k2, k3])       # adjustment speed of each venue when following
    p = np.empty((n_obs, n))
    p[0] = np.log(100_000.0)
    e = rng.normal(0.0, 1.0, size=(n_obs, n))

    for t in range(1, n_obs):
        lead = 0 if (leader_switch_at is None or t < leader_switch_at) else 1
        for i in range(n):
            if i == lead:
                p[t, i] = p[t - 1, i] + sigma_leader * e[t, i]
            else:
                p[t, i] = (p[t - 1, i]
                           + speeds[i] * (p[t - 1, lead] - p[t - 1, i])
                           + sigma_noise * e[t, i])

    idx = pd.date_range("2026-01-01", periods=n_obs, freq="1s", tz="UTC")
    panel = pd.DataFrame(p, index=idx, columns=list(LOG_COLS))
    for c in ("age_binance", "age_coinbase", "age_kraken"):
        panel[c] = 0.0
    panel["stale_any"] = False
    return panel


if __name__ == "__main__":
    df = simulate_panel(n_obs=5_000)
    spread = df["log_binance"] - df["log_coinbase"]
    assert df.shape == (5_000, 7)  # 3 log cols + 3 age cols + stale_any
    assert spread.abs().max() < 0.05, "followers should stay tethered to leader"

    sw = simulate_panel(n_obs=5_000, leader_switch_at=2_500)
    assert (sw["log_binance"] - sw["log_coinbase"]).abs().max() < 0.05, "still tethered after switch"
    print("synthetic selftest OK — spread std:", round(spread.std(), 6), "| switch DGP OK")
