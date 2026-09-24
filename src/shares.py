"""
Phase 5 — price-discovery shares (src/shares.py). THE core of the project.

Two measures from one VECM fit:

GONZALO-GRANGER COMPONENT SHARE (adjustment speeds only):
    The leader is the venue others chase — the one that does NOT error-
    correct. alpha_perp (the orthogonal complement of alpha) points at it:
        CS_j = alpha_perp_j / sum_k alpha_perp_k

HASBROUCK INFORMATION SHARE (adjustment speeds AND innovation sizes):
    Share of the EFFICIENT-PRICE innovation variance attributable to venue j.
    Key simplification our design earns: with rank n-1 there is exactly one
    common trend, so the long-run impact matrix Psi(1) = beta_perp *
    (alpha_perp' Gamma beta_perp)^{-1} * alpha_perp' has rank 1 — every row
    is proportional to alpha_perp'. The scale cancels in the IS ratio, so
    psi = alpha_perp works directly:
        IS_j = ([psi F]_j)^2 / (psi Omega psi'),   Omega = F F' (Cholesky)

    THE CATCH: when venue innovations are contemporaneously correlated, the
    Cholesky attributes shared variance to whichever venue comes FIRST in
    the ordering. IS is therefore a RANGE, not a point: we compute it under
    every venue ordering (n! = 6 for three venues) and report lower/upper
    bounds, their midpoint, and the all-orderings mean. Wide bounds are a
    finding in themselves — they say the sampling grid is too coarse to
    separate the venues (Phase 7's frequency sweep).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np
import pandas as pd
from scipy.linalg import null_space

import vecm as _vecm
from vecm import VECMOutput


def alpha_perp(alpha: np.ndarray) -> np.ndarray:
    """Orthogonal complement of alpha (n x r) -> vector of length n.

    Defined by alpha' @ alpha_perp = 0, i.e. the null space of alpha'.
    Rank n-1 makes it one-dimensional; a null vector's sign is arbitrary,
    so it is normalized to a positive sum (shares should mostly be >= 0;
    a slightly negative component is possible and worth reporting, not
    hiding).
    """
    ap = null_space(alpha.T)
    if ap.shape[1] != 1:
        raise ValueError(
            f"expected one common trend (rank n-1); got alpha_perp dim {ap.shape[1]}"
        )
    ap = ap[:, 0]
    total = ap.sum()
    if abs(total) < 1e-12:
        raise ValueError("alpha_perp components cancel out — degenerate system")
    return ap if total > 0 else -ap


def component_shares(alpha: np.ndarray) -> np.ndarray:
    ap = alpha_perp(alpha)
    return ap / ap.sum()


@dataclass(frozen=True)
class SharesResult:
    names: tuple[str, ...]
    cs: np.ndarray        # Gonzalo-Granger component shares
    is_lower: np.ndarray  # Hasbrouck bounds over all orderings
    is_upper: np.ndarray
    is_mid: np.ndarray    # (lower + upper) / 2
    is_mean: np.ndarray   # mean across all orderings
    n_orderings: int


def information_shares(v: VECMOutput) -> SharesResult:
    psi = alpha_perp(v.alpha)
    omega = v.omega
    n = len(psi)
    denom = float(psi @ omega @ psi)  # efficient-price innovation variance

    per_venue: list[list[float]] = [[] for _ in range(n)]
    for perm in permutations(range(n)):
        idx = list(perm)
        om_p = omega[np.ix_(idx, idx)]
        try:
            F = np.linalg.cholesky(om_p)
        except np.linalg.LinAlgError:  # numerically borderline PD: tiny jitter
            F = np.linalg.cholesky(om_p + 1e-14 * np.eye(n))
        contrib = (psi[idx] @ F) ** 2 / denom
        for pos, venue in enumerate(idx):
            per_venue[venue].append(float(contrib[pos]))

    arr = np.array(per_venue)  # (n, n!)
    return SharesResult(
        names=v.names,
        cs=component_shares(v.alpha),
        is_lower=arr.min(axis=1),
        is_upper=arr.max(axis=1),
        is_mid=(arr.min(axis=1) + arr.max(axis=1)) / 2,
        is_mean=arr.mean(axis=1),
        n_orderings=arr.shape[1],
    )


# ---------------------------------------------------------------------------
# Information Leadership Share (Yan & Zivot 2010; Putnins 2013)
# ---------------------------------------------------------------------------
# Both IS and CS respond to RELATIVE NOISE as well as to leadership. CS in
# particular rewards the quieter venue: a venue whose price carries less
# transitory noise looks like one the others "adjust to", even if it is the
# one that is late. Putnins shows the two contaminations largely cancel in
#     IL_1 = |(IS_1/IS_2) (CS_2/CS_1)|,   ILS_1 = IL_1 / (IL_1 + IL_2),
# i.e. with r_i = IS_i / CS_i:   ILS_1 = r_1^2 / (r_1^2 + r_2^2).
# ILS is defined for TWO venues, so it is computed pairwise. IS for a pair
# has two Cholesky orderings, giving IS_a in [lower, upper]; ILS_a is
# increasing in IS_a, so evaluating at both ends gives the ILS RANGE. A
# leader is identified only if the whole range sits on one side of 0.5.


def _ils(is_a: float, cs_a: float, cs_b: float) -> float:
    eps = 1e-12
    ra = abs(is_a) / max(abs(cs_a), eps)
    rb = abs(1.0 - is_a) / max(abs(cs_b), eps)
    return ra * ra / (ra * ra + rb * rb)


def information_leadership_pairwise(logs: pd.DataFrame, k_ar_diff: int) -> pd.DataFrame:
    rows = []
    names = [c.removeprefix("log_") for c in logs.columns]
    for a, b in combinations(range(logs.shape[1]), 2):
        out = _vecm.fit(logs.iloc[:, [a, b]], k_ar_diff=k_ar_diff)
        res = information_shares(out)
        cs_a, cs_b = float(res.cs[0]), float(res.cs[1])
        is_lo, is_hi = float(res.is_lower[0]), float(res.is_upper[0])
        ils_lo, ils_hi = _ils(is_lo, cs_a, cs_b), _ils(is_hi, cs_a, cs_b)
        if ils_lo > 0.5:
            verdict = f"{names[a]} leads"
        elif ils_hi < 0.5:
            verdict = f"{names[b]} leads"
        else:
            verdict = "not identified at this grid"
        rows.append({
            "venue_a": names[a], "venue_b": names[b],
            "cs_a": cs_a, "is_a_lower": is_lo, "is_a_upper": is_hi,
            "ils_a_lower": ils_lo, "ils_a_upper": ils_hi,
            "ils_a_mid": _ils((is_lo + is_hi) / 2, cs_a, cs_b),
            "verdict": verdict,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Offline selftests: analytic case + end-to-end on the synthetic DGP
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # (1) Analytic: diagonal Omega -> ordering irrelevant, bounds collapse,
    #     and IS reduces to psi_j^2 sigma_j^2 / sum_k psi_k^2 sigma_k^2.
    alpha = np.array([[0.0, 0.0], [-0.1, 0.0], [0.0, -0.1]])  # venue 0 leads
    omega = np.diag([4.0, 1.0, 1.0])
    fake = VECMOutput(
        names=("v0", "v1", "v2"), alpha=alpha, beta=np.zeros((3, 2)),
        gamma_sum=np.zeros((3, 3)), omega=omega,
        eigenvalues=np.zeros(3), k_ar_diff=1, coint_rank=2, nobs=0,
    )
    r = information_shares(fake)
    ap = alpha_perp(alpha)
    analytic = (ap**2 * np.diag(omega)) / (ap**2 @ np.diag(omega))
    assert np.allclose(r.is_lower, r.is_upper, atol=1e-10), "diagonal Omega: bounds must collapse"
    assert np.allclose(r.is_mid, analytic, atol=1e-10), (r.is_mid, analytic)
    assert np.allclose(r.cs, [1.0, 0.0, 0.0], atol=1e-12)
    assert abs(r.is_mid.sum() - 1.0) < 1e-10

    # (2) End-to-end: synthetic DGP -> leader must dominate both measures.
    import synthetic
    import vecm as vecm_mod

    panel = synthetic.simulate_panel(n_obs=20_000)
    logs = panel[list(synthetic.LOG_COLS)]
    out = vecm_mod.fit(logs, k_ar_diff=2)
    res = information_shares(out)
    assert res.cs[0] > 0.9, f"leader CS should be ~1, got {res.cs}"
    assert res.is_mid[0] > 0.8, f"leader IS should dominate, got {res.is_mid}"
    assert res.is_mid.argmax() == 0 and res.cs.argmax() == 0
    # (3) ILS on the standard DGP: the true leader must be identified.
    il = information_leadership_pairwise(logs, k_ar_diff=2)
    bc = il[(il.venue_a == "binance") & (il.venue_b == "coinbase")].iloc[0]
    assert bc["ils_a_lower"] > 0.5, f"ILS should identify binance: {bc.to_dict()}"

    # (4) The case ILS exists for: a NOISY LEADER vs a QUIET FOLLOWER.
    # CS crowns the follower; ILS must point back to the leader.
    import pandas as _pd
    rng = np.random.default_rng(3)
    T = 200_000
    m = np.cumsum(rng.normal(0, 1e-4, T))
    lead = m + rng.normal(0, 1.5e-4, T)                  # observes m_t, noisy
    follow = np.r_[m[0], m[:-1]] + rng.normal(0, 1e-5, T)  # one second late, quiet
    two = _pd.DataFrame({"log_lead": lead, "log_follow": follow})
    r4 = information_shares(vecm_mod.fit(two, k_ar_diff=5))
    assert r4.cs[1] > 0.6, f"CS should (wrongly) favor the quiet follower: {r4.cs}"
    il4 = information_leadership_pairwise(two, k_ar_diff=5).iloc[0]
    assert il4["ils_a_lower"] > 0.45 and il4["ils_a_upper"] > 0.9, il4.to_dict()

    print("shares selftest OK")
    print("  CS      :", np.round(res.cs, 4))
    print("  IS mid  :", np.round(res.is_mid, 4))
    print("  IS bounds:", [f"[{lo:.4f}, {hi:.4f}]" for lo, hi in zip(res.is_lower, res.is_upper, strict=True)])
    print(f"  noisy-leader test: CS(follower)={r4.cs[1]:.3f}, ILS(leader) in "
          f"[{il4['ils_a_lower']:.3f}, {il4['ils_a_upper']:.3f}]")
