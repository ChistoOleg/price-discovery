"""
Phase 4 — VECM estimation (src/vecm.py).

    dP_t = alpha (beta' P_{t-1}) + sum_i Gamma_i dP_{t-i} + c + eps_t

WHY THIS IS HAND-ROLLED AND NOT statsmodels.VECM:
statsmodels' VECM.fit() materializes a T x T projection matrix, so memory
grows with the SQUARE of the sample — terabytes at this project's ~2M rows.

WHY THIS VERSION ALSO AVOIDS THE T x m DESIGN MATRIX:
the first hand-rolled version built Z2 (T x (nk+1)) and ran least squares on
it. Fine at k=10; at the k=60/120 lag sweep the robustness plan calls for,
that matrix alone is 3-6 GB. The Johansen procedure never needs Z2 itself —
only the cross-products Z2'Z2, Z2'Z0, Z2'Z1 and the small Z0/Z1 Gram
matrices. Those are accumulated here in row chunks, so memory is O(m^2)
independent of T, and the whole fit is a single pass over the data.

THE JOHANSEN ML PROCEDURE (this is the econometrics):
  1. Z0 = dP_t, Z1 = P_{t-1}, Z2 = [dP_{t-1} ... dP_{t-k}, 1]  (never stored)
  2. Partial out short-run dynamics: R0, R1 = residuals of Z0, Z1 on Z2,
     obtained through the cross-products:  R0'R1 = Z0'Z1 - Z0'Z2 (Z2'Z2)^-1 Z2'Z1
  3. Moment matrices S00, S01, S11 (n x n).
  4. Generalized eigenproblem S10 S00^-1 S01 v = lambda S11 v: the top-r
     eigenvectors are the cointegration vectors beta (reduced-rank regression).
  5. alpha = S01 beta under the beta'S11 beta = I normalization.
  6. Omega = S00 - alpha alpha'  (closed-form ML residual covariance)
     Gamma_i, c from (Z2'Z2)^-1 Z2'(Z0 - Z1 beta alpha')  — also cross-products.

TWO NUMERICAL TRAPS, HANDLED:
  * Levels are ~11.5 (log price) with tiny within-sample variation. Forming
    Z1'Z1 raw and subtracting the projection cancels ~5 significant digits.
    Z1 is centered on its first row (any constant is absorbed by the
    intercept in Z2, so residuals and estimates are unchanged).
  * Lagged returns (~1e-4) next to a constant column (1) make Z2'Z2 badly
    scaled. Lag columns are divided by the overall return std; coefficients
    are rescaled back afterwards.

The constant is UNRESTRICTED (in Z2) — statsmodels' deterministic="co".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, eigh, solve, solve_triangular

CHUNK_ROWS = 200_000  # rows per accumulation chunk (~memory knob, not a result knob)


@dataclass(frozen=True)
class VECMOutput:
    names: tuple[str, ...]
    alpha: np.ndarray        # (n, r) adjustment speeds (Phillips-normalized)
    beta: np.ndarray         # (n, r) cointegration vectors (top r x r block = I)
    gamma_sum: np.ndarray    # (n, n) sum of short-run Gamma_i
    omega: np.ndarray        # (n, n) innovation covariance (ML)
    eigenvalues: np.ndarray  # all n Johansen eigenvalues (desc), for trace stats
    k_ar_diff: int
    coint_rank: int
    nobs: int


def _cross_products(x: np.ndarray, k: int):
    """One chunked pass: all cross-products the Johansen procedure needs.

    With dx[s] = x[s+1]-x[s], the equation at time s uses
        Z0 = dx[s], Z1 = x[s], Z2 = [dx[s-1] ... dx[s-k], 1]   for s = k..N-2,
    giving T = N-1-k usable rows. Row j of the design corresponds to s = k+j.
    """
    dx = np.diff(x, axis=0)
    N1, n = dx.shape
    T = N1 - k
    if T < 10 * (n * k + 1):
        raise ValueError(f"too few rows ({T}) for k={k} with n={n}")
    m = n * k + 1
    scale = float(dx.std()) or 1.0   # lag-column scaling (single scalar)
    x0 = x[k].copy()                 # Z1 centering constant

    A = np.zeros((m, m))
    C0 = np.zeros((m, n))
    C1 = np.zeros((m, n))
    G00 = np.zeros((n, n))
    G01 = np.zeros((n, n))
    G11 = np.zeros((n, n))

    for a in range(0, T, CHUNK_ROWS):
        b = min(a + CHUNK_ROWS, T)
        Z0c = dx[k + a : k + b]
        Z1c = x[k + a : k + b] - x0
        parts = [dx[k - i + a : k - i + b] / scale for i in range(1, k + 1)]
        parts.append(np.ones((b - a, 1)))
        Z2c = np.hstack(parts)
        A += Z2c.T @ Z2c
        C0 += Z2c.T @ Z0c
        C1 += Z2c.T @ Z1c
        G00 += Z0c.T @ Z0c
        G01 += Z0c.T @ Z1c
        G11 += Z1c.T @ Z1c
    return A, C0, C1, G00, G01, G11, T, scale


def fit(logs: pd.DataFrame, k_ar_diff: int, coint_rank: int | None = None) -> VECMOutput:
    """Johansen ML fit. Rank defaults to n-1 — the one-common-trend
    structure theory dictates for one asset traded on n venues. The Johansen
    TEST (Phase 3) is reported alongside; if it disagrees, that is a
    data-quality flag to investigate, not a reason to silently change the
    model."""
    x = logs.to_numpy(dtype=np.float64)
    n = x.shape[1]
    r = (n - 1) if coint_rank is None else coint_rank

    A, C0, C1, G00, G01, G11, T, scale = _cross_products(x, k_ar_diff)

    # Projection coefficients on Z2 (used for both residualization and Gamma)
    B0 = solve(A, C0, assume_a="pos")
    B1 = solve(A, C1, assume_a="pos")
    S00 = (G00 - C0.T @ B0) / T
    S01 = (G01 - C0.T @ B1) / T
    S11 = (G11 - C1.T @ B1) / T

    # Generalized eigenproblem via the S11 Cholesky transform:
    #   M = C^-1 S10 S00^-1 S01 C^-T  (symmetric PSD),  S11 = C C'
    # Real venue prices are collinear to ~1e-6, so S11 can be numerically
    # borderline PD; a trace-scaled jitter keeps the factorization alive.
    try:
        C = cholesky(S11, lower=True)
    except np.linalg.LinAlgError:
        C = cholesky(S11 + 1e-12 * np.trace(S11) * np.eye(n), lower=True)
    W = solve_triangular(C, S01.T, lower=True)          # C^-1 S10
    M = W @ np.linalg.solve(S00, W.T)
    eigvals, V = eigh(M)                                # ascending
    order = np.argsort(eigvals)[::-1]
    eigvals, V = eigvals[order], V[:, order]

    beta = solve_triangular(C.T, V[:, :r], lower=False)  # beta'S11 beta = I
    alpha = S01 @ beta
    omega = S00 - alpha @ alpha.T                         # closed-form ML Omega

    # Short-run coefficients: (Z2'Z2)^-1 Z2'(Z0 - Z1 beta alpha') = B0 - B1 (beta alpha')
    coef2 = B0 - B1 @ (beta @ alpha.T)                   # (m, n)
    gamma_sum = np.zeros((n, n))
    for i in range(k_ar_diff):                           # rows are Gamma_i' (scaled)
        gamma_sum += coef2[i * n : (i + 1) * n, :].T / scale

    # IDENTIFICATION: alpha and beta are only pinned down up to an invertible
    # r x r rotation Q. Rotate to the Phillips normalization (top r x r block
    # of beta = identity) so alpha reads as log-units of adjustment per
    # second. alpha_perp — and every share measure — is invariant to this.
    Q = beta[:r, :]
    if abs(np.linalg.det(Q)) > 1e-12:
        beta = beta @ np.linalg.inv(Q)
        alpha = alpha @ Q.T

    return VECMOutput(
        names=tuple(logs.columns),
        alpha=alpha,
        beta=beta,
        gamma_sum=gamma_sum,
        omega=omega,
        eigenvalues=np.clip(eigvals, 0.0, 1.0),
        k_ar_diff=k_ar_diff,
        coint_rank=r,
        nobs=T,
    )


def choose_k_ar_diff(logs: pd.DataFrame, maxlags: int = 10) -> int:
    """AIC over k = 1..maxlags:  log|Omega_k| + 2 * p_k / T,
    p_k = n(nk + r + 1) free coefficients per system (lags + ECT + const).

    Honest note: on millions of rows the penalty is negligible and AIC will
    usually select the cap. That is fine for a DEFAULT; the lag-length
    robustness sweep (run_analysis --lags 30/60/120) is the real check.
    """
    n = logs.shape[1]
    best_k, best_aic = 1, np.inf
    for k in range(1, maxlags + 1):
        out = fit(logs, k_ar_diff=k)
        sign, logdet = np.linalg.slogdet(out.omega)
        if sign <= 0:
            continue
        p = n * (n * k + out.coint_rank + 1)
        aic = logdet + 2.0 * p / out.nobs
        if aic < best_aic:
            best_k, best_aic = k, aic
    return best_k


# ---------------------------------------------------------------------------
# Offline selftests:
#   (1) correctness vs statsmodels on a small sample (where it can run)
#   (2) DGP recovery (leader's alpha ~ 0)
#   (3) chunking invariance: many chunks == one chunk, to machine precision
#   (4) scale: long lags on a large sample fit comfortably in memory
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import resource
    import time

    # (1) validate against the reference implementation on 4k obs.
    # beta is only identified up to an invertible rotation, so compare the
    # rotation-invariant objects: Pi = alpha beta' and Omega.
    from statsmodels.tsa.vector_ar.vecm import VECM as SM_VECM

    import synthetic

    panel_s = synthetic.simulate_panel(n_obs=4_000)
    logs_s = panel_s[list(synthetic.LOG_COLS)]
    ours = fit(logs_s, k_ar_diff=2)
    sm = SM_VECM(logs_s.to_numpy(), k_ar_diff=2, coint_rank=2,
                 deterministic="co").fit()
    pi_ours = ours.alpha @ ours.beta.T
    pi_sm = np.asarray(sm.alpha) @ np.asarray(sm.beta).T
    assert np.allclose(pi_ours, pi_sm, atol=1e-6), (
        f"Pi mismatch vs statsmodels:\n{pi_ours}\nvs\n{pi_sm}")
    assert np.allclose(ours.omega, np.asarray(sm.sigma_u), rtol=0.02), \
        "Omega mismatch vs statsmodels"
    # Gamma from the cross-product route must match the reference too
    sm_gamma_sum = sum(np.asarray(sm.gamma)[:, i * 3:(i + 1) * 3] for i in range(2))
    assert np.allclose(ours.gamma_sum, sm_gamma_sum, atol=1e-6), "Gamma mismatch"

    # (2) DGP recovery: leader (col 0) barely error-corrects, followers do.
    panel = synthetic.simulate_panel(n_obs=20_000, k2=0.08, k3=0.12)
    logs = panel[list(synthetic.LOG_COLS)]
    out = fit(logs, k_ar_diff=2)
    row_norm = np.abs(out.alpha).sum(axis=1)
    assert row_norm[0] < 0.02, f"leader alpha should be ~0: {row_norm}"
    assert row_norm[1] > 0.04 and row_norm[2] > 0.06, f"followers adjust: {row_norm}"
    assert np.all(np.linalg.eigvalsh(out.omega) > 0)

    # (3) chunking must not change anything
    import vecm as _self
    saved = _self.CHUNK_ROWS
    _self.CHUNK_ROWS = 1_000
    out_chunked = fit(logs, k_ar_diff=2)
    _self.CHUNK_ROWS = saved
    assert np.allclose(out.alpha, out_chunked.alpha, atol=1e-10)
    assert np.allclose(out.omega, out_chunked.omega, atol=1e-16)

    k = choose_k_ar_diff(logs, maxlags=5)
    assert 1 <= k <= 5

    # (4) scale: 200k rows at k=60 (m = 181 columns) — the sweep that was
    # previously out of reach; memory should stay in the hundreds of MB.
    big = synthetic.simulate_panel(n_obs=200_000)
    t0 = time.time()
    out_big = fit(big[list(synthetic.LOG_COLS)], k_ar_diff=60)
    dt = time.time() - t0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    assert out_big.nobs > 199_000 and np.abs(out_big.alpha).sum(axis=1)[0] < 0.02
    print(f"vecm selftest OK — k(AIC)={k}, alpha row norms={np.round(row_norm, 4)}, "
          f"200k-row k=60 fit {dt:.1f}s peak {peak_mb}MB")
