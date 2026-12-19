"""Checks on the hand-written Johansen estimator in src/vecm.py.

vecm.fit never builds the T x T or T x m matrices that statsmodels needs, so it
can run on ~1M one-second rows. These tests check that it still gives the same
answers as statsmodels on samples small enough for statsmodels to handle, and
that it recovers a leader that is known by construction.
"""

import warnings

import numpy as np
import pytest
import synthetic
import vecm
from diagnostics import johansen_rank
from shares import information_shares
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

COLS = list(synthetic.LOG_COLS)


def _logs(n_obs, seed=2):
    return synthetic.simulate_panel(n_obs=n_obs, seed=seed)[COLS]


@pytest.mark.parametrize("seed, n_obs, k", [(2, 4_000, 2), (5, 6_000, 3), (11, 3_000, 1)])
def test_trace_statistics_match_coint_johansen(seed, n_obs, k):
    logs = _logs(n_obs, seed)
    ours = vecm.fit(logs, k_ar_diff=k)
    with warnings.catch_warnings():
        # coint_johansen can return eigenvalues with ~1e-17 imaginary parts
        warnings.simplefilter("ignore")
        ref = coint_johansen(logs.to_numpy(), det_order=0, k_ar_diff=k)

    lam = ours.eigenvalues
    trace = np.array([-ours.nobs * np.log1p(-lam[r:]).sum() for r in range(lam.size)])

    np.testing.assert_allclose(np.sort(lam), np.sort(np.real(ref.eig)), rtol=0, atol=1e-12)
    np.testing.assert_allclose(trace, np.asarray(ref.lr1, dtype=float), rtol=1e-9)


def test_fit_matches_statsmodels_vecm():
    # beta is identified only up to an invertible rotation, so compare the
    # rotation-invariant objects: Pi = alpha beta', Omega and the summed Gammas.
    logs = _logs(4_000)
    ours = vecm.fit(logs, k_ar_diff=2)
    sm = VECM(logs.to_numpy(), k_ar_diff=2, coint_rank=2, deterministic="co").fit()

    np.testing.assert_allclose(
        ours.alpha @ ours.beta.T, np.asarray(sm.alpha) @ np.asarray(sm.beta).T, atol=1e-6
    )
    # statsmodels applies a degrees-of-freedom correction to sigma_u; ours is the ML estimate
    np.testing.assert_allclose(ours.omega, np.asarray(sm.sigma_u), rtol=0.02)
    sm_gamma_sum = sum(np.asarray(sm.gamma)[:, i * 3 : (i + 1) * 3] for i in range(2))
    np.testing.assert_allclose(ours.gamma_sum, sm_gamma_sum, atol=1e-6)


def test_johansen_selects_one_common_trend():
    result = johansen_rank(_logs(20_000), k_ar_diff=2)
    assert result["selected_rank"] == result["expected_rank"] == 2


def test_known_leader_does_not_error_correct():
    out = vecm.fit(_logs(20_000), k_ar_diff=2)
    row_norm = np.abs(out.alpha).sum(axis=1)
    assert row_norm[0] < 0.02, row_norm  # the leader barely adjusts
    assert row_norm[1] > 0.04 and row_norm[2] > 0.06, row_norm  # the followers do
    assert np.all(np.linalg.eigvalsh(out.omega) > 0)


def test_shares_identify_the_known_leader():
    shares = information_shares(vecm.fit(_logs(20_000), k_ar_diff=2))
    assert shares.cs[0] > 0.9, shares.cs
    assert shares.is_mid[0] > 0.8, shares.is_mid
    assert shares.cs.argmax() == 0 and shares.is_mid.argmax() == 0


def test_chunked_accumulation_changes_nothing(monkeypatch):
    logs = _logs(20_000)
    one_pass = vecm.fit(logs, k_ar_diff=2)
    monkeypatch.setattr(vecm, "CHUNK_ROWS", 1_000)
    chunked = vecm.fit(logs, k_ar_diff=2)
    np.testing.assert_allclose(chunked.alpha, one_pass.alpha, atol=1e-10)
    np.testing.assert_allclose(chunked.omega, one_pass.omega, atol=1e-16)
