"""Var4DGaussNewtonSubspace: Levenberg-Marquardt 4D-Var with the exact Jacobian (batched forward mode) on a control subspace.

  * with no frozen entries (the whole toy state is the control) it reaches the minimum the incremental Var4DOperator reaches, in a few iterations;
  * with frozen leading entries (B^(1/2) zero there, as a parameter-only calibration) those entries keep the background and the cost still falls;
  * the Jacobian chunking does not change the result (chunk 1, 5, 64);
  * a non-finite cost stops the run.
"""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dabench as dab

sys.path.insert(0, os.path.dirname(__file__))
from dacycler_compiled_window_test import (DT, LOCS, N, N_CYCLES, S, SIG_B, InputsModel,  # noqa: E402
                                           _setup, obs_vector, state)

jax.config.update("jax_enable_x64", True)


def _run(cls, B_half=None, **kw):
    f, truth, xb = _setup()
    obs = obs_vector(truth, LOCS)
    dc = cls(system_dim=N, delta_t=DT, model_obj=InputsModel(), tlm_op_factory=None,
             B_half_op=B_half or (lambda v: SIG_B * v), steps_per_window=S, **kw)
    out = dc.cycle(input_state=state(xb), start_time=0.0, obs_vector=obs, obs_error_sd=0.05, n_cycles=N_CYCLES,
                   analysis_window=float(S - 1), return_forecast=True, model_inputs=jnp.asarray(f))
    return np.asarray(out['x'].data), truth, xb


def test_reaches_the_incremental_minimum():
    a_op, truth, xb = _run(dab.dacycler.Var4DOperator, n_outer_loops=8, n_inner_loops=100, inner_tol=1e-14)
    a_gn, _, _ = _run(dab.dacycler.Var4DGaussNewtonSubspace, n_frozen=0, num_iters=8, jac_chunk=5)
    assert np.abs(a_gn[0, 0] - a_op[0, 0]).max() < 1e-4


def test_chunk_size_does_not_change_the_result():
    a1, _, _ = _run(dab.dacycler.Var4DGaussNewtonSubspace, n_frozen=0, num_iters=4, jac_chunk=1)
    a5, _, _ = _run(dab.dacycler.Var4DGaussNewtonSubspace, n_frozen=0, num_iters=4, jac_chunk=5)
    a64, _, _ = _run(dab.dacycler.Var4DGaussNewtonSubspace, n_frozen=0, num_iters=4, jac_chunk=64)
    np.testing.assert_allclose(a1, a5, atol=1e-10)
    np.testing.assert_allclose(a1, a64, atol=1e-10)


def test_frozen_entries_keep_the_background():
    nf = 4
    mask = jnp.concatenate([jnp.zeros(nf), jnp.ones(N - nf)])
    a, truth, xb = _run(dab.dacycler.Var4DGaussNewtonSubspace, B_half=lambda v: SIG_B * v * mask, n_frozen=nf, num_iters=6, jac_chunk=4)
    np.testing.assert_allclose(a[0, 0][:nf], np.asarray(xb)[:nf], atol=0)
    assert np.abs(a[0, 0][nf:] - truth[0][nf:]).mean() < np.abs(np.asarray(xb)[nf:] - truth[0][nf:]).mean()


def test_nonfinite_cost_stops():
    with pytest.raises(Exception, match="non-finite cost"):
        _run(dab.dacycler.Var4DGaussNewtonSubspace, B_half=lambda v: SIG_B * v * jnp.nan, n_frozen=0, num_iters=2)


def test_trust_region_and_rejection_reuse():
    """max_step limits every step (the analysis still approaches the incremental minimum with enough iterations); a tiny radius moves less."""
    a_op, truth, xb = _run(dab.dacycler.Var4DOperator, n_outer_loops=8, n_inner_loops=100, inner_tol=1e-14)
    a_tr, _, _ = _run(dab.dacycler.Var4DGaussNewtonSubspace, n_frozen=0, num_iters=30, jac_chunk=6, max_step=1.0)
    assert np.abs(a_tr[0, 0] - a_op[0, 0]).max() < 1e-3
    a_small, _, _ = _run(dab.dacycler.Var4DGaussNewtonSubspace, n_frozen=0, num_iters=2, jac_chunk=6, max_step=1e-3)
    assert np.abs(a_small[0, 0] - np.asarray(xb)).max() < 2 * 1e-3 * SIG_B + 1e-12


def test_jacobian_check_fails_fast():
    """jac_check_tol: a passing check runs on (the toy's tangent matches its finite difference); a failing one stops before the iterations."""
    a, _, _ = _run(dab.dacycler.Var4DGaussNewtonSubspace, n_frozen=0, num_iters=2, jac_chunk=6, verbose=True, jac_check_tol=0.5)
    assert np.all(np.isfinite(a))
    with pytest.raises(Exception, match="Jacobian check failed"):
        _run(dab.dacycler.Var4DGaussNewtonSubspace, n_frozen=0, num_iters=2, jac_chunk=6, verbose=True, jac_check_tol=-1.0)
    with pytest.raises(ValueError, match="needs verbose"):
        _run(dab.dacycler.Var4DGaussNewtonSubspace, n_frozen=0, num_iters=2, jac_check_tol=0.5)


def test_jacobian_check_step():
    """jac_check_step: a larger centred step still passes on the smooth toy (the check is not tied to 1e-2)."""
    a, _, _ = _run(dab.dacycler.Var4DGaussNewtonSubspace, n_frozen=0, num_iters=2, jac_chunk=6, verbose=True, jac_check_tol=0.5, jac_check_step=0.3)
    assert np.all(np.isfinite(a))


def test_jacobian_check_noise():
    """jac_check_noise (pass_mult, ident_mult): the noise floor is measured and reported; a passing check still passes; with pass_mult 0 the percentage gate alone decides."""
    a, _, _ = _run(dab.dacycler.Var4DGaussNewtonSubspace, n_frozen=0, num_iters=2, jac_chunk=6, verbose=True, jac_check_tol=0.5, jac_check_step=0.3, jac_check_noise=(2.0, 3.0))
    assert np.all(np.isfinite(a))
    with pytest.raises(Exception, match="Jacobian check failed"):
        _run(dab.dacycler.Var4DGaussNewtonSubspace, n_frozen=0, num_iters=2, jac_chunk=6, verbose=True, jac_check_tol=-1.0, jac_check_step=0.3, jac_check_noise=(0.0, 3.0))
