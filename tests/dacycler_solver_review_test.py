"""One test per finding of the review of the 4D-Var solvers (OceanCurrentsML review 7a, 24 Dec 2026)."""
import os
import re
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dabench as dab
from dabench.dacycler import _utils as du
from dabench.dacycler._per_time_h import r_inv_diagonal
from dabench.dacycler._var4d_backprop_mf import lanczos_eigs
from dabench.dacycler._var4d_operator_utils import extract_B_factors
from dabench.dacycler._var4d_window_memory import auto_block

sys.path.insert(0, os.path.dirname(__file__))
from dacycler_compiled_window_test import (DT, LOCS, N, S, SIG_B, SIG_Q, ClockModel, InputsModel,  # noqa: E402
                                           _setup, clock_tlm_factory, obs_vector, state)

jax.config.update("jax_enable_x64", True)
C = dab.dacycler
OP, WC, GN, MF, MFWC = C.Var4DOperator, C.Var4DOperatorWC, C.Var4DGaussNewtonSubspace, C.Var4DBackpropMF, C.Var4DBackpropMFWC
INNER = dict(n_outer_loops=2, n_inner_loops=40, inner_tol=1e-12)


def cycler(cls, model=None, **kw):
    if issubclass(cls, WC):
        kw.setdefault("Q_half", SIG_Q)
    if cls in (OP, WC):
        kw = {**INNER, **kw}
    if cls is GN:
        kw = {**dict(n_frozen=0, num_iters=8, jac_chunk=6), **kw}
    kw.setdefault("B_half_op", lambda v: SIG_B * v)
    return cls(system_dim=N, delta_t=DT, model_obj=model or InputsModel(), tlm_op_factory=None, steps_per_window=S, **kw)


def run(dc, times=None, n_cycles=1, edit=None, sd=0.05, start=0.0, dtype=float, **kw):
    """The first analysis (or all frames, n_cycles > 1) with observations at `times`."""
    f, truth, xb = _setup()
    obs = obs_vector(truth, LOCS, times=None if times is None else np.asarray(times).round().astype(int))
    if times is not None:
        obs = obs.assign_coords(time=np.asarray(times, float))
    if edit is not None:
        obs = edit(obs)
    obs = obs.assign_coords(time=obs.time.values + start)
    st = state(xb)
    st["x"] = st["x"].astype(dtype)
    out = dc.cycle(input_state=st, start_time=start, obs_vector=obs, obs_error_sd=sd, n_cycles=n_cycles, analysis_window=float(S - 1),
                   return_forecast=True, model_inputs=jnp.asarray(f, dtype), **kw)
    a = np.asarray(out["x"].data)
    return a[0, 0] if n_cycles == 1 else a


WINDOW = [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("cls", [OP, WC])
def test_1_in_scan_too_many_times_per_step_stops_and_padding_does_not_count(cls):
    with pytest.raises(ValueError, match="fall on model step 2"):
        run(cycler(cls, obs_in_scan=True), times=[0, 1, 2, 2.2, 3, 4])
    np.testing.assert_allclose(run(cycler(cls, obs_in_scan=True), times=WINDOW, obs_times_per_window=8), run(cycler(cls), times=WINDOW), atol=1e-10)


class _Program:
    def __init__(self, size, fn):
        self.size, self.fn = size, fn

    def __call__(self, *a):
        return self.fn(*a)

    def memory_analysis(self):
        return type("M", (), dict(argument_size_in_bytes=0, output_size_in_bytes=0, temp_size_in_bytes=self.size))


@pytest.mark.parametrize("sizes,limit,want", [({4: 40, 24: 60, 168: 200}, 1000, None), ({4: 40, 24: 60, 168: 204}, 100, 56), ({4: 40, 24: 60, 56: 130, 28: 90}, 100, 28)])
def test_2_auto_block_measures_and_runs_the_block_it_chooses(monkeypatch, sizes, limit, want):
    """Every block is a function of its own; a block that does not fit although the fit said so is not used."""
    built, choice, compiled = [], [], []

    def build(block):
        def window(x):
            built.append(block)
            return x
        return window

    size = lambda k: sizes.get(k, 40 + (k - 4))  # noqa: E731
    real = jax.jit

    def jit(fn):
        j = real(fn)

        class J:
            def lower(self, *a):
                j.lower(*a)
                b = built[-1]
                compiled.append(b)
                return type("L", (), dict(compile=lambda self: _Program(size(b or 168), j)))()

            def __call__(self, *a):
                return j(*a)
        return J()

    monkeypatch.setattr("dabench.dacycler._var4d_window_memory.jax.jit", jit)
    monkeypatch.setattr(type(jax.devices()[0]), "memory_stats", lambda self: {"bytes_limit": limit}, raising=False)
    auto_block(build, 168, 1.0, choice.append)(jnp.zeros(2))
    assert choice == [want] and want in built
    assert len(compiled) == len(set(compiled)) and compiled[0] is None   # the plain window first, nothing twice
    assert want is not None or compiled == [None]


def test_2_the_window_is_traced_with_each_block(monkeypatch):
    """The solver's real window: the memory differs between blocks (it was the same at every block: one trace reused)."""
    seen = []
    import dabench.dacycler._var4d_operator_utils as ou
    real = ou.blocked_scan
    monkeypatch.setattr(ou, "blocked_scan", lambda f, c, xs, n, block=None: (seen.append(block), real(f, c, xs, n, block))[1])
    dc = cycler(OP)
    dc._model_timesteps, dc._obs_vector = jnp.arange(S) * DT, obs_vector(_setup()[1], LOCS)
    f, _, xb = _setup()
    n = len(LOCS)
    dc.H = jnp.eye(N)[jnp.asarray(LOCS)]
    args = (jnp.asarray(xb), jnp.zeros((S, n)), jnp.tile(jnp.asarray(LOCS), (S, 1)), jnp.ones((S, n), bool), jnp.ones(S, bool), jnp.arange(S) * DT, 0.05, jnp.arange(S - 1) * DT, jnp.asarray(f[:S - 1]), None)
    for b in (2, 3, None):
        seen.clear()
        jax.jit(dc._window_with_block(b)).lower(*args)
        assert set(seen) == {b}
    assert dc._scan.block is None


def test_3_subspace_padding_and_two_times_on_a_step():
    ref = run(cycler(GN), times=WINDOW)
    np.testing.assert_allclose(run(cycler(GN), times=WINDOW, obs_times_per_window=8), ref, atol=1e-10)
    np.testing.assert_allclose(ref, run(cycler(OP, n_outer_loops=8, n_inner_loops=100, inner_tol=1e-14), times=WINDOW), atol=1e-4)
    with pytest.raises(ValueError, match="fall on model step 2"):
        run(cycler(GN), times=[0, 1, 2, 2.2, 3, 4])


@pytest.mark.parametrize("cls,kw", [(OP, {}), (WC, dict(Q_half=None)), (WC, {})])
def test_4_health_lines_in_every_constraint(cls, kw, capfd):
    a0 = run(cycler(cls, **kw), times=WINDOW)
    capfd.readouterr()
    a1 = run(cycler(cls, health=True, obs_groups=[("a", 0, 2), ("b", 2, 6)], **kw), times=WINDOW)
    jax.effects_barrier()
    out = [x for x in capfd.readouterr().out.splitlines() if x.startswith("[4dvar-health]")]
    np.testing.assert_allclose(a1, a0, atol=1e-13)
    assert len(out) == 4 and ("Jq" in out[0]) == (kw == {} and cls is WC)
    jo = float(re.search(r"Jo ([0-9.e+-]+) \(2Jo", out[0]).group(1))
    np.testing.assert_allclose(sum(float(x) for x in re.findall(r"[ab] ([0-9.e+-]+) \(p", out[1])), jo, rtol=2e-3)


def test_5_refresh_B_is_refused():
    with pytest.raises(NotImplementedError, match="refresh_B_each_outer"):
        cycler(OP, refresh_B_each_outer=True)


@pytest.mark.parametrize("cls", [OP, C.Var4DBackprop])
def test_6_default_H_of_moving_observers(cls):
    H = np.asarray(cls._calc_default_H(type("X", (), dict(system_dim=6)), jnp.asarray([[0, 1], [2, 3], [4, 5]])))
    for i in range(3):
        np.testing.assert_array_equal(H[i], np.eye(6)[[2 * i, 2 * i + 1]])


def test_7_lanczos_finds_equal_eigenvalues_and_stops_at_the_full_space():
    A = jnp.asarray(np.diag([1.0] * 4 + [50.0] * 4))
    lam, U = lanczos_eigs(lambda p: A @ p, jnp.ones(8), 12)
    np.testing.assert_allclose(np.sort(np.asarray(lam)), [0.0] * 4 + [1.0] * 4 + [50.0] * 4, atol=1e-10)
    assert not np.any(np.asarray(lanczos_eigs(lambda p: A @ p, jnp.zeros(8), 5)[0]))


def test_7_lanczos_goes_on_when_the_space_is_exhausted():
    rng = np.random.default_rng(0)
    u = rng.standard_normal((2, 40))
    A = jnp.asarray(np.eye(40) + 1e4 * u.T @ u)
    lam, U = lanczos_eigs(lambda p: A @ p, jnp.asarray(u[0] + u[1]), 20)
    n = np.linalg.norm(np.asarray(U), axis=1)
    keep = n > 0.5
    G = np.asarray(U)[keep] @ np.asarray(U)[keep].T
    np.testing.assert_allclose(G, np.eye(keep.sum()), atol=1e-8)
    np.testing.assert_allclose(np.sort(np.asarray(lam))[-2:], np.linalg.eigvalsh(np.asarray(A))[-2:], rtol=1e-8)
    kw = dict(num_iters=60, lr_decay=0.95)
    few = lambda o: o.isel(observations=slice(0, 2))  # noqa: E731
    ref = run(cycler(OP, n_outer_loops=8), times=[2], edit=few)
    for k in (2, 20):
        np.testing.assert_allclose(run(cycler(MF, n_lanczos=k, **kw), times=[2], edit=few), ref, atol=1e-3)


def test_8_sigma_of_the_probed_B_does_not_depend_on_the_probes():
    rng = np.random.default_rng(1)
    Q = jnp.asarray(np.linalg.qr(rng.standard_normal((200, 3)))[0])
    M = Q @ jnp.diag(jnp.asarray([3.0, 2.0, 1.0])) @ Q.T
    for E in (256, 2048):
        np.testing.assert_allclose(extract_B_factors(lambda z: M @ z, 200, K=3, E=E).sigma, [3.0, 2.0, 1.0], rtol=0.15)


@pytest.mark.parametrize("cls", [OP, WC, GN, MF])
def test_9_a_missing_value_is_left_out(cls):
    def nan(o):
        o["x"].values[2, 1] = np.nan
        return o
    sd = np.full((6, 6), 0.05)
    sd2 = sd.copy()
    sd2[2, 1] = np.nan
    ref = run(cycler(cls), times=WINDOW, sd=jnp.asarray(sd2))
    assert np.isfinite(ref).all()
    np.testing.assert_allclose(run(cycler(cls), times=WINDOW, edit=nan), ref, atol=1e-10)
    np.testing.assert_allclose(run(cycler(cls), times=WINDOW, edit=nan, sd=jnp.asarray(sd2)), ref, atol=1e-10)


@pytest.mark.parametrize("cls,kw", [(MF, {}), (MFWC, {}), (MF, dict(optimizer="adam"))])
def test_10_a_blow_up_at_the_last_step_stops(cls, kw):
    with pytest.raises(Exception, match="non-finite cost"):
        run(cycler(cls, num_iters=1, learning_rate=1e200, n_lanczos=0, **kw), times=WINDOW)
        jax.effects_barrier()


def test_11_relative_damping_acts_in_the_weak_constraint():
    kw = dict(n_outer_loops=1, lm_lambda=1.0)
    d = {c: np.abs(run(cycler(c, lm_relative=True, **kw), times=WINDOW) - run(cycler(c, **kw), times=WINDOW)).max() for c in (OP, WC)}
    assert d[OP] > 0.05 and d[WC] > 0.05


def test_12_correlated_R_is_refused():
    R = 0.05 ** 2 * (0.8 * np.ones((6, 6)) + 0.2 * np.eye(6))
    with pytest.raises(ValueError, match="correlated"):
        cycler(OP, R=R)
    with pytest.raises(ValueError, match="correlated"):
        r_inv_diagonal(jnp.asarray(R), 6, None)
    np.testing.assert_allclose(r_inv_diagonal(jnp.diag(jnp.arange(1.0, 7.0)), 6, None), 1 / np.arange(1.0, 7.0))


def test_13_16_subspace_in_float32(capfd):
    """No obs_groups (its default bound overflowed int32), and a noise floor that is measured."""
    jax.config.update("jax_enable_x64", False)
    try:
        a = run(cycler(GN, num_iters=2, verbose=True, jac_check_tol=0.5, jac_check_noise=(3.0, 1.0)), times=WINDOW, dtype=np.float32)
        jax.effects_barrier()
    finally:
        jax.config.update("jax_enable_x64", True)
    out = capfd.readouterr().out
    noise = float(re.search(r"units\) ([0-9.e+-]+)", out).group(1))
    assert np.isfinite(a).all() and 0 < noise < 1e-2 and "NOT MEASURED" not in out


def test_14_large_start_time_in_float32():
    a = run(cycler(OP), times=WINDOW, dtype=np.float32)
    with pytest.warns(UserWarning, match="consecutive steps"):
        b = run(cycler(OP), times=WINDOW, dtype=np.float32, start=1.7e9)
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_15_21_windows_without_observations_keep_the_background():
    with pytest.warns(UserWarning, match="no observation in window"):
        a = run(cycler(MF, num_iters=3), times=WINDOW[:5], n_cycles=3)
    np.testing.assert_allclose(a[1, 0], np.asarray(run_background(a[0], 0)), atol=1e-12)
    xb = _setup()[2]
    for cls in (OP, WC, GN, MF):
        with pytest.warns(UserWarning, match="no observation in window"):
            np.testing.assert_allclose(run(cycler(cls), times=[9, 10]), xb, atol=1e-14)


def run_background(frames, c):
    """The state after the last frame of a window."""
    from dacycler_compiled_window_test import phys_step
    return phys_step(jnp.asarray(frames[-1]), _setup()[0][c * (S - 1) + S - 2])


def test_21_without_observations_on_the_scan_path():
    f, truth, xb = _setup()
    B = lambda v: SIG_B * v * jnp.concatenate([jnp.ones(N), jnp.zeros(1)])  # noqa: E731
    dc = OP(system_dim=N + 1, delta_t=DT, model_obj=ClockModel(f), tlm_op_factory=clock_tlm_factory, B_half_op=B, steps_per_window=S, **INNER)
    z = np.append(xb, 0.0)
    with pytest.warns(UserWarning, match="no observation in window"):
        out = dc.cycle(input_state=state(z), start_time=0.0, obs_vector=obs_vector(truth, LOCS, times=np.array([9, 10])), obs_error_sd=0.05, n_cycles=1, analysis_window=float(S - 1))
    np.testing.assert_allclose(np.asarray(out["x"].data).ravel()[:N + 1], z, atol=1e-14)


def test_17_probed_B_works_in_a_second_call():
    f, truth, xb = _setup()
    dc = OP(system_dim=N + 1, delta_t=DT, model_obj=ClockModel(f), tlm_op_factory=clock_tlm_factory, B_rank=5, B_probes=8, steps_per_window=S, **INNER)
    go = lambda: np.asarray(dc.cycle(input_state=state(np.append(xb, 0.0)), start_time=0.0, obs_vector=obs_vector(truth, LOCS), obs_error_sd=0.05, n_cycles=2, analysis_window=float(S - 1))["x"].data)  # noqa: E731
    np.testing.assert_array_equal(go(), go())


def test_18_masks_and_locations_of_two_variables():
    a = np.arange(2 * 3 * 4).reshape(2, 3, 4)   # (variable, time, obs)
    want = np.stack([np.concatenate([a[0, t], a[1, t]]) for t in range(3)])
    np.testing.assert_array_equal(du._time_first(a), want)
    np.testing.assert_array_equal(du._time_first(jnp.asarray(a)), want)


def test_19_a_shifted_analysis_time_is_refused():
    with pytest.raises(ValueError, match="analysis_time_in_window"):
        run(cycler(OP), times=WINDOW, analysis_time_in_window=2.5)


def test_20_a_boundary_observation_in_one_window_only():
    """With "earlier" the second window equals one whose first observation time is missing; the default keeps both."""
    a = {b: run(cycler(OP, boundary_obs=b), n_cycles=2) for b in ("both", "earlier")}
    np.testing.assert_array_equal(a["both"][0], a["earlier"][0])
    assert np.abs(a["both"][1] - a["earlier"][1]).max() > 1e-4
    dc = cycler(OP, boundary_obs="earlier")
    dc.steps_per_window = S
    f, truth, xb = _setup()
    _, idx = dc._prepare_cycle(state(xb), 0.0, obs_vector(truth, LOCS), 0.05, 3, float(S - 1), None)
    np.testing.assert_array_equal(idx - 1, [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, -1], [11, 12, 13, 14, 15, -1]])
    with pytest.raises(ValueError, match="boundary_obs"):
        cycler(OP, boundary_obs="later")


def test_22_function_h_is_refused_by_the_old_backprop():
    with pytest.raises(NotImplementedError, match="Var4DOperator"):
        C.Var4DBackprop(system_dim=N, delta_t=DT, model_obj=InputsModel(), h=lambda x: x[:6])


def test_scan_options_belong_to_one_solver():
    import dabench.dacycler._var4d_operator_utils as ou
    import dabench.dacycler._var4d_weak_utils as wu
    a, b = cycler(OP, obs_in_scan=True, tlm_checkpoint_block=2), cycler(OP)
    assert a._scan == ou.ScanOptions(2, True, 1) and b._scan == ou.ScanOptions()
    for old in (ou.set_tlm_checkpoint_auto, ou.set_tlm_checkpoint_block, wu.set_obs_in_scan, wu.set_obs_per_step_max):
        with pytest.raises(RuntimeError, match="constructor"):
            old(1)
    with pytest.raises(ValueError, match="window_memory_frac"):
        cycler(OP, tlm_checkpoint_block="auto")


@pytest.mark.parametrize("cls,kw", [(OP, {}), (WC, {})])
def test_health_does_not_keep_the_window_out_of_the_compilation_cache(cls, kw):
    """No host callback in the window's program: JAX stores only programs without one."""
    dc = cycler(cls, health=True, obs_groups=[("a", 0, 6)], **kw)
    seen = []
    real = dc._window_inputs
    dc._window_inputs = lambda *a: (seen.append(a), real(*a))[1]
    run(dc, times=WINDOW)
    text = jax.jit(real).lower(*[jax.tree_util.tree_map(lambda x: jnp.zeros(x.shape, x.dtype), a) for a in seen[0]]).as_text()
    assert "callback" not in text
