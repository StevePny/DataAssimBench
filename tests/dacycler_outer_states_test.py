"""``outer_states`` / ``keep_outer`` of the matrix-free 4D-Var: the start state and the real cost of every outer loop from one compiled window, an ALARM
when a loop raises the real cost, and the analysis of the loop with the lowest one on request; the analysis is the same as without them."""
import os
import re
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dabench as dab

sys.path.insert(0, os.path.dirname(__file__))
from dacycler_compiled_window_test import LOCS, N, S, SIG_B, _inputs_cycler, _setup, obs_vector, phys_step, state  # noqa: E402

jax.config.update("jax_enable_x64", True)
OP, WC = dab.dacycler.Var4DOperator, dab.dacycler.Var4DOperatorWC
CYCLES = 2


def _run(dc, n_cycles=CYCLES):
    f, truth, xb = _setup()
    obs = obs_vector(truth, LOCS)
    out = dc.cycle(input_state=state(xb), start_time=0.0, obs_vector=obs, obs_error_sd=0.05, n_cycles=n_cycles, analysis_window=float(S - 1),
                   return_forecast=True, model_inputs=jnp.asarray(f))
    return np.asarray(out['x'].data), f, xb, np.asarray(obs['x'].data)


def _cost(x0, xb, f, y):
    """The window's nonlinear cost of cycle 0, written out: every frame is observed at LOCS."""
    xs = [np.asarray(x0)]
    for k in range(S - 1):
        xs.append(np.asarray(phys_step(jnp.asarray(xs[-1]), f[k])))
    return 0.5 * np.sum(((x0 - xb) / SIG_B) ** 2) + 0.5 * np.sum(((np.stack(xs)[:, LOCS] - y[:S]) / 0.05) ** 2)


def _breaks_loop(dc, loop, factor):
    """The inner solve of this outer loop fails: its increment times ``factor``."""
    solve = dc._innerloop_4d

    def bad(*a, outer_idx=0, **k):
        dv, info = solve(*a, outer_idx=outer_idx, **k)
        return (dv + factor if outer_idx == loop else dv), info
    dc._innerloop_4d = bad
    return dc


@pytest.mark.parametrize("cls", [OP, WC])
@pytest.mark.parametrize("keep", ["last", "lowest_cost"])
def test_records_every_loop_and_leaves_the_analysis(cls, keep, capfd):
    a0, *_ = _run(_inputs_cycler(cls))
    dc = _inputs_cycler(cls, outer_states=True, keep_outer=keep, health=True)
    a1, f, xb, y = _run(dc)
    out = capfd.readouterr().out
    np.testing.assert_allclose(a1, a0, rtol=1e-9 if keep == "lowest_cost" else 1e-12, atol=1e-12)
    assert len(dc.outer_loops) == CYCLES
    r = dc.outer_loops[0]
    assert r["x"].shape == (3, N) and r["Jb"][0] == 0
    np.testing.assert_allclose(r["x"][0], xb, rtol=1e-12)
    np.testing.assert_allclose(r["x"][r["kept"]], a1[0, 0], rtol=1e-12)
    np.testing.assert_allclose(r["Jb"] + r["Jo"], [_cost(x, xb, f, y) for x in r["x"]], rtol=1e-8)
    health = [float(m) for m in re.findall(r"\[4dvar-health\] outer \d: J ([0-9.e+-]+)", out)][:2]     # the health line's J of loop k is the real cost after loop k - 1
    np.testing.assert_allclose((r["Jb"] + r["Jo"])[:2], health, rtol=1e-3)
    assert out.count("[4dvar-outer] real cost") == CYCLES
    _run(dc)
    assert len(dc.outer_loops) == CYCLES        # of the last call only


@pytest.mark.parametrize("factor", [3.0, np.nan])
def test_failed_last_loop_alarms_and_the_rule_keeps_the_best(factor, capfd):
    dc = _breaks_loop(_inputs_cycler(OP, outer_states=True, keep_outer="lowest_cost"), 1, factor)
    a, f, xb, y = _run(dc, 1)
    out, r = capfd.readouterr().out, dc.outer_loops[0]
    assert r["kept"] == 1 and "ALARM: outer loop 2 raised" in out and "ALARM: the analysis is that of loop 1" in out
    xs = [r["x"][1]]
    for k in range(S - 2):
        xs.append(np.asarray(phys_step(jnp.asarray(xs[-1]), f[k])))
    np.testing.assert_allclose(a[0], np.stack(xs), rtol=1e-12)        # the whole trajectory is the kept loop's
    one = _inputs_cycler(OP)
    one.n_outer_loops = 1
    np.testing.assert_allclose(a[0], _run(one, 1)[0][0], rtol=1e-9)   # and equals a run with one outer loop


def test_failed_loop_is_kept_with_an_alarm_by_default(capfd):
    dc = _breaks_loop(_inputs_cycler(OP, outer_states=True), 1, 3.0)
    a, *_ = _run(dc, 1)
    out, r = capfd.readouterr().out, dc.outer_loops[0]
    assert r["kept"] == 2 and "ALARM: outer loop 2 raised" in out and "the analysis is that of" not in out
    np.testing.assert_allclose(a[0, 0], r["x"][2], rtol=1e-12)


def test_refusals():
    with pytest.raises(ValueError, match="needs outer_states"):
        _inputs_cycler(OP, keep_outer="lowest_cost")
    with pytest.raises(ValueError, match="keep_outer"):
        _inputs_cycler(OP, outer_states=True, keep_outer="best")
    with pytest.raises(NotImplementedError, match="strong constraint"):
        _run(_inputs_cycler(WC, outer_states=True, Q_half=True, eta_mode="constant"))
    with pytest.raises(NotImplementedError, match="outer_states"):
        _run(_inputs_cycler(dab.dacycler.Var4DBackpropMF, outer_states=True))
