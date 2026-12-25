"""Utils for data assimilation cyclers"""

import os

import jax.numpy as jnp
import jax
import numpy as np
import xarray as xr
from dabench import _xarray_jax as xj


# For typing
ArrayLike = list | np.ndarray | jax.Array
XarrayDatasetLike = xr.Dataset | xj.XjDataset

# opus5_plan_091126.md sec 5: segfault localization. A non-finite value
# reaching native eigh/Cholesky can segfault instead of propagating as NaN
# (cache-race, JAX_DISABLE_JIT=1 and JAX_ENABLE_X64=1 have all been ruled
# out -- the crash reproduces identically at the same computational step
# under all three). This env-gated probe is a no-op unless
# MLTLM_DEBUG_EIGH=1 is set -- zero behavior/perf change otherwise.
_DEBUG_EIGH = bool(os.environ.get("MLTLM_DEBUG_EIGH"))

def _get_all_times(
        start_time: float,
        analysis_window: float,
        analysis_cycles: int
        ) -> jax.Array:
    """Calculate times of the centers of all analysis windows.

    Args:
        start_time: Start time of DA experiment in model time units.
        analysis_window: Length of analysis window, in model time 
            units.
        analysis_cycles: Number of analysis cycles to perform.

    Returns:
        Array of all analysis window center-times.

    
    """
    # NB: build the per-cycle offsets as ``arange(N) * window`` (an INTEGER
    # index scaled by the window) rather than ``arange(0, N*window, window)``.
    # The float-stop form returns N+1 elements whenever floating-point rounding
    # nudges ``N*window`` just above the last multiple (e.g. window=0.1 at
    # N in {3, 6, 12}), which then mismatches the length-N ``repeat`` addend and
    # silently corrupts the obs schedule; ``arange(N)`` is exactly N elements
    # for any window, and its first-N values are byte-identical to the old form
    # on every non-buggy case.
    all_times = (
            jnp.repeat(start_time, analysis_cycles)
            + jnp.arange(analysis_cycles)*analysis_window
                    )

    return all_times


def _get_obs_indices(
        analysis_times: ArrayLike,
        obs_times: ArrayLike,
        analysis_window: float,
        start_inclusive: bool = True,
        end_inclusive: bool = False
        ) -> list:
    """Get indices of obs times for each analysis cycle to pass to jax.lax.scan

    Args:
        analysis_times: List of times for all analysis window, centered
            in middle of time window. Output of _get_all_times().
        obs_times: List of times for all observations.
        analysis_window: Length of analysis window.
        start_inclusive: Include obs times equal to beginning of 
            analysis window. Default is True
        end_inclusive: Include obs times equal to end of 
            analysis window. Default is False.
    
    Returns:
        List with each element containing array of obs indices for the
            corresponding analysis cycle.
    """
    # Get the obs vectors for each analysis window
    all_filtered_idx = [jnp.where(
        # Greater than start of window
        (obs_times > cur_time - analysis_window/2)
        # AND Less than end of window
        * (obs_times < cur_time + analysis_window/2)
        # AND not equal to start of window
        * (1-(1-start_inclusive)*jnp.isclose(obs_times, cur_time - analysis_window/2,
                                             rtol=0))
        # AND not equal to end of window
        * (1-(1-end_inclusive)*jnp.isclose(obs_times, cur_time + analysis_window/2,
                                           rtol=0))
        # OR Equal to start of window end
        + start_inclusive*jnp.isclose(obs_times, cur_time - analysis_window/2,
                                      rtol=0)
        # OR Equal to end of window
        + end_inclusive*jnp.isclose(obs_times, cur_time + analysis_window/2,
                                    rtol=0)
        )[0] for cur_time in analysis_times]

    return all_filtered_idx


def _time_resize(
        row: ArrayLike,
        size: int,
        add_one: bool
        ) -> np.ndarray:
    new = np.array(row) + add_one
    new.resize(size)
    return new


def _time_first(a: ArrayLike) -> ArrayLike:
    """``(variable, time, obs)`` as ``(time, variable * obs)``, the order of the observation values (stacked over variable and obs at each time)."""
    np_ = np if isinstance(a, np.ndarray) else jnp
    return np_.moveaxis(a, 1, 0).reshape(a.shape[1], -1)


def _pad_time_indices(
        obs_indices: ArrayLike,
        add_one: bool = True
        ) -> ArrayLike:
    """Pad observation indices for each analysis window.

    Args:
        obs_indices: List of arrays where each array contains
            obs indices for an analysis cycle. Result of _get_obs_indices.
        add_one: If True, will add one to all index values to encode
            indices to be masked out for DA (i.e. zeros represent indices to
            be masked out). Default is True.

    Returns:
        padded_indices: Array of padded obs_indices, with shape: 
            (num_analysis_cycles, max_obs_per_cycle).
    """
    # find longest row length
    # (at least one row, masked: windows without any observation keep the background)
    row_length = max(1, max(len(row) for row in obs_indices))
    padded_indices = np.array([_time_resize(row, row_length, add_one)
                               for row in obs_indices])

    return padded_indices


def _obs_resize(
        row: ArrayLike,
        size: float
        ) -> np.ndarray:
    new_vals_locs = np.array(np.stack(row), order='F')
    new_vals_locs.resize((new_vals_locs.shape[0], size))
    mask = np.ones_like(new_vals_locs[0]).astype(int)
    if size > len(row[0]):
        mask[-(size-len(row[0])):] = 0
    return np.vstack([new_vals_locs, mask]).T


def _pad_obs_locs(
        obs_vec: XarrayDatasetLike
        ) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
    """Pad observation location indices to equal spacing

    Args:
        obs_vec: Xarray containing times, locations, and values of obs.

    Returns:
        Tuple containing padded arrays of obs
            values and locations, and binary array masks where 1 is
            a valid observation value/location and 0 is not.
    """
    # Find longest row length
    row_length = max(obs_vec.values, key=len).__len__()
    padded_arrays_masks = np.array([_obs_resize(row, row_length) for row in
                                    np.stack([obs_vec.values,
                                              obs_vec.location_indices],
                                              axis=1)], dtype=float)
    vals, locs, masks = (padded_arrays_masks[...,0],
                         padded_arrays_masks[...,1:-1].astype(int),
                         padded_arrays_masks[...,2].astype(bool))
    if locs.shape[-1] == 1:
        locs = locs[..., 0]

    return vals, locs, masks


# ── Shared SPD linear algebra for the ETKF transform ──────────────────────
# Used by ETKF / ETKF4D (one global K x K solve) and LETKF / LETKF4D (one per
# grid point, under vmap).  Kept here (a cycler-agnostic module) so both the
# base ETKF and its LETKF subclass import the SAME solver without a circular
# import through the package __init__.

def _spd_inv_sqrt_ns(A: ArrayLike, n_iter: int = 20) -> jax.Array:
    """Inverse square root ``A^{-1/2}`` of an SPD matrix via Newton-Schulz.

    Coupled (product-form Denman-Beavers) iteration -- **matmul-only**, so XLA
    lowers it to batched GEMM on the accelerator, sidestepping the eigh/SVD
    kernels that XLA runs UNBATCHED (sequentially, on the host) for matrices
    wider than 32.  For the SPD ETKF transform this matches the eigh-based
    ``A^{-1/2}`` to round-off and is what makes the T42 LETKF solve GPU-bound.

    Scale ``B = A / s`` with ``s`` an UPPER BOUND on the spectral radius (row-
    sum / Gershgorin bound) so every eigenvalue of ``B`` lies in ``(0, 1]`` --
    the convergence region.  Iterate::

        Y_0 = B, Z_0 = I
        T   = 1.5 I - 0.5 Z_k Y_k
        Y_{k+1} = Y_k T,  Z_{k+1} = T Z_k

    ``Y_k -> B^{1/2}``, ``Z_k -> B^{-1/2}`` quadratically; undo the scale:
    ``A^{-1/2} = Z_inf / sqrt(s)``.  Operates on the last two axes, so it
    ``vmap``/batches cleanly.

    Args:
        A: SPD matrix (or batch), ``(..., K, K)``.
        n_iter: Coupled iterations (fp64 64x64, kappa<1e3: ~15 -> ~1e-12).

    Returns:
        ``A^{-1/2}``, same shape/dtype as ``A``.
    """
    A = jnp.asarray(A)
    dtype = A.dtype
    K = A.shape[-1]
    I = jnp.eye(K, dtype=dtype)
    # Gershgorin upper bound on the spectral radius: max absolute row sum.
    # (>= rho(A) for any A; tight enough that B=A/s has eigenvalues in (0,1].)
    s = jnp.max(jnp.sum(jnp.abs(A), axis=-1), axis=-1)         # (...,)
    s = jnp.maximum(s, jnp.asarray(jnp.finfo(dtype).tiny, dtype))
    s = s[..., None, None]
    Y = A / s
    Z = jnp.broadcast_to(I, A.shape).astype(dtype)
    half = jnp.asarray(0.5, dtype)
    three_half = jnp.asarray(1.5, dtype)

    # Gradient-checkpointed jax.lax.scan (was an unrolled Python for-loop):
    # identical matmul sequence, but reverse-mode AD no longer retains every
    # one of the n_iter (up to 40) iterations' (Y, Z, T) intermediates -- it
    # recomputes each step from its own (Y, Z) input during backward instead.
    # This matters most when A is BATCHED over many local solves (e.g.
    # LETKF4D's dense localization vmaps this over every grid point), where
    # an unrolled tape of shape (n_points, n_iter, K, K) is what actually
    # exhausted GPU memory for a real T21 (state_dim ~500+) reverse-mode
    # gradient (jax.grad through a full DA-cycle tape, W5 FSOI in MLTLM).
    # Forward numerics are byte-for-byte the same coupled iteration.
    @jax.checkpoint
    def _ns_step(carry, _):
        Y, Z = carry
        T = three_half * I - half * (Z @ Y)
        return (Y @ T, T @ Z), None

    (Y, Z), _ = jax.lax.scan(_ns_step, (Y, Z), xs=None, length=int(n_iter))
    return Z / jnp.sqrt(s)


def ns_iter_sweep(A, n_iters=(4, 8, 12, 16, 20, 30, 40, 60),
                  dtypes=("float32", "float64"), verbose=True):
    """Diagnose the Newton-Schulz SPD inverse-sqrt on YOUR transform.

    Before trusting the ``eigh_impl="newton_schulz"`` path for an ETKF/LETKF
    solve you should confirm, on a transform representative of your own system
    (its dimension, ensemble size, localization and inflation all set the
    conditioning of ``A = (K-1)/rho I + Y^T R^{-1} Y``), that (a) your working
    precision can converge at all and (b) ``ns_iters`` is large enough to reach
    the floor.  This routine runs the EXACT coupled iteration used internally
    (:func:`_spd_inv_sqrt_ns`) and captures the relative residual
    ``||Z A Z - I||_F / sqrt(K)`` at EVERY step, so it exposes both
    under-convergence and the round-off-driven late-iteration growth/divergence
    that the coupled form can suffer in low precision.

    Key facts it will surface: fp32 has a HARD precision floor set by ``cond2(A)``
    (no ``ns_iters`` overcomes it -- above ~1e8 fp32 diverges to NaN); fp64
    converges cleanly but high-conditioning transforms need more iterations
    (e.g. ~40 at cond2 >= 1e10, where 20 is under-converged).

    Args:
        A: An SPD transform ``(K, K)`` from your system (e.g. built as
            ``(K-1) I + Yb.T @ (Rinv * Yb)`` for one grid point), array-like.
        n_iters: Iteration counts to report the residual at.
        dtypes: Precisions to test (needs ``jax_enable_x64=True`` for float64).
        verbose: Print a per-precision summary table.

    Returns:
        ``dict`` keyed by dtype name -> ``dict`` with ``cond2`` (float),
        ``residuals`` (list, per-step in fp64 metric, length ``max(n_iters)``),
        ``best`` (min residual), ``best_iter`` (1-based), ``at`` (residual at
        each requested ``n_iters``), and ``late_growth`` (bool: residual rose
        >3x above its minimum after the minimum -- a divergence warning sign).
    """
    A64 = np.asarray(A, dtype=np.float64)
    K = A64.shape[-1]
    Iref = np.eye(K)
    w = np.linalg.eigvalsh(A64)
    cond2 = float(w[-1] / max(w[0], 1e-300))
    n_max = int(max(n_iters))
    out = {}
    for dtname in dtypes:
        dt = jnp.dtype(dtname)
        Adt = jnp.asarray(A64, dtype=dt)
        Ik = jnp.eye(K, dtype=dt)
        s = jnp.maximum(jnp.max(jnp.sum(jnp.abs(Adt), axis=-1)),
                        jnp.asarray(jnp.finfo(dt).tiny, dt))
        Y = Adt / s
        Z = Ik
        half = jnp.asarray(0.5, dt)
        three_half = jnp.asarray(1.5, dt)
        resids = []
        for _ in range(n_max):
            T = three_half * Ik - half * (Z @ Y)
            Y = Y @ T
            Z = T @ Z
            Zc = np.asarray(Z / jnp.sqrt(s), np.float64)
            resids.append(
                float(np.linalg.norm(Zc @ A64 @ Zc - Iref) / np.sqrt(K))
                if np.isfinite(Zc).all() else float("nan"))
        arr = np.array(resids)
        finite = arr[np.isfinite(arr)]
        if finite.size:
            best_i = int(np.nanargmin(arr))
            best = float(arr[best_i])
            tail = arr[best_i + 1:]
            late = bool(np.isfinite(tail).any()
                        and np.nanmax(tail) > 3.0 * best)
        else:
            best_i, best, late = -1, float("nan"), True
        at = {int(n): (float(arr[n - 1]) if n <= len(arr) else float("nan"))
              for n in n_iters}
        out[dtname] = dict(cond2=cond2, residuals=resids, best=best,
                           best_iter=best_i + 1, at=at, late_growth=late)
    if verbose:
        print(f"[ns_iter_sweep] K={K}  cond2(A)={cond2:.3e}")
        for dtname, r in out.items():
            per = "  ".join(f"n{n}={r['at'][n]:.1e}" for n in n_iters)
            print(f"  {dtname}: best={r['best']:.2e}@iter{r['best_iter']}  "
                  f"late-growth={r['late_growth']}\n        {per}")
    return out


def _resolve_eigh_impl(eigh_impl: str | None) -> str | None:
    """Validate/normalize an ``eigh_impl`` selector (shared by all cyclers).

    Accepts ``None``/``"qr"``/``"jacobi"``/``"newton_schulz"``/``"ns"`` (the
    last folds to ``"newton_schulz"``); anything else raises so a typo fails
    loudly at construction rather than silently defaulting.
    """
    _valid = ("qr", "jacobi", "newton_schulz", "ns")
    if eigh_impl is not None and str(eigh_impl).lower() not in _valid:
        raise ValueError(
            "eigh_impl must be None, 'qr', 'jacobi', or 'newton_schulz', "
            f"got {eigh_impl!r}")
    _ei = None if eigh_impl is None else str(eigh_impl).lower()
    return "newton_schulz" if _ei == "ns" else _ei


def _solve_pa_wa(A: ArrayLike, eigh_impl: str | None, ns_iters: int
                 ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Shared SPD solve ``Pa = A^{-1}``, ``Wa = ((K-1) A^{-1})^{1/2}``.

    The single source of truth for the ETKF transform's SPD linear algebra,
    used by :class:`ETKF`, :class:`ETKF4D` (one global ``K x K`` solve) and
    :class:`LETKF`/:class:`LETKF4D` (one per grid point, under ``vmap``).
    ``A = (K-1)/rho I + Y^T R^{-1} Y`` is SPD.

    Backends (all matching to round-off for SPD ``A``):
      * eigh-based (``None``/``qr``/``jacobi``): symmetric eigendecomp,
        ``Pa=(V/w)V^T``, ``Wa=(V sqrt((K-1)/w))V^T``.  ``None`` uses
        ``jnp.linalg.eigh`` (byte-identical to prior callers); the lax path
        swaps its ``(v, w)`` return to jnp's ``(w, v)``.
      * ``newton_schulz``: eigh-FREE.  ``_spd_inv_sqrt_ns`` computes
        ``Z = A^{-1/2}`` via a matmul-only coupled iteration (batched GEMM on
        the accelerator), then ``Pa = Z Z``, ``Wa = sqrt(K-1) Z``.

    Returns ``(Pa, Wa, ns_resid)`` where ``ns_resid`` is the relative
    convergence residual ``||Z A Z - I||_F / sqrt(K)`` on the NS path (a
    finite scalar signalling whether ``ns_iters`` sufficed), and ``NaN`` on
    the eigh paths (no iterative residual to report).
    """
    A = jnp.asarray(A)
    dtype = A.dtype
    K = A.shape[-1]
    I = jnp.eye(K, dtype=dtype)
    if _DEBUG_EIGH:
        jax.debug.print(
            "[_solve_pa_wa] A shape={s} dtype={d} all_finite={f} "
            "any_nan={n} any_inf={i} min={mn:.6e} max={mx:.6e}",
            s=A.shape, d=A.dtype, f=jnp.all(jnp.isfinite(A)),
            n=jnp.any(jnp.isnan(A)), i=jnp.any(jnp.isinf(A)),
            mn=jnp.min(A), mx=jnp.max(A))
    eigh_impl = _resolve_eigh_impl(eigh_impl)
    if eigh_impl == "newton_schulz":
        Z = _spd_inv_sqrt_ns(A, n_iter=int(ns_iters))          # A^{-1/2}
        Pa = Z @ Z                                             # A^{-1}
        Wa = jnp.sqrt(jnp.asarray(K - 1, dtype)) * Z           # ((K-1)A^{-1})^½
        # Relative residual of the inverse-sqrt: ||Z A Z - I||_F / sqrt(K).
        resid = (jnp.linalg.norm(Z @ A @ Z - I)
                 / jnp.sqrt(jnp.asarray(K, dtype)))
        return Pa, Wa, resid
    Pa, Wa = _eigh_pa_wa(A, eigh_impl)
    return Pa, Wa, jnp.asarray(jnp.nan, dtype)


def _eigh_decomp(A, eigh_impl):
    if eigh_impl is None:
        return jnp.linalg.eigh(A)
    # EighImplementation values are lowercase ("qr"/"jacobi"); the lax API
    # returns (v, w) -- swap to jnp's (w, v).
    impl = jax.lax.linalg.EighImplementation(eigh_impl)
    V, w_eig = jax.lax.linalg.eigh(A, implementation=impl)
    return w_eig, V


def _eigh_pa_wa_fwd(A, eigh_impl):
    """Forward ``Pa = pinv(A)``, ``Wa = ((K-1) pinv(A))^{1/2}`` (+ eigs)."""
    K = A.shape[-1]
    w_eig, V = _eigh_decomp(A, eigh_impl)
    inv_eig = jnp.where(w_eig > 0, 1.0 / w_eig, 0.0)
    Pa = (V * inv_eig) @ V.T                                   # pinv(A), SPD
    sqrt_eig = jnp.sqrt(jnp.clip((K - 1) * inv_eig, 0.0))
    Wa = (V * sqrt_eig) @ V.T                                  # ((K-1)A^{-1})^½
    return Pa, Wa, w_eig, V


_EIGH_CODES = (None, "qr", "jacobi")


def _eigh_pa_wa_plain(A, eigh_impl_code):
    Pa, Wa, _, _ = _eigh_pa_wa_fwd(A, _EIGH_CODES[eigh_impl_code])
    return Pa, Wa


_eigh_pa_wa_core = jax.custom_jvp(_eigh_pa_wa_plain, nondiff_argnums=(1,))


@_eigh_pa_wa_core.defjvp
def _eigh_pa_wa_core_jvp(eigh_impl_code, primals, tangents):
    """Daleckii-Krein JVP: ``dF = V (G o (V^T dA V)) V^T``.

    The divided differences of ``f1(l)=1/l`` and ``f2(l)=sqrt(K-1) l^{-1/2}``
    are used in CLOSED form, which is exact for ``l_i != l_j`` AND equals
    ``f'(l)`` at ``l_i == l_j`` -- so degenerate spectra (e.g. ``A=(K-1)/rho I``
    at a grid point with no obs in the localisation radius) give finite,
    exact derivatives.  Non-positive eigenvalues (the pinv branch, where
    f == 0) get G == 0; ``jnp.where`` guards use safe operands (double-where)
    so no NaN/inf leaks into the cotangent.
    """
    (A,), (dA,) = primals, tangents
    K = A.shape[-1]
    Pa, Wa, w, V = _eigh_pa_wa_fwd(A, _EIGH_CODES[eigh_impl_code])
    pos = w > 0
    ws = jnp.where(pos, w, jnp.ones_like(w))                   # safe eigs
    s = jnp.sqrt(ws)
    both = pos[:, None] & pos[None, :]
    # f1 = 1/l:       (f1(li)-f1(lj))/(li-lj) = -1/(li lj)
    G1 = jnp.where(both, -1.0 / (ws[:, None] * ws[None, :]), 0.0)
    # f2 = c l^{-1/2}: divided difference = -c / (si sj (si + sj))
    c = jnp.sqrt(jnp.asarray(K - 1, A.dtype))
    G2 = jnp.where(both, -c / (s[:, None] * s[None, :]
                               * (s[:, None] + s[None, :])), 0.0)
    dA = 0.5 * (dA + jnp.swapaxes(dA, -1, -2))
    dAh = V.T @ dA @ V
    dPa = V @ (G1 * dAh) @ V.T
    dWa = V @ (G2 * dAh) @ V.T
    return (Pa, Wa), (dPa, dWa)


def _eigh_pa_wa(A, eigh_impl):
    """eigh-based ``(Pa, Wa)`` with a degeneracy-safe Daleckii-Krein JVP."""
    return _eigh_pa_wa_core(A, _EIGH_CODES.index(eigh_impl))


# ── Shared observation-space DA metrics reduction ─────────────────────────
# Single source of truth for the native obs-space diagnostics emitted (opt-in)
# by every cycler's cycle(..., return_metrics=True) path.  All cyclers call
# THIS implementation so the reduction (masking, RMS, bias, spread) is
# identical across ETKF / ETKF4D / LETKF / LETKF4D / Var4D / Var4DOperator.

def _b_derived_obs_spread(H, C, active_mask, dtype=None):
    """RMS per-obs obs-space std implied by a state-space covariance ``C``.

    Deterministic (variational) analogue of the ensemble ``obs_space_spread``:
    projects ``C`` into obs space (``diag(H C H^T)``, the per-obs prior/posterior
    variance) and returns ``sqrt(mean_over_active(diag))``.  ``H`` is the
    observation operator (obs x state), ``C`` a state-space covariance (e.g. the
    static background ``B`` or the analysis posterior ``A``).  NaN when no active
    obs.  Used by Var3D/Var4D to emit the B-derived spread metrics in place of
    the ensemble estimate (which they do not have).
    """
    dtype = H.dtype if dtype is None else dtype
    H = jnp.asarray(H, dtype)
    C = jnp.asarray(C, dtype)
    active = jnp.asarray(active_mask, bool)
    m = active.astype(dtype)
    n = jnp.sum(m)
    per_obs_var = jnp.sum((H @ C) * H, axis=1)            # diag(H C H^T)
    safe = jnp.where(n > 0, n, jnp.asarray(1, dtype))
    return jnp.where(n > 0, jnp.sqrt(jnp.sum(per_obs_var * m) / safe),
                     jnp.asarray(jnp.nan, dtype))


def _obs_space_metrics(y, Hxb_mean, Hxa_mean, active_mask, sigma2_diag,
                       ens_obs=None, return_per_obs=False, dtype=None,
                       Hxa_end_mean=None, end_active_mask=None,
                       ens_obs_end=None, spread_background_override=None,
                       spread_analysis_end_override=None):
    """Aggregate (+ optional per-obs) observation-space DA metrics.

    All reductions are restricted to ACTIVE observations (``active_mask``);
    a cycle with zero active obs yields NaN scalars and ``n_active_obs=0``.
    Innovations are vs the actual observations ``y`` (O-F = y - Hxb_mean,
    O-A = y - Hxa_mean).  ``obs_space_spread_background`` (the PRIOR/background
    spread at the analysis time) is the RMS per-obs ensemble std when
    ``ens_obs`` is supplied; deterministic (variational) cyclers instead pass a
    precomputed B-derived scalar via ``spread_background_override`` (see
    :func:`_b_derived_obs_spread`).  It is NaN only when neither is supplied.
    ``dtype`` follows the analysis dtype (fp64 x64).

    End-of-window O-A (the quality of the ICs handed to the NEXT cycle):
    ``Hxa_end_mean`` is the analysis mean PROPAGATED TO THE WINDOW END, and
    ``end_active_mask`` selects the observations valid at the window end (obs
    whose true time == the window end).  When supplied, ``o_minus_a_rms_end``
    /``bias_a_end`` score ``y - Hxa_end_mean`` over the END-obs only; when
    omitted they are NaN.  These two scalars are ALWAYS present in the returned
    dict (NaN when not supplied) so the emitted metric schema is uniform across
    every cycler (a ``jax.lax.scan`` pytree-consistency requirement).

    End-of-window ANALYSIS spread (the spread of the ensemble handed to the
    NEXT cycle -- distinct from ``obs_space_spread_background``, which is the
    PRIOR spread at the analysis time ``tau``): ``ens_obs_end`` is the
    analysis-ensemble obs-space PERTURBATIONS (obs x ens) at the window end.
    When supplied, ``obs_space_spread_analysis_end`` is the RMS per-obs ensemble
    std over the END-obs (``end_active_mask``).  Deterministic (variational)
    cyclers instead pass a precomputed posterior scalar via
    ``spread_analysis_end_override`` (Var4D: the TLM-propagated posterior at the
    window end; Var3D-FGAT: the static posterior at ``tau``).  NaN only when
    neither is supplied.  Always present in the returned dict for schema
    uniformity.
    """
    dtype = y.dtype if dtype is None else dtype
    y = jnp.asarray(y, dtype)
    active = jnp.asarray(active_mask, bool)
    m = active.astype(dtype)
    n_active = jnp.sum(m)
    of = y - jnp.asarray(Hxb_mean, dtype)
    oa = y - jnp.asarray(Hxa_mean, dtype)
    of_m, oa_m = of * m, oa * m
    safe = jnp.where(n_active > 0, n_active, jnp.asarray(1, dtype))
    of_rms = jnp.sqrt(jnp.sum(of_m ** 2) / safe)
    oa_rms = jnp.sqrt(jnp.sum(oa_m ** 2) / safe)
    bias_f = jnp.sum(of_m) / safe
    bias_a = jnp.sum(oa_m) / safe
    if spread_background_override is not None:
        # Deterministic (variational) B-derived background spread; already a
        # reduced scalar (no per-obs / active masking to reapply here).
        spread = jnp.asarray(spread_background_override, dtype)
    elif ens_obs is None:
        spread = jnp.asarray(jnp.nan, dtype)
    else:
        per_obs_var = jnp.mean(jnp.asarray(ens_obs, dtype) ** 2, axis=1)
        spread = jnp.sqrt(jnp.sum(per_obs_var * m) / safe)
    s2a = jnp.where(active, jnp.asarray(sigma2_diag, dtype),
                    jnp.asarray(-jnp.inf, dtype))
    sigma_obs_max = jnp.sqrt(jnp.max(s2a))
    nan = jnp.asarray(jnp.nan, dtype)
    valid = n_active > 0

    # End-of-window O-A (next-cycle IC quality), scored over END-obs only.
    if Hxa_end_mean is None:
        oa_end_rms = nan
        bias_a_end = nan
        n_end = jnp.asarray(0, dtype)
    else:
        end_active = (active if end_active_mask is None
                      else jnp.asarray(end_active_mask, bool))
        me = end_active.astype(dtype)
        n_end = jnp.sum(me)
        safe_e = jnp.where(n_end > 0, n_end, jnp.asarray(1, dtype))
        oa_e = (y - jnp.asarray(Hxa_end_mean, dtype)) * me
        oa_end_rms = jnp.where(n_end > 0,
                               jnp.sqrt(jnp.sum(oa_e ** 2) / safe_e), nan)
        bias_a_end = jnp.where(n_end > 0, jnp.sum(oa_e) / safe_e, nan)

    # End-of-window ANALYSIS spread (next-cycle IC spread), over END-obs only;
    # emitted as ``obs_space_spread_analysis_end`` (cf. the PRIOR/background
    # spread at tau emitted as ``obs_space_spread_background``).
    if spread_analysis_end_override is not None:
        # Deterministic (variational) posterior spread scalar (Var4D:
        # TLM-propagated to the window end; Var3D-FGAT: static posterior at tau).
        spread_end = jnp.asarray(spread_analysis_end_override, dtype)
    elif ens_obs_end is None:
        spread_end = nan
    else:
        end_active_s = (active if end_active_mask is None
                        else jnp.asarray(end_active_mask, bool))
        me_s = end_active_s.astype(dtype)
        n_end_s = jnp.sum(me_s)
        safe_es = jnp.where(n_end_s > 0, n_end_s, jnp.asarray(1, dtype))
        per_obs_var_e = jnp.mean(jnp.asarray(ens_obs_end, dtype) ** 2, axis=1)
        spread_end = jnp.where(
                n_end_s > 0,
                jnp.sqrt(jnp.sum(per_obs_var_e * me_s) / safe_es), nan)

    out = {
        "o_minus_f_rms": jnp.where(valid, of_rms, nan),
        "o_minus_a_rms": jnp.where(valid, oa_rms, nan),
        "bias_f": jnp.where(valid, bias_f, nan),
        "bias_a": jnp.where(valid, bias_a, nan),
        "obs_space_spread_background": (
                spread if (ens_obs is None
                           or spread_background_override is not None)
                else jnp.where(valid, spread, nan)),
        "sigma_obs_max": jnp.where(valid, sigma_obs_max, nan),
        "n_active_obs": n_active.astype(dtype),
        "o_minus_a_rms_end": oa_end_rms,
        "bias_a_end": bias_a_end,
        "n_active_obs_end": n_end,
        "obs_space_spread_analysis_end": spread_end,
    }
    if return_per_obs:
        out["o_minus_f"] = jnp.where(active, of, nan)
        out["o_minus_a"] = jnp.where(active, oa, nan)
        out["obs_active"] = m
        # Differentiable (training-facing) innovations: ZERO-masked at inactive
        # obs via the safe-gradient DOUBLE-WHERE.  The eval fields above use
        # ``where(active, of, nan)``, whose reverse pass routes a NaN cotangent
        # into ``of`` at inactive slots (0*NaN=NaN), poisoning gradients even
        # when the forward value is finite.  Here we FIRST replace inactive
        # entries with a safe 0 (so no NaN/Inf enters the VJP), THEN multiply by
        # the 0/1 mask -- finite everywhere and correctly zero-gradient at
        # inactive obs.  ``of``/``oa`` are already finite (y - H x on real
        # inputs); the double-where also hardens against padded-obs NaNs.
        of_safe = jnp.where(active, of, jnp.asarray(0, dtype))
        oa_safe = jnp.where(active, oa, jnp.asarray(0, dtype))
        out["o_minus_f_masked"] = of_safe * m
        out["o_minus_a_masked"] = oa_safe * m
    return out


# ── Reshapeable, after-run-accessible metrics container ───────────────────
class CyclerMetrics:
    """Reshapeable container for a cycler's per-cycle obs-space DA metrics.

    Wraps the assembled per-cycle metrics (one row per analysis cycle) and is
    stored on the cycler instance after ``cycle(..., return_metrics=True)`` (as
    ``cycler.metrics``), so the diagnostics are accessible AFTER the run without
    having to thread the return tuple through every caller.  It is also still
    returned from ``cycle`` for backward compatibility.

    Backed by an internal :class:`xarray.Dataset` so it duck-types the previous
    ``metrics_ds[name].data`` / ``name in metrics_ds`` usage exactly (existing
    consumers need no change), while adding reshape / conversion / memory
    helpers:

    * ``to_dataset()``      -> the underlying :class:`xarray.Dataset`.
    * ``to_numpy()``        -> ``{name: np.ndarray}`` flat dict.
    * ``as_dict()``         -> alias of ``to_numpy()``.
    * ``keys()``            -> metric names.
    * ``reshape(**shape)``  -> a NEW CyclerMetrics with the leading ``cycle``
      axis reshaped (e.g. ``reshape(outer=n_outer, inner=n_inner)`` to split a
      flat cycle axis into a 2-D layout).
    * ``sel_cycles(sl)``    -> a NEW CyclerMetrics restricted to a cycle slice.
    * ``nbytes``            -> total array bytes held (memory stat).
    * ``memory_report()``   -> human-readable one-line memory/shape summary.

    Memory: in the default metrics mode only per-cycle SCALARS are held (tiny),
    so this is negligible even at high resolution; per-obs debug arrays
    (``metrics_mode='debug'``) are the only growth term and are surfaced via
    :attr:`nbytes` / :meth:`memory_report` so callers can watch usage at T42+.
    """

    def __init__(self, dataset: xr.Dataset):
        self._ds = dataset

    # -- duck-typing the previous xr.Dataset usage --------------------------
    def __getitem__(self, key):
        return self._ds[key]

    def __contains__(self, key):
        return key in self._ds

    def __iter__(self):
        return iter(self._ds)

    def keys(self):
        return list(self._ds.data_vars)

    @property
    def sizes(self):
        return self._ds.sizes

    # -- conversions --------------------------------------------------------
    def to_dataset(self) -> xr.Dataset:
        return self._ds

    def to_numpy(self) -> dict:
        return {k: np.asarray(self._ds[k].data) for k in self._ds.data_vars}

    def as_dict(self) -> dict:
        return self.to_numpy()

    # -- reshaping ----------------------------------------------------------
    def reshape(self, **shape) -> "CyclerMetrics":
        """Split the leading ``cycle`` axis into named dims (product must match).

        Example: ``m.reshape(experiment=3, cycle=10)`` turns a length-30 cycle
        axis into a ``(experiment, cycle)`` layout on every metric variable.
        """
        n = int(self._ds.sizes.get("cycle", 0))
        prod = int(np.prod(list(shape.values()))) if shape else 0
        if prod != n:
            raise ValueError(
                f"reshape product {prod} does not match cycle length {n}")
        new_dims = tuple(shape.keys())
        data_vars = {}
        for k in self._ds.data_vars:
            da = self._ds[k]
            trailing = tuple(d for d in da.dims if d != "cycle")
            arr = np.asarray(da.data).reshape(
                    tuple(shape.values()) + tuple(
                        da.sizes[d] for d in trailing))
            data_vars[k] = (new_dims + trailing, arr)
        return CyclerMetrics(xr.Dataset(data_vars))

    def sel_cycles(self, cycle_slice) -> "CyclerMetrics":
        return CyclerMetrics(self._ds.isel(cycle=cycle_slice))

    # -- memory -------------------------------------------------------------
    @property
    def nbytes(self) -> int:
        # Compute from shape/dtype (size * itemsize) rather than
        # ``np.asarray(...).nbytes`` so this works on JAX arrays -- including
        # traced ones under ``jax.grad``/``jax.jit`` -- without forcing a
        # device->host transfer or breaking the trace (differentiable-metrics
        # path, ``detach_metrics=False``).  Numeric result is identical for
        # numpy-backed datasets.
        total = 0
        for k in self._ds.data_vars:
            data = self._ds[k].data
            total += int(data.size) * int(data.dtype.itemsize)
        return int(total)

    def memory_report(self) -> str:
        mb = self.nbytes / (1024.0 ** 2)
        n_cycles = int(self._ds.sizes.get("cycle", 0))
        n_vars = len(self._ds.data_vars)
        has_obs = "obs" in self._ds.sizes
        obs = f", obs={int(self._ds.sizes.get('obs', 0))}" if has_obs else ""
        return (f"CyclerMetrics: {n_vars} vars, cycles={n_cycles}{obs}, "
                f"{mb:.3f} MiB")

    def __repr__(self) -> str:
        return f"<{self.memory_report()}>"