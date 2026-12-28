"""Class for matrix-free (operator-based) Var 4D Data Assimilation Cycler"""

import inspect
import os
import warnings
from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
import jax.scipy as jscipy
import numpy as np
import xarray as xr
from dabench import _xarray_jax as xj

from dabench import dacycler
import dabench.dacycler._utils as dac_utils
from dabench.dacycler._per_time_h import (LinearObsOperator,
                                          make_per_time_H, as_dtype,
                                          check_uncorrelated, drop_missing,
                                          is_function_operator,
                                          r_inv_diagonal)
from dabench.model import Model
from dabench.dacycler._var4d_operator_utils import (
    BFactors,
    ScanOptions,
    build_B_half,
    extract_B_factors,
    pcg_lanczos_solve,
    quadratic_cost,
    window_tlm_rollout,
    )
from dabench.dacycler._var4d_weak_utils import check_obs_steps, model_rollout
from dabench.dacycler._var4d_window_memory import auto_block, report_consts


# For typing
ArrayLike = np.ndarray | jax.Array
XarrayDatasetLike = xr.Dataset | xj.XjDataset
TLMOpFactory = Callable[[Model, ArrayLike], Callable[
        [ArrayLike, ArrayLike], ArrayLike]]



def _print_lanczos_kappa(alphas, betas, n_iter, outer):
    """Ritz values of the CG-implied Lanczos tridiagonal:
    T[k,k] = 1/a_k + b_{k-1}/a_{k-1}, T[k,k+1] = sqrt(b_k)/a_k."""
    n = int(n_iter)
    a = np.asarray(alphas, np.float64)[:n]
    b = np.asarray(betas, np.float64)[:n]
    if n < 2 or np.any(a <= 0):
        print(f"[lanczos/outer{outer}] n={n} (no estimate)", flush=True)
        return
    diag = 1.0 / a
    diag[1:] += b[:-1] / a[:-1]
    off = np.sqrt(np.maximum(b[:-1], 0.0)) / a[:-1]
    T = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    ev = np.linalg.eigvalsh(T)
    print(f"[lanczos/outer{outer}] n={n} ritz_min={ev[0]:.4e} "
          f"ritz_max={ev[-1]:.4e} kappa_est={ev[-1] / max(ev[0], 1e-300):.4e}",
          flush=True)

class Var4DOperator(dacycler.DACycler):
    """Matrix-free 4D-Var DA Cycler.

    Mirrors :class:`Var4D` but replaces the explicit-Jacobian path
    (``model_obj.compute_tlm`` returning a stacked ``(T, D, D)`` matrix
    plus ``bicgstab`` on ``I + B sum_t M^T H^T R^{-1} H M``) with a
    matrix-free operator path:

      * The tangent-linear model is provided as a callable
        ``tlm_op(x_t, dx_t) -> dx_{t+1}`` (e.g. produced by a TLM
        emulator's ``jax.vjp``).  No Jacobian is ever materialised.
      * The background-error covariance is supplied either as factors
        ``BFactors(U, sigma, sigma_bg)`` or as a callable
        ``B_half_op(v) -> dx`` and absorbed into the cost via the
        control-variable transform ``dx_0 = B^(1/2) v``.
      * The inner GN normal equation is solved by
        :func:`pcg_lanczos_solve`, which exposes the Lanczos
        tridiagonal / Ritz values as inner-loop diagnostics.

    The cycle / window / observation plumbing is inherited from
    :class:`DACycler`; ``_cycle_obsop`` is the only override required
    by ``cycle()``.  Suitable for high-dimensional ML-emulated TLMs
    where forming ``M`` densely is prohibitive.

    Args:
        system_dim: System dimension.
        delta_t: The timestep of the model (assumed uniform).
        model_obj: Forecast model object. Used only for the
            nonlinear background rollout via
            ``model_obj.forecast(state_vec, n_steps=...)``; the
            Jacobian is never queried.
        tlm_op_factory: Callable
            ``(model_obj, x_linear) -> tlm_op(x_t, dx_t)`` that closes
            the TLM at a specified linearisation state. Called once
            per outer iteration. The returned callable must be
            strictly linear in ``dx_t``.
        tlm_adj_op_factory: Optional adjoint factory with signature
            ``(model_obj, x_linear) -> tlm_adj_op(x_t, w_t)``. When
            None (default), the adjoint is obtained via ``jax.vjp``
            on the forward TLM, which is sufficient for the PCG-
            Lanczos HVP path.
        B_factors: Optional :class:`BFactors` background covariance
            factorisation. If None and ``B_half_op`` is also None,
            factors are estimated via :func:`extract_B_factors` on
            the outer-0 TLM with rank ``B_rank`` and ``B_probes``
            probes (or, if also None, falls back to identity).
        B_half_op: Optional matrix-free ``B^(1/2)`` callable. Takes
            precedence over ``B_factors`` when both are provided.
        B_half_factory: Optional per-cycle ``B^(1/2)`` factory
            ``B_half_factory(x_linear, tlm_op, outer_idx) -> apply_B_half``.
            Rebuilt at outer 0 of every analysis cycle from the current
            background ``x_linear`` (flow-dependent "errors of the day"
            B), then held fixed across the remaining outers of that
            window (unless ``refresh_B_each_outer``).  Used in place of a
            static ``B_factors`` / RSVD; ranks below ``B_half_op`` but
            above ``B_factors`` in the resolution order.
        B_rank: Retained rank for auto-built ``B_factors``. Default 50.
        B_probes: Number of Gaussian probes for the RSVD when
            auto-building. Default 64.
        B_floor: Isotropic floor for auto-built ``B_factors``.
        R: Observation error covariance matrix.
        H: Observation operator matrix.
        h: Nonlinear observation operator ``h(x) -> (obs_dim,)`` for one
            observation time (JAX-traceable; ``H`` must then be None).
            Compiled-window path only (``cycle(compile_once=True)``).
            Every outer loop recomputes the innovations ``y - h(x)`` on
            that outer's trajectory and relinearises: the inner loop uses
            ``H' = jvp(h)`` bound to the trajectory at each observation
            time (incremental 4D-Var with a nonlinear observation operator).
        n_outer_loops: Outer Gauss-Newton iterations. Default 3.
        n_inner_loops: Inner PCG-Lanczos iterations per outer (an int, or a list: one per outer loop, the last repeating).
            Default 30.
        inner_tol: Relative residual tolerance for inner solve.
        steps_per_window: Number of timesteps per analysis window.
        obs_window_indices: Trajectory step for each obs in the
            analysis window.
        refresh_B_each_outer: Not supported (True is refused): the control
            ``v`` is accumulated under one ``B^(1/2)``; with another one per
            outer loop it no longer describes the linearisation state and the
            outer loops do not converge.
        health: One line per outer loop with the cost terms, the inner solve
            and the gradient norm; with ``obs_groups`` a second line with Jo
            by observation type.
        outer_states: Compiled window, strong constraint: keep the start state
            and the REAL (nonlinear) cost of the background and of every outer
            loop in :attr:`outer_loops` (one dict per cycle), and print the
            real cost after the last loop, which the ``health`` lines leave
            out (their "after inner" is the quadratic model's value). A loop
            that ends with a higher real cost than an earlier one, or a
            non-finite one, prints an ALARM line. The analysis is unchanged.
        keep_outer: ``"last"`` (default): the analysis is the last loop's;
            ``"lowest_cost"``: that of the loop with the lowest real cost (the
            background counts as loop 0); a loop other than the last is named
            in the ALARM line. Needs ``outer_states``.
        tlm_checkpoint_block: Checkpoint the tangent-linear scan in blocks of
            this many steps (None: plain scan; see
            :class:`~dabench.dacycler._var4d_operator_utils.ScanOptions`).
            ``"auto"``: on the first call of the compiled window, the longest
            block whose measured memory is within ``window_memory_frac`` of the
            device memory.
        window_memory_frac: Needed with ``"auto"``.
        obs_in_scan, obs_per_step_max: See ``ScanOptions``. A window with more
            observation times at one step is refused.
        boundary_obs: An observation exactly between two windows of one
            ``cycle()`` call: ``"both"`` (default) windows assimilate it, or
            only the ``"earlier"`` one, whose analysis the next background
            already carries.
    """
    _in_4d: bool = True
    _uses_ensemble: bool = False

    def __init__(self,
                 system_dim: int,
                 delta_t: float,
                 model_obj: Model,
                 tlm_op_factory: TLMOpFactory,
                 tlm_adj_op_factory: TLMOpFactory | None = None,
                 B_factors: BFactors | None = None,
                 B_half_op: Callable[[ArrayLike], ArrayLike] | None = None,
                 B_half_factory: Callable[
                     [ArrayLike, Callable, int],
                     Callable[[ArrayLike], ArrayLike]] | None = None,
                 B_rank: int = 50,
                 B_probes: int = 64,
                 B_floor: float = 0.0,
                 R: ArrayLike | None = None,
                 H: ArrayLike | None = None,
                 h: Callable | None = None,
                 n_outer_loops: int = 3,
                 n_inner_loops: int | list = 30,
                 inner_tol: float = 1e-6,
                 steps_per_window: int = 1,
                 obs_window_indices: ArrayLike | None = None,
                 refresh_B_each_outer: bool = False,
                 lm_lambda: float = 0.0,
                 lm_relative: bool = False,
                 lm_power_iters: int = 3,
                 verbose: bool = False,
                 health: bool = False,
                 obs_groups=None,
                 outer_states: bool = False,
                 keep_outer: str = "last",
                 tlm_checkpoint_block: int | str | None = None,
                 window_memory_frac: float | None = None,
                 obs_in_scan: bool = False,
                 obs_per_step_max: int = 1,
                 boundary_obs: str = "both",
                 **kwargs
                 ):
        self.steps_per_window = steps_per_window
        self.obs_window_indices = obs_window_indices
        self.n_outer_loops = n_outer_loops
        self.n_inner_loops = n_inner_loops

        self.inner_tol = inner_tol
        self.tlm_op_factory = tlm_op_factory
        self.tlm_adj_op_factory = tlm_adj_op_factory
        self.B_factors = B_factors
        self.B_half_op = B_half_op
        self.B_half_factory = B_half_factory
        self._window_B_half = None      # B^(1/2) of the window being computed, set at its outer loop 0
        self.B_rank = int(B_rank)
        self.B_probes = int(B_probes)
        self.B_floor = float(B_floor)
        if refresh_B_each_outer:
            raise NotImplementedError(
                "refresh_B_each_outer: the accumulated control v belongs to "
                "one B^(1/2); rebuilding B between outer loops gives an "
                "analysis that depends on their number")
        if boundary_obs not in ("both", "earlier"):
            raise ValueError(f"boundary_obs {boundary_obs!r}: 'both' or 'earlier'")
        self.boundary_obs = boundary_obs
        auto = tlm_checkpoint_block == "auto"
        if auto and not window_memory_frac:
            raise ValueError("tlm_checkpoint_block='auto' needs window_memory_frac")
        self._auto_frac = float(window_memory_frac) if auto else None
        self._scan = ScanOptions(
            None if auto or not tlm_checkpoint_block else int(tlm_checkpoint_block),
            bool(obs_in_scan), int(obs_per_step_max))
        self.lm_lambda = float(lm_lambda)
        self.lm_relative = bool(lm_relative)
        self.lm_power_iters = int(lm_power_iters)
        self.verbose = bool(verbose)
        # one line per outer loop (cost terms, PCG iterations, gradient norm) through jax.debug.print: a static flag, so the compiled
        # window is built once either way and is unchanged when it is off
        self.health = bool(health)
        # (name, first, stop) column ranges of the observation vector: with health, Jo and the observation count of each group on a second line
        self.obs_groups = tuple((str(n), int(a), int(b)) for n, a, b in (obs_groups or ()))
        if keep_outer not in ("last", "lowest_cost"):
            raise ValueError(f"keep_outer {keep_outer!r}: 'last' or 'lowest_cost'")
        if keep_outer != "last" and not outer_states:
            raise ValueError("keep_outer='lowest_cost' needs outer_states=True")
        self.outer_states = bool(outer_states)
        self.keep_outer = keep_outer
        self.outer_loops = []           # with outer_states: one dict per cycle of the last cycle() call

        if R is not None and np.ndim(R) == 2:
            check_uncorrelated(R)
        if H is not None and not is_function_operator(H):
            H = jnp.array(H)

        super().__init__(system_dim=system_dim,
                         delta_t=delta_t,
                         model_obj=model_obj,
                         B=None, R=R, H=H, h=h)

    def inner_at(self, outer_idx) -> int:
        """Inner iterations of outer loop `outer_idx`: `n_inner_loops` an int (every outer) or a schedule (a list, one per outer; the last entry repeats), e.g. few inner
        iterations while the trajectory is far from the observations and more once the outer loops have brought it close."""
        n = self.n_inner_loops
        if isinstance(n, (list, tuple)):
            return int(n[min(int(outer_idx), len(n) - 1)])
        return int(n)

    def _calc_default_H(self,
                        obs_loc_indices: ArrayLike
                        ) -> jax.Array:
        Hs = jnp.zeros((obs_loc_indices.shape[0], obs_loc_indices.shape[1],
                        self.system_dim),
                       dtype=jnp.float32)
        return Hs.at[jnp.arange(Hs.shape[0])[:, None],
                     jnp.arange(Hs.shape[1])[None], obs_loc_indices].set(1.0)

    def _calc_default_R(self,
                        obs_values: ArrayLike,
                        obs_error_sd: float
                        ) -> jax.Array:
        return jnp.identity(obs_values[0].shape[0])*(obs_error_sd**2)

    def _rollout_background(self,
                            x0_ds: XarrayDatasetLike,
                            n_steps: int
                            ) -> jax.Array:
        """Nonlinear background rollout via ``model_obj.forecast``.

        Returns the stacked trajectory as a plain JAX array of shape
        ``(n_steps, system_dim)`` (the DABench ``forecast`` contract:
        ``n_steps`` frames, last at the window boundary); the xarray
        scaffolding is unwrapped here because the inner loop is purely
        algebraic.
        """
        _, X_ds = self.model_obj.forecast(x0_ds, n_steps=n_steps)
        X_ar = X_ds.to_stacked_array('system', ['time'])
        return jnp.asarray(X_ar.data)

    def _innerloop_4d(self,
                      x_b_traj: ArrayLike,
                      v_total: ArrayLike,
                      tlm_op: Callable[[ArrayLike, ArrayLike], ArrayLike],
                      apply_B_half: Callable[[ArrayLike], ArrayLike],
                      Hs: ArrayLike,
                      obs_vals: ArrayLike,
                      obs_window_indices: ArrayLike,
                      obs_time_mask: ArrayLike,
                      R_inv_diag: ArrayLike,
                      outer_idx: int = 0,
                      aux: tuple | None = None,
                      ) -> tuple[jax.Array, dict]:
        """PCG-Lanczos inner solve in CVT v-space.

        Precomputes the innovations against the current outer's
        background trajectory, builds the matrix-free Gauss-Newton
        HVP via ``jax.jvp(jax.grad(J), ...)``, and runs PCG-Lanczos
        to refine ``v_total`` by ``delta_v``.

        ``aux = (times, inputs)`` (compiled-window path) is passed to the
        four-argument TLM ``tlm_op(x_t, dx_t, t_k, u_k)``.

        Returns:
            Tuple ``(delta_v, info)`` where ``info`` is the PCG
            diagnostics dict from :func:`pcg_lanczos_solve`.
        """
        innovations = jax.vmap(
                lambda i: obs_vals[i] - Hs[i] @ x_b_traj[obs_window_indices[i]]
                )(jnp.arange(Hs.shape[0]))

        if self.verbose:
            jax.debug.print(
                    "  [idx/outer{o}] x_b_traj.shape={s}  "
                    "obs_window_indices={owi}  obs_time_mask={otm}",
                    o=outer_idx, s=jnp.array(x_b_traj.shape),
                    owi=obs_window_indices, otm=obs_time_mask)
            innov_norms = jnp.linalg.norm(innovations, axis=-1)
            jax.debug.print(
                    "  [innov/outer{o}] per-obs ||y - H x_b||={n}",
                    o=outer_idx, n=innov_norms)

        kw_aux = {} if aux is None else dict(aux=aux)

        def J_of_dv(dv: ArrayLike) -> jax.Array:
            return quadratic_cost(
                    dv, v_total,
                    tlm_op=tlm_op,
                    x_b_traj=x_b_traj,
                    Hs=Hs,
                    innovations=innovations,
                    obs_window_indices=obs_window_indices,
                    obs_time_mask=obs_time_mask,
                    R_inv_diag=R_inv_diag,
                    apply_B_half=apply_B_half,
                    scan=self._scan,
                    **kw_aux,
                    )

        grad_J = jax.grad(J_of_dv)
        dv0 = jnp.zeros_like(v_total)
        b_rhs = -grad_J(dv0)

        if self.verbose:
            def J_b_only(dv: ArrayLike) -> jax.Array:
                v_full = v_total + dv
                return 0.5 * jnp.sum(v_full * v_full)
            gb = jax.grad(J_b_only)(dv0)
            go = -b_rhs - gb
            jax.debug.print(
                    "  [grad/outer{o}] ||grad J_b||={gb:.3e}  "
                    "||grad J_o||={go:.3e}  ratio_o/b={r:.3e}",
                    o=outer_idx,
                    gb=jnp.linalg.norm(gb),
                    go=jnp.linalg.norm(go),
                    r=jnp.linalg.norm(go) / jnp.maximum(
                            jnp.linalg.norm(gb), 1e-30))

        lm = self._damping(grad_J, dv0, outer_idx)

        def hvp_fn(p: ArrayLike) -> jax.Array:
            return jax.jvp(grad_J, (dv0,), (p,))[1] + lm * p

        delta_v, info = pcg_lanczos_solve(
                hvp_fn, b_rhs,
                max_iter=self.inner_at(outer_idx), tol=self.inner_tol,
                verbose=self.verbose,
                verbose_tag=f"pcg/outer{int(outer_idx)}")
        if os.environ.get("DABENCH_LANCZOS_KAPPA"):
            # extreme Ritz values of the inner-loop Hessian from the CG
            # coefficients (Lanczos tridiagonal): an estimate of the
            # condition number the solver faces. Diagnostic only.
            jax.debug.callback(_print_lanczos_kappa, info["alphas"],
                               info["betas"], info["n_iter"],
                               int(outer_idx))
        if self.verbose:
            J0 = J_of_dv(dv0)
            J_star = J_of_dv(delta_v)
            jax.debug.print(
                    "  [J/outer{outer}] J(0)={J0:.3e}  "
                    "J(dv*)={Js:.3e}  ratio={r:.3e}",
                    outer=outer_idx, J0=J0, Js=J_star,
                    r=J_star / jnp.where(J0 > 0, J0, jnp.ones_like(J0)))
        if self.health:
            info["health"] = self._health_terms(
                    innovations, R_inv_diag, obs_time_mask, v_total,
                    J_of_dv(delta_v), b_rhs, info)
        return delta_v, info

    def _damping(self, grad_J, z0, outer_idx):
        """Levenberg-Marquardt damping of the inner normal equation,
        ``(H + lm I) dz = b``: shrinks the inner step when H is poorly
        conditioned or when the TLM is not valid over a full step.

        With ``lm_relative`` it is ``lm_lambda`` times the spectral radius of
        the observation term S of ``H = I + S`` (power iteration), which
        carries the ``(sigma_b / sigma_o)^2`` factor: an absolute damping does
        nothing when ``||S|| >> 1``. ``z0`` is the zero control increment
        (``v``, or ``v`` and ``chi`` in the weak constraint)."""
        if not (self.lm_relative and self.lm_lambda > 0.0):
            return self.lm_lambda

        def S_apply(p: ArrayLike) -> jax.Array:
            return jax.jvp(grad_J, (z0,), (p,))[1] - p

        u0 = jax.random.normal(jax.random.PRNGKey(int(outer_idx)),
                               z0.shape, dtype=z0.dtype)
        u0 = u0 / jnp.maximum(jnp.linalg.norm(u0), 1e-30)

        def _pi_step(u: ArrayLike, _: None) -> tuple[jax.Array, jax.Array]:
            w = S_apply(u)
            nrm = jnp.linalg.norm(w)
            return w / jnp.maximum(nrm, 1e-30), nrm

        _, rho_hist = jax.lax.scan(_pi_step, u0, xs=None,
                                   length=max(int(self.lm_power_iters), 1))
        rho_S = rho_hist[-1]
        lm = self.lm_lambda * jnp.maximum(rho_S, 1e-30)
        if self.verbose:
            jax.debug.print("  [lm/outer{o}] relative: rho(S)={r:.3e}  "
                            "lambda_eff={le:.3e}", o=outer_idx, r=rho_S, le=lm)
        return lm

    def _health_terms(self, innovations, R_inv_diag, obs_time_mask, v_total,
                      J_inner, b_rhs, info, chi_total=None) -> dict:
        """The numbers of the ``health`` lines of one outer loop: the nonlinear
        cost at its iterate, the quadratic model's value ``J_inner`` after the
        inner solve, and Jo by observation type (``obs_groups``)."""
        w = jnp.broadcast_to(R_inv_diag, innovations.shape)
        act = obs_time_mask[:, None] & (w > 0) & (innovations != 0)  # dense observation vectors: unobserved elements carry a zero innovation, they are not observations
        jo = jnp.where(act, 0.5 * w * innovations * innovations, 0.0)
        out = dict(Jb=0.5 * jnp.sum(v_total * v_total), Jo=jnp.sum(jo),
                   p=jnp.sum(act), J1=J_inner, g=jnp.linalg.norm(b_rhs),
                   n=info["n_iter"], c=info["converged"],
                   by_type=[(jnp.sum(jo[:, a:b]), jnp.sum(act[:, a:b]))
                            for _, a, b in self.obs_groups])
        if chi_total is not None:
            out["Jq"] = 0.5 * jnp.sum(chi_total * chi_total)
        return out

    def _print_health(self, outer, h) -> None:
        """The ``health`` lines from the (host) values of :meth:`_health_terms`."""
        h = jax.tree_util.tree_map(lambda a: np.asarray(a).item(), h)
        J = h["Jb"] + h.get("Jq", 0.0) + h["Jo"]
        jq = f"Jq {h['Jq']:.3e} + " if "Jq" in h else ""
        print(f"[4dvar-health] outer {int(outer)}: J {J:.4e} = Jb {h['Jb']:.3e} + {jq}"
              f"Jo {h['Jo']:.3e} (2Jo/p {2 * h['Jo'] / max(h['p'], 1):.3f}, p {h['p']}) | "
              f"after inner: J {h['J1']:.4e} (ratio {h['J1'] / (J if J > 0 else 1.0):.3f}) | "
              f"|grad| {h['g']:.3e} | PCG {h['n']} it, converged {h['c']}", flush=True)
        if self.obs_groups:
            print(f"[4dvar-health] outer {int(outer)}: Jo by type: "
                  + ", ".join(f"{nm} {jo:.3e} (p {n})" for (nm, _, _), (jo, n)
                              in zip(self.obs_groups, h["by_type"])), flush=True)

    def _run_window(self, window, x_b, args) -> tuple[jax.Array, jax.Array]:
        """``(x_a, trajectory)`` of the compiled window; its health values
        (a third output) are printed here: a print from inside the program
        would keep JAX from storing it in the persistent compilation cache.
        With ``outer_states`` a fourth output goes to ``self.outer_loops``."""
        x_a, traj, *more = window(x_b, *args)
        for outer, h in enumerate(more[0] if more else ()):
            self._print_health(outer, h)
        if len(more) > 1:
            o = {k: np.asarray(v) for k, v in more[1].items()}
            o["kept"] = int(o["kept"])
            self.outer_loops.append(o)
            self._print_outer_costs(o)
        return x_a, traj

    def _print_outer_costs(self, o) -> None:
        """The real cost after every outer loop, and an ALARM for a loop that
        raised it or for an analysis that is not the last loop's."""
        J, last = o["Jb"] + o["Jo"], len(o["Jo"]) - 1
        print("[4dvar-outer] real cost: background " + f"{J[0]:.4e}"
              + "".join(f", after loop {k} {J[k]:.4e}" for k in range(1, last + 1))
              + f" | last: Jb {o['Jb'][last]:.3e} + Jo {o['Jo'][last]:.3e}"
              f" | analysis from loop {o['kept']}", flush=True)
        for k in range(1, last + 1):
            if not J[k] <= J[k - 1]:        # also a NaN
                print(f"[4dvar-outer] ALARM: outer loop {k} raised the real "
                      f"cost ({J[k - 1]:.4e} -> {J[k]:.4e}): its inner solve "
                      "failed or its step left the linear range", flush=True)
        if o["kept"] != last:
            print(f"[4dvar-outer] ALARM: the analysis is that of loop "
                  f"{o['kept']}, not of the last loop {last} "
                  "(keep_outer='lowest_cost')", flush=True)

    def _supports_outer_states(self) -> bool:
        """Whether this cycler's compiled window has the outer loops of
        :meth:`Var4DOperator._window_inputs`."""
        return type(self)._window_inputs is Var4DOperator._window_inputs

    def _real_cost(self, traj, v, Hs, obs_vals, owi, obs_time_mask,
                   R_inv_diag) -> tuple[jax.Array, jax.Array]:
        """``(Jb, Jo)`` of the nonlinear trajectory ``traj`` from the start
        state with control ``v``: the terms of the ``health`` line."""
        d = jax.vmap(lambda i: obs_vals[i] - Hs[i] @ traj[owi[i]])(
                jnp.arange(Hs.shape[0]))
        w = jnp.broadcast_to(R_inv_diag, d.shape) * obs_time_mask[:, None]
        return 0.5 * jnp.sum(v * v), 0.5 * jnp.sum(w * d * d)

    def _ensure_B_half(self,
                       x_linear: ArrayLike,
                       tlm_op: Callable[[ArrayLike, ArrayLike], ArrayLike],
                       outer_idx: int
                       ) -> Callable[[ArrayLike], ArrayLike]:
        """Resolve the ``B^(1/2)`` callable for the current outer.

        Preference order: user-supplied ``B_half_op`` >
        per-cycle ``B_half_factory`` > user-supplied ``B_factors`` >
        RSVD-built factors from :func:`extract_B_factors`.  Whatever depends
        on the window's background is built at its outer loop 0 and kept for
        the others, never for the next window or call (it may be a tracer of
        this one).
        """
        if self.B_half_op is not None:
            return self.B_half_op
        if self.B_half_factory is None and self.B_factors is not None:
            return build_B_half(self.B_factors)
        if outer_idx == 0:
            if self.B_half_factory is not None:
                self._window_B_half = self.B_half_factory(
                        x_linear, tlm_op, outer_idx)
            else:
                self._window_B_half = build_B_half(extract_B_factors(
                        lambda dx: tlm_op(x_linear, dx),
                        system_dim=int(self.system_dim),
                        K=self.B_rank, E=self.B_probes,
                        sigma_bg=self.B_floor,
                        dtype=x_linear.dtype))
        return self._window_B_half

    def _cycle_obsop(self,
                     xb0_ds: XarrayDatasetLike,
                     obs_values: ArrayLike,
                     obs_loc_indices: ArrayLike,
                     obs_time_mask: ArrayLike,
                     obs_loc_mask: ArrayLike,
                     H: ArrayLike | None = None,
                     h: Callable | None = None,
                     R: ArrayLike | None = None,
                     B: ArrayLike | None = None,
                     obs_window_indices=None,
                     ) -> XarrayDatasetLike:
        """One analysis window: incremental GN with matrix-free TLM.

        Resolves ``Hs`` / ``R`` / observation alignment exactly the
        way :meth:`Var4D._cycle_obsop` does, then runs ``n_outer_loops``
        outer iterations of: (1) nonlinear rollout, (2) close TLM at
        the current linearisation, (3) ensure ``B^(1/2)``, (4) PCG-
        Lanczos inner solve in v-space, (5) accumulate ``v_total``.
        Returns the analysis ``x_a = x_b + B^(1/2) v_total`` as an
        xarray Dataset on the same coordinates as ``xb0_ds``.
        """
        if H is None and h is None:
            if self.H is None:
                if self.h is None:
                    H = self._calc_default_H(obs_loc_indices)
                    Hs = jax.lax.cond(
                            self._obs_vector.stationary_observers,
                            lambda: H,
                            lambda: (obs_loc_mask[:, :, jnp.newaxis] * H))
                else:
                    raise ValueError(
                            "Var4DOperator only supports linear H (matrix).")
            else:
                # Single H (obs_dim, system_dim); per-time mask applied to the
                # product, never materialised as (T, obs_dim, system_dim).
                Hs = make_per_time_H(
                        self.H, obs_values.shape[0], obs_loc_mask,
                        self._obs_vector.stationary_observers)

        if self.outer_states:
            raise NotImplementedError(
                "outer_states needs the compiled-window path "
                "(cycle(compile_once=True))")
        if self._auto_frac:
            raise NotImplementedError(
                "tlm_checkpoint_block='auto' needs the compiled-window path "
                "(cycle(compile_once=True))")
        if jnp.ndim(self.obs_error_sd) == 2:
            raise NotImplementedError(
                "an error per observation (2-D obs_error_sd) needs the "
                "compiled-window path (model_inputs, obs_inputs or "
                "compile_once)")
        # diagonal R stays a vector (a dense (N, N) R OOMs real networks)
        R_inv_diag = r_inv_diagonal(R if R is not None else self.R,
                                    obs_values.shape[-1], self.obs_error_sd)
        obs_values, R_inv_diag = drop_missing(obs_values, R_inv_diag)

        # Cache the original coords / template so we can reattach them
        # to the analysis state at the end.
        xb0_xr = (xb0_ds.to_xarray()
                  if isinstance(xb0_ds, xj.XjDataset) else xb0_ds)
        x_b0 = jnp.asarray(
                xb0_xr.to_stacked_array('system', []).data).ravel()
        v_total = jnp.zeros_like(x_b0)
        apply_B_half = None
        last_info: dict | None = None
        xb_traj0 = None                       # outer-0 background trajectory

        for outer in range(self.n_outer_loops):
            # Linearisation state for this outer:
            #   outer 0  → x_b (no v yet)
            #   outer >0 → x_b + B^(1/2) v_total
            x_l = (x_b0 if apply_B_half is None
                   else x_b0 + apply_B_half(v_total))
            x_l_ds = self._array_to_dataset_like(x_l, xb0_xr)
            x_b_traj = self._rollout_background(
                    x_l_ds, n_steps=self.steps_per_window)
            if outer == 0:
                xb_traj0 = x_b_traj

            tlm_op = self.tlm_op_factory(self.model_obj, x_b_traj[0])
            apply_B_half = self._ensure_B_half(x_b_traj[0], tlm_op, outer)

            delta_v, info = self._innerloop_4d(
                    x_b_traj, v_total, tlm_op, apply_B_half,
                    Hs, obs_values, jnp.asarray(obs_window_indices),
                    obs_time_mask, R_inv_diag,
                    outer_idx=outer)
            v_total = v_total + delta_v
            last_info = info
            if self.health:
                jax.debug.callback(self._print_health, outer, info["health"], ordered=False)

        # Convergence guard (behaviour-neutral): warn once per window when
        # the final inner solve did not reach inner_tol, so an under-
        # converged cycle flags itself instead of silently degrading the
        # analysis.  Emitting an aggregate k/N count across windows would
        # require changing the base cycler's scan return signature, which
        # we deliberately avoid; this prints per failing window and is
        # silent on success.
        _ni = last_info["n_iter"]
        _rel = (last_info["residual_norms"][_ni]
                / jnp.maximum(last_info["residual_norms"][0], 1e-30))
        jax.lax.cond(
                last_info["converged"],
                lambda: None,
                lambda: jax.debug.print(
                    "[warn] inner PCG not converged: n_iter={n}/{m} "
                    "rel={r:.2e} (tol={t:.0e}); if analysis is degraded "
                    "raise --n-inner / --lm-relative -- but note early "
                    "stopping can be benign regularisation at tight "
                    "sigma_obs (more iters are not always better).",
                    n=_ni, m=self.inner_at(self.n_outer_loops - 1), r=_rel, t=self.inner_tol),
                )

        x_a = x_b0 + apply_B_half(v_total)
        xa_ds = self._array_to_dataset_like(x_a, xb0_xr)
        if not self._return_metrics:
            return xa_ds
        dtype = x_a.dtype
        xa_traj = self._rollout_background(xa_ds, n_steps=self.steps_per_window)
        Hs_m = as_dtype(Hs, dtype)
        owi = jnp.asarray(obs_window_indices)
        Hxb = jax.vmap(lambda i: Hs_m[i] @ xb_traj0[owi[i]])(
                jnp.arange(Hs_m.shape[0]))
        Hxa = jax.vmap(lambda i: Hs_m[i] @ xa_traj[owi[i]])(
                jnp.arange(Hs_m.shape[0]))
        y = jnp.asarray(obs_values, dtype).reshape(-1)
        obs_dim = Hs_m.shape[1]
        active = (jnp.repeat(jnp.asarray(obs_time_mask, bool), obs_dim)
                  & jnp.asarray(obs_loc_mask, bool).reshape(-1)
                  & (R_inv_diag > 0).reshape(-1))
        # R_inv_diag is per-obs-location (obs_dim,); sigma2 = 1/R_inv on active
        # entries, broadcast across the n_times obs slots to the flat obs axis.
        sigma2_loc = jnp.where(R_inv_diag > 0,
                               1.0 / jnp.where(R_inv_diag > 0, R_inv_diag,
                                               jnp.ones_like(R_inv_diag)),
                               jnp.zeros_like(R_inv_diag))
        sigma2_diag = jnp.broadcast_to(
                sigma2_loc.astype(dtype),
                (Hs_m.shape[0], obs_dim)).reshape(-1)

        # End-of-window O-A (next-cycle IC quality): analysis re-forecast to the
        # window END, scored against obs valid at the end (owi == last idx).
        end_idx = self.steps_per_window - 1
        Hxa_end = jax.vmap(lambda i: Hs_m[i] @ xa_traj[end_idx])(
                jnp.arange(Hs_m.shape[0]))
        end_active = (active & jnp.repeat(owi == end_idx, obs_dim))
        # NOTE: obs-space SPREAD overrides are omitted here (=> NaN, schema
        # uniform with Var4DBackprop).  This is a MATRIX-FREE cycler: B and the
        # window TLM are applied as operators (apply_B_half / tlm_op), never
        # materialised, precisely to avoid O(system_dim) dense cost.  Deriving
        # obs_space_spread_background / _analysis_end (as Var4D does) would
        # require densifying B_half and M via system_dim matvecs per cycle,
        # defeating the operator design; the O-F/O-A innovations that training
        # and forensics consume do NOT depend on the spreads.
        metrics = dac_utils._obs_space_metrics(
                y, Hxb.reshape(-1).astype(dtype), Hxa.reshape(-1).astype(dtype),
                active, sigma2_diag, ens_obs=None,
                return_per_obs=(self._metrics_mode == "debug"), dtype=dtype,
                Hxa_end_mean=Hxa_end.reshape(-1).astype(dtype),
                end_active_mask=end_active)
        return xa_ds, metrics

    # ------------------------------------------------------------------
    # Compiled-window path (``cycle(model_inputs=..., obs_inputs=...,
    # compile_once=True)``): the window is one jax.jit-ed function of the
    # per-cycle data, built once per cycler instance and configuration.
    # ------------------------------------------------------------------
    _supports_inputs: bool = True

    def _model_step_inputs(self) -> Callable:
        """The model step as ``F(x, t, u)`` on a flat state, detected once.

        ``model_obj.step_fn()`` may return ``F(x)`` (time-independent model,
        wrapped) or ``F(x, t, u)`` (``t`` the model time of the step, ``u``
        its row of ``model_inputs``, None when there are none).
        """
        F3 = getattr(self, "_step3", None)
        if F3 is None:
            if not callable(getattr(self.model_obj, "step_fn", None)):
                raise NotImplementedError(
                    "the compiled-window path needs model_obj.step_fn() "
                    "returning F(x) or F(x, t, u) on a flat state")
            F = self.model_obj.step_fn()
            F3 = F if _n_positional(F) >= 3 else (lambda x, t, u: F(x))
            self._step3 = F3
        return F3

    def _tlm_op_inputs(self, x_linear: ArrayLike) -> Callable:
        """Four-argument TLM ``tlm_op(x_t, dx_t, t_k, u_k)``.

        A user ``tlm_op_factory`` whose op takes four arguments is used as
        is; one whose op takes two (time-independent) is wrapped; with no
        factory the TLM is ``jax.jvp`` of the model step at ``(t_k, u_k)``.
        """
        if self.tlm_op_factory is not None:
            op = self.tlm_op_factory(self.model_obj, x_linear)
            if _n_positional(op) >= 4:
                return op
            return lambda x_t, dx_t, t_k, u_k: op(x_t, dx_t)
        F = self._model_step_inputs()
        return lambda x_t, dx_t, t_k, u_k: jax.jvp(
                lambda x: F(x, t_k, u_k), (x_t,), (dx_t,))[1]

    def _check_B_compiled(self) -> None:
        if (self.B_half_op is None and self.B_half_factory is None
                and self.B_factors is None):
            raise NotImplementedError(
                "the compiled-window path needs B_half_op, B_half_factory or "
                "B_factors")

    def _obs_steps(self, obs_times: ArrayLike) -> jax.Array:
        """The model step of each observation time (relative to the window
        start)."""
        return jnp.argmin(jnp.abs(obs_times[:, None]
                                  - self._model_timesteps[None]), axis=1)

    def _obs_times_per_step(self) -> tuple:
        """The most observation times one model step can take in this solver
        (None: any number), and why."""
        if self._scan.obs_in_scan:
            return self._scan.obs_per_step_max, "obs_per_step_max with obs_in_scan"
        return None, ""

    def _resolve_Hs_inputs(self, obs_values, obs_loc_indices, obs_loc_mask,
                           obs_inputs):
        """``Hs`` as in :meth:`_cycle_obsop`, with ``obs_inputs`` bound per
        time when ``H`` takes them."""
        if self.H is None:
            if self.h is not None:
                raise ValueError(
                    "a nonlinear h needs the compiled-window path "
                    "(cycle(compile_once=True))")
            if obs_inputs is not None:
                raise ValueError(
                    "obs_inputs need a LinearObsOperator H with "
                    "takes_inputs=True")
            H = self._calc_default_H(obs_loc_indices)
            return jax.lax.cond(
                    self._obs_vector.stationary_observers,
                    lambda: H,
                    lambda: (obs_loc_mask[:, :, jnp.newaxis] * H))
        return make_per_time_H(
                self.H, obs_values.shape[0], obs_loc_mask,
                self._obs_vector.stationary_observers, obs_inputs=obs_inputs)

    def _window_inputs(self, x_b0, obs_vals, obs_loc_indices, obs_loc_mask,
                       obs_time_mask, obs_times, obs_error_sd, times, u,
                       o):
        """One window on flat arrays: ``(x_a, trajectory (S, D))`` (and with
        ``health`` its values per outer loop, see :meth:`_run_window`), the
        trajectory being the forecast from ``x_a`` over the window (its last
        frame is the next background).  Strong constraint; see
        :class:`Var4DOperatorWC` for the forced version."""
        S = int(self.steps_per_window)
        owi = self._obs_steps(obs_times)
        nonlinear_h = self.H is None and self.h is not None
        if nonlinear_h and o is not None:
            raise ValueError("obs_inputs are for a linear H; a nonlinear h "
                             "is relinearised internally")
        Hs = (None if nonlinear_h else
              self._resolve_Hs_inputs(obs_vals, obs_loc_indices,
                                      obs_loc_mask, o))
        obs_vals, R_inv_diag = drop_missing(
                obs_vals,
                r_inv_diagonal(self.R, obs_vals.shape[-1], obs_error_sd))
        F = self._model_step_inputs()
        aux = (times, u)
        u0 = jax.tree_util.tree_map(lambda a: a[0], u)
        v_total = jnp.zeros_like(x_b0)
        apply_B_half = None
        health, states, costs = [], [], []

        def linear_h(traj):
            if not nonlinear_h:
                return Hs, obs_vals
            return self._linearised_h(traj[owi], obs_vals, obs_loc_mask)

        def record(x, traj, H_k, y_k):
            states.append(x)
            costs.append(self._real_cost(traj, v_total, H_k, y_k, owi,
                                         obs_time_mask, R_inv_diag))

        for outer in range(self.n_outer_loops):
            x_l = (x_b0 if apply_B_half is None
                   else x_b0 + apply_B_half(v_total))
            x_b_traj = model_rollout(F, x_l, times, u)
            tlm_op = self._tlm_op_inputs(x_b_traj[0])
            apply_B_half = self._ensure_B_half(
                    x_b_traj[0],
                    lambda x, dx: tlm_op(x, dx, times[0], u0), outer)
            Hs_k, y_k = linear_h(x_b_traj)
            if self.outer_states:
                record(x_l, x_b_traj, Hs_k, y_k)
            delta_v, info = self._innerloop_4d(
                    x_b_traj, v_total, tlm_op, apply_B_half, Hs_k, y_k,
                    owi, obs_time_mask, R_inv_diag, outer_idx=outer, aux=aux)
            v_total = v_total + delta_v
            health.append(info.get("health"))
        x_a = x_b0 + apply_B_half(v_total)
        traj = model_rollout(F, x_a, times, u)
        if not self.outer_states:
            return (x_a, traj, health) if self.health else (x_a, traj)
        record(x_a, traj, *linear_h(traj))
        x_all = jnp.stack(states)
        Jb, Jo = (jnp.stack(c) for c in zip(*costs))
        kept = jnp.asarray(self.n_outer_loops)
        if self.keep_outer == "lowest_cost":
            J = Jb + Jo
            J = jnp.where(jnp.isfinite(J), J, jnp.inf)
            # the last of equal costs: a converged solve keeps its last loop
            kept = J.shape[0] - 1 - jnp.argmin(J[::-1])
            x_a, traj = jax.lax.cond(
                    kept == self.n_outer_loops, lambda: (x_a, traj),
                    lambda: (x_all[kept],
                             model_rollout(F, x_all[kept], times, u)))
        return (x_a, traj, health if self.health else [],
                dict(x=x_all, Jb=Jb, Jo=Jo, kept=kept))

    def _linearised_h(self, x_obs, obs_vals, obs_loc_mask):
        """Nonlinear ``h`` about the trajectory at the observation times
        ``x_obs`` (T, D): per-time ``H' = jvp(h)`` and observations shifted so
        that the inner loop's innovations ``y' - H' x`` equal ``y - h(x)``
        at ``x = x_obs`` (masked observations are left unchanged)."""
        h = self.h
        lin = LinearObsOperator(
                lambda dx, x_l: jax.jvp(h, (x_l,), (dx,))[1],
                (obs_vals.shape[-1], x_obs.shape[-1]), x_obs.dtype,
                takes_inputs=True)
        Hs = make_per_time_H(lin, obs_vals.shape[0], obs_loc_mask,
                             self._obs_vector.stationary_observers,
                             obs_inputs=x_obs)
        hx, jx = jax.vmap(lambda x: jax.jvp(h, (x,), (x,)))(x_obs)
        mask = jnp.asarray(obs_loc_mask, obs_vals.dtype)
        return Hs, obs_vals - mask * (hx - jx)

    def fso(self, input_state, start_time, obs_vector, obs_error_sd,
            analysis_window, forecast_error, model_inputs=None,
            obs_inputs=None, obs_times_per_window=None,
            analysis_time_in_window=None, cycle=0, n_cg=500):
        """Forecast sensitivity to observations of one window (see
        :mod:`dabench.dacycler._fso`).  Cycles before ``cycle`` are run to
        get its background; then the window ``cycle`` is analysed, the
        observation-space sensitivities are computed about its analysis
        trajectory, and the impact of every observation on
        ``forecast_error(x_a)`` (a scalar function of the analysis state at
        the window start, e.g. the misfit of a forecast from it) is returned.
        Strong constraint, compiled-window path (needs ``B_half_op``,
        ``B_half_factory`` or ``B_factors``).  Returns ``dict(impact,
        sensitivity, innovation, total, total_linear, x_a, x_b)`` with arrays
        of the window's shape ``(obs_times, obs_dim)``; ``total_linear =
        grad(J_e) . (x_a - x_b)``."""
        from dabench.dacycler._fso import fso_impacts
        self._check_B_compiled()
        self._return_metrics = False
        setup = self._compiled_setup(
            input_state, start_time, obs_vector, int(cycle) + 1, obs_error_sd,
            analysis_window, analysis_time_in_window, model_inputs,
            obs_times_per_window)
        window = self._compiled_window()
        x_b = setup['x_b']
        for c in range(int(cycle)):
            args = self._window_args(setup, c, start_time, analysis_window,
                                     model_inputs, obs_inputs)
            _, traj = self._run_window(window, x_b, args)
            x_b = traj[-1]
        (obs_vals, loc_idx, loc_mask, time_mask, obs_times, sd, times, u,
         o) = self._window_args(setup, int(cycle), start_time,
                                analysis_window, model_inputs, obs_inputs)
        x_a, _ = self._run_window(
                window, x_b, (obs_vals, loc_idx, loc_mask, time_mask,
                              obs_times, sd, times, u, o))
        S = int(self.steps_per_window)
        owi = self._obs_steps(obs_times)
        Hs = self._resolve_Hs_inputs(obs_vals, loc_idx, loc_mask, o)
        Rinv = r_inv_diagonal(self.R, obs_vals.shape[-1], sd)
        F = self._model_step_inputs()
        aux = (times, u)
        u0 = jax.tree_util.tree_map(lambda a: a[0], u)
        xb_traj = model_rollout(F, x_b, times, u)
        xa_traj = model_rollout(F, x_a, times, u)
        tlm_op = self._tlm_op_inputs(xa_traj[0])
        apply_B_half = self._ensure_B_half(
                xa_traj[0], lambda x, dx: tlm_op(x, dx, times[0], u0), 0)
        n_obs = obs_vals.shape[0]
        mask = (jnp.asarray(time_mask)[:, None] & jnp.asarray(loc_mask)
                & jnp.isfinite(obs_vals))
        Hxb = jax.vmap(lambda i: Hs[i] @ xb_traj[owi[i]])(jnp.arange(n_obs))
        d = jnp.where(mask, obs_vals - Hxb, 0.0)
        Rinv = jnp.broadcast_to(Rinv, d.shape) * mask

        def L(v):
            dxs = window_tlm_rollout(tlm_op, xa_traj, apply_B_half(v), aux=aux,
                                     block=self._scan.block)
            return jax.vmap(lambda i: Hs[i] @ dxs[owi[i]])(jnp.arange(n_obs)) * mask

        g = jax.grad(forecast_error)(x_a)
        _, Bt = jax.vjp(apply_B_half, jnp.zeros_like(x_a))
        res = fso_impacts(L, Rinv, d, Bt(g)[0], n_cg=n_cg)
        res.update(total_linear=jnp.vdot(g, x_a - x_b), x_a=x_a, x_b=x_b)
        return res

    def _compiled_window(self) -> Callable:
        """The jitted window, rebuilt only if the window configuration
        changes (the per-cycle data are its arguments)."""
        if self.outer_states and not self._supports_outer_states():
            raise NotImplementedError(
                f"outer_states: not for {type(self).__name__} as configured "
                "(strong constraint of Var4DOperator only)")
        key = (int(self.steps_per_window), float(self.delta_t),
               bool(self._obs_vector.stationary_observers))
        if getattr(self, "_window_key", None) != key:
            self._window_key = key
            self._window_jit = jax.jit(self._window_inputs)
            if self._auto_frac:
                self._window_jit = auto_block(
                    self._window_with_block, int(self.steps_per_window) - 1,
                    self._auto_frac, self._set_block)
            elif os.environ.get("DABENCH_REPORT_CONSTS"):
                self._window_jit = report_consts(self._window_inputs,
                                                 self._window_jit)
        return self._window_jit

    def _window_with_block(self, block: int | None) -> Callable:
        """The window with this checkpoint block, as a new function: jax.jit
        keeps one trace per function object, so another block needs another
        object."""
        def window(*args):
            before = self._scan
            self._set_block(block)
            try:
                return self._window_inputs(*args)
            finally:
                self._scan = before
        return window

    def _set_block(self, block: int | None) -> None:
        self._scan = self._scan._replace(block=block)

    def reset_compiled(self) -> None:
        """Forget the cached model step and compiled window (call after
        changing the model or the cycler's operators in place)."""
        self._step3 = None
        self._window_key = None
        self._window_jit = None

    def _compiled_setup(self, input_state, start_time, obs_vector, n_cycles,
                        obs_error_sd, analysis_window, analysis_time_in_window,
                        model_inputs, obs_times_per_window):
        """Host-side set-up shared by the compiled cycle and :meth:`fso`: the
        prepared cycler, the stacked background, and the arrays that each
        window gathers its observations from."""
        input_state, all_filtered_padded = self._prepare_cycle(
            input_state, start_time, obs_vector, obs_error_sd, n_cycles,
            analysis_window, analysis_time_in_window)
        S = int(self.steps_per_window)
        n_win_steps = S - 1
        template = input_state.drop_vars('_cur_time')
        st = template.to_stacked_array('system', [])
        x_b = jnp.asarray(st.data).ravel()

        obs_all = np.asarray(self._obs_vector[self._observed_vars]
                             .to_stacked_array('system', ['time']).data)
        times_all = np.asarray(self._obs_vector.time.data, dtype=float)
        loc_all = np.asarray(self._obs_vector.system_index.data)
        mask_all = np.asarray(self._obs_loc_masks)
        fp = np.asarray(all_filtered_padded)
        n_win = fp.shape[1]
        if obs_times_per_window is not None:
            if obs_times_per_window < n_win:
                raise ValueError(
                    f"obs_times_per_window={obs_times_per_window} < "
                    f"{n_win} observation times in a window")
            fp = np.concatenate(
                [fp, np.zeros((fp.shape[0], obs_times_per_window - n_win),
                              fp.dtype)], axis=1)
            n_win = obs_times_per_window
        if model_inputs is not None:
            need = int(n_cycles) * n_win_steps
            for leaf in jax.tree_util.tree_leaves(model_inputs):
                if leaf.shape[0] < need:
                    raise ValueError(
                        f"model_inputs leaves need >= {need} rows "
                        f"(n_cycles * (steps_per_window - 1)), got "
                        f"{leaf.shape[0]}")
        sd = jnp.asarray(self.obs_error_sd, dtype=x_b.dtype)
        sd_all = sd if sd.ndim == 2 else None     # an error per (time, observation)
        if sd_all is not None and sd_all.shape != obs_all.shape:
            raise ValueError(
                f"a 2-D obs_error_sd must have the shape of the observation "
                f"values {obs_all.shape}, got {sd_all.shape}")
        return dict(st=st, x_b=x_b, obs_all=obs_all, times_all=times_all,
                    loc_all=loc_all, mask_all=mask_all, fp=fp, n_win=n_win,
                    n_win_steps=n_win_steps, sd=sd, sd_all=sd_all)

    def _window_args(self, setup, c, start_time, analysis_window,
                     model_inputs, obs_inputs):
        """Arguments of the compiled window of cycle ``c`` after the
        background: observations, locations, masks, times (from the window start), error,
        model time of every step, model inputs and observation-operator
        inputs. The times are formed here in double precision: in float32 a
        large start time (seconds since 1970) has a spacing of minutes."""
        fp, n_win_steps = setup['fp'], setup['n_win_steps']
        dtype = setup['x_b'].dtype
        fi = fp[c] - 1          # -1 on padding (masked), as the scan path
        u = (None if model_inputs is None else jax.tree_util.tree_map(
                lambda a: jnp.asarray(
                    np.asarray(a)[c * n_win_steps:(c + 1) * n_win_steps]),
                model_inputs))
        o = (None if obs_inputs is None else jax.tree_util.tree_map(
                lambda a: jnp.asarray(np.asarray(a)[fi]), obs_inputs))
        t0 = float(start_time) + c * float(analysis_window)
        obs_times = setup['times_all'][fi] - t0
        dt = float(self.delta_t)
        times = t0 + np.arange(n_win_steps) * dt
        if n_win_steps > 1 and np.any(np.diff(times.astype(dtype)) <= 0):
            warnings.warn(
                f"model time {t0:g} in {dtype}: consecutive steps of {dt:g} get "
                "the same time; a model that depends on t needs times nearer 0 "
                "or float64", stacklevel=2)
        most, why = self._obs_times_per_step()
        if most is not None:
            steps = np.argmin(np.abs(obs_times[:, None]
                                     - np.arange(n_win_steps + 1)[None] * dt), axis=1)
            check_obs_steps(steps, fp[c] > 0, most, why)
        sd_all = setup['sd_all']
        return (jnp.asarray(setup['obs_all'][fi]),
                jnp.asarray(dac_utils._time_first(setup['loc_all'][:, fi])),
                jnp.asarray(dac_utils._time_first(setup['mask_all'][:, fi]).astype(bool)),
                jnp.asarray(fp[c] > 0),
                jnp.asarray(obs_times, dtype=dtype),
                setup['sd'] if sd_all is None else sd_all[fi],
                jnp.asarray(times, dtype=dtype), u, o)

    def _cycle_with_inputs(self, input_state, start_time, obs_vector,
                           n_cycles, obs_error_sd, analysis_window,
                           analysis_time_in_window, return_forecast,
                           return_final_state, return_background,
                           model_inputs, obs_inputs, obs_times_per_window):
        """``cycle()`` on the compiled-window path: host-side gathers of each
        cycle's observations and inputs (fixed shapes), one jitted window per
        cycle, the same return structure as the original path."""
        self._check_B_compiled()
        self._return_metrics = False
        self.metrics = None
        self.outer_loops = []
        setup = self._compiled_setup(
            input_state, start_time, obs_vector, n_cycles, obs_error_sd,
            analysis_window, analysis_time_in_window, model_inputs,
            obs_times_per_window)
        st, x_b = setup['st'], setup['x_b']
        window = self._compiled_window()
        trajs = []
        for c in range(int(n_cycles)):
            args = self._window_args(setup, c, start_time, analysis_window,
                                     model_inputs, obs_inputs)
            x_a, traj = self._run_window(window, x_b, args)
            trajs.append(traj)
            x_b = traj[-1]

        def to_ds(traj):
            return xr.DataArray(
                np.asarray(traj), dims=('time', 'system'),
                coords={'system': st['system']}).to_unstacked_dataset('system')

        frames = [to_ds(t) for t in trajs]
        all_vals_ds = xr.Dataset(
            {var: (('cycle',) + tuple(frames[0][var].dims),
                   np.stack([f[var].data for f in frames]))
             for var in frames[0].data_vars}
        ).rename_dims({'time': 'cycle_timestep'})
        analysis_ds = (all_vals_ds.drop_isel(cycle_timestep=-1)
                       if return_forecast
                       else all_vals_ds.isel(cycle_timestep=0))
        result = [analysis_ds]
        if return_final_state:
            result.append(frames[-1].isel(time=-1, drop=True))
        if return_background:
            result.append(all_vals_ds.isel(cycle_timestep=-1))
        if len(result) == 1:
            return result[0]
        return tuple(result)

    @staticmethod
    def _array_to_dataset_like(arr: ArrayLike,
                               template: xr.Dataset
                               ) -> xr.Dataset:
        """Reshape a flat ``(system_dim,)`` array back to ``template``'s
        variable layout.

        Mirrors the inverse of ``template.to_stacked_array('system', [])``;
        used to re-wrap analysis states as xarray for downstream
        consumers (forecast, metrics).
        """
        stacked = template.to_stacked_array('system', [])
        stacked = stacked.copy(data=jnp.asarray(arr))
        return stacked.to_unstacked_dataset('system').assign_attrs(
                template.attrs)


def _n_positional(fn: Callable) -> int:
    """Number of positional parameters of ``fn`` (a large number for
    ``*args``); used to tell ``F(x)`` from ``F(x, t, u)`` and two- from
    four-argument TLM callables."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return 1
    n = 0
    for p in params:
        if p.kind == p.VAR_POSITIONAL:
            return 99
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            n += 1
    return n
