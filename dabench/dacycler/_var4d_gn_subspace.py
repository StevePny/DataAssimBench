"""Gauss-Newton (Levenberg-Marquardt) 4D-Var on a small control subspace, with the exact Jacobian by batched forward-mode differentiation.

For parameter calibration with the model state frozen (``B^(1/2)`` zero on the first ``n_frozen`` entries of the control, as in a stage that tunes only the
model's parameters), the control is the last ``m = system_dim - n_frozen`` entries of ``v`` (tens to a few hundred numbers). Then the whole Gauss-Newton
Hessian is cheap to form exactly: the Jacobian ``J = dG/dtheta`` of the observation-space image ``G(theta) = H(M(x_b + B^(1/2) theta))`` is built one
column per control direction by ``jax.jvp``, ``jac_chunk`` columns at a time under ``jax.vmap`` (on a GPU a single window step is launch-latency bound,
so the lanes of a chunk cost little more than one forward run), and each iteration solves the ``m x m`` system

    (I + J^T W J + lam diag(I + J^T W J)) d = -(theta + J^T W r),    r = G(theta) - y,

accepting the step if the nonlinear cost decreases (``lam`` divided by ``lm_down``), otherwise rejecting it (``lam`` times ``lm_up``). The observations are
applied inside the time scan, so no trajectory is stored by the Jacobian or the cost. A non-finite cost at the current point stops the run at once.

Compared with :class:`Var4DBackpropMF` (first-order steps, many of them) this converges in a few iterations when ``m`` is small; it is not meant for a
full-state control (``m`` columns of forward runs).
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np

from dabench.dacycler._per_time_h import r_inv_diagonal
from dabench.dacycler._var4d_backprop_mf import stop_if_nonfinite
from dabench.dacycler._var4d_operator import Var4DOperator
from dabench.dacycler._var4d_weak_utils import model_rollout


def _warn_no_floor(noise):
    if not float(noise) > 0:
        print("[gn-subspace] check noise floor NOT MEASURED: the perturbation changed no observed value; jac_check_noise has no effect", flush=True)


class Var4DGaussNewtonSubspace(Var4DOperator):
    """Levenberg-Marquardt 4D-Var on the control entries after ``n_frozen`` (see the module docstring).

    Args:
        n_frozen: Leading control entries held at the background (their ``B^(1/2)`` columns are zero, e.g. the model state in a parameter
            calibration); the control is ``v[n_frozen:]``.
        num_iters: Levenberg-Marquardt iterations (each: one Jacobian, one solve, one trial cost).
        lm_lambda0: Starting damping ``lam`` (relative to ``diag(A)``).
        lm_up, lm_down: Damping factors after a rejected / accepted step.
        jac_chunk: Jacobian columns per vectorised forward-mode pass (memory: ``jac_chunk`` tangent copies of one step's working set).
        max_step: Trust radius: the step's norm in control units (prior spreads) is scaled down to it (None: no limit). A rejected step reuses
            the Jacobian and re-solves with more damping (one trial cost, no new Jacobian).
        jac_check_step: Finite-difference step of the start check in control units (prior spreads; default 1e-2). OCML 20 Dec 2026: a forward model with a
            saturated small-scale noise floor (~1e-3 m in a day from any perturbation) needs a step whose signal clears it.
        jac_check_noise: (pass_mult, ident_mult) or None. The model's own noise in the finite difference is measured once (control 0 changed by a few units in the last place, scaled
            like the check's difference): a control passes if its tangent matches within jac_check_tol OR within pass_mult x that noise; a control whose finite-difference
            signal is below ident_mult x the noise is reported as not identifiable in this window (no failure). OCML 20 Dec 2026: a fixed-size mm noise floor made a weak
            control (bbl_coef, 40x weaker) fail at 32 % while its tangent was right.
        jac_check_tol: Fail fast on the start check (needs ``verbose``): if for any checked control RMS(J column - finite difference) /
            max(RMS J column, RMS finite difference) exceeds this, the run stops at once with a RuntimeError instead of iterating on a Jacobian
            that does not match the model (OCML, 20 Dec 2026: NI / MC / MED stage 1b ran 8 h after a failed check). None: report only.
        **kwargs: As :class:`Var4DOperator` (``B_half_op`` etc.; ``n_outer_loops`` / ``n_inner_loops`` are not used).
    """

    def __init__(self, *args, n_frozen: int, num_iters: int = 6, lm_lambda0: float = 1e-2, lm_up: float = 10.0,
                 lm_down: float = 3.0, jac_chunk: int = 16, max_step: float | None = None, jac_check_tol: float | None = None, jac_check_step: float = 1e-2, jac_check_noise: tuple | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_frozen = int(n_frozen)
        self.num_iters = int(num_iters)
        self.lm_lambda0 = float(lm_lambda0)
        self.lm_up = float(lm_up)
        self.lm_down = float(lm_down)
        self.jac_chunk = int(jac_chunk)
        self.jac_check_tol = None if jac_check_tol is None else float(jac_check_tol)
        self.jac_check_step = float(jac_check_step)
        self.jac_check_noise = None if jac_check_noise is None else tuple(float(x) for x in jac_check_noise)  # (pass_mult, ident_mult): noise-aware verdict  # the finite-difference step of the start check (control units); a model with a small-scale noise floor needs a step whose signal clears it
        if self.jac_check_tol is not None and not self.verbose:
            raise ValueError("jac_check_tol needs verbose=True (the Jacobian check runs in the verbose start report)")
        self.max_step = None if max_step is None else float(max_step)  # trust region: the step's norm (control units, i.e. prior spreads) is scaled down to max_step
        if self.n_frozen < 0 or self.n_frozen >= int(self.system_dim):
            raise ValueError(f"n_frozen={n_frozen} must be in [0, system_dim={self.system_dim})")

    def _obs_times_per_step(self) -> tuple:
        return 1, "Var4DGaussNewtonSubspace applies one observation time per model step"

    def _window_inputs(self, x_b0, obs_vals, obs_loc_indices, obs_loc_mask,
                       obs_time_mask, obs_times, obs_error_sd, times, u,
                       o):
        S = int(self.steps_per_window)
        owi = self._obs_steps(obs_times)
        Hs = self._resolve_Hs_inputs(obs_vals, obs_loc_indices,
                                     obs_loc_mask, o)
        R_inv = r_inv_diagonal(self.R, obs_vals.shape[-1], obs_error_sd)
        F = self._model_step_inputs()
        u0 = jax.tree_util.tree_map(lambda a: a[0], u)
        n_obs = obs_vals.shape[0]
        valid = (jnp.asarray(obs_time_mask)[:, None]
                 & jnp.isfinite(obs_vals)
                 & (jnp.broadcast_to(R_inv, obs_vals.shape) > 0))
        y = jnp.where(valid, obs_vals, 0.0)
        w = jnp.where(valid, jnp.broadcast_to(R_inv, obs_vals.shape), 0.0)
        # the observation time of each window step (-1: none), padding rows left out; one per step (_obs_times_per_step, checked before the window)
        step_obs = jnp.full(S, -1, dtype=jnp.int32).at[jnp.where(jnp.asarray(obs_time_mask, bool), owi, S)].set(jnp.arange(n_obs, dtype=jnp.int32), mode="drop")

        tlm_op = self._tlm_op_inputs(x_b0)
        apply_B_half = self._ensure_B_half(
                x_b0, lambda x, dx: tlm_op(x, dx, times[0], u0), 0)
        nf, D = self.n_frozen, x_b0.shape[0]
        m = D - nf
        obs_dim = obs_vals.shape[-1]

        def h_at(k, x):  # the observation of step k (zeros if none)
            i = step_obs[k]
            return jnp.where(i >= 0, Hs[jnp.maximum(i, 0)] @ x, jnp.zeros(obs_dim, x.dtype))

        def G(theta):  # (n_obs, obs_dim) model image of the observations, nonlinear; no stored trajectory
            x0 = x_b0 + apply_B_half(jnp.concatenate([jnp.zeros(nf, theta.dtype), theta]))
            out0 = jnp.zeros((n_obs, obs_dim), x0.dtype)
            out0 = jnp.where((step_obs[0] >= 0), out0.at[jnp.maximum(step_obs[0], 0)].set(h_at(0, x0)), out0)

            def body(carry, inp):
                x, out = carry
                k, t_k, u_k = inp
                xn = F(x, t_k, u_k)
                i = step_obs[k + 1]
                out = jnp.where(i >= 0, out.at[jnp.maximum(i, 0)].set(Hs[jnp.maximum(i, 0)] @ xn), out)
                return (xn, out), None

            (_, out), _ = jax.lax.scan(body, (x0, out0), (jnp.arange(S - 1), times, u))
            return out

        def cost_and_r(theta):
            r = jnp.where(valid, G(theta) - y, 0.0)
            return 0.5 * jnp.sum(theta * theta) + 0.5 * jnp.sum(w * r * r), r

        n_ch = -(-m // self.jac_chunk)
        cols = jnp.arange(n_ch * self.jac_chunk).reshape(n_ch, self.jac_chunk)

        def jacobian(theta):  # (m, n_obs * obs_dim): row c = dG/dtheta_c, chunks of jac_chunk columns under vmap
            def chunk(cs):
                T = jax.vmap(lambda c: jnp.zeros(m, theta.dtype).at[jnp.minimum(c, m - 1)].set(jnp.where(c < m, 1.0, 0.0)))(cs)
                return jax.vmap(lambda t: jax.jvp(G, (theta,), (t,))[1].reshape(-1))(T)
            Jc = jax.lax.map(chunk, cols)
            return Jc.reshape(n_ch * self.jac_chunk, -1)[:m]

        wf = w.reshape(-1)

        def lm_iter(carry, k):
            theta, lam, J0, r0, A, gb, fresh = carry
            jax.debug.callback(functools.partial(stop_if_nonfinite, tag="gn-subspace"), J0, k, ordered=True)

            def new_system(_):  # the Jacobian only after an accepted step (or at the start): a rejected step re-solves the same system with more damping
                Jm = jacobian(theta)                               # (m, n)
                return jnp.eye(m, dtype=theta.dtype) + (Jm * wf[None]) @ Jm.T, -(theta + Jm @ (wf * r0.reshape(-1)))

            A, gb = jax.lax.cond(fresh, new_system, lambda _: (A, gb), None)
            d = jnp.linalg.solve(A + lam * jnp.diag(jnp.diag(A)), gb)
            nd = jnp.linalg.norm(d)
            if self.max_step is not None:
                d = d * jnp.minimum(1.0, self.max_step / jnp.maximum(nd, 1e-30))
            J1, r1 = cost_and_r(theta + d)
            ok = jnp.isfinite(J1) & (J1 < J0)
            if self.verbose:
                jax.debug.print("[gn-subspace] iter {k}: cost {j0:.6e} -> trial {j1:.6e} ({a}), lambda {l:.2e}, |step| {s:.3e} (solve {n:.3e}), jacobian {f}",
                                k=k, j0=J0, j1=J1, a=jnp.where(ok, 1, 0), l=lam, s=jnp.linalg.norm(d), n=nd, f=jnp.where(fresh, 1, 0), ordered=True)
            theta = jnp.where(ok, theta + d, theta)
            lam = jnp.where(ok, lam / self.lm_down, lam * self.lm_up)
            return (theta, lam, jnp.where(ok, J1, J0), jnp.where(ok, r1, r0), A, gb, ok), J0

        theta0 = jnp.zeros(m, x_b0.dtype)
        J0, r0 = cost_and_r(theta0)
        # Diagnostics (OCML, 16 Dec 2026, user: "print out the Jo and Jb terms" and the parameter B against R): with obs_groups (name, first, stop) column ranges of the
        # global observation vector (the compact layout's per-row column is o["oidx"]), Jb, Jo per group, and per control the RMS of its Jacobian column (B^1/2 e_c mapped to the
        # observations, i.e. the parameter's background spread in observation space) against the RMS observation error of the group, at the start and at the end.
        groups = self.obs_groups if self.obs_groups else (("all", 0, int(jnp.iinfo(jnp.int32).max)),)
        col = (o["oidx"] if (isinstance(o, dict) and "oidx" in o) else jnp.broadcast_to(jnp.arange(obs_dim), (n_obs, obs_dim)))
        gmask = [((col >= a) & (col < b) & valid).reshape(-1) for _, a, b in groups]

        def report(tag, th, r):
            if not self.verbose:
                return
            jax.debug.print("[gn-subspace] " + tag + ": Jb {jb:.6e}  Jo {jo:.6e}", jb=0.5 * jnp.sum(th * th), jo=0.5 * jnp.sum(w * r * r), ordered=True)
            Jm = jacobian(th)
            rf = r.reshape(-1)
            if tag == "start":  # the Jacobian column against a finite difference of G itself (1e-2 spread): a mismatch is a JVP / path bug, not the model's TLM
                g0 = G(th).reshape(-1)
                vm = valid.reshape(-1)
                if self.jac_check_noise is not None:  # the noise of the model in the check's finite difference: a perturbation too small to have any real effect
                    # the smallest change of control 0 that the working precision keeps: a few units in the last place of the state entry it moves most (of 1 where the
                    # background is smaller: a parameter's deviation is added to its value inside the model); 1e-12 alone is lost in float32
                    dx_ = apply_B_half(jnp.zeros(D, th.dtype).at[nf].set(1.0))
                    i0_ = jnp.argmax(jnp.abs(dx_))
                    eps_ = jnp.maximum(1e-12, 8 * jnp.finfo(th.dtype).eps * jnp.maximum(jnp.abs(x_b0[i0_]), 1.0) / jnp.maximum(jnp.abs(dx_[i0_]), 1e-30))
                    e0_ = jnp.zeros(m, th.dtype).at[0].set(eps_)
                    nfd_ = (G(th + e0_).reshape(-1) - G(th - e0_).reshape(-1)) / (2 * self.jac_check_step)
                    noise_ = jnp.sqrt(jnp.sum(jnp.where(vm, nfd_ ** 2, 0.0)) / jnp.maximum(jnp.sum(vm), 1))
                    jax.debug.print("[gn-subspace] check noise floor: RMS finite difference of a +/-{e:.1e} perturbation (in step {st:g} units) {n:.4e}", st=self.jac_check_step, e=eps_, n=noise_, ordered=True)
                    jax.debug.callback(_warn_no_floor, noise_, ordered=True)
                else:
                    noise_ = jnp.zeros((), th.dtype)
                for c_ in range(min(m, 8)):
                    e_ = jnp.zeros(m, th.dtype).at[c_].set(self.jac_check_step)
                    fd = (G(th + e_).reshape(-1) - G(th - e_).reshape(-1)) / (2 * self.jac_check_step)  # centred
                    jd = jax.jvp(G, (th,), (jnp.zeros(m, th.dtype).at[c_].set(1.0),))[1].reshape(-1)  # the same column without vmap / chunking
                    # verdict first (OCML, 20 Dec 2026: the step-by-step diagnostics below cost ~30 min per control on CPU; fail before them)
                    if self.jac_check_tol is not None:
                        ja_ = jnp.sqrt(jnp.sum(jnp.where(vm, Jm[c_] ** 2, 0.0)) / jnp.maximum(jnp.sum(vm), 1))
                        fa_ = jnp.sqrt(jnp.sum(jnp.where(vm, fd ** 2, 0.0)) / jnp.maximum(jnp.sum(vm), 1))
                        da_ = jnp.sqrt(jnp.sum(jnp.where(vm, (fd - Jm[c_]) ** 2, 0.0)) / jnp.maximum(jnp.sum(vm), 1))
                        rel_ = da_ / jnp.maximum(jnp.maximum(ja_, fa_), 1e-30)

                        def _fail(rel, ja, fa, dd, nz, c=c_, tol=self.jac_check_tol, nm=self.jac_check_noise):
                            pm_, im_ = nm if nm is not None else (0.0, 0.0)
                            ok_noise = nm is not None and float(dd) <= pm_ * float(nz)
                            ident = nm is None or float(fa) >= im_ * float(nz)
                            print(f"[gn-subspace] check control {c} verdict: RMS Jacobian column {float(ja):.4e}, RMS finite difference {float(fa):.4e}, relative difference {float(rel):.3g} "
                                  f"(tol {tol}); RMS difference {float(dd):.3e} vs noise {float(nz):.3e}" + ("" if ident else f"; NOT IDENTIFIABLE in this window (signal < {im_:g} x noise)"), flush=True)
                            if not np.isfinite(rel) or (rel > tol and not ok_noise):
                                raise RuntimeError(f"[gn-subspace] Jacobian check failed for control {c}: relative difference {float(rel):.3g} > jac_check_tol {tol} "
                                                   "(the tangent does not match a finite difference of the model; stopping before the iterations)")
                        jax.debug.callback(_fail, rel_, ja_, fa_, da_, noise_, ordered=True)
                    jax.debug.print("[gn-subspace] check control " + str(c_) + ": RMS unbatched jvp {a:.4e} (vs the batched column above / below)",
                                    a=jnp.sqrt(jnp.sum(jnp.where(vm, jd ** 2, 0.0)) / jnp.maximum(jnp.sum(vm), 1)), ordered=True)
                    v2 = valid.reshape(n_obs, obs_dim)
                    js_ = jnp.sqrt(jnp.sum(jnp.where(v2, jd.reshape(n_obs, obs_dim) ** 2, 0.0), axis=1) / jnp.maximum(jnp.sum(v2, axis=1), 1))
                    fs_ = jnp.sqrt(jnp.sum(jnp.where(v2, fd.reshape(n_obs, obs_dim) ** 2, 0.0), axis=1) / jnp.maximum(jnp.sum(v2, axis=1), 1))
                    jax.debug.print("[gn-subspace] check control " + str(c_) + " by observation time (step of the window, RMS jvp / RMS FD, active obs): steps {st}; jvp {j}; fd {f}; n {nn}",
                                    st=obs_times[:min(n_obs, 24)], j=js_[:24], f=fs_[:24], nn=jnp.sum(v2, axis=1)[:24], ordered=True)
                    jm_ = jnp.abs(jd.reshape(n_obs, obs_dim)) * v2
                    i_t = jnp.argmax(jnp.max(jm_, axis=1)); i_c = jnp.argmax(jm_[i_t])
                    jax.debug.print("[gn-subspace] check control " + str(c_) + ": largest |jvp| {mx:.3e} at observation time index {it} (time {tt}), row {ic}, global column {gc}",
                                    mx=jm_[i_t, i_c], it=i_t, tt=obs_times[i_t], ic=i_c, gc=col[i_t, i_c], ordered=True)
                    gcol = col[i_t, i_c]
                    # step-by-step: the parameter tangent through the window next to a finite-difference twin (1e-2 spread), every 6 steps: the value at the bad column and the
                    # largest tangent entry with its state index (OCML, 17 Dec 2026: find the step and the state component where the TLM leaves the nonlinear model)
                    x0_ = x_b0 + apply_B_half(jnp.concatenate([jnp.zeros(nf, th.dtype), th]))
                    d0_ = apply_B_half(jnp.concatenate([jnp.zeros(nf, th.dtype), jnp.zeros(m, th.dtype).at[c_].set(1.0)]))
                    xe_ = x0_ + self.jac_check_step * d0_

                    def stp(carry, inp):
                        x, dx, xe = carry
                        k, t_k, u_k = inp
                        xn, dxn = jax.jvp(lambda z: F(z, t_k, u_k), (x,), (dx,))
                        xen = F(xe, t_k, u_k)
                        gc_ = jnp.minimum(gcol, x.shape[0] - 1)
                        ia = jnp.argmax(jnp.abs(dxn))
                        out = (dxn[gc_], (xen[gc_] - xn[gc_]) / self.jac_check_step, jnp.abs(dxn[ia]), ia, jnp.max(jnp.abs(xen - xn)) / self.jac_check_step)
                        return (xn, dxn, xen), out
                    _, (dcol, fcol, dmax, imax, fmax) = jax.lax.scan(stp, (x0_, d0_, xe_), (jnp.arange(S - 1), times, u))
                    sel = jnp.arange(5, S - 1, 6)
                    jax.debug.print("[gn-subspace] step check control " + str(c_) + " every 6 steps (column {gc}): tangent at column {a}; FD at column {b}; max |tangent| {c}; at state index {d}; max |FD| {e}",
                                    gc=gcol, a=dcol[sel], b=fcol[sel], c=dmax[sel], d=imax[sel], e=fmax[sel], ordered=True)
                    hit = (col == gcol) & v2
                    jser = jnp.sum(jnp.where(hit, jd.reshape(n_obs, obs_dim), 0.0), axis=1)
                    fser = jnp.sum(jnp.where(hit, fd.reshape(n_obs, obs_dim), 0.0), axis=1)
                    jax.debug.print("[gn-subspace] check control " + str(c_) + ": that column over all observation times (0 where not observed): times {t}; jvp {j}; fd {f}",
                                    t=obs_times, j=jser, f=fser, ordered=True)
                    jax.debug.print("[gn-subspace] check control " + str(c_) + ": RMS Jacobian column {a:.4e}, RMS finite difference (step {st:g}) {b:.4e}, RMS difference {d:.4e}, max |FD| {mx:.4e}",
                                    a=jnp.sqrt(jnp.sum(jnp.where(vm, Jm[c_] ** 2, 0.0)) / jnp.maximum(jnp.sum(vm), 1)),
                                    b=jnp.sqrt(jnp.sum(jnp.where(vm, fd ** 2, 0.0)) / jnp.maximum(jnp.sum(vm), 1)),
                                    d=jnp.sqrt(jnp.sum(jnp.where(vm, (fd - Jm[c_]) ** 2, 0.0)) / jnp.maximum(jnp.sum(vm), 1)),
                                    mx=jnp.max(jnp.where(vm, jnp.abs(fd), 0.0)), st=self.jac_check_step, ordered=True)
            for (gname, _, _), gm in zip(groups, gmask):
                ng = jnp.maximum(jnp.sum(gm), 1)
                sig = jnp.sqrt(jnp.sum(jnp.where(gm, 1.0 / jnp.maximum(wf, 1e-30), 0.0)) / ng)
                jo_g = 0.5 * jnp.sum(jnp.where(gm, wf * rf * rf, 0.0))
                hb = jnp.sqrt(jnp.sum(jnp.where(gm[None], Jm * Jm, 0.0), axis=1) / ng)
                jax.debug.print("[gn-subspace] " + tag + " group " + gname + ": n {n}, Jo {jo:.6e} (2Jo/n {q:.3f}), RMS sigma_o {sg:.4g}, residual RMS {rr:.4g}; per control B^1/2 in obs space RMS {hb} (ratio to sigma_o {hr})",
                                n=jnp.sum(gm), jo=jo_g, q=2 * jo_g / ng, sg=sig, rr=jnp.sqrt(jnp.sum(jnp.where(gm, rf * rf, 0.0)) / ng), hb=hb, hr=hb / jnp.maximum(sig, 1e-30), ordered=True)
        A0, gb0 = jnp.zeros((m, m), x_b0.dtype), jnp.zeros(m, x_b0.dtype)
        report("start", theta0, r0)
        (theta, _, Jend, _, _, _, _), Js = jax.lax.scan(lm_iter, (theta0, jnp.asarray(self.lm_lambda0, x_b0.dtype), J0, r0, A0, gb0, jnp.asarray(True)),
                                                         jnp.arange(self.num_iters))
        jax.debug.callback(functools.partial(stop_if_nonfinite, tag="gn-subspace"), Jend, self.num_iters, ordered=True)
        report("end", theta, cost_and_r(theta)[1])
        if self.verbose:
            jax.debug.print("[gn-subspace] cost {j0:.6e} -> {j1:.6e} in {n} iterations ({m} controls)", j0=Js[0], j1=Jend, n=self.num_iters, m=m)
        x_a = x_b0 + apply_B_half(jnp.concatenate([jnp.zeros(nf, theta.dtype), theta]))
        return x_a, model_rollout(F, x_a, times, u)
