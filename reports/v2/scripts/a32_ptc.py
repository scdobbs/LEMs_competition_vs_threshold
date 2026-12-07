#!/usr/bin/env python3
"""Addendum 32, added (not in the directive): a pseudo-transient solver for the steady hillslope equations, tried because the
package's Newton iteration stops on its line search with a relative residual near 1e-6 on the networks of this run.

The discrete residual F(z) of the flux form is the rate of surface change dz/dt of the same discrete model (uplift plus the
divergence of the hillslope flux), so the steady solution is the long-time limit of dz/dt = F(z). One step is an implicit Euler
step linearised with the package's exact Jacobian J:  (J - I/dt) delta = -F,  z <- z + delta.  With dt -> infinity this is the
Newton step; with a finite dt the system is better conditioned and the step is a damped one that follows the model's own
relaxation. dt follows the residual (switched evolution relaxation): dt <- dt * ||F_old|| / ||F_new||, growth capped at
PTC_GROW per step; a step that raises ||F|| by more than PTC_REJECT is rejected and dt is cut by 4. The stopping test is the
package's (relative residual <= rtol and largest update <= utol). Nothing in the package is changed: `install()` replaces the
name `newton_solve` inside lemcvt.models.partitioned_nonlinear for this process only, so the equations, the clip, the residual
and the Jacobian are the package's.

  a32_ptc.py --pass K [--cap N] [--dt0 YEARS]    one solve on the network of pass K of the self-consistent run, started
                                                   from that pass's stored surface; writes <run>/ptc/pass<K>_*.{json,npy,npz}
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PTC_DT0 = 1.0e4          # years
PTC_GROW = 10.0
PTC_REJECT = 2.0
PTC_DT_MIN = 1.0


def ptc_solve(system, z0_flat: np.ndarray, max_iter: int = 60, rtol: float = 1e-10, utol: float = 1e-6, linear_solver: str | None = None, dt0: float | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    from scipy.sparse import identity
    from scipy.sparse.linalg import spsolve
    t0 = time.perf_counter()
    hs = system.hs
    z = z0_flat.copy()
    st = system.state(z)
    n_h = hs.size
    eye = identity(n_h, format="csr")
    dt = float(dt0 if dt0 is not None else PTC_DT0)
    hist: list[dict[str, Any]] = [{"iter": 0, "rel_residual": st["rel"], "max_abs_over_U": st["max_abs_over_U"], "frac_clipped": st["frac_clipped"]}]
    converged, stop, n_iter = False, "max_iter", 0
    if st["rel"] <= rtol:
        converged, stop = True, "tolerance_at_start"
    it = 0
    while not converged and it < max_iter:
        it += 1
        n_iter = it
        ta = time.perf_counter()
        J = system.jacobian(z, st)
        try:
            delta = spsolve((J - eye / dt).tocsc(), -st["F"])
        except Exception:  # noqa: BLE001
            stop = "singular_jacobian"
            break
        if not np.all(np.isfinite(delta)):
            stop = "nonfinite_step"
            break
        z_try = z.copy()
        z_try[hs] += delta
        st_try = system.state(z_try)
        ratio = st_try["normF"] / st["normF"] if st["normF"] > 0 else 0.0
        upd = float(np.max(np.abs(delta)))
        if not np.isfinite(st_try["normF"]) or ratio > PTC_REJECT:
            hist.append({"iter": it, "step": 0.0, "dt": dt, "rejected": True, "ratio": float(ratio), "rel_residual": st["rel"], "update_max_abs": 0.0, "t_iter": time.perf_counter() - ta})
            dt /= 4.0
            print(f"  ptc {it}: rejected (residual x {ratio:.2g}); dt -> {dt:.3g} yr", flush=True)
            if dt < PTC_DT_MIN:
                stop = "dt_underflow"
                break
            continue
        z, st = z_try, st_try
        hist.append({"iter": it, "step": 1.0, "dt": dt, "ratio": float(ratio), "update_max_abs": upd, "rel_residual": st["rel"], "max_abs_over_U": st["max_abs_over_U"], "frac_clipped": st["frac_clipped"],
                     "t_iter": time.perf_counter() - ta})
        print(f"  ptc {it}: dt {dt:.3g} yr, relative residual {st['rel']:.3e} (x {ratio:.3g}), largest update {upd:.2e} m, at the clip {st['frac_clipped']:.4%} [{time.perf_counter() - t0:.0f} s]", flush=True)
        if st["rel"] <= rtol and upd <= utol:
            converged, stop = True, "tolerance"
            break
        dt *= min(PTC_GROW, max(1.0 / max(ratio, 1e-300), 0.5))
    from lemcvt.models.nonlinear_newton import classify
    info = {"solver": "newton", "variant": "pseudo_transient", "form": system.form, "clip": system.clip, "linear_solver": "direct", "n_iter": n_iter, "max_iter": max_iter, "rtol": rtol, "utol": utol,
            "converged": converged, "stop_reason": stop, "rel_residual": st["rel"], "max_abs_over_U": st["max_abs_over_U"], "frac_clipped": st["frac_clipped"], "outcome": classify(converged, st["frac_clipped"]),
            "n_hillslope": int(n_h), "iterations": hist, "wall_s": time.perf_counter() - t0, "dt_last": dt}
    return z, info


def install(dt0: float | None = None) -> None:
    """Route the model's Newton call to ptc_solve in this process (no file of the package is changed)."""
    import lemcvt.models.partitioned_nonlinear as pn

    def _solve(system, z0, max_iter, rtol, utol, linear_solver=None):
        return ptc_solve(system, z0, max_iter, rtol, utol, linear_solver, dt0)
    pn.newton_solve = _solve


def main() -> None:
    from a23_common import dump, json_ready, slurm_record
    from a24_common import load_box
    from a26_common import domain_nonlinear_model, keep_masks, run_parameters, to_grid_filled
    from a28_common import NSC_SC, unpack
    from a29_pilot import evaluate
    from a32_common import RUN_NAME, S_PER_NEWTON_ITER, out_path
    p = argparse.ArgumentParser()
    p.add_argument("--pass", dest="k", type=int, required=True)
    p.add_argument("--cap", type=int, default=60)
    p.add_argument("--dt0", type=float, default=PTC_DT0)
    p.add_argument("--start", default=None, help="a surface file to start from instead of the pass's stored surface")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("ptc", "x")))
    print(f"ESTIMATE: one solve, up to {a.cap} steps at ~{S_PER_NEWTON_ITER:.0f} s (one factorisation each, no line search): at most {a.cap * S_PER_NEWTON_ITER / 3600:.1f} h on 1 CPU", flush=True)
    dom = load_box()
    prm = run_parameters(dom, "A1")
    mask = unpack(np.load(out_path("loop", f"{RUN_NAME}_masks.npz"))[f"it{a.k}"], dom["shape"])
    f = domain_nonlinear_model(dom, prm["U"], prm["K0"])
    gd = f.grid_data
    keep = keep_masks(gd, dom)
    src = a.start or out_path("loop", f"{RUN_NAME}_it{a.k}.npy")
    z_init = np.load(src).astype(float)[gd["rev_j"], gd["rev_i"]]
    install(a.dt0)
    row, Z, g_clip, g_int = evaluate(f, dom, prm["D"], NSC_SC, mask, keep, z_init, prm["U"], a.cap)
    Zg, holes = to_grid_filled(dom, Z)
    tag = f"pass{a.k}{a.tag}"
    np.save(out_path("ptc", f"{tag}_surface.npy"), Zg)
    np.savez_compressed(out_path("ptc", f"{tag}_clip.npz"), clip=np.packbits(g_clip), interior=np.packbits(g_int))
    Z0 = np.load(src).astype(float)
    dz = np.abs(Zg - Z0)[dom["domain"]]
    nw = f.last_newton or {}
    row |= {"pass": a.k, "start": src, "dt0": a.dt0, "surface_holes": holes, "max_abs_change_from_start_m": float(np.nanmax(dz)), "p99_abs_change_from_start_m": float(np.nanpercentile(dz, 99)),
            "n_cells_changed_over_1cm": int(np.sum(dz > 0.01)), "n_cells_changed_over_10cm": int(np.sum(dz > 0.1)), "iterations": nw.get("iterations"), "job": os.environ.get("SLURM_JOB_ID")}
    dump(json_ready(row), out_path("ptc", f"{tag}.json"))
    print(f"{tag}: {'converged' if row['converged'] else 'NOT converged'} ({row['stop_reason']}) in {row['n_iter']} steps, {row['wall_s']:.0f} s; relative residual {row['rel_residual']:.2e}; mass {row['flux_rel_error']:+.1e}; "
          f"interior at the limit {row['frac_clipped_interior']:.4%}; misfit {row['mse_poly']:.2f}; change from the start: largest {row['max_abs_change_from_start_m']:.3f} m, 99th percentile "
          f"{row['p99_abs_change_from_start_m']:.2e} m, {row['n_cells_changed_over_1cm']:,} cells over 1 cm [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
