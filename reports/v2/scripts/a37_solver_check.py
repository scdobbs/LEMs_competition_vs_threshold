#!/usr/bin/env python3
"""Addendum 37, paste a37-2 item 5: the solver check before the reruns.

The scorecard's section 3.4 nonlinear split model (a34d_nl_loop.py: K0, D 0.004643 m2/yr, S_c 0.50, on its own network with the
minimum-area rule; pass 5 of that loop) is restarted at 1 m from its stored surface, on its stored network, with the same call as
that loop (a29_pilot.evaluate: the package's flux-form Newton solver, tangent clip, cap 60). The check passes if Newton converges to
the package tolerance in at most SOLVER_CHECK_MAX_ITER iterations. If it does not, the reruns do not start (the jobs depend on this
one with afterok).

Also reported: the same restart through this addendum's own model object and grid loader (a37_common.build_model on
a36_common.load_grid(1)), which is the path the control's reruns take.

usage: a37_solver_check.py      ->  <run>/tests/solver_check.json ; exit 1 if the check fails
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

from a37_common import D, NEWTON_CAP, RESULTS_ROOT, S_C, SOLVER_CHECK_MAX_ITER, Ledger, M, U, build_model, dump, field_values, json_ready, load_grid, out_path, slurm_record

A34C_DU71 = os.path.join(RESULTS_ROOT, "20261208T203543Z_a34c_ttv_K_D_scorecard", "du71")
PASS = 5


def main() -> None:
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("tests", "x")))
    led = Ledger("solver_check")
    import a34_common  # noqa: F401  (sets the earlier run-id defaults)
    from a24_common import load_box
    from a26_common import domain_nonlinear_model, keep_masks, run_parameters
    from a28_common import unpack
    from a29_pilot import evaluate
    dom = load_box()
    prm = run_parameters(dom, "A1")
    fv = field_values()
    assert abs(prm["U"] - U) < 1e-18 and abs(prm["K0"] / fv["K0"] - 1) < 1e-12, (prm["U"], prm["K0"], fv["K0"])
    Zs = np.load(os.path.join(A34C_DU71, f"NL71_it{PASS}.npy"))
    mask = unpack(np.load(os.path.join(A34C_DU71, "NL71_masks.npz"))[f"it{PASS}"], dom["shape"])
    stored_rec: dict[str, Any] = {"surface": f"NL71_it{PASS}.npy", "dtype": str(Zs.dtype), "n_network": int(mask.sum())}
    print(f"stored surface NL71 pass {PASS}: {Zs.dtype}, network {mask.sum():,} cells; D {D:.6f}, S_c {S_C}, m {M} [{time.time() - t0:.0f} s]", flush=True)

    out: dict[str, Any] = {"stored": stored_rec, "max_iter_allowed": SOLVER_CHECK_MAX_ITER, "paths": {}}
    # (a) the scorecard loop's own call
    f = domain_nonlinear_model(dom, prm["U"], prm["K0"])
    gd = f.grid_data
    z0 = np.asarray(Zs, dtype=float)[gd["rev_j"], gd["rev_i"]]
    row, Z, _gc, _gi = evaluate(f, dom, D, S_C, mask, keep_masks(gd, dom), z0, prm["U"], NEWTON_CAP)
    hist = row.get("rel_residual_history") or []
    a = {"converged": bool(row["converged"]), "stop_reason": row["stop_reason"], "n_iter": int(row["n_iter"]), "rel_residual": row["rel_residual"], "rel_residual_at_start": hist[0] if hist else None,
         "mass_rel_error": row["flux_rel_error"], "wall_s": row["wall_s"], "max_abs_dz_m": float(np.nanmax(np.abs(np.asarray(Z, dtype=float) - np.asarray(Zs, dtype=float)))),
         "frac_clipped_all": row["frac_clipped_all"], "frac_clipped_interior": row["frac_clipped_interior"], "line_search_steps": row["line_search_steps"]}
    a["passed"] = bool(a["converged"] and a["n_iter"] <= SOLVER_CHECK_MAX_ITER)
    out["paths"]["scorecard_call"] = a
    print(f"(a) the scorecard loop's call: Newton {a['stop_reason']} in {a['n_iter']} it, {a['wall_s']:.0f} s; relative residual {a['rel_residual_at_start']} at the start, {a['rel_residual']:.1e} at the end; "
          f"mass {a['mass_rel_error']:+.1e}; max |dz| from the stored surface {a['max_abs_dz_m']:.1e} m [{time.time() - t0:.0f} s]", flush=True)
    dump(json_ready(out), out_path("tests", "solver_check.json"))
    del f

    # (b) this addendum's model object and grid
    G = load_grid(1)
    assert G["Z"].shape == dom["shape"]
    f2 = build_model(G, fv["K0"])
    g2 = f2.grid_data
    z0b = np.asarray(Zs, dtype=float)[g2["rev_j"], g2["rev_i"]]
    t1 = time.perf_counter()
    f2(0.0, D, S_C, solver="newton", form="flux", z_init=z0b, channel_mask=mask & G["valid"], clip="tangent", newton_max_iter=NEWTON_CAP)
    nw = f2.last_newton
    b = {"converged": bool(nw["converged"]), "stop_reason": nw["stop_reason"], "n_iter": int(nw["n_iter"]), "rel_residual": float(nw["rel_residual"]), "rel_residual_at_start": nw["iterations"][0]["rel_residual"],
         "wall_s": time.perf_counter() - t1, "max_abs_dz_m": float(np.max(np.abs(f2.last_z_flat - z0b))), "same_cells_as_a": bool(g2["n"] == gd["n"])}
    b["passed"] = bool(b["converged"] and b["n_iter"] <= SOLVER_CHECK_MAX_ITER)
    out["paths"]["a37_call"] = b
    print(f"(b) this addendum's model object: Newton {b['stop_reason']} in {b['n_iter']} it, {b['wall_s']:.0f} s; relative residual {b['rel_residual_at_start']} at the start, {b['rel_residual']:.1e} at the end; "
          f"max |dz| {b['max_abs_dz_m']:.1e} m [{time.time() - t0:.0f} s]", flush=True)
    out["passed"] = bool(a["passed"] and b["passed"])
    dump(json_ready(out), out_path("tests", "solver_check.json"))
    led.tick()
    print(f"SOLVER CHECK: {'PASSED' if out['passed'] else 'FAILED'}", flush=True)
    if not out["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
