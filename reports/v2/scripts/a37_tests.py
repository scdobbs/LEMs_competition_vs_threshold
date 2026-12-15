#!/usr/bin/env python3
"""Addendum 37, directive 1.1: the three tests of the nonlinear-creep-plus-incision system (a37_common.make_incision_system).

  linear    S_c -> infinity (1e12) reproduces Addendum 36's A5 surface (A_c = 5,000 m2) to 1e-8 relative, at 8 m and at 1 m.
            The reference is the A5 linear solve made again in float64 (a36_common.Operators.solve); the Newton solve starts from the
            lidar, not from the reference. Relative = the largest elevation difference / the reference's relief. The stored
            Addendum 36 surface (float32) is compared beside it.
  strip     With no cell above A_c the solve reproduces a 1-D steady nonlinear hillslope against its analytic profile (Roering et
            al. 2007) to 1e-6 relative (4,000 cells; the set-up of tests/test_addendum26.py).
  mass      At a steady state with nonlinear creep engaged (8 m, A_c = 5,000 m2, S_c = 2.0 from the linear surface), total incision
            plus the creep flux into the held cells equals U x the area of the unknown cells to 1e-8 relative.

usage: a37_tests.py --test strip|linear|mass [--dx 8]
Writes <run>/tests/<test>[_dx<d>].json; exits non-zero when a test fails.
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import numpy as np

from a37_common import (
    SC_LINEAR,
    D,
    M,
    Operators,
    U,
    a36_out,
    build_model,
    coefficients,
    dump,
    field_values,
    json_ready,
    load_grid,
    make_incision_system,
    mass_balance,
    out_path,
    start_vector,
)


def roering_profile(x: np.ndarray, U_: float, D_: float, S_c: float) -> np.ndarray:
    u = 2.0 * U_ * x / (D_ * S_c)
    s = np.sqrt(1.0 + u * u)
    return (S_c * S_c * D_ / (2.0 * U_)) * (np.log(0.5 * (1.0 + s)) - s + 1.0)


def test_strip() -> dict[str, Any]:
    from lemcvt.models.nonlinear_newton import newton_solve
    U1, D1, S_c, L = 1.0e-4, 1.0e-2, 0.6, 150.0
    errs = {}
    for N in (500, 1000, 2000, 4000):
        dx = L / N
        x = (np.arange(N + 1) + 0.5) * dx
        z_an = roering_profile(x, U1, D1, S_c)
        Z0 = np.zeros((1, N + 1))
        Z0[0, N] = z_an[N]
        A = np.ones((1, N + 1))
        A[0, N] = 1e6
        FD = np.ones((1, N + 1), dtype=np.uint8)
        FD[0, N] = 0
        fixed = np.zeros((1, N + 1), dtype=bool)
        fixed[0, N] = True
        G = {"Z": Z0, "A": A, "FD": FD, "dx": dx, "fixed": fixed}
        ops = Operators(G)
        f = build_model(G, 1e-5, U1)
        cK = np.zeros(ops.n)                                   # no cell above A_c: no incision anywhere
        system = make_incision_system(f, ops.M_adv0, cK, D1, S_c, U1)
        z0 = start_vector(system, Z0[ops.rj, ops.ri])
        z, info = newton_solve(system, z0, max_iter=60)
        assert info["converged"], info["stop_reason"]
        zz = np.empty(N + 1)
        zz[ops.ri] = z
        errs[N] = float(np.max(np.abs(zz - z_an)) / (z_an[0] - z_an[-1]))
        print(f"strip N {N}: relative error {errs[N]:.3e}, Newton {info['n_iter']} it, first-iterate clipped share {info['iterations'][0]['frac_clipped']:.2f}", flush=True)
    ok = errs[4000] <= 1e-6 and errs[1000] < errs[500] / 3 and errs[2000] < errs[1000] / 3 and errs[4000] < errs[2000] / 3
    return {"test": "strip", "errors": errs, "limit": 1e-6, "passed": bool(ok)}


def test_linear(dx: int) -> dict[str, Any]:
    from lemcvt.models.nonlinear_newton import newton_solve
    t0 = time.time()
    G = load_grid(dx)
    K0 = field_values()["K0"]
    ops = Operators(G)
    co = coefficients("A5_5000", G, K0, {})
    z_ref, sol = ops.solve(co["cK"], co["cD"])
    print(f"linear {dx} m: reference LU solve {sol['wall_s']:.0f} s, residual {sol['residual_rel']:.1e} [{time.time() - t0:.0f} s]", flush=True)
    f = build_model(G, K0)
    assert np.array_equal(f.grid_data["rev_j"], ops.rj) and np.array_equal(f.grid_data["rev_i"], ops.ri)
    system = make_incision_system(f, ops.M_adv0, co["cK"][ops.rj, ops.ri], D, SC_LINEAR, U)
    st_ref = system.state(start_vector(system, z_ref))
    z0 = start_vector(system, G["Z"][ops.rj, ops.ri])
    z, info = newton_solve(system, z0, max_iter=10)
    relief = float(z_ref.max() - z_ref.min())
    err = float(np.max(np.abs(z - z_ref)) / relief)
    stored = np.load(a36_out("fit", f"dx{dx}_surfaces.npz"))["A5_5000"][ops.rj, ops.ri].astype(float)
    out = {"test": "linear", "dx": dx, "n_unknown": int(system.hs.size), "residual_rel_at_reference": st_ref["rel"], "newton_from_lidar": {k: info[k] for k in ("converged", "n_iter", "stop_reason", "rel_residual", "wall_s")},
           "max_abs_diff_m": float(np.max(np.abs(z - z_ref))), "relief_m": relief, "relative_error": err, "limit": 1e-8, "max_abs_diff_from_stored_float32_m": float(np.max(np.abs(z - stored))),
           "passed": bool(err <= 1e-8 and info["converged"]), "wall_s": time.time() - t0}
    print(f"linear {dx} m: residual at the reference {st_ref['rel']:.1e}; Newton from the lidar {info['n_iter']} it ({info['stop_reason']}); max |dz| {out['max_abs_diff_m']:.2e} m of {relief:.0f} m relief = {err:.1e}; "
          f"against the stored float32 surface {out['max_abs_diff_from_stored_float32_m']:.1e} m [{time.time() - t0:.0f} s]", flush=True)
    return out


def test_mass(dx: int) -> dict[str, Any]:
    from lemcvt.models.nonlinear_newton import newton_solve
    G = load_grid(dx)
    K0 = field_values()["K0"]
    ops = Operators(G)
    co = coefficients("A5_5000", G, K0, {})
    z_lin, _sol = ops.solve(co["cK"], co["cD"])
    f = build_model(G, K0)
    system = make_incision_system(f, ops.M_adv0, co["cK"][ops.rj, ops.ri], D, 2.0, U)
    z, info = newton_solve(system, start_vector(system, z_lin), max_iter=60)
    st = system.state(z)
    mb = mass_balance(system, z, st)
    moved = float(np.max(np.abs(z - z_lin)))
    out = {"test": "mass", "dx": dx, "S_c": 2.0, "converged": bool(info["converged"]), "n_iter": int(info["n_iter"]), "rel_residual": st["rel"], "mass": mb, "max_change_from_linear_m": moved,
           "limit": 1e-8, "passed": bool(info["converged"] and abs(mb["rel_error"]) <= 1e-8 and moved > 1.0)}
    print(f"mass {dx} m at S_c 2.0: Newton {info['n_iter']} it ({info['stop_reason']}); incision {mb['incision_share']:.4f} of U x area, creep to the held cells {mb['creep_to_held_m3_yr'] / mb['expected_m3_yr']:.4f}; "
          f"relative error {mb['rel_error']:+.2e}; surface moved up to {moved:.1f} m from the linear one", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--test", choices=("strip", "linear", "mass"), required=True)
    p.add_argument("--dx", type=int, default=8)
    a = p.parse_args()
    out = test_strip() if a.test == "strip" else (test_linear(a.dx) if a.test == "linear" else test_mass(a.dx))
    dump(json_ready(out), out_path("tests", a.test + ("" if a.test == "strip" else f"_dx{a.dx}") + ".json"))
    print(f"TEST {a.test}{'' if a.test == 'strip' else ' ' + str(a.dx) + ' m'}: {'PASSED' if out['passed'] else 'FAILED'}", flush=True)
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    _ = M
    main()
