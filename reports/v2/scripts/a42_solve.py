#!/usr/bin/env python3
"""Addendum 42, Part B: the mixed model with nonlinear creep in every cell, on one grid, by continuation in S_c.

    0 = U + div( D grad z / (1 - (|grad z| / S_c)^2) ) - K0 A_i^m (z_i - z_recv(i)) / dL_i     on every cell that is not a held outlet

The Addendum 37 system (a37_common.make_incision_system: the package's flux-form creep operator, tangent clip, Newton, with the
linear incision operator added) with the plain coefficient K0 A^m on every cell and no correction factor. Grids, D8 receivers and
areas, held outlets and no-flux edges are Addendum 36 Part A's.

  --check        directive section 3, before use: at 8 m, S_c = 1e12 solved by Newton from the lidar must reproduce the stored linear
                 mixed surface (Addendum 36, fit/dx8_plain.npy, float64) to 1e-8 relative (largest difference / the surface's relief).
                 Exit 1 if not.
  --dx d         the continuation on one grid: first rung 1.5 x the largest |grad z| of the linear surface (the solver's slope
                 stencil, all unknown cells), then 12 equal steps in log S_c to 0.50; a solve that is not accepted is retried at half
                 the step, up to 4 halvings (a37_solve.py's ladder 2, the same code path). Acceptance: the Addendum 32 rule
                 (a37_common.verdict). Direct linear solver. Resumable from the last accepted surface.
  --estimate-from 8   print the cost estimate for 4, 2 and 1 m from the 8 m record.
Cost guard: a solve starts only while the ledger's sum plus the cost of this job's previous solve is under 60 core-hours.
Outputs <run>/solve/NLAD_dx<d>.json, NLAD_dx<d>_last.npz (float64 surface, clipped cells, S_c of the last accepted step).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

from a37_common import CLIP_CONVERGED_SHARE, LINEAR_FROM_FACTOR, MAX_HALVINGS, NEWTON_CAP, SC_LINEAR, build_model, clip_shares, ladder2, make_incision_system, mass_balance, slope_stats, start_vector, to_grid, verdict
from a42_common import GUARD_CORE_H, S_C, D, Ledger, M, U, c36, dump, json_ready, load_json, out_path, rpath, slurm_record


def check() -> None:
    from lemcvt.models.nonlinear_newton import newton_solve
    t0 = time.time()
    led = Ledger("check")
    G = c36.load_grid(8)
    K0 = c36.field_values()["K0"]
    ops = c36.Operators(G)
    co = c36.coefficients("plain", G, K0, {})
    stored = np.load(rpath("A36_RUN", "fit", "dx8_plain.npy"))
    assert stored.dtype == np.float64, stored.dtype
    z_ref = stored[ops.rj, ops.ri]
    f = build_model(G, K0)
    assert np.array_equal(f.grid_data["rev_j"], ops.rj) and np.array_equal(f.grid_data["rev_i"], ops.ri)
    system = make_incision_system(f, ops.M_adv0, co["cK"][ops.rj, ops.ri], D, SC_LINEAR, U)
    st_ref = system.state(start_vector(system, z_ref))
    z, info = newton_solve(system, start_vector(system, G["Z"][ops.rj, ops.ri]), max_iter=10)
    relief = float(z_ref.max() - z_ref.min())
    err = float(np.max(np.abs(z - z_ref)) / relief)
    out = {"dx": 8, "n_unknown": int(system.hs.size), "n_incision_cells": int((co["cK"][ops.rj, ops.ri] > 0).sum()), "residual_rel_at_stored": st_ref["rel"], "newton_from_lidar": {k: info[k] for k in ("converged", "n_iter", "stop_reason", "rel_residual", "wall_s")},
           "max_abs_diff_m": float(np.max(np.abs(z - z_ref))), "relief_m": relief, "relative_error": err, "limit": 1e-8, "passed": bool(err <= 1e-8 and info["converged"]), "wall_s": time.time() - t0}
    dump(json_ready(out), out_path("solve", "linear_check.json"))
    led.tick()
    print(f"LINEAR CHECK at 8 m: incision on {out['n_incision_cells']:,} of {out['n_unknown']:,} unknown cells; residual of the stored surface in the S_c = 1e12 system {st_ref['rel']:.1e}; Newton from the lidar {info['n_iter']} it "
          f"({info['stop_reason']}); max |dz| {out['max_abs_diff_m']:.2e} m of {relief:.0f} m relief = {err:.1e} (limit 1e-8): {'PASSED' if out['passed'] else 'FAILED'}", flush=True)
    sys.exit(0 if out["passed"] else 1)


def estimate(src: int) -> None:
    r = load_json(out_path("solve", f"NLAD_dx{src}.json"))
    its = sum(s["n_iter"] for s in r["steps"])
    t = sum(s["wall_s"] for s in r["steps"]) / max(its, 1)
    n0 = r["n_unknown"]
    rows = []
    for d in (4, 2, 1):
        n = n0 * (src / d) ** 2
        # Addendum 37's measured times per Newton iteration of this system with the direct solver: 6 s at 4 m, 47 s at 2 m, 465 s at 1 m
        t_d = max(t * (n / n0) ** 1.3, {4: 6.0, 2: 47.0, 1: 465.0}[d])
        lo, hi = its * t_d / 3600.0, 2.5 * its * t_d / 3600.0
        rows.append({"dx": d, "s_per_iteration": t_d, "iterations_8m": its, "core_h_low": lo, "core_h_high": hi})
        print(f"ESTIMATE mixed model with nonlinear creep at {d} m: {its} Newton iterations at {src} m, {t_d:.0f} s each at {d} m: {lo:.1f} to {hi:.1f} core-h (1 CPU; the high end is 2.5 x the {src} m iteration count, "
              f"as Addendum 37's finer grids needed)", flush=True)
    dump({"from_dx": src, "rows": rows, "guard_core_h": GUARD_CORE_H}, out_path("solve", "estimate.json"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dx", type=int, choices=(1, 2, 4, 8))
    p.add_argument("--check", action="store_true")
    p.add_argument("--estimate-from", type=int, default=0)
    a = p.parse_args()
    slurm_record(os.path.dirname(out_path("solve", "x")))
    if a.check:
        check()
    if a.estimate_from:
        estimate(a.estimate_from)
        return
    from lemcvt.models.nonlinear_newton import newton_solve
    t0 = time.time()
    d = a.dx
    led = Ledger(f"NLAD_dx{d}")
    chk = load_json(out_path("solve", "linear_check.json"))
    assert chk["passed"], "the linear check has not passed"
    K0 = c36.field_values()["K0"]
    G = c36.load_grid(d)
    shape = G["Z"].shape
    valid, poly = G["valid"], G["poly"] & G["valid"]
    json_path, last_path = out_path("solve", f"NLAD_dx{d}.json"), out_path("solve", f"NLAD_dx{d}_last.npz")
    rec: dict[str, Any] = load_json(json_path) if os.path.exists(json_path) else {"model": "NLAD", "dx": d, "steps": [], "status": "running"}
    rec.update({"plain": "Mixed model with nonlinear creep in every cell", "U": U, "D": D, "K0": K0, "m": M, "S_c_target": S_C, "linear_solver": "direct", "newton_cap": NEWTON_CAP, "n_cells": int(valid.sum()), "linear_check": chk})
    f = build_model(G, K0)
    gd = f.grid_data
    rj, ri = gd["rev_j"], gd["rev_i"]
    ops = c36.Operators(G)
    assert np.array_equal(ops.rj, rj) and np.array_equal(ops.ri, ri)
    co = c36.coefficients("plain", G, K0, {})
    z_lin, sol = ops.solve(co["cK"], co["cD"])
    stored = np.load(rpath("A36_RUN", "fit", f"dx{d}_plain.npy"))[rj, ri].astype(float)
    system = make_incision_system(f, ops.M_adv0, co["cK"][rj, ri], D, SC_LINEAR, U)
    st0 = system.state(start_vector(system, z_lin))
    unknown = valid & ~G["fixed"]
    beside = G["fixed"] & valid                                       # no channel set in this model: "excluding" leaves out the held cells and their 4-neighbours
    stats = slope_stats(st0["slopes"], rj[system.hs], ri[system.hs], shape, unknown, beside)
    rec.update({"n_unknown": int(system.hs.size), "start_gradient": stats,
                "linear_start": {"lu_wall_s": sol["wall_s"], "lu_residual_rel": sol["residual_rel"], "residual_rel_in_nonlinear_system": st0["rel"], "max_abs_diff_from_a36_m": float(np.max(np.abs(z_lin - stored)))}})
    print(f"mixed model with nonlinear creep at {d} m: {system.hs.size:,} unknown cells; linear start LU {sol['wall_s']:.0f} s, residual in the S_c = 1e12 system {st0['rel']:.1e}, max |dz| from the stored surface "
          f"{rec['linear_start']['max_abs_diff_from_a36_m']:.1e} m; largest |grad z| {stats['all']['max']:.3f}, 99.9th percentile {stats['all']['p999']:.3f}, median {stats['all']['median']:.3f} [{time.time() - t0:.0f} s]", flush=True)
    z = start_vector(system, z_lin)

    def solve_step(S_c: float, z_from: np.ndarray) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
        system.S_c = float(S_c)
        z_new, info = newton_solve(system, z_from, max_iter=NEWTON_CAP, linear_solver="direct")
        st = system.state(z_new)
        mb = mass_balance(system, z_new, st)
        cg = np.zeros(shape, dtype=bool)
        cg[rj[system.hs], ri[system.hs]] = st["clipped"]
        row = {"converged": bool(info["converged"]), "stop_reason": info["stop_reason"], "n_iter": int(info["n_iter"]), "rel_residual": float(st["rel"]), "mass_rel_error": mb["rel_error"], "mass": mb,
               "clip": clip_shares(cg, unknown, beside, poly), "max_slope_over_Sc": float(st["slopes"].max() / S_c), "max_Deff_over_D": float(st["D_eff"].max() / D), "wall_s": float(info["wall_s"]),
               "line_search_steps": [h.get("step") for h in info["iterations"][1:]]}
        return z_new, row, cg

    def guard_stops(S_c: float) -> bool:
        used = led.used()
        mine = [s["wall_s"] for s in rec["steps"] if s.get("job") == os.environ.get("SLURM_JOB_ID")]
        need = mine[-1] / 3600.0 * led.cpus if mine else 0.0
        if used + need >= GUARD_CORE_H:
            rec["status"] = "stopped_by_guard"
            rec["guard"] = {"guard_core_h": GUARD_CORE_H, "used_core_h": used, "previous_solve_core_h": need, "not_started_S_c": float(S_c)}
            print(f"GUARD ({GUARD_CORE_H:g} core-h for Addendum 42): {used:.2f} used, the previous solve took {need:.2f}; S_c {S_c:.6g} is not started", flush=True)
            return True
        return False

    done = [s for s in rec["steps"] if s["verdict"] != "failed"]
    if done and os.path.exists(last_path):
        Lz = np.load(last_path)
        assert abs(float(Lz["S_c"]) - done[-1]["S_c"]) < 1e-12
        z = Lz["Z"][rj, ri].astype(float)
        print(f"resuming after S_c {done[-1]['S_c']:.6g}", flush=True)
    rungs = rec.get("rungs") or ladder2(stats["all"]["max"])
    rec["rungs"] = rungs
    cur = done[-1]["S_c"] if done else None
    i = 0 if cur is None else next((k for k, r in enumerate(rungs) if r < cur * (1 - 1e-12)), len(rungs))
    halv = 0
    print(f"ladder: first rung {rungs[0]:.4f} = 1.5 x {stats['all']['max']:.4f}; rungs " + ", ".join(f"{r:.4g}" for r in rungs), flush=True)
    rec["status"] = "running"
    while i < len(rungs):
        target = rungs[i]
        frm = cur if cur is not None else LINEAR_FROM_FACTOR * rungs[0]
        trial = target if halv == 0 else float(np.exp(np.log(frm) + (np.log(target) - np.log(frm)) / 2 ** halv))
        if guard_stops(trial):
            break
        rec["in_flight"] = {"S_c": float(trial), "core_h_used_at_start": led.used(), "job": os.environ.get("SLURM_JOB_ID")}
        dump(json_ready(rec), json_path)
        z_new, row, cg = solve_step(trial, z)
        rec.pop("in_flight", None)
        row |= {"S_c": float(trial), "verdict": verdict(row["converged"], row["rel_residual"], row["mass_rel_error"]), "job": os.environ.get("SLURM_JOB_ID"), "rung": i, "target": float(target), "from_S_c": cur, "halvings": halv}
        row["clip_under_1pct"] = bool(row["clip"]["share_excluding"] < CLIP_CONVERGED_SHARE)
        rec["steps"].append(row)
        print(f"{d} m S_c {trial:.6g}" + ("" if halv == 0 else f" (rung {target:.6g}, step halved {halv} x)") + f": {row['verdict']} (Newton {row['stop_reason']}, {row['n_iter']} it, {row['wall_s']:.0f} s); relative residual "
              f"{row['rel_residual']:.1e}; mass {row['mass_rel_error']:+.1e}; at the slope limit {row['clip']['share_all']:.3%} of all cells; max slope {row['max_slope_over_Sc']:.3f} S_c; incision share {row['mass']['incision_share']:.3f} "
              f"[{time.time() - t0:.0f} s; {led.used():.2f} core-h]", flush=True)
        if row["verdict"] == "failed":
            np.savez_compressed(out_path("solve", f"NLAD_dx{d}_failed_sc{trial:.6g}.npz"), Z=to_grid(gd, z_new, shape).astype(np.float32), clipped=np.packbits(cg))
            halv += 1
            dump(json_ready(rec), json_path)
            if halv > MAX_HALVINGS:
                rec["status"] = "stopped_failed_step"
                rec["failed_rung"] = float(target)
                break
            continue
        z, cur = z_new, trial
        np.savez_compressed(last_path, Z=to_grid(gd, z, shape), clipped=np.packbits(cg), S_c=np.array(float(trial)), shape=np.array(shape))
        if halv == 0:
            i += 1
        halv = 0
        dump(json_ready(rec), json_path)
    acc = [s for s in rec["steps"] if s["verdict"] != "failed"]
    rec["last_accepted_S_c"] = acc[-1]["S_c"] if acc else None
    rec["reached_target"] = bool(acc and abs(acc[-1]["S_c"] - S_C) < 1e-12)
    if rec["reached_target"]:
        rec["status"] = "done"
    rec["wall_s"] = rec.get("wall_s", 0.0) + time.time() - t0
    rec["core_h_this_grid"] = rec.get("core_h_this_grid", 0.0) + (time.time() - t0) * led.cpus / 3600.0
    dump(json_ready(rec), json_path)
    led.tick()
    print(f"mixed model with nonlinear creep at {d} m: {rec['status']}; last accepted S_c {rec['last_accepted_S_c']}; this grid {rec['core_h_this_grid']:.2f} core-h [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
