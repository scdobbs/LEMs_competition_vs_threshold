#!/usr/bin/env python3
"""Addendum 43, Part B items 2 to 5: the mixed model at the Allegheny Plateau or Gabilan Mesa, with linear and with nonlinear
creep, on the site's 8, 4 and 2 m grids (a43_grids.py), and the linear surface at 1 m made again in float64.

    0 = U + div( D grad z / (1 - (|grad z| / S_c)^2) ) - K0 A_i^m (z_i - z_recv(i)) / dL_i     on every cell that is not held

In order, for one site (one process, resumable):
  1. 8 m: the linear surface (one LU); the solver check (S_c = 1e12 by Newton from the lidar must reproduce it to 1e-8 of its
     relief, else exit 1); the continuation to the site's S_c; the printed estimate for 4 m and 2 m.
  2. 4 m: linear, continuation; the printed estimate for 2 m from the 4 m record.
  3. 2 m, linear and nonlinear, only if that estimate is under 5 core-hours.
  4. 1 m: the linear surface in float64 (the stored Addendum 38 AD.npy is float32; the largest difference is recorded).
Continuation (paste a37-2, Addendum 42's code path): first rung 1.5 x the largest |grad z| of the linear surface at the solver's
slope stencil over all free cells, then 12 equal steps in log S_c to the target; a solve that is not accepted is retried at half
the step, up to 4 halvings; acceptance by the Addendum 32 rule (a37_common.verdict); Newton cap 60; direct linear solver. If a
rung fails after 4 halvings the grid stops there with its lowest accepted S_c; nothing is changed and no fallback is used.
Cost guard: a solve starts only while the ledger's sum plus the cost of this job's previous solve is under 20 core-hours.
Outputs <run>/solve/<site>/{check.json, LIN_dx<d>.npy, LIN_dx<d>.json, NL_dx<d>.json, NL_dx<d>_last.npz, estimate.json}.
usage: a43_solve.py --site AP|GM
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a37_common import CLIP_CONVERGED_SHARE, clip_shares, slope_stats, verdict  # noqa: E402
from a43_common import (  # noqa: E402
    CHECK_LIMIT,
    GUARD_CORE_H,
    LINEAR_FROM_FACTOR,
    MAX_HALVINGS,
    NEWTON_CAP,
    NL_SPACINGS_B,
    SC_LINEAR,
    TWO_M_MAX_CORE_H,
    Ledger,
    Model,
    dump,
    json_ready,
    ladder,
    load_json,
    out_path,
    rpath,
    slurm_record,
)

EXP_TIME = 1.6          # seconds per Newton iteration against the number of unknowns (Addendum 37: 6, 47, 465 s at 4, 2, 1 m at TTV)
ITER_GROWTH = 1.2       # Newton iterations of the next finer grid against this one's (Addendum 42: 103, 120, 142)


def linear(mod: Model, site: str, d: int, t0: float) -> np.ndarray:
    p_npy, p_json = out_path("solve", site, f"LIN_dx{d}.npy"), out_path("solve", site, f"LIN_dx{d}.json")
    if os.path.exists(p_npy) and os.path.exists(p_json):
        return np.load(p_npy)[mod.rj, mod.ri]
    z, sol = mod.linear_solve()
    Zg = mod.grid(z)
    st, mb = mod.balance(z, SC_LINEAR)
    free = mod.G["poly"] & mod.unknown
    rec = {"site": site, "dx": d, "values": mod.v, "n_unknown": int(mod.system.hs.size), "lu": sol, "residual_rel_in_nonlinear_system": float(st["rel"]), "mass": mb,
           "relief_study_area_m": float(np.nanmax(Zg[free]) - np.nanmin(Zg[free])), "job": os.environ.get("SLURM_JOB_ID")}
    if d == 1:
        stored = np.load(rpath("A38_RUN", "parta", site, "AD.npy")).astype(float)[mod.rj, mod.ri]
        rec["max_abs_diff_from_stored_float32_m"] = float(np.max(np.abs(z - stored)))
        rec["stored_relative_to_relief"] = rec["max_abs_diff_from_stored_float32_m"] / float(z.max() - z.min())
    np.save(p_npy, Zg)
    dump(json_ready(rec), p_json)
    print(f"{site} {d} m linear creep: {mod.system.hs.size:,} free cells, LU {sol['wall_s']:.1f} s, residual {sol['residual_rel']:.1e}; relief in the study area {rec['relief_study_area_m']:.0f} m; incision share "
          f"{mb['incision_share']:.3f}; closure {mb['rel_error']:+.1e}" + (f"; largest difference from the stored float32 surface {rec['max_abs_diff_from_stored_float32_m']:.2e} m" if d == 1 else "")
          + f" [{time.time() - t0:.0f} s]", flush=True)
    return z


def check(mod: Model, site: str, z_lin: np.ndarray, t0: float) -> None:
    from lemcvt.models.nonlinear_newton import newton_solve
    p = out_path("solve", site, "check.json")
    if os.path.exists(p) and load_json(p)["passed"]:
        return
    mod.system.S_c = SC_LINEAR
    z, info = newton_solve(mod.system, mod.start(mod.flat(mod.G["Z"])), max_iter=10)
    relief = float(z_lin.max() - z_lin.min())
    err = float(np.max(np.abs(z - z_lin)) / relief)
    out = {"site": site, "dx": 8, "n_unknown": int(mod.system.hs.size), "newton_from_lidar": {k: info[k] for k in ("converged", "n_iter", "stop_reason", "rel_residual", "wall_s")},
           "max_abs_diff_m": float(np.max(np.abs(z - z_lin))), "relief_m": relief, "relative_error": err, "limit": CHECK_LIMIT, "passed": bool(err <= CHECK_LIMIT and info["converged"])}
    dump(json_ready(out), p)
    print(f"SOLVER CHECK {site} at 8 m: Newton at S_c = 1e12 from the lidar, {info['n_iter']} it ({info['stop_reason']}); max |dz| from the linear surface {out['max_abs_diff_m']:.2e} m of {relief:.0f} m = {err:.1e} "
          f"(limit 1e-8): {'PASSED' if out['passed'] else 'FAILED'} [{time.time() - t0:.0f} s]", flush=True)
    if not out["passed"]:
        sys.exit(1)


def continuation(mod: Model, site: str, d: int, z_lin: np.ndarray, led: Ledger, t0: float) -> dict[str, Any]:
    from lemcvt.models.nonlinear_newton import newton_solve
    G, v, system = mod.G, mod.v, mod.system
    S_target = v["S_c"]
    shape = mod.shape
    rj, ri = mod.rj, mod.ri
    json_path, last_path = out_path("solve", site, f"NL_dx{d}.json"), out_path("solve", site, f"NL_dx{d}_last.npz")
    rec: dict[str, Any] = load_json(json_path) if os.path.exists(json_path) else {"model": "NL", "site": site, "dx": d, "steps": [], "status": "running"}
    if rec["status"] in ("done", "stopped_failed_step"):
        print(f"{site} {d} m nonlinear creep: already {rec['status']}", flush=True)
        return rec
    rec.update({"plain": "Mixed model with nonlinear creep in every cell", "values": v, "S_c_target": S_target, "linear_solver": "direct", "newton_cap": NEWTON_CAP, "n_unknown": int(system.hs.size)})
    system.S_c = SC_LINEAR
    st0 = system.state(mod.start(z_lin))
    unknown = mod.unknown
    beside = G["fixed"] & G["valid"]
    poly = G["poly"] & G["valid"]
    stats = slope_stats(st0["slopes"], rj[system.hs], ri[system.hs], shape, unknown, beside)
    rec["start_gradient"] = stats
    z = mod.start(z_lin)

    def solve_step(S_c: float, z_from: np.ndarray) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
        from a37_common import mass_balance
        system.S_c = float(S_c)
        z_new, info = newton_solve(system, z_from, max_iter=NEWTON_CAP, linear_solver="direct")
        st = system.state(z_new)
        mb = mass_balance(system, z_new, st)
        cg = np.zeros(shape, dtype=bool)
        cg[rj[system.hs], ri[system.hs]] = st["clipped"]
        row = {"converged": bool(info["converged"]), "stop_reason": info["stop_reason"], "n_iter": int(info["n_iter"]), "rel_residual": float(st["rel"]), "mass_rel_error": mb["rel_error"], "mass": mb,
               "clip": clip_shares(cg, unknown, beside, poly), "max_slope_over_Sc": float(st["slopes"].max() / S_c), "max_Deff_over_D": float(st["D_eff"].max() / v["D"]), "wall_s": float(info["wall_s"])}
        return z_new, row, cg

    def guard_stops(S_c: float) -> bool:
        used = led.used()
        mine = [s["wall_s"] for s in rec["steps"] if s.get("job") == os.environ.get("SLURM_JOB_ID")]
        need = mine[-1] / 3600.0 * led.cpus if mine else 0.0
        if used + need >= GUARD_CORE_H:
            rec["status"] = "stopped_by_guard"
            rec["guard"] = {"guard_core_h": GUARD_CORE_H, "used_core_h": used, "previous_solve_core_h": need, "not_started_S_c": float(S_c)}
            print(f"GUARD ({GUARD_CORE_H:g} core-h for Addendum 43): {used:.2f} used, the previous solve took {need:.2f}; S_c {S_c:.6g} is not started", flush=True)
            return True
        return False

    done = [s for s in rec["steps"] if s["verdict"] != "failed"]
    if done and os.path.exists(last_path):
        Lz = np.load(last_path)
        assert abs(float(Lz["S_c"]) - done[-1]["S_c"]) < 1e-12
        z = Lz["Z"][rj, ri].astype(float)
        print(f"resuming after S_c {done[-1]['S_c']:.6g}", flush=True)
    rungs = rec.get("rungs") or ladder(stats["all"]["max"], S_target)
    rec["rungs"] = rungs
    cur = done[-1]["S_c"] if done else None
    i = 0 if cur is None else next((k for k, r in enumerate(rungs) if r < cur * (1 - 1e-12)), len(rungs))
    halv = 0
    print(f"{site} {d} m nonlinear creep: {system.hs.size:,} free cells; largest |grad z| of the linear surface {stats['all']['max']:.3f} (99.9th percentile {stats['all']['p999']:.3f}, median {stats['all']['median']:.3f}); "
          f"ladder " + ", ".join(f"{r:.4g}" for r in rungs), flush=True)
    rec["status"] = "running"
    while i < len(rungs):
        target = rungs[i]
        frm = cur if cur is not None else LINEAR_FROM_FACTOR * rungs[0]
        trial = target if halv == 0 else float(np.exp(np.log(frm) + (np.log(target) - np.log(frm)) / 2 ** halv))
        if guard_stops(trial):
            break
        dump(json_ready(rec), json_path)
        z_new, row, cg = solve_step(trial, z)
        row |= {"S_c": float(trial), "verdict": verdict(row["converged"], row["rel_residual"], row["mass_rel_error"]), "job": os.environ.get("SLURM_JOB_ID"), "rung": i, "target": float(target), "from_S_c": cur, "halvings": halv}
        row["clip_under_1pct"] = bool(row["clip"]["share_excluding"] < CLIP_CONVERGED_SHARE)
        rec["steps"].append(row)
        print(f"{site} {d} m S_c {trial:.6g}" + ("" if halv == 0 else f" (rung {target:.6g}, step halved {halv} x)") + f": {row['verdict']} (Newton {row['stop_reason']}, {row['n_iter']} it, {row['wall_s']:.0f} s); relative residual "
              f"{row['rel_residual']:.1e}; mass {row['mass_rel_error']:+.1e}; cells at the solver's clip {row['clip']['share_all']:.3%}; max slope {row['max_slope_over_Sc']:.3f} S_c "
              f"[{time.time() - t0:.0f} s; {led.used():.2f} core-h]", flush=True)
        if row["verdict"] == "failed":
            halv += 1
            dump(json_ready(rec), json_path)
            if halv > MAX_HALVINGS:
                rec["status"] = "stopped_failed_step"
                rec["failed_rung"] = float(target)
                break
            continue
        z, cur = z_new, trial
        np.savez_compressed(last_path, Z=mod.grid(z), clipped=np.packbits(cg), S_c=np.array(float(trial)), shape=np.array(shape))
        if halv == 0:
            i += 1
        halv = 0
        dump(json_ready(rec), json_path)
    acc = [s for s in rec["steps"] if s["verdict"] != "failed"]
    rec["last_accepted_S_c"] = acc[-1]["S_c"] if acc else None
    rec["reached_target"] = bool(acc and abs(acc[-1]["S_c"] - S_target) < 1e-12)
    if rec["reached_target"]:
        rec["status"] = "done"
    rec["n_iter_total"] = int(sum(s["n_iter"] for s in rec["steps"]))
    rec["solve_wall_s"] = float(sum(s["wall_s"] for s in rec["steps"]))
    rec["core_h"] = rec["solve_wall_s"] * led.cpus / 3600.0
    dump(json_ready(rec), json_path)
    led.tick()
    print(f"{site} {d} m nonlinear creep: {rec['status']}; last accepted S_c {rec['last_accepted_S_c']}; {rec['n_iter_total']} Newton iterations in {len(rec['steps'])} solves ({sum(s['verdict'] == 'failed' for s in rec['steps'])} failed), "
          f"{rec['core_h']:.2f} core-h [{time.time() - t0:.0f} s]", flush=True)
    return rec


def estimate(site: str, src: dict[str, Any], targets: tuple[int, ...], n_unknown: dict[int, int], cpus: int) -> dict[int, float]:
    its = max(src["n_iter_total"], 1)
    t_it = src["solve_wall_s"] / its
    out = {}
    for d in targets:
        steps = int(round(np.log2(src["dx"] / d)))
        est = its * ITER_GROWTH ** steps * t_it * (n_unknown[d] / src["n_unknown"]) ** EXP_TIME * cpus / 3600.0
        out[d] = float(est)
        print(f"ESTIMATE {site} mixed model with nonlinear creep at {d} m, from the {src['dx']} m run ({its} Newton iterations, {t_it:.2f} s each on {src['n_unknown']:,} cells): "
              f"{its * ITER_GROWTH ** steps:.0f} iterations x {t_it * (n_unknown[d] / src['n_unknown']) ** EXP_TIME:.1f} s = {est:.2f} core-h ({cpus} CPU billed); more if a step fails and is halved", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--site", required=True, choices=("AP", "GM"))
    a = p.parse_args()
    site = a.site
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("solve", site, "x")))
    led = Ledger(f"solve_{site}")
    from a43_common import load_grid
    n_unknown = {d: int((load_grid(site, d)["valid"] & ~load_grid(site, d)["fixed"]).sum()) for d in NL_SPACINGS_B}
    est_all: dict[str, Any] = {}
    recs: dict[int, dict[str, Any]] = {}
    for d in NL_SPACINGS_B:
        if d == 2:
            e2 = est_all.get("from_4", {}).get(2)
            if recs[4]["status"] != "done":
                print(f"{site}: the 4 m run did not reach S_c ({recs[4]['status']}); the 2 m run is not started", flush=True)
                break
            if e2 is None or e2 >= TWO_M_MAX_CORE_H:
                print(f"{site}: the estimate for 2 m ({e2}) is not under {TWO_M_MAX_CORE_H:g} core-h; the 2 m run is not started", flush=True)
                break
        mod = Model(site, d)
        z_lin = linear(mod, site, d, t0)
        if d == 8:
            check(mod, site, z_lin, t0)
        recs[d] = continuation(mod, site, d, z_lin, led, t0)
        if recs[d].get("n_iter_total"):
            est_all[f"from_{d}"] = estimate(site, recs[d], tuple(q for q in NL_SPACINGS_B if q < d), n_unknown, led.cpus)
            dump(json_ready({"site": site, "estimates_core_h": est_all, "rule": f"2 m is run if the estimate from the 4 m record is under {TWO_M_MAX_CORE_H:g} core-h", "exponent": EXP_TIME, "iteration_growth": ITER_GROWTH}),
                 out_path("solve", site, "estimate.json"))
        del mod
    mod = Model(site, 1)
    linear(mod, site, 1, t0)
    led.tick()
    print(f"done; {led.used():.2f} core-h used by all a43 processes [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
