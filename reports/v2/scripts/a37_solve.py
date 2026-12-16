#!/usr/bin/env python3
"""Addendum 37, directive 1.2 and 1.3: one model on one grid, by continuation in S_c from the linear surface.

  --model H5000 | H10000   Hergarten's fix with nonlinear creep (a37_common.make_incision_system), A_c = 5,000 or 10,000 m2. Start:
                           Addendum 36's A5 linear surface of that grid (made again in float64, checked against the stored one).
  --model NS               The nonlinear split model on the grid's net_C (the package's solver, flux form, Newton, tangent clip).
                           Start: the linear split surface (the package's own S_c = 1e12 solve, checked against Addendum 36's).

Continuation: S_c = 2.0, 1.0, 0.7, 0.6, 0.55, 0.50, each from the last accepted surface. A step is accepted if Newton converges to
the package tolerance; accepted and flagged if not converged but relative residual <= 1e-5 and |mass-balance error| <= 1e-4;
otherwise the grid stops and the last accepted S_c is the result. The cost guard (a37_common.Ledger) is checked before each step.
Resumable: accepted steps in the record are skipped and the last accepted surface is the start.

Paste a37-2 (--ladder 2, the default now): the first rung is 1.5 x the largest |grad z| of the starting surface (the solver's slope
stencil, all unknown cells), then 12 equal steps in log S_c to 0.50. A solve that is not accepted is retried at half the step (in
log S_c from the last accepted surface), up to 4 halvings; after an accepted part-step the rung is tried again with the count reset.
The acceptance rule is unchanged. Records go to <run>/solve2/. The control is NSmin (net_C less its cells under A_min) from its own
linear surface. --start-only writes the starting surface's gradient statistics to <run>/start/ and stops. --ladder 1 is the
directive's first ladder (records in <run>/solve/), kept for the record.

Outputs <run>/solve/<model>_dx<d>.json, <model>_dx<d>_last.npz (float64 surface, clipped cells, S_c of the last accepted step).
With --estimate-from 8 the per-iteration times of the 8 m records are scaled to the other grids and printed.
usage: a37_solve.py --model M --dx d
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Any

import numpy as np

from a37_common import (
    CLIP_CONVERGED_SHARE,
    GUARD_CORE_H,
    GUARD_START_CORE_H,
    LADDER,
    LINEAR_FROM_FACTOR,
    MAX_HALVINGS,
    MODELS,
    NEWTON_CAP,
    S_C,
    SC_LINEAR,
    SPACINGS,
    D,
    Ledger,
    M,
    Operators,
    U,
    a36_out,
    a_min,
    build_model,
    clip_shares,
    coefficients,
    dump,
    field_values,
    json_ready,
    ladder2,
    load_grid,
    load_json,
    make_incision_system,
    mass_balance,
    out_path,
    slope_stats,
    slurm_record,
    start_vector,
    to_grid,
    verdict,
)

S_PER_ITER_1M_A29 = 76.0       # Addendum 29: one Newton iteration of the split model on the 1 m domain, 1 CPU


def estimate() -> None:
    """From the 8 m records: iterations per step, and the time per iteration scaled by the cell count."""
    rows = []
    total = 0.0
    for model in MODELS:
        p = out_path("solve", f"{model}_dx8.json")
        if not os.path.exists(p):
            p = out_path("solve", "NS_dx8.json")              # NSmin (added after the 8 m run) is costed as NS
        r8 = load_json(p)
        its = sum(s["n_iter"] for s in r8["steps"])
        t8 = sum(s["wall_s"] for s in r8["steps"]) / max(its, 1)
        n8 = r8["n_unknown"]
        for d in (4, 2, 1):
            n = n8 * (8 / d) ** 2
            # sparse LU of a 2-D stencil grows about as n^1.3; never below Addendum 29's measured 76 s at 1 m
            t = t8 * (n / n8) ** 1.3
            if d == 1:
                t = max(t, S_PER_ITER_1M_A29)
            its_d = min(int(np.ceil(1.5 * its)), NEWTON_CAP * len(LADDER))
            h = (its_d * t + 600.0 * (d == 1)) / 3600.0
            rows.append((model, d, its, its_d, t, h))
            total += h
    for model, d, its, its_d, t, h in rows:
        print(f"ESTIMATE {model} at {d} m: {its} Newton iterations at 8 m x 1.5 = {its_d}, {t:.1f} s each: {h:.2f} core-h (1 CPU)", flush=True)
    worst = sum(NEWTON_CAP * len(LADDER) * S_PER_ITER_1M_A29 / 3600.0 for _ in MODELS)
    print(f"ESTIMATE total for 4, 2 and 1 m, all models: {total:.1f} core-h; if every 1 m step ran to the cap of {NEWTON_CAP}: {worst:.0f} core-h. Guard {GUARD_CORE_H:.0f} core-h "
          f"(no step starts past {GUARD_START_CORE_H:.0f}).", flush=True)
    dump({"rows": [{"model": m_, "dx": d, "iterations_8m": i, "iterations_assumed": j, "s_per_iteration": t, "core_h": h} for m_, d, i, j, t, h in rows], "total_core_h": total, "worst_case_1m_core_h": worst},
         out_path("solve", "estimate.json"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODELS))
    p.add_argument("--dx", type=int, choices=SPACINGS)
    p.add_argument("--estimate-from", type=int, default=0)
    p.add_argument("--ladder", type=int, choices=(1, 2), default=2)
    p.add_argument("--start-only", action="store_true")
    p.add_argument("--linear", choices=("direct", "gmres"), default="direct", help="the package's linear solver inside Newton (Hergarten runs)")
    p.add_argument("--sub", default="", help="output subdirectory (default solve for ladder 1, solve2 for ladder 2)")
    p.add_argument("--item-guard", type=float, default=0.0, help="paste a37-3: core-hour guard of this item alone (its own ledger, --ledger-sub)")
    p.add_argument("--ledger-sub", default="ledger")
    p.add_argument("--max-rungs", type=int, default=0, help="stop after this many rungs (diagnostics)")
    a = p.parse_args()
    sub = a.sub or ("solve" if a.ladder == 1 else "solve2")
    if a.estimate_from:
        estimate()
        return
    from lemcvt.models.nonlinear_newton import d_eff, flux_to_fixed, newton_solve
    t0 = time.time()
    model, d = a.model, a.dx
    spec = MODELS[model]
    if a.ladder == 2 and model == "NS" and not a.start_only:
        raise SystemExit("paste a37-2 dropped the control on net_C as it is; use NSmin")
    slurm_record(os.path.dirname(out_path(sub, "x")))
    led = Ledger(f"{model}_dx{d}", a.ledger_sub)
    assert not a.item_guard or a.ledger_sub != "ledger"
    fv = field_values()
    K0, ks = fv["K0"], fv["ks"]
    am = a_min(ks)
    G = load_grid(d)
    shape = G["Z"].shape
    valid, poly = G["valid"], G["poly"] & G["valid"]
    json_path, last_path = out_path(sub, f"{model}_dx{d}.json"), out_path(sub, f"{model}_dx{d}_last.npz")
    if a.start_only:
        json_path = out_path("start", f"{model}_dx{d}.json")
    rec: dict[str, Any] = load_json(json_path) if os.path.exists(json_path) else {"model": model, "dx": d, "steps": [], "status": "running"}
    rec.update({"plain": spec["plain"], "U": U, "D": D, "K0": K0, "ks": ks, "m": M, "S_c_target": S_C, "ladder": list(LADDER) if a.ladder == 1 else "a37-2", "linear_solver": a.linear, "A_min_m2": am, "newton_cap": NEWTON_CAP, "n_cells": int(valid.sum())})
    print(f"{model} at {d} m: {valid.sum():,} cells; K0 {K0:.6e}, D {D:.6e}, U {U:.2e}; A_min = ({ks:.4f} / {S_C})^(1/{M}) = {am:.1f} m2 [{time.time() - t0:.0f} s]", flush=True)
    f = build_model(G, K0)
    gd = f.grid_data
    rj, ri = gd["rev_j"], gd["rev_i"]

    if spec["kind"] == "hergarten":
        Ac = spec["A_c"]
        assert Ac >= am, (Ac, am)                          # directive 1.2: A_c must be at least A_min
        ops = Operators(G)
        assert np.array_equal(ops.rj, rj) and np.array_equal(ops.ri, ri)
        co = coefficients(spec["a36"], G, K0, {})
        chan = co["label"]
        z_lin, sol = ops.solve(co["cK"], co["cD"])
        stored = np.load(a36_out("fit", f"dx{d}_surfaces.npz"))[spec["a36"]][rj, ri].astype(float)
        system = make_incision_system(f, ops.M_adv0, co["cK"][rj, ri], D, SC_LINEAR, U)
        st0 = system.state(start_vector(system, z_lin))
        unknown = valid & ~G["fixed"]
        beside = (chan | G["fixed"]) & valid
        rec.update({"A_c": Ac, "factor": co["info"]["factor"], "n_channel": int(chan.sum()), "share_channel_study_area": float((chan & poly).sum() / poly.sum()), "n_unknown": int(system.hs.size),
                    "linear_start": {"lu_wall_s": sol["wall_s"], "lu_residual_rel": sol["residual_rel"], "residual_rel_in_nonlinear_system": st0["rel"],
                                     "max_abs_diff_from_a36_float32_m": float(np.max(np.abs(z_lin - stored)))}})
        print(f"linear start: LU {sol['wall_s']:.0f} s; its residual in the S_c = 1e12 system {st0['rel']:.1e}; max |dz| from Addendum 36's stored surface {rec['linear_start']['max_abs_diff_from_a36_float32_m']:.1e} m; "
              f"{chan.sum():,} cells with A >= {Ac:g} m2 ({rec['share_channel_study_area']:.2%} of the study area) [{time.time() - t0:.0f} s]", flush=True)
        z = start_vector(system, z_lin)
        stats = slope_stats(st0["slopes"], rj[system.hs], ri[system.hs], shape, unknown, beside)

        def solve_step(S_c: float, z_from: np.ndarray) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
            system.S_c = float(S_c)
            z_new, info = newton_solve(system, z_from, max_iter=NEWTON_CAP, linear_solver=a.linear)
            st = system.state(z_new)
            mb = mass_balance(system, z_new, st)
            cg = np.zeros(shape, dtype=bool)
            cg[rj[system.hs], ri[system.hs]] = st["clipped"]
            row = {"converged": bool(info["converged"]), "stop_reason": info["stop_reason"], "n_iter": int(info["n_iter"]), "rel_residual": float(st["rel"]), "mass_rel_error": mb["rel_error"], "mass": mb,
                   "clip": clip_shares(cg, unknown, beside, poly), "max_slope_over_Sc": float(st["slopes"].max() / S_c), "max_Deff_over_D": float(st["D_eff"].max() / D),
                   "line_search_steps": [h.get("step") for h in info["iterations"][1:]], "wall_s": float(info["wall_s"]),
                   "t_jacobian_s": float(sum(h.get("t_jacobian", 0.0) for h in info["iterations"])), "t_linear_s": float(sum(h.get("t_solve", 0.0) for h in info["iterations"])),
                   "t_line_search_s": float(sum(h.get("t_line_search", 0.0) for h in info["iterations"])), "gmres_iterations": [h.get("gmres_iterations") for h in info["iterations"][1:]] if a.linear == "gmres" else None}
            return z_new, row, cg
    else:
        net = G["net_C"] & valid
        under = net & (G["A"] < am)
        if spec.get("min_area"):
            net = net & ~under
            rec["n_removed_min_area"] = int(under.sum())
        Zl, _cm = f(0.0, D, SC_LINEAR, solver="newton", form="flux", channel_mask=net, clip="tangent", newton_max_iter=NEWTON_CAP)
        z = f.last_z_flat.copy()
        stored = np.load(a36_out("fit", f"dx{d}_surfaces.npz"))["split"][rj, ri].astype(float)
        hs0 = f.last_hillslope_indices
        hm0 = np.zeros(gd["n"], dtype=bool)
        hm0[hs0] = True
        unknown = to_grid(gd, hm0, shape, False, bool)
        beside = valid & ~unknown
        stats = slope_stats(f.compute_slopes(z, hs0), rj[hs0], ri[hs0], shape, unknown, beside)
        rec.update({"n_channel": int(net.sum()), "n_channel_under_A_min": int(under.sum()), "n_channel_under_A_min_study_area": int((under & poly).sum()), "n_unknown": int(hs0.size),
                    "linear_start": {"outcome": f.last_outcome["stop_reason"], "max_abs_diff_from_a36_float32_m": float(np.nanmax(np.abs(z - stored)))}})
        print(f"linear start (the package's S_c = 1e12 solve): {f.last_outcome['stop_reason']}; max |dz| from Addendum 36's linear split surface {rec['linear_start']['max_abs_diff_from_a36_float32_m']:.1e} m; "
              f"network {net.sum():,} cells; net_C has {under.sum():,} cells under A_min ({'removed' if spec.get('min_area') else 'kept: the control is on net_C as it is'}) [{time.time() - t0:.0f} s]", flush=True)

        def solve_step(S_c: float, z_from: np.ndarray) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
            t1 = time.perf_counter()
            f(0.0, D, float(S_c), solver="newton", form="flux", z_init=z_from, channel_mask=net, clip="tangent", newton_max_iter=NEWTON_CAP)
            wall = time.perf_counter() - t1
            hs, z_new, nw = f.last_hillslope_indices, f.last_z_flat.copy(), f.last_newton
            hm = np.zeros(gd["n"], dtype=bool)
            hm[hs] = True
            cm = ~hm
            s = f.compute_slopes(z_new, hs)
            De, _dD, clipped = d_eff(s, D, S_c, "tangent")
            fx = flux_to_fixed(gd, hs, hm, De, z_new, z_new, cm, z_new)
            exp_ = U * fx["hillslope_area"]
            cg = np.zeros(shape, dtype=bool)
            cg[rj[hs], ri[hs]] = clipped
            row = {"converged": bool(nw["converged"]), "stop_reason": nw["stop_reason"], "n_iter": int(nw["n_iter"]), "rel_residual": float(nw["rel_residual"]), "mass_rel_error": float(fx["total"] / exp_ - 1.0),
                   "mass": {"creep_to_channel_and_held_m3_yr": fx["total"], "expected_m3_yr": exp_}, "clip": clip_shares(cg, unknown, beside, poly), "max_slope_over_Sc": float(s.max() / S_c),
                   "max_Deff_over_D": float(De.max() / D), "line_search_steps": [h.get("step") for h in nw["iterations"][1:]], "wall_s": wall}
            return z_new, row, cg

    rec["start_gradient"] = stats
    print(f"starting surface: largest |grad z| {stats['all']['max']:.4f}, 99.9th percentile {stats['all']['p999']:.4f} (all {stats['all']['n']:,} unknown cells); "
          f"{stats['excluding']['max']:.4f} and {stats['excluding']['p999']:.4f} excluding cells beside a channel or held cell [{time.time() - t0:.0f} s]", flush=True)
    if a.start_only:
        rec["status"] = "start_only"
        dump(json_ready(rec), json_path)
        led.tick()
        return

    def run_one(S_c: float, z_from: np.ndarray, extra: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
        # paste a37-4: what is being solved is on record before the solve, so a job ended by its time limit leaves its state
        rec["in_flight"] = {"S_c": float(S_c), "core_h_used_at_start": led.used(), "job": os.environ.get("SLURM_JOB_ID"), "linear": a.linear} | extra
        dump(json_ready(rec), json_path)
        z_new, row, cg = solve_step(S_c, z_from)
        rec.pop("in_flight", None)
        row |= {"linear": a.linear, "S_c": float(S_c), "verdict": verdict(row["converged"], row["rel_residual"], row["mass_rel_error"]), "job": os.environ.get("SLURM_JOB_ID")} | extra
        row["clip_under_1pct"] = bool(row["clip"]["share_excluding"] < CLIP_CONVERGED_SHARE)
        rec["steps"].append(row)
        print(f"{model} {d} m S_c {S_c:.6g}{extra.get('note', '')}: {row['verdict']} (Newton {row['stop_reason']}, {row['n_iter']} it, {row['wall_s']:.0f} s); relative residual {row['rel_residual']:.1e}; mass {row['mass_rel_error']:+.1e}; "
              f"at the clip {row['clip']['share_all']:.3%} of all cells, {row['clip']['share_excluding']:.3%} excluding cells beside a channel or held cell; max slope {row['max_slope_over_Sc']:.3f} S_c "
              f"[{time.time() - t0:.0f} s; {led.used():.2f} core-h]", flush=True)
        if row["verdict"] == "failed":
            np.savez_compressed(out_path(sub, f"{model}_dx{d}_failed_sc{S_c:.6g}.npz"), Z=to_grid(gd, z_new, shape).astype(np.float32), clipped=np.packbits(cg))
        return z_new, row, cg

    def keep(z_acc: np.ndarray, cg: np.ndarray, S_c: float) -> None:
        np.savez_compressed(last_path, Z=to_grid(gd, z_acc, shape), clipped=np.packbits(cg), S_c=np.array(float(S_c)), shape=np.array(shape))

    def guard_stops(S_c: float) -> bool:
        used = led.used()
        if a.item_guard:
            # paste a37-3: the item's own guard; a solve that took as long as the job's previous one must still fit under it
            mine = [s["wall_s"] for s in rec["steps"] if s.get("job") == os.environ.get("SLURM_JOB_ID")]
            need = mine[-1] / 3600.0 * led.cpus if mine else 0.0
            if used + need >= a.item_guard:
                rec["status"] = "stopped_by_guard"
                rec["item_guard"] = {"guard_core_h": a.item_guard, "used_core_h": used, "previous_solve_core_h": need, "not_started_S_c": float(S_c)}
                print(f"GUARD (paste a37-3, {a.item_guard:g} core-h for this item): {used:.2f} core-h used, the previous solve took {need:.2f}; S_c {S_c:.6g} is not started", flush=True)
                return True
            return False
        if used >= GUARD_START_CORE_H:
            rec["status"] = "stopped_by_guard"
            print(f"GUARD: {used:.1f} core-h used by all Addendum 37 processes; S_c {S_c:.6g} is not started", flush=True)
            return True
        return False

    # ---- resume
    done = [s for s in rec["steps"] if s["verdict"] != "failed"]
    if done and os.path.exists(last_path):
        L = np.load(last_path)
        assert abs(float(L["S_c"]) - done[-1]["S_c"]) < 1e-12
        z = L["Z"][rj, ri].astype(float)
        print(f"resuming after S_c {done[-1]['S_c']:.6g}", flush=True)
    if a.ladder == 1:
        rec["steps"] = done
        for S_c in LADDER:
            if any(abs(s["S_c"] - S_c) < 1e-12 for s in done):
                continue
            if guard_stops(S_c):
                break
            z_new, row, cg = run_one(S_c, z, {})
            if row["verdict"] == "failed":
                rec["status"] = "stopped_failed_step"
                dump(json_ready(rec), json_path)
                break
            z = z_new
            keep(z, cg, S_c)
            dump(json_ready(rec), json_path)
    else:
        rungs = rec.get("rungs") or ladder2(stats["all"]["max"])
        rec["rungs"] = rungs
        if a.max_rungs:
            rungs = rungs[:a.max_rungs]
        cur = done[-1]["S_c"] if done else None
        i = 0 if cur is None else next((k for k, r in enumerate(rungs) if r < cur * (1 - 1e-12)), len(rungs))
        halv = 0
        print(f"ladder: first rung {rungs[0]:.4f} = {rec.get('S_c0_factor', 1.5):g} x {stats['all']['max']:.4f}; rungs " + ", ".join(f"{r:.4g}" for r in rungs), flush=True)
        rec["status"] = "running"
        while i < len(rungs):
            target = rungs[i]
            frm = cur if cur is not None else LINEAR_FROM_FACTOR * rungs[0]
            trial = target if halv == 0 else float(np.exp(np.log(frm) + (np.log(target) - np.log(frm)) / 2 ** halv))
            if guard_stops(trial):
                break
            z_new, row, cg = run_one(trial, z, {"rung": i, "target": float(target), "from_S_c": cur, "halvings": halv, "note": "" if halv == 0 else f" (rung {target:.6g}, step halved {halv} x)"})
            if row["verdict"] == "failed":
                halv += 1
                dump(json_ready(rec), json_path)
                if halv > MAX_HALVINGS:
                    rec["status"] = "stopped_failed_step"
                    rec["failed_rung"] = float(target)
                    break
                continue
            z, cur = z_new, trial
            keep(z, cg, trial)
            if halv == 0:
                i += 1
            halv = 0
            dump(json_ready(rec), json_path)
        if i >= len(rungs) and a.max_rungs:
            rec["status"] = "stopped_max_rungs"
    acc = [s for s in rec["steps"] if s["verdict"] != "failed"]
    rec["last_accepted_S_c"] = acc[-1]["S_c"] if acc else None
    rec["reached_target"] = bool(acc and abs(acc[-1]["S_c"] - S_C) < 1e-12)
    if rec["reached_target"]:
        rec["status"] = "done"
    rec["wall_s"] = rec.get("wall_s", 0.0) + time.time() - t0
    dump(json_ready(rec), json_path)
    led.tick()
    print(f"{model} at {d} m: {rec['status']}; last accepted S_c {rec['last_accepted_S_c']} [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
