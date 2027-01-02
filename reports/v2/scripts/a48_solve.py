#!/usr/bin/env python3
"""Addendum 48, directive 2 and 3.1: solves of the partitioned model with nonlinear creep on the 4 m grids (a48_common's
docstring, "Solving"). The solver routes are Addendum 47's own functions (a47_solve.solve_ladder with Addendum 46's 12 steps
and 4 halvings; a47_solve.lift), called with A47_RUN pointed at this run directory so that they write here. No mapped head is read.

  --case TTV|CB|CBS1|CBS2 --ladder T [T ...]   each threshold by the Addendum 46 route (finished thresholds are skipped)
  --case ... --added                           the same for the thresholds added around the lowest local misfit
  --case ... --lift                            every threshold the ladder failed on, from high to low, by the lifting route from
                                               the accepted surface of the next higher accepted threshold
  --case ... --route-check                     once: the lowest ladder-accepted threshold with an accepted next higher threshold
                                               is solved again by the lifting route into check_route/ and compared (0.01 m)
  --estimate N                                 after the second solve of this process, print the estimate for N solves in all

Coos Bay cases refuse to start before <run>/fit/parta.json says that the 4 m test passed at Tennessee Valley (directive 2).
Per threshold: solve/<key>.json, surfaces/<key>_lin.npz and <key>_nl.npz (float32). Status: done | failed | stopped_by_guard | running.
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Any

import numpy as np

import a48_common as c
from a48_common import dump, json_ready, load_json

os.environ["A47_RUN"] = os.environ["A48_RUN"]                      # a47_solve's functions write into this run directory
os.environ["A47_GUARD_START"] = str(c.GUARD_CORE_H)                # and stop at this addendum's guard
import a47_solve as s47  # noqa: E402

assert s47.c.run_dir() == c.run_dir() and s47.c.GUARD_START_CORE_H == c.GUARD_CORE_H


def lift_from(f, S: dict[str, Any], v: dict[str, Any], case: str, thr: float, z_from: np.ndarray, from_label: str, led: c.Ledger, t0: float) -> tuple[dict[str, Any], np.ndarray | None]:
    """One threshold from an accepted surface by the lifting route (a47_solve.solve_from's lift branch, with this addendum's network)."""
    gd = f.grid_data
    shape = S["G"]["Z"].shape
    key = c.key_of(case, thr)
    json_path, nl_path = s47.opath("solve", f"{key}.json"), s47.opath("surfaces", f"{key}_nl.npz")
    old: dict[str, Any] = load_json(json_path) if os.path.exists(json_path) else {}
    if old.get("status") == "done" and os.path.exists(nl_path):
        print(f"{key}: already done (route {old.get('route')})", flush=True)
        return old, s47.load_surface(nl_path, gd)
    if old.get("status") == "failed" and old.get("route") == "lift" and old.get("from") == from_label:
        print(f"{key}: already failed by the lifting route from {from_label}", flush=True)
        return old, None
    earlier = old.get("earlier_routes", [])
    if old.get("route"):
        earlier = earlier + [{k: old.get(k) for k in ("route", "from", "status", "last_accepted_S_c", "failed_rung", "n_newton", "solve_wall_s")}]
    net = c.network(S, case, thr)["net"]
    rec: dict[str, Any] = {"key": key, "route": "lift", "from": from_label, "values": v, "S_c_target": v["S_c"], "n_channel": int(net.sum()), "dx": float(S["G"]["dx"]), "newton_cap": s47.c.NEWTON_CAP, "steps": [],
                           "status": "running", "earlier_routes": earlier}
    if old.get("linear"):
        rec["linear"] = old["linear"]
    if s47.guard(led, key):
        rec["status"] = "stopped_by_guard"
        dump(json_ready(rec), json_path)
        return rec, None
    dump(json_ready(rec), json_path)
    z_new, row = s47.lift(f, v, net, z_from, key, rec, json_path, led, t0)
    if rec["status"] == "stopped_by_guard":
        dump(json_ready(rec), json_path)
        return rec, None
    rec["n_newton"] = int(sum(q["n_iter"] for q in rec["steps"]))
    rec["solve_wall_s"] = float(sum(q["wall_s"] for q in rec["steps"]) + float(rec["lift"].get("finish_wall_s", 0.0)))
    rec["final"] = row
    ok = row["verdict"] != "failed"
    rec["status"] = "done" if ok else "failed"
    rec["last_accepted_S_c"] = v["S_c"] if ok else None
    if ok:
        rec["flagged"] = bool(row["verdict"] == "accepted_flagged")
        np.savez_compressed(nl_path, Z=s47.to_grid(gd, z_new, shape).astype(np.float32), S_c=np.array(float(v["S_c"])))
    s47.finish(rec, json_path, led, t0)
    return rec, (z_new if ok else None)


def status_of(case: str, thr: float) -> str:
    r = c.solve_record(case, thr)
    return r["status"] if r else "not run"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=list(c.CASES), required=True)
    p.add_argument("--ladder", type=float, nargs="*", default=[])
    p.add_argument("--added", action="store_true", help="the ladder route for the thresholds added around the lowest local misfit (fit/refine_<case>.json)")
    p.add_argument("--lift", action="store_true")
    p.add_argument("--route-check", action="store_true")
    p.add_argument("--estimate", type=int, default=0)
    a = p.parse_args()
    from lemcvt.models.partitioned_nonlinear import partitioned_threshold_model_nonlinear
    t0 = time.time()
    site = c.site_of(a.case)
    if site != "TTV":
        pa = os.path.join(c.run_dir(), "fit", "parta.json")
        if not (os.path.exists(pa) and load_json(pa).get("passes")):
            raise SystemExit("the 4 m test at Tennessee Valley has not passed (fit/parta.json); Coos Bay is not run")
    c.slurm_record(c.out_path("solve", "x")[:-2])
    S = c.load_site(site)
    G = S["G"]
    v = c.case_values(a.case)
    s47.c.S_C = v["S_c"]                                            # a47_solve.near() labels a near-solution with it; nothing else reads it here
    led = c.Ledger(f"{a.case}_{'ladder' if a.ladder else 'lift' if a.lift else 'check'}")
    f = partitioned_threshold_model_nonlinear(G["Z"], G["A"], G["FD"], float(G["dx"]), c.M, v["U"], v["K0"], outlets=G["fixed"], noflux_outside=True)
    gd = f.grid_data
    s47.MSE.update({"sel": G["score"][gd["rev_j"], gd["rev_i"]], "shape": G["Z"].shape})
    s47.MSE["zl"] = G["Z"][gd["rev_j"], gd["rev_i"]][s47.MSE["sel"]].astype(float)
    print(f"case {a.case}: {G['valid'].sum():,} cells at {G['dx']:g} m; U {v['U']:.3g}, K {v['K0']:.6e} (k_s {v['ks']:.4f}), D {v['D']:.6e} (D/U {v['D'] / v['U']:.2f} m), S_c {v['S_c']}, A_min {v['A_min']:.1f} m2 "
          f"[{time.time() - t0:.0f} s; ledger {led.used():.2f} core-h of {c.GUARD_CORE_H:g}]", flush=True)
    walls: list[float] = []
    if a.added:
        a.ladder = list(a.ladder) + sorted((t for t in c.thresholds_of(a.case) if t not in c.LADDER[a.case]), reverse=True)
    for thr in a.ladder:
        assert thr in c.thresholds_of(a.case), thr
        if status_of(a.case, thr) == "done":
            print(f"{c.key_of(a.case, thr)}: already done", flush=True)
            continue
        rec = s47.solve_ladder(f, G, c.network(S, a.case, thr)["net"], v, c.key_of(a.case, thr), led, t0, c.OLD_STEPS, c.OLD_HALVINGS, "old")
        walls.append(float(rec.get("solve_wall_s", 0.0)))
        if a.estimate and len(walls) == 2:
            mean = float(np.mean(walls))
            print(f"ESTIMATE ({c.SITE_PLAIN[site]}): the first two solves took {walls[0]:.0f} and {walls[1]:.0f} s on 1 CPU; at {mean:.0f} s each, {a.estimate} solves are about {a.estimate * mean / 3600.0:.1f} core-h "
                  f"(low thresholds and the lifting route take longer). Guard: no solve starts once the ledger is at {c.GUARD_CORE_H:g} core-h.", flush=True)
    if a.lift:
        for thr in sorted(c.thresholds_of(a.case), reverse=True):
            if status_of(a.case, thr) != "failed":
                continue
            higher = [t for t in c.accepted(a.case) if t > thr]
            if not higher:
                print(f"{c.key_of(a.case, thr)}: no accepted surface at a higher threshold to lift from; it stays failed", flush=True)
                continue
            t_from = min(higher)
            z = s47.load_surface(c.surface_path(a.case, t_from), gd)
            lift_from(f, S, v, a.case, thr, z, f"{a.case} {t_from:g}", led, t0)
    if a.route_check:
        out = c.out_path("check_route", f"check_{a.case}.json")
        if os.path.exists(out):
            print(f"route check of {a.case}: already made", flush=True)
        else:
            acc = [t for t in c.accepted(a.case) if (c.solve_record(a.case, t) or {}).get("route") == "old"]
            pairs = [(lo, hi) for lo, hi in zip(acc[:-1], acc[1:], strict=True) if c.thresholds_of(a.case).index(hi) == c.thresholds_of(a.case).index(lo) + 1]
            if not pairs:
                print(f"route check of {a.case}: no pair of neighbouring ladder-accepted thresholds; not made", flush=True)   # nothing is written: the check can be made later
            else:
                lo, hi = pairs[0]
                s47.SUB["solve"], s47.SUB["surfaces"] = "check_route/solve", "check_route/surfaces"
                z = s47.load_surface(c.surface_path(a.case, hi), gd)
                rec, z_new = lift_from(f, S, v, a.case, lo, z, f"{a.case} {hi:g}", led, t0)
                if z_new is not None:
                    new = np.load(s47.opath("surfaces", f"{c.key_of(a.case, lo)}_nl.npz"))["Z"].astype(float)
                    s47.compare(new, c.surface_path(a.case, lo), G, f"{a.case} at {lo:g} m2 by the lifting route from {hi:g} m2 against the Addendum 46 route", out,
                                {"case": a.case, "threshold": lo, "from": hi, "n_newton": rec["n_newton"], "solve_wall_s": rec["solve_wall_s"]})
                else:
                    dump({"status": rec["status"], "passes": False, "case": a.case, "threshold": lo, "from": hi, "time": c.stamp()}, out)
                s47.SUB["solve"], s47.SUB["surfaces"] = "solve", "surfaces"
    led.tick()
    print(f"done [{time.time() - t0:.0f} s; ledger {led.used():.2f} core-h]", flush=True)


if __name__ == "__main__":
    main()
