#!/usr/bin/env python3
"""Addendum 43, Parts A and B: measures 1 to 6 (directive section 1, a43_common.measure_surface) of the mixed model with linear
and with nonlinear creep on every grid of one site. No solve.

Surfaces read:
  TTV  linear creep     <A36 run>/fit/dx<d>_plain.npy (float64), d = 8, 4, 2, 1
       nonlinear creep  <A42 run>/solve/NLAD_dx<d>_last.npz, used only if its record says the target S_c 0.50 was reached and the
                        file's S_c is 0.50; otherwise the record's state is stored and nothing is measured as a result
  AP, GM  linear creep  <run>/solve/<site>/LIN_dx<d>.npy (a43_solve.py; float64), d = 8, 4, 2 (if run), 1
       nonlinear creep  <run>/solve/<site>/NL_dx<d>_last.npz with its record; a grid that stopped above the site's S_c is
                        measured at its lowest accepted S_c and labelled so (its readings are UNREADABLE)
Checks (directive sections 1 and 9.2): the TTV incision shares at 8, 4, 2 m against 0.41, 0.28, 0.19 (to 0.01; exit 1 if not);
mass closure of every surface against 1e-6; on TTV the steepness against a36_common.steepness.
Beside them the lidar on each grid, the slope-limit prediction, and at AP and GM the stored Addendum 38 rows of the split models.
Output <run>/measure/<site>.json. usage: a43_measure.py --site TTV|AP|GM
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a43_common import (  # noqa: E402
    CLOSURE_LIMIT,
    SHARE_EXPECT,
    SHARE_TOL,
    SPACINGS,
    Ledger,
    Model,
    c36,
    dom_1m,
    dump,
    hillslope_cells,
    json_ready,
    lidar_row,
    load_grid,
    load_json,
    measure_surface,
    out_path,
    rpath,
    site_values,
    slope_limit_prediction,
    slurm_record,
)


def nonlinear_source(site: str, d: int, S_target: float) -> dict[str, Any]:
    if site == "TTV":
        jp, lp = rpath("A42_RUN", "solve", f"NLAD_dx{d}.json"), rpath("A42_RUN", "solve", f"NLAD_dx{d}_last.npz")
    else:
        jp, lp = out_path("solve", site, f"NL_dx{d}.json"), out_path("solve", site, f"NL_dx{d}_last.npz")
    if not os.path.exists(jp):
        return {"state": "not run"}
    r = load_json(jp)
    acc = [s for s in r["steps"] if s["verdict"] != "failed"]
    info: dict[str, Any] = {"state": r.get("status"), "reached_target": bool(r.get("reached_target")), "last_accepted_S_c": acc[-1]["S_c"] if acc else None, "n_solves": len(r["steps"]),
                            "n_failed": int(sum(s["verdict"] == "failed" for s in r["steps"])), "n_flagged": int(sum(s["verdict"] == "accepted_flagged" for s in r["steps"])),
                            "n_iter": int(sum(s["n_iter"] for s in r["steps"])), "first_rung": r["rungs"][0] if r.get("rungs") else None,
                            "core_h": r.get("core_h_this_grid", r.get("core_h")), "last_step": {k: acc[-1].get(k) for k in ("verdict", "stop_reason", "n_iter", "rel_residual", "mass_rel_error", "max_slope_over_Sc")} if acc else None,
                            "clip_share_all": acc[-1]["clip"]["share_all"] if acc else None}
    if acc and os.path.exists(lp):
        L = np.load(lp)
        if abs(float(L["S_c"]) - acc[-1]["S_c"]) < 1e-12:
            info["Z"] = L["Z"].astype(float)
            info["S_c_of_surface"] = float(L["S_c"])
            info["at_target"] = bool(info["reached_target"] and abs(float(L["S_c"]) - S_target) < 1e-12)
    return info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--site", required=True, choices=("TTV", "AP", "GM"))
    site = p.parse_args().site
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("measure", "x")))
    led = Ledger(f"measure_{site}")
    v = site_values(site)
    dom = dom_1m(site)
    hs = hillslope_cells(site, dom)
    rec: dict[str, Any] = {"site": site, "values": v, "n_hillslope_cells": int(hs.sum()), "grids": {}, "checks": {"shares": {}, "closure": {}, "steepness_against_a36": {}}}
    for d in SPACINGS[site]:
        G = load_grid(site, d)
        mod = Model(site, d, G)
        row: dict[str, Any] = {"dx": d, "n_free": int(mod.system.hs.size), "n_held": int((G["fixed"] & G["valid"]).sum()), "lidar": lidar_row(G, v, dom, hs), "prediction": slope_limit_prediction(G, v)}
        lin_path = rpath("A36_RUN", "fit", f"dx{d}_plain.npy") if site == "TTV" else out_path("solve", site, f"LIN_dx{d}.npy")
        if os.path.exists(lin_path):
            Zl = np.load(lin_path)
            assert Zl.dtype == np.float64, (lin_path, Zl.dtype)
            row["linear"] = measure_surface(mod, Zl, None, dom, hs)
            rec["checks"]["closure"][f"linear_{d}"] = row["linear"]["closure"]
            if site == "TTV":
                rec["checks"]["steepness_against_a36"][f"linear_{d}"] = [row["linear"]["study"]["steepness"]["ratio"], c36.steepness(Zl, G, v["ks"])["ratio"]]
        else:
            row["linear"] = None
        src = nonlinear_source(site, d, v["S_c"])
        Zn = src.pop("Z", None)
        row["nonlinear_run"] = src
        if Zn is not None:
            q = measure_surface(mod, Zn, src["S_c_of_surface"], dom, hs)
            q["at_target"] = src["at_target"]
            row["nonlinear"] = q
            rec["checks"]["closure"][f"nonlinear_{d}"] = q["closure"]
            if site == "TTV":
                rec["checks"]["steepness_against_a36"][f"nonlinear_{d}"] = [q["study"]["steepness"]["ratio"], c36.steepness(Zn, G, v["ks"])["ratio"]]
                if src["at_target"] and d in SHARE_EXPECT:
                    rec["checks"]["shares"][str(d)] = {"measured": q["incision_share"], "expected": SHARE_EXPECT[d], "ok": bool(abs(q["incision_share"] - SHARE_EXPECT[d]) <= SHARE_TOL)}
        else:
            row["nonlinear"] = None
        rec["grids"][str(d)] = row

        def line(name: str, q: dict[str, Any] | None) -> str:
            if q is None:
                return f"  {name}: none"
            s = q["study"]
            lim = "" if q["S_c"] is None else f"; at the limit {s['at_limit_d8_slope']:.3f} (D8 slope), {s['at_limit_solver_gradient']:.3f} (solver gradient)"
            return (f"  {name}: incision share {q['incision_share']:.4f}; closure {q['closure']:+.1e}; E median {s['E']['median']:.3f} ({s['E']['q25']:.3f} to {s['E']['q75']:.3f}), below 0 {s['E_share_below_0']:.3f}, above 1 "
                    f"{s['E_share_above_1']:.3f}{lim}; relief {q['relief_m']:.0f} m ({q['relief_m'] / row['lidar']['relief_m']:.2f} x); gradient {q['gradient'] / row['lidar']['gradient']:.2f} x; steepness "
                    f"{s['steepness']['ratio']:.3f} ({s['steepness']['n_nonpositive']} of {s['n_cells']} cells with no drop)")

        print(f"{site} {d} m: {row['n_free']:,} free cells, {row['n_held']} held; lidar relief {row['lidar']['relief_m']:.0f} m, gradient {row['lidar']['gradient']:.3f}, steepness {row['lidar']['study']['steepness'].get('ratio')}; "
              f"slope-limit prediction {row['prediction']['study']['median']:.3f}; nonlinear run {src} [{time.time() - t0:.0f} s]", flush=True)
        print(line("linear creep", row["linear"]), flush=True)
        print(line(f"nonlinear creep (S_c {src.get('S_c_of_surface')})", row["nonlinear"]), flush=True)
        del mod
    if site in ("AP", "GM"):
        m = load_json(rpath("A38_RUN", "partb", site, "measures.json"))
        rec["stored_1m"] = {k: {q: m["rows"][k][q] for q in ("name", "steepness_ratio", "gradient_ratio", "relief_study_area_m", "relief_ratio", "gradient")} for k in ("LID", "AD", "LS", "NL") if k in m["rows"]}
        rec["stored_1m"]["scored_pass"] = {k: m["runs"][k].get("scored_pass") for k in ("LS", "NL") if k in m["runs"]}
    else:
        # the two split models on their own networks at 1 m (stored scorecard surfaces), through the same relief, gradient and
        # steepness code; their stored gradient ratios (1.51 and 0.96) are the check
        from a43_common import channel_cells, gradient_median, steepness
        G1 = load_grid(site, 1)
        lid = rec["grids"]["1"]["lidar"]
        free = G1["poly"] & G1["valid"] & ~G1["fixed"]
        sel = channel_cells(G1)["study"]
        rec["stored_1m"] = {}
        for k, fn, name in (("LS", "LS71_it20.npy", "Linear split model on its own network"), ("NL", "NL71_it5.npy", "Nonlinear split model on its own network")):
            Zs = np.load(rpath("A34C_RUN", "du71", fn)).astype(float)
            g = gradient_median(Zs, G1, dom, hs)
            rec["stored_1m"][k] = {"name": name, "file": fn, "relief_study_area_m": float(np.nanmax(Zs[free]) - np.nanmin(Zs[free])), "relief_ratio": float(np.nanmax(Zs[free]) - np.nanmin(Zs[free])) / lid["relief_m"],
                                   "gradient": g, "gradient_ratio": g / lid["gradient"], "steepness_ratio": steepness(Zs, G1, v["m"], v["ks"], sel).get("ratio")}
            print(f"TTV {name} (1 m, stored surface {fn}): relief {rec['stored_1m'][k]['relief_study_area_m']:.0f} m ({rec['stored_1m'][k]['relief_ratio']:.2f} x), gradient {g / lid['gradient']:.2f} x, steepness "
                  f"{rec['stored_1m'][k]['steepness_ratio']:.2f}", flush=True)
    cl = rec["checks"]["closure"]
    rec["checks"]["closure_worst"] = max((abs(x) for x in cl.values()), default=None)
    rec["checks"]["closure_ok"] = bool(all(abs(x) <= CLOSURE_LIMIT for x in cl.values()))
    sh = rec["checks"]["shares"]
    rec["checks"]["shares_ok"] = bool(all(q["ok"] for q in sh.values())) if sh else None
    rec["wall_s"] = time.time() - t0
    dump(json_ready(rec), out_path("measure", f"{site}.json"))
    led.tick()
    print(f"{site} checks: closure worst {rec['checks']['closure_worst']:.1e} (limit 1e-6): {'ok' if rec['checks']['closure_ok'] else 'NOT MET'}; shares {sh}: {rec['checks']['shares_ok']}; steepness against a36_common "
          f"{rec['checks']['steepness_against_a36']}", flush=True)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)
    if site == "TTV" and rec["checks"]["shares_ok"] is False:
        print("STOP: the Tennessee Valley incision shares are not reproduced to 0.01", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
