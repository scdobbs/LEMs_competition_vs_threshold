#!/usr/bin/env python3
"""Addendum 37, directive section 2: the measures on every surface of one grid.

Surfaces: the grid's lidar; the reused Addendum 36 surfaces (plain AD, Hergarten's fix with linear diffusion at both A_c, the linear
split control; stored float32, not rerun); the new surfaces of a37_solve.py at their last accepted S_c.

  1. Channel steepness ratio exactly as Addendum 36 (a36_common.steepness: the mean-log form at concavity 0.33 on the study-area
     cells with A >= 1e4 m2, the median form, and the form on the split network's cells only).
  2. At 1 m: relief in the study area; hillslope gradient / lidar and crest (hilltop) curvature / lidar by the scorecard section 3.4
     method (a34b_measure.hillslope_set with a25_common.gradient_sigma, median over the finite cells; a25_common.own_crest_set, the
     median 11 m curvature on the surface's own crests in the study area; under 50 crest cells there is no curvature value).
  3. At 2, 4, 8 m: the hillslope gradient by the scorecard's own route for coarse surfaces (a34b_measure.py's control rows): the
     surface is brought to the 1 m lattice by bilinear interpolation (a26_measures.resample_to_1m), measured as at 1 m, and divided
     by the same grid's lidar treated the same way.
  4. Cells: the share of study-area cells with A >= A_c, its overlap with the split network, and the clipped shares of the solve.

usage: a37_measure.py --dx 1|2|4|8      ->  <run>/measure/dx<d>.json
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Any

import numpy as np

from a37_common import MODELS, REUSED, RESULTS_ROOT, SPACINGS, Ledger, a36_out, dump, field_values, json_ready, load_grid, load_json, out_path, overlap, slurm_record, steepness

MIN_CREST = 50


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dx", type=int, choices=SPACINGS, required=True)
    a = p.parse_args()
    d = a.dx
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("measure", "x")))
    led = Ledger(f"measure_dx{d}", os.environ.get("A37_LEDGER_SUB", "ledger"))
    from a23_common import ROAD_BUFFER_HILLTOP_M
    from a25_common import gradient_sigma, own_crest_set
    from a26_measures import resample_to_1m
    from a34b_measure import hillslope_set
    fv = field_values()
    ks_ref = fv["ks"]
    G = load_grid(d)
    G1 = G if d == 1 else load_grid(1)
    dom = G1["a23"]
    hs = hillslope_set(dom)
    road = dom["road_dist"] <= ROAD_BUFFER_HILLTOP_M
    inp = G["poly"] & G["valid"]
    net = G["net_C"]

    surfaces: dict[str, tuple[str, np.ndarray, dict[str, Any]]] = {"lidar": ("Real landscape (lidar)", np.where(G["valid"], G["Z"], np.nan), {"kind": "lidar"})}
    S36 = np.load(a36_out("fit", f"dx{d}_surfaces.npz"))
    for k, name in REUSED.items():
        surfaces[k] = (name, S36[k].astype(float), {"kind": "reused", "from": "Addendum 36, stored float32, not rerun"})
    for model, spec in MODELS.items():
        if model == "NS":
            continue                                                   # dropped by paste a37-2
        # the paste a37-2 ladder's record where the grid was rerun; else the first ladder's record (grids that reached 0.50 on it)
        sub = "solve2" if os.path.exists(out_path("solve2", f"{model}_dx{d}.json")) else "solve"
        jp, lp = out_path(sub, f"{model}_dx{d}.json"), out_path(sub, f"{model}_dx{d}_last.npz")
        if not (os.path.exists(jp) and os.path.exists(lp)):
            print(f"{model} at {d} m: no accepted surface, left out", flush=True)
            continue
        r = load_json(jp)
        if sub == "solve":
            assert r.get("reached_target"), (model, d)
        L = np.load(lp)
        Z = L["Z"].astype(float)
        last = [s for s in r["steps"] if s["verdict"] != "failed"][-1]
        assert abs(float(L["S_c"]) - last["S_c"]) < 1e-12
        Z = np.where(G["valid"] & ~np.isfinite(Z), G["Z"], Z)        # none expected; counted
        surfaces[model] = (spec["plain"], Z, {"kind": "new", "ladder": 1 if sub == "solve" else 2, "S_c": float(L["S_c"]), "reached_target": bool(r.get("reached_target")), "status": r["status"], "verdict_last": last["verdict"], "clip": last["clip"],
                                               "rel_residual": last["rel_residual"], "mass_rel_error": last["mass_rel_error"], "n_iter_total": int(sum(s["n_iter"] for s in r["steps"])),
                                               "solve_wall_s": float(sum(s["wall_s"] for s in r["steps"])), "steps": [{q: s.get(q) for q in ("S_c", "verdict", "stop_reason", "n_iter", "rel_residual", "mass_rel_error", "wall_s", "target", "halvings")} | {"clip_all": s["clip"]["share_all"], "clip_excluding": s["clip"]["share_excluding"]} for s in r["steps"]],
                                               "A_c": r.get("A_c"), "n_channel": r.get("n_channel"), "n_channel_under_A_min": r.get("n_channel_under_A_min"), "n_removed_min_area": r.get("n_removed_min_area")})

    def shape_measures(Z: np.ndarray, curvature: bool) -> dict[str, Any]:
        Z1 = Z if d == 1 else resample_to_1m(Z, G, dom)
        g = gradient_sigma(np.where(np.isfinite(dom["Z"]), Z1, np.nan))[hs]
        g = g[np.isfinite(g)]
        out: dict[str, Any] = {"gradient_median": float(np.median(g)), "n_hillslope_finite": int(g.size)}
        if curvature:
            own = own_crest_set(Z1, road, dom["poly"])
            out |= {"crest_curvature": own["C_median"], "crest_ci68": own["ci68"], "n_crest": own["n_in_poly"], "few_crests": bool(own["n_in_poly"] < MIN_CREST)}
        return out

    rec: dict[str, Any] = {"dx": d, "ks_ref": ks_ref, "n_poly": int(inp.sum()), "rows": {}}
    lid: dict[str, Any] = {}
    for key, (name, Z, meta) in surfaces.items():
        t1 = time.time()
        q: dict[str, Any] = {"name": name} | meta
        q["steepness"] = steepness(Z, G, ks_ref)
        q["relief_m"] = float(np.nanmax(Z[inp]) - np.nanmin(Z[inp]))
        q |= shape_measures(Z, curvature=(d == 1))
        if key == "lidar":
            lid = q
            if d == 1:
                assert abs(q["gradient_median"] - 0.3733) < 5e-4, q["gradient_median"]                 # the scorecard's lidar median
                ref = os.path.join(RESULTS_ROOT, os.environ.get("A34B_RUN", ""), "measures.json")
                if os.environ.get("A34B_RUN") and os.path.exists(ref):
                    lr = load_json(ref)["per_surface"]["lidar"]
                    q["scorecard_lidar"] = {"crest_curvature": lr["crest_curvature"], "gradient": lr["gradient"]}
                    assert abs(q["crest_curvature"] / lr["crest_curvature"] - 1) < 1e-9 and abs(q["gradient_median"] / lr["gradient"] - 1) < 1e-9, (q["crest_curvature"], lr)
        q["gradient_ratio"] = q["gradient_median"] / lid["gradient_median"]
        if d == 1:
            q["crest_ratio"] = None if (q["few_crests"] or not q["crest_curvature"]) else q["crest_curvature"] / lid["crest_curvature"]
            q["crest_ci68_ratio"] = None if (q["few_crests"] or not q["crest_ci68"]) else [v / lid["crest_curvature"] for v in q["crest_ci68"]]
        Ac = meta.get("A_c") or {"A5_5000": 5000.0, "A5_10000": 10000.0}.get(key)
        if Ac:
            q["A_c"] = Ac
            q["label"] = overlap(G["valid"] & (G["A"] >= Ac), net, G)
        rec["rows"][key] = q
        st = q["steepness"]
        print(f"{d} m {key}: ratio {st.get('ratio', float('nan')):.4g} (median {st.get('ratio_median', float('nan')):.4g}, on the split network {st['on_network']['ratio']}); relief {q['relief_m']:.0f} m; "
              f"gradient / lidar {q['gradient_ratio']:.3f}" + (f"; crest curvature / lidar {q['crest_ratio']} ({q['n_crest']} crest cells)" if d == 1 else "") + (f"; S_c {meta['S_c']:g}" if "S_c" in meta else "")
              + f" [{time.time() - t1:.0f} s; {time.time() - t0:.0f} s]", flush=True)
        dump(json_ready(rec), out_path("measure", f"dx{d}.json"))
    led.tick()
    print(f"measures at {d} m done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
