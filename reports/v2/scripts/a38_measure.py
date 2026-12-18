#!/usr/bin/env python3
"""Addendum 38, Part B measures (directive section 3 as amended by paste a38-4: no head tests). Per site, one row per surface:

  - channel steepness ratio (Addendum 36 measure): study-area cells with lidar A >= 1e4 m2, not held, with a receiver; S the drop
    of the surface to the lidar's D8 receiver; k_s = exp(mean(ln S + m ln A)), cells with S <= 0 left out; ratio = k_s / (U/K0);
  - hillslope gradient / lidar (scorecard method): the median 2 m-smoothed gradient over the interior hillslope cells of the study
    area defined with the lidar's network under C_site (not channel, not held, not 4-adjacent to either, valley floor excluded:
    12 m block slope under 0.10 connected to the network; a34b_measure.hillslope_set without its TTV count checks);
  - crest curvature / lidar (scorecard method): a25_common.own_crest_set on each surface (its own filled D8, the Addendum 23
    hilltop rules, 11 m curvature, segment bootstrap), inside the study area; under 50 crest cells is "too few to measure";
  - relief in the study area;
  - slope against area exactly as a35_compute.stage_sa (1 m and 2 m-smoothed; the lidar check; the factor 10^(median over
    shared bins of |log10 model median - log10 lidar median|) below and at or above 1e4 m2).
Surfaces: LID; AD; LS and NL at pass 0 (the lidar's network) and at the scored pass; at AP also NLD (D sensitivity).
Outputs <A38 run>/partb/<site>/{measures.json, sa.json, hist.npz}.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a38_common import KS_A_MIN, ROAD_BUFFER_HILLTOP_M, SITES, dump, json_ready, load_domain, load_json, out_path, slurm_record, tiger_roads  # noqa: E402
from a38_parta import SUB, model_domain, pa  # noqa: E402

MIN_CREST = 50
NAMES = {"LID": "Real landscape (1 m lidar)", "AD": "AD model", "LS0": "Linear split model on the lidar's network (pass 0)", "LS": "Linear split model on its own network",
         "NL0": "Nonlinear split model on the lidar's network (pass 0)", "NL": "Nonlinear split model on its own network",
         "NLD0": "Nonlinear split model, D from hilltop curvature, lidar's network (pass 0)", "NLD": "Nonlinear split model, D from hilltop curvature, own network"}


def surfaces(site: str, dom: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    Zs: dict[str, np.ndarray] = {"LID": dom["Z"]}
    info: dict[str, Any] = {}
    if os.path.exists(pa(site, "AD.npy")):
        Zs["AD"] = np.load(pa(site, "AD.npy")).astype(float)
        info["AD"] = load_json(pa(site, "AD.json"))
    for run in ("LS", "NL", "NLD"):
        p = pa(site, f"{run}.json")
        if not os.path.exists(p):
            continue
        r = load_json(p)
        info[run] = r
        done = [q["pass"] for q in r["passes"] if "mse_study_area" in q]
        if 0 in done:
            Zs[f"{run}0"] = np.load(pa(site, f"{run}_it0.npy")).astype(float)
        if r.get("scored_pass") is not None and r["scored_pass"] in done:
            Zs[run] = np.load(pa(site, f"{run}_it{r['scored_pass']}.npy")).astype(float)
    return Zs, info


def hillslope_set(dom: dict[str, Any]) -> np.ndarray:
    from a29b_clip_location import BLOCK_M, CROSS, FLOOR_SLOPE, block_slope
    from scipy.ndimage import binary_dilation, label
    n0 = dom["net_C_site"]
    box = dom["rec"]["box"]
    S12 = block_slope(dom["Z"], dom["domain"], int(box["full_rows"][0]), int(box["full_cols"][0]), BLOCK_M)
    low = dom["domain"] & np.isfinite(S12) & (S12 < FLOOR_SLOPE)
    lab, _n = label(low, structure=CROSS)
    touch = np.unique(lab[binary_dilation(n0, structure=CROSS) & low])
    floor = np.isin(lab, touch[touch > 0]) & low
    fixed = dom["domain"] & (n0 | dom["outlets"])
    interior = dom["domain"] & ~fixed & ~binary_dilation(fixed, structure=CROSS)
    return interior & dom["poly"] & ~floor


def main() -> None:
    from a23_common import fill_and_route, gaussian_smooth_nan
    from a25_common import gradient_sigma, own_crest_set
    from a35_common import HIST_A, HIST_S, SMOOTH_M
    from a35_compute import binned, lidar_check, steepest_slope, table_numbers
    from a36_common import receiver_drop
    from scipy.ndimage import distance_transform_edt
    p = argparse.ArgumentParser()
    p.add_argument("--site", required=True, choices=list(SITES))
    a = p.parse_args()
    site = a.site
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("partb", site, "x")))
    dom = model_domain(site)
    fv = load_json(out_path(SUB, site, "setup.json"))["field_values"]
    m, ks_field = fv["m"], fv["ks"]
    Zs, info = surfaces(site, dom)
    cells = dom["poly"] & dom["domain"]
    ny, nx = dom["shape"]
    rd = tiger_roads(SITES[site]["tiger"], SITES[site]["epsg"], dom["x0"], dom["y1"], nx, ny)
    road = (distance_transform_edt(~rd["cells"]) if rd["cells"].any() else np.full((ny, nx), np.inf)) <= ROAD_BUFFER_HILLTOP_M
    hs = hillslope_set(dom)
    G = {"dx": 1.0, "FD": dom["FD"], "valid": dom["domain"]}
    rows: dict[str, Any] = {}
    for k, Z in Zs.items():
        Zd = np.where(dom["domain"], Z, np.nan)
        S, ok = receiver_drop(Zd, G)
        sel = ok & dom["poly"] & (dom["A"] >= KS_A_MIN) & ~dom["outlets"]
        s, ar = S[sel], dom["A"][sel]
        pos = s > 0
        ks = float(np.exp((np.log(s[pos]) + m * np.log(ar[pos])).mean()))
        o = own_crest_set(Zd, road, dom["poly"])
        g = gradient_sigma(Zd)[hs]
        g = g[np.isfinite(g)]
        rows[k] = {"name": NAMES[k], "ks": ks, "steepness_ratio": ks / ks_field, "n_ks_cells": int(sel.sum()), "n_ks_nonpositive": int((~pos).sum()),
                   "gradient": float(np.median(g)), "gradient_p16": float(np.percentile(g, 16)), "gradient_p84": float(np.percentile(g, 84)), "n_hillslope_cells": int(g.size),
                   "crest_curvature": o["C_median"], "crest_ci68": o["ci68"], "n_crest": o["n_in_poly"], "n_crest_segments": o["n_segments"], "few_crests": bool(o["n_in_poly"] < MIN_CREST),
                   "relief_study_area_m": float(np.nanmax(Zd[cells]) - np.nanmin(Zd[cells])), "z_min_m": float(np.nanmin(Zd[cells])), "z_max_m": float(np.nanmax(Zd[cells]))}
        print(site, k, {q: v for q, v in rows[k].items() if q != "name"}, f"[{time.time() - t0:.0f} s]", flush=True)
    lid = rows["LID"]
    for k, r in rows.items():
        r["gradient_ratio"] = r["gradient"] / lid["gradient"]
        r["crest_ratio"] = (r["crest_curvature"] / lid["crest_curvature"]) if (r["crest_curvature"] and not r["few_crests"]) else None
        r["crest_ci68_ratio"] = [v / lid["crest_curvature"] for v in r["crest_ci68"]] if (r["crest_ci68"] and not r["few_crests"]) else None
        r["relief_ratio"] = r["relief_study_area_m"] / lid["relief_study_area_m"]
    # ---- slope against area (a35_compute.stage_sa)
    ea = np.arange(HIST_A[0], HIST_A[1] + 1e-9, HIST_A[2])
    es = np.arange(HIST_S[0], HIST_S[1] + 1e-9, HIST_S[2])
    sa: dict[str, Any] = {"n_study_area_cells": int(cells.sum()), "versions": {}}
    hist: dict[str, np.ndarray] = {"edges_log10_area": ea, "edges_log10_slope": es}
    for ver, sigma in (("1m", 0.0), ("2m", SMOOTH_M)):
        per: dict[str, Any] = {}
        for k, Zk in Zs.items():
            Z = np.where(dom["domain"], Zk, np.nan)
            if sigma > 0:
                Z = gaussian_smooth_nan(Z, sigma)
            fr = fill_and_route(Z, 1.0)
            S = steepest_slope(Z)
            ok = cells & np.isfinite(fr["A"]) & np.isfinite(S) & (S > 0)
            A, Sv = fr["A"][ok], S[ok]
            H, _, _ = np.histogram2d(np.log10(A) + 1e-9, np.log10(Sv), bins=[ea, es])
            hist[f"{ver}_{k}"] = H.astype(np.int32)
            per[k] = {"n_cells": int(ok.sum()), "bins": binned(A, Sv)}
        chk = lidar_check(per["LID"]["bins"])
        tab = {k: table_numbers(per[k]["bins"], per["LID"]["bins"]) for k in Zs if k != "LID"}
        for k, t in tab.items():
            for part in ("below", "above"):
                v = t[part]["median_abs_dlog10"]
                t[part]["factor"] = float(10 ** v) if v is not None else None
        sa["versions"][ver] = {"smoothing_m": sigma, "per_surface": per, "lidar_check": chk, "table": tab}
        print(site, ver, "lidar check", chk["pass"], {k: (t["below"]["factor"], t["above"]["factor"], t["n_bins_model_above_lidar"], t["n_shared_bins"]) for k, t in tab.items()}, f"[{time.time() - t0:.0f} s]", flush=True)
    sa["used"] = "2m"
    dump(json_ready({"site": site, "field_values": fv, "rows": rows, "runs": {k: {q: v for q, v in r.items() if q not in ("passes", "continuation")} for k, r in info.items()}}), out_path("partb", site, "measures.json"))
    dump(json_ready(sa), out_path("partb", site, "sa.json"))
    np.savez_compressed(out_path("partb", site, "hist.npz"), **hist)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
