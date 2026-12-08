#!/usr/bin/env python3
"""Addendum 34 scorecard (a34c), the two things the a34b measures file does not hold. No solve; 2 CPUs.

1. The lidar's own spread, for the shaded bands of the scorecard (rules fixed here before any value was looked at):
   - crest sharpness: the 10th to 90th percentile of the 11 m crest curvature over the lidar's own crest cells inside the M&D study
     area (the cells the a34b median is taken over), divided by their median. Also recorded: the same over the medians of the
     crest segments (one value per ridge segment), which is the spread from ridge to ridge.
   - hillslope gradient: the 10th to 90th percentile of the 2 m smoothed gradient over the a34b hillslope cells (interior hillslope
     cells inside the study area, valley floor excluded; 1,893,004), divided by their median.
2. The linear split model with Heimsath's D scaled to 65 m/Myr (D = 0.0025 x 65 / 35 = 0.004643). The a34b file has only D = 0.0025 at
   65 m/Myr. The stored Addendum 25 surface at U = 35 m/Myr, D = 0.0025, K0 = 35 / k_s is the same steady surface: the linear split
   model's steady state depends only on U / K (k_s, the same) and U / D (0.014 1/m either way). That is asserted from the stored
   record, and the surface is measured exactly as a34b measured the others (own crests, same hillslope cells).

3. The AD model at the same field values (item 6 of the scorecard directive): the stored Addendum 25 surface at U = 35 m/Myr,
   D = 0.0025, K0 = 35 / k_s, which is the AD steady surface at U = 65, D = 0.004643, K0 = 65 / k_s (same K / D and U / D).

Writes <A34C run>/extras.json.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a34_common  # noqa: E402,F401  (sets the earlier run-id defaults)
from a23_common import RESULTS_ROOT, ROAD_BUFFER_HILLTOP_M, dump, json_ready, load_domain, load_json, slurm_record  # noqa: E402
from a25_common import curvature_a, gradient_sigma, own_crest_set  # noqa: E402
from a25_common import out_path as a25_out  # noqa: E402
from a34_common import D_FIELD, U_CHANNEL, U_RIDGE  # noqa: E402
from a34b_measure import A27_OWN_CREST_LIDAR, hillslope_set  # noqa: E402

A34B_RUN = "20261208T192125Z_a34b_ttv_K_D_recovery"
PCT = (10.0, 90.0)


def run_dir() -> str:
    rid = os.environ.get("A34C_RUN")
    if not rid:
        raise SystemExit("A34C_RUN is not set")
    p = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(p, exist_ok=True)
    return p


def spread(v: np.ndarray) -> dict[str, float]:
    v = v[np.isfinite(v)]
    med = float(np.median(v))
    lo, hi = (float(np.percentile(v, p)) for p in PCT)
    return {"n": int(v.size), "median": med, "p10": lo, "p90": hi, "p10_over_median": lo / med, "p90_over_median": hi / med,
            "p16": float(np.percentile(v, 16)), "p84": float(np.percentile(v, 84))}


def main() -> None:
    from a19_common import segments_of
    t0 = time.time()
    slurm_record(run_dir())
    print("ESTIMATE a34c_measure: two surfaces at 47 s each (a34b) plus loading: about 4 min on 2 CPUs.", flush=True)
    M = load_json(os.path.join(RESULTS_ROOT, A34B_RUN, "measures.json"))
    dom = load_domain()
    road = dom["road_dist"] <= ROAD_BUFFER_HILLTOP_M
    hs = hillslope_set(dom)

    # ---- 1. the lidar's own spread
    own = own_crest_set(dom["Z"], road, dom["poly"])
    assert abs(own["C_median"] / A27_OWN_CREST_LIDAR - 1) < 1e-9, own["C_median"]
    C = curvature_a(dom["Z"])
    mask = own["mask"]
    cells = C[mask]
    # segments of the whole counted set are not returned by own_crest_set; segments of the in-polygon crest cells are used
    seg = segments_of(mask)[mask]
    seg_med = np.array([np.median(cells[seg == s]) for s in np.unique(seg)])
    g = gradient_sigma(dom["Z"])[hs]
    lid = {"crest_cells": spread(cells), "crest_segment_medians": spread(seg_med), "gradient_cells": spread(g),
           "a34b_box": {"crest": M["per_surface"]["lidar"]["crest_ci68"], "gradient": [M["per_surface"]["lidar"]["gradient_p16"], M["per_surface"]["lidar"]["gradient_p84"]]}}
    assert abs(lid["gradient_cells"]["median"] / M["per_surface"]["lidar"]["gradient"] - 1) < 1e-12
    print("lidar spread:", lid, flush=True)

    # ---- 2. the linear split model at Heimsath's D scaled to 65 m/Myr
    rec = load_json(a25_out("fits", "split_field.json"))
    r35, r65 = rec["runs"]["SP_f35_25"], rec["runs"]["SP_f65_25"]
    assert abs(r35["U"] - U_RIDGE) < 1e-15 and abs(r35["D"] - D_FIELD) < 1e-15, r35
    assert abs(r35["U_over_K"] / r65["U_over_K"] - 1) < 1e-12, (r35["U_over_K"], r65["U_over_K"])
    D_scaled = D_FIELD * U_CHANNEL / U_RIDGE
    assert abs(r35["U_over_D"] / (U_CHANNEL / D_scaled) - 1) < 1e-12
    Z = np.load(a25_out("fits", "split_field_surfaces.npz"))["SP_f35_25"].astype(float)
    o = own_crest_set(Z, road, dom["poly"])
    gz = gradient_sigma(Z)[hs]
    gz = gz[np.isfinite(gz)]
    lidq = M["per_surface"]["lidar"]
    ls = {"plain": "Linear split model, Heimsath's D scaled to 65 m/Myr (K₀, nothing fitted)", "model": "linear split", "D": D_scaled, "K_over_K0": 1.0, "K_fitted": False,
          "stored_as": "Addendum 25 SP_f35_25 (U 35 m/Myr, D 0.0025, K0 35 / k_s): the same U/K and U/D", "mse_poly": r35["mse_poly"],
          "crest_curvature": o["C_median"], "crest_ci68": o["ci68"], "n_crest": o["n_in_poly"], "n_segments": o["n_segments"],
          "gradient": float(np.median(gz)), "gradient_p16": float(np.percentile(gz, 16)), "gradient_p84": float(np.percentile(gz, 84)),
          "crest_ratio": o["C_median"] / lidq["crest_curvature"], "gradient_ratio": float(np.median(gz)) / lidq["gradient"],
          "curvature_over_U_over_D": o["C_median"] / (U_CHANNEL / D_scaled)}
    print("LS_scaled:", ls, flush=True)

    # ---- 3. the AD model at K0 and Heimsath's D scaled to 65 m/Myr (item 6). The stored Addendum 25 surface at U = 35 m/Myr,
    # D = 0.0025, K0 = 35 / k_s is the same steady surface: Addendum 25 builds the AD surface as h(r) + (U / D) g(r) with r = K / D
    # (a25_fit.py, the field stage), so it depends only on K / D and U / D, and both are the same at U = 65, D = 0.004643,
    # K0 = 65 / k_s. Asserted from the stored record.
    ra = load_json(a25_out("fits", "AD_field.json"))
    a35, a65 = ra["runs"]["AD_f35_25"], ra["runs"]["AD_f65_25"]
    assert abs(a35["U"] - U_RIDGE) < 1e-15 and abs(a35["D"] - D_FIELD) < 1e-15, a35
    assert abs((a35["K0"] / a35["U"]) / (a65["K0"] / a65["U"]) - 1) < 1e-12
    assert abs(a35["r"] / (a65["K0"] / D_scaled) - 1) < 1e-12 and abs(a35["U_over_D"] / (U_CHANNEL / D_scaled) - 1) < 1e-12, (a35["r"], a65["K0"] / D_scaled)
    Za = np.load(a25_out("fits", "AD_field_surfaces.npz"))["AD_f35_25"].astype(float)
    oa = own_crest_set(Za, road, dom["poly"])
    ga = gradient_sigma(Za)[hs]
    ga = ga[np.isfinite(ga)]
    ad = {"plain": "AD model, K₀ and Heimsath's D scaled to 65 m/Myr (nothing fitted)", "model": "AD", "D": D_scaled, "K_over_K0": 1.0, "K_fitted": False,
          "stored_as": "Addendum 25 AD_f35_25 (U 35 m/Myr, D 0.0025, K0 35 / k_s): the same K/D and U/D", "mse_poly": a35["mse_poly"],
          "crest_curvature": oa["C_median"], "crest_ci68": oa["ci68"], "n_crest": oa["n_in_poly"], "n_segments": oa["n_segments"],
          "gradient": float(np.median(ga)), "gradient_p16": float(np.percentile(ga, 16)), "gradient_p84": float(np.percentile(ga, 84)),
          "crest_ratio": (oa["C_median"] / lidq["crest_curvature"]) if oa["C_median"] else None, "gradient_ratio": float(np.median(ga)) / lidq["gradient"]}
    print("AD_scaled:", ad, flush=True)
    dump(json_ready({"lidar_spread": lid, "LS_scaled": ls, "AD_scaled": ad, "percentiles": PCT}), os.path.join(run_dir(), "extras.json"))
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
