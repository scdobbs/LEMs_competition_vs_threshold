#!/usr/bin/env python3
"""Addendum 34 follow-up (Tennessee Valley, K and D recovery): crest curvature and hillslope gradient of every stored model surface,
each on the surface's OWN crests and hillslopes. Stored surfaces only: no solve, no package change. 2 CPUs.

The rules, fixed here before any result was looked at:

1. Crest curvature: the Addendum 27 part A method exactly (`a25_common.own_crest_set`: the surface's own filled 1 m D8, the
   Addendum 19/23 hilltop rules, 11 m quadratic curvature, the median over crest cells inside the M&D study area, 68 % interval by
   the segment bootstrap). Before any new row is read the script must reproduce: the lidar's 0.013784936 1/m (to 1e-9), the ratio
   1.7263 on the Addendum 26 fit's stored surface (to 0.5 %), and Addendum 34's ratio at D 0.0030, S_c 0.52 (crest.json, to 1e-9).
   It stops if any of the three fails.
2. Hillslope gradient: the measure of the old figure's vertical axis (Addendum 25 figure 1, Addendum 26 figure 3): the gradient of
   the surface smoothed with a Gaussian of sigma = 2 m (`a25_common.gradient_sigma`), median over hillslope cells. The cell set is
   new: interior hillslope cells inside the study area with the valley floor excluded, which is Addendum 34's set (not a channel or
   outlet cell of the lidar's network N0, not 4-adjacent to one, inside the study area, not valley floor by the a29b rule; 1,893,004
   cells, asserted). For the split models that network is the model's own. The AD model has no channel cells of its own (it uses
   the lidar's drainage area in every cell), so the same set is used for it; said in the report. The "68 % interval" of the
   gradient is the 16th to 84th percentile of the cells (the bootstrap interval of a median over 1.9 M cells would be invisibly
   thin); the crest's is the segment bootstrap of the median.
3. Crest match: ratio (model's own crests / lidar) against D over the Addendum 34 ladder at S_c,1%, D 0.0015 to 0.0100; D_crest by
   linear interpolation in log D between the two ladder values that bracket ratio = 1 (every crossing is recorded; the first going
   up in D is D_crest); if none, the closest ladder value is reported.
4. K recovery: K / K0 as stored by each fit, K0 the channel-profile value on the 1 m grid (1.3377e-5). AD at 1, 2, 4, 8 m:
   `optimum_poly` (the fit inside the study area); the value against the K0 of each grid is recorded beside it. Linear split fitted:
   Addendum 23's fit on the lidar's network (key PF_C). Nonlinear K check: the parabola vertex of Addendum 34 (0.93); the stored
   surface nearest to it is K = 0.95 K0.

Surfaces on the 2, 4 and 8 m grids are brought to the 1 m lattice by bilinear interpolation (`a26_measures.resample_to_1m`,
Addendum 26's way) before both measures; the lidar averaged to the same grid and brought back the same way is measured as a control.
Writes <A34B run>/measures.json.
"""
from __future__ import annotations

import math
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a34_common  # noqa: E402,F401  (sets the earlier run-id defaults)
from a23_common import RESULTS_ROOT, ROAD_BUFFER_HILLTOP_M, dump, json_ready, load_domain, load_json, slurm_record  # noqa: E402
from a25_common import a23_path, gradient_sigma, own_crest_set  # noqa: E402
from a25_common import out_path as a25_out  # noqa: E402
from a26_common import load_grid  # noqa: E402
from a26_common import out_path as a26_out  # noqa: E402
from a26_measures import resample_to_1m  # noqa: E402
from a27_common import a26_surface  # noqa: E402
from a28_common import NSC_SC  # noqa: E402
from a29c_steep_channel import floor_mask  # noqa: E402
from a34_common import D_FIELD, D_LADDER, N0_EXPECT, U_CHANNEL, U_RIDGE, d_tag, sc_key  # noqa: E402
from a34_common import out_path as a34_out  # noqa: E402

A27_OWN_CREST_LIDAR = 0.013784936030657852
A27_A1_RATIO = 1.7263231128756518
N_HILL_EXPECT = 1_893_004
LADDER_D = tuple(d for d in D_LADDER if d > 0.0010 + 1e-12)        # D 0.0010 is unresolved and left out
AD_SPACINGS = (1, 2, 4, 8)


def run_dir() -> str:
    rid = os.environ.get("A34B_RUN")
    if not rid:
        raise SystemExit("A34B_RUN is not set")
    p = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(p, exist_ok=True)
    return p


def hillslope_set(dom: dict[str, Any]) -> np.ndarray:
    from scipy.ndimage import binary_dilation
    n0 = dom["net_C"]
    assert int(n0.sum()) == N0_EXPECT, int(n0.sum())
    fixed = dom["domain"] & (n0 | dom["outlets"])
    hill = dom["domain"] & ~fixed
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    interior = hill & ~binary_dilation(fixed, structure=cross)
    hs = interior & dom["poly"] & ~floor_mask(dom, n0)
    assert int(hs.sum()) == N_HILL_EXPECT, int(hs.sum())
    return hs


def crossing(D: np.ndarray, r: np.ndarray) -> dict[str, Any]:
    """Rule 3: where the ratio equals 1, by linear interpolation in log D between bracketing ladder values."""
    out: dict[str, Any] = {"crossings": []}
    for i in range(D.size - 1):
        a, b = r[i] - 1.0, r[i + 1] - 1.0
        if a == 0.0 or a * b < 0:
            t = 0.0 if a == 0.0 else a / (a - b)
            out["crossings"].append({"D": float(math.exp(math.log(D[i]) + t * (math.log(D[i + 1]) - math.log(D[i])))), "between": [float(D[i]), float(D[i + 1])],
                                     "ratios": [float(r[i]), float(r[i + 1])]})
    j = int(np.argmin(np.abs(r - 1.0)))
    out["closest"] = {"D": float(D[j]), "ratio": float(r[j])}
    if out["crossings"]:
        dc = out["crossings"][0]["D"]
        out |= {"D_crest": dc, "D_crest_over_U_m": dc / U_CHANNEL, "D_at_35": dc * U_RIDGE / U_CHANNEL}
    return out


def main() -> None:
    t0 = time.time()
    slurm_record(run_dir())
    print("ESTIMATE a34b_measure: 23 surfaces, each one fill-and-route and two 1 m filters on 5.4 M cells (the four crest surfaces of Addendum 34 took about 4 min together): "
          "about 25 min on 2 CPUs = 0.8 core-h.", flush=True)
    dom = load_domain()
    road = dom["road_dist"] <= ROAD_BUFFER_HILLTOP_M
    hs = hillslope_set(dom)
    sm = load_json(a34_out("parta", "summary.json"))
    kc = load_json(a34_out("parta", "kcheck.json"))
    a34_crest = load_json(a34_out("parta", "crest.json"))
    fx = load_json(a23_path("fits", "fixed.json"))
    K0 = float(fx["K0"])
    missing: list[str] = []

    # ---- the list of surfaces: key -> record with a loader (nothing is loaded yet)
    S: dict[str, dict[str, Any]] = {}
    S["lidar"] = {"plain": "Real landscape (lidar)", "model": "lidar", "load": lambda: dom["Z"]}
    S["NL_a26"] = {"plain": "Nonlinear split model, the Addendum 26 fit (S_c 0.561321)", "model": "nonlinear", "D": D_FIELD, "S_c": NSC_SC, "K_over_K0": 1.0, "K_fitted": False,
                   "path": a26_surface("A1", NSC_SC)}
    for D in LADDER_D:
        q = sm["per_D"][d_tag(D)]
        if "sc_1pct" not in q:
            missing.append(f"nonlinear ladder D {D:g}: no S_c,1% entry")
            continue
        sc = q["sc_1pct"]["S_c"]
        S[f"NL_{d_tag(D)}"] = {"plain": f"Nonlinear split model, D {D:g}, S_c,1% {sc:g}", "model": "nonlinear", "ladder": True, "D": D, "S_c": sc, "K_over_K0": 1.0, "K_fitted": False,
                               "path": a34_out("ladder", f"{d_tag(D)}_sc{sc_key(sc)}.npy")}
    S["NL_Kcheck"] = {"plain": f"Nonlinear split model, K check (D {kc['D']:g}, S_c {kc['S_c']:g}, surface at K 0.95 K₀)", "model": "nonlinear", "D": kc["D"], "S_c": kc["S_c"],
                      "K_over_K0": float(kc["K_over_K0"]), "K_fitted": True, "K_over_K0_surface": 0.95, "path": a34_out("kcheck", "K0.950.npy")}
    pf = fx["models"]["PF_C"]
    S["LS_fit"] = {"plain": "Linear split model, fitted (K and D)", "model": "linear split", "D": pf["D"], "K_over_K0": pf["K_over_K0"], "K_fitted": True,
                   "npz": (a23_path("fits", "fixed_surfaces.npz"), "PF_C")}
    S["LS_field"] = {"plain": "Linear split model, Heimsath's D (K₀, nothing fitted)", "model": "linear split", "D": D_FIELD, "K_over_K0": 1.0, "K_fitted": False,
                     "npz": (a25_out("fits", "split_field_surfaces.npz"), "SP_f65_25")}
    for b in AD_SPACINGS:
        jp = a23_path("fits", "AD.json") if b == 1 else a26_out("fits", f"dx{b}_AD.json")
        zp = a23_path("fits", "AD_surfaces.npz") if b == 1 else a26_out("fits", f"dx{b}_AD_surface.npz")
        if not (os.path.exists(jp) and os.path.exists(zp)):
            missing.append(f"AD model fitted at {b} m")
            continue
        o = load_json(jp)
        S[f"AD_{b}m"] = {"plain": f"AD model, fitted at {b} m", "model": "AD", "dx": b, "D": o["optimum_poly"]["D"], "K_over_K0": o["optimum_poly"]["K"] / K0, "K_fitted": True,
                         "K_over_K0_this_grid": o.get("K_over_K0_this_grid_poly"), "npz": (zp, "AD")}
    S["AD_field"] = {"plain": "AD model, Heimsath's D (K₀, nothing fitted)", "model": "AD", "dx": 1, "D": D_FIELD, "K_over_K0": 1.0, "K_fitted": False,
                     "npz": (a25_out("fits", "AD_field_surfaces.npz"), "AD_f65_25")}
    for b in AD_SPACINGS[1:]:
        S[f"lidar_{b}m"] = {"plain": f"Control: the lidar averaged to {b} m and brought back to 1 m", "model": "control", "dx": b, "control": True}

    def load(k: str) -> np.ndarray | None:
        q = S[k]
        if "load" in q:
            return q["load"]()
        if q.get("control"):
            G = load_grid(q["dx"])
            return resample_to_1m(G["Z"], G, dom)
        if "path" in q:
            if not os.path.exists(q["path"]):
                return None
            return np.load(q["path"]).astype(float)
        p, key = q["npz"]
        if not os.path.exists(p):
            return None
        z = np.load(p)
        if key not in z.files:
            return None
        Z = z[key].astype(float)
        if q.get("dx", 1) != 1:
            Z = resample_to_1m(Z, load_grid(q["dx"]), dom)
        return Z

    def measure(k: str) -> dict[str, Any] | None:
        t1 = time.perf_counter()
        Z = load(k)
        if Z is None:
            missing.append(S[k]["plain"])
            print(f"{k}: NOT FOUND, left out", flush=True)
            return None
        own = own_crest_set(Z, road, dom["poly"])
        g = gradient_sigma(Z)[hs]
        g = g[np.isfinite(g)]
        q = {a: b for a, b in S[k].items() if a not in ("load", "path", "npz")}
        q |= {"crest_curvature": own["C_median"], "crest_ci68": own["ci68"], "n_crest": own["n_in_poly"], "n_segments": own["n_segments"],
              "gradient": float(np.median(g)), "gradient_p16": float(np.percentile(g, 16)), "gradient_p84": float(np.percentile(g, 84)), "n_hill": int(g.size)}
        if q.get("D") and q["model"] != "lidar":
            q["curvature_over_U_over_D"] = own["C_median"] / (U_CHANNEL / q["D"])
        print(f"{k}: measured [{time.perf_counter() - t1:.0f} s]", flush=True)
        return q

    # ---- rule 1: the three reproductions, before any new row
    per: dict[str, Any] = {}
    for k in ("lidar", "NL_a26", f"NL_{d_tag(0.0030)}"):
        q = measure(k)
        assert q is not None, k
        per[k] = q
    lid = per["lidar"]["crest_curvature"]
    r26 = per["NL_a26"]["crest_curvature"] / lid
    r30 = per[f"NL_{d_tag(0.0030)}"]["crest_curvature"] / lid
    r30_a34 = a34_crest["per_surface"]["best"]["ratio_to_lidar"]
    checks = {"lidar": {"value": lid, "expected": A27_OWN_CREST_LIDAR, "ok": bool(abs(lid / A27_OWN_CREST_LIDAR - 1) < 1e-9)},
              "a26_fit_ratio": {"value": r26, "expected": A27_A1_RATIO, "ok": bool(abs(r26 / A27_A1_RATIO - 1) < 0.005)},
              "a34_D0.0030_ratio": {"value": r30, "expected": r30_a34, "ok": bool(abs(r30 / r30_a34 - 1) < 1e-9)}}
    print("CHECKS", checks, flush=True)
    if not all(c["ok"] for c in checks.values()):
        dump(json_ready({"checks": checks}), os.path.join(run_dir(), "checks_failed.json"))
        raise SystemExit("a reproduction failed: stop")

    for k in S:
        if k not in per:
            q = measure(k)
            if q is not None:
                per[k] = q
    gl = per["lidar"]["gradient"]
    for q in per.values():
        q["crest_ratio"] = q["crest_curvature"] / lid
        q["gradient_ratio"] = q["gradient"] / gl

    lad = sorted((q for q in per.values() if q.get("ladder")), key=lambda q: q["D"])
    cm = crossing(np.array([q["D"] for q in lad]), np.array([q["crest_ratio"] for q in lad]))
    rec = {"checks": checks, "order": list(per), "per_surface": per, "crest_match": cm, "missing": missing, "K0": K0, "U": U_CHANNEL, "n_hill": N_HILL_EXPECT,
           "wall_s": time.time() - t0}
    dump(json_ready(rec), os.path.join(run_dir(), "measures.json"))
    print(f"crest match: {cm}", flush=True)
    print(f"missing: {missing}", flush=True)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
