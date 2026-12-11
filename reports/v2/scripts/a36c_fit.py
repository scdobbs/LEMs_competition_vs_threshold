#!/usr/bin/env python3
"""Addendum 36, paste a36-3, step 3 (lemcvt environment): Pelletier's fix (A4) with his lidar smoothing and his exponent, D-infinity
areas (richdem).

  R1  no smoothing, exponent m        = the a36-2 row A4D_c010 (read from its files, not rerun)
  R2  smoothing,    exponent m        cK = K0 (A/w)^m (a36-2's coefficient form)
  R3  no smoothing, exponent p = 2m   cK = K0 c^p (A/w)^p
  R4  smoothing,    exponent p = 2m   the primary row
  R4_c005                              R4 at c = 0.005
with w = c sqrt(A) on valley cells (f < 1.2) and d on hillslope cells (not capped), cD = D d/w on valley cells and D elsewhere. With
p = 2m the valley cells' incision is K0 c^p (A / (c sqrt(A)))^p = K0 A^m exactly (asserted). "Smoothing" means the areas, the f test
(its bilinear d/2 step included) and w come from the smoothed surfaces of a36c_prep.py. The steady solve's D8 receivers and slopes,
the outlets, the domain and the channel steepness measure are the lidar's, exactly as in every other row.

--estimate prints the cost estimate and exits.
Outputs <run>/fit/dx<d>_a4s.json, dx<d>_a4s_surfaces.npz, dx<d>_a4s_labels.npz. usage: a36c_fit.py
"""
from __future__ import annotations

import os
import sys
import time
import warnings
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a36_common import A4_F_VALLEY, KS_A_MIN, SPACINGS, D, M, Operators, dump, field_values, json_ready, load_grid, out_path, overlap, slurm_record, steepness  # noqa: E402
from a36_fit import measures_1m  # noqa: E402

P = 2.0 * M
RUNS = {"R2": {"smooth": True, "exp": "m", "c": 0.01}, "R3": {"smooth": False, "exp": "p", "c": 0.01}, "R4": {"smooth": True, "exp": "p", "c": 0.01},
        "R4_c005": {"smooth": True, "exp": "p", "c": 0.005}}


def valley_test(d: int, tag: str, v: np.ndarray) -> dict[str, np.ndarray]:
    A = np.load(out_path("dinf", f"dx{d}_A{tag}.npy"))
    Ah = np.load(out_path("dinf", f"dx{d}_A{tag}half.npy"))
    assert A.shape == v.shape and (np.isfinite(A) == v).all()
    ny, nx = A.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Amax = np.nanmax(Ah.reshape(ny, 2, nx, 2), axis=(1, 3))
    f = A / Amax
    return {"A": A, "f": f, "valley": v & (f < A4_F_VALLEY)}


def main() -> None:
    if "--estimate" in sys.argv:
        print(f"estimate: {len(RUNS)} runs x 4 grids; at 1 m {len(RUNS)} solves x 105 s = {len(RUNS) * 105 / 60:.0f} min, the coarse grids and the measures 5 min, smoothing and D-infinity areas 3 min: "
              f"about 16 min x 2 CPUs = 0.5 core-hours (stop at 5)", flush=True)
        return
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("fit", "x")))
    fv = field_values()
    K0, ks_ref = fv["K0"], fv["ks"]
    for d in (8, 4, 2, 1):
        assert d in SPACINGS
        G = load_grid(d)
        v, net = G["valid"], G["net_C"]
        inp = G["poly"] & v
        big = inp & (G["A"] >= KS_A_MIN) & ~G["fixed"]
        VT = {False: valley_test(d, "", v), True: valley_test(d, "s", v)}
        rec: dict[str, Any] = {"dx": d, "p": P, "runs": {}, "n_ks_cells": int(big.sum()),
                               "f_quantiles": {("smoothed" if k else "unsmoothed"): [float(q) for q in np.nanpercentile(x["f"][v], [5, 25, 50, 75, 95])] for k, x in VT.items()},
                               "dinf_vs_d8_area_on_ks_cells": {("smoothed" if k else "unsmoothed"): {"median_ratio": float(np.median(x["A"][big] / G["A"][big])), "p05": float(np.percentile(x["A"][big] / G["A"][big], 5))}
                                                               for k, x in VT.items()}}
        ref1: dict[str, Any] = {}
        if d == 1:
            from a25_common import gradient_sigma
            from a34b_measure import hillslope_set
            hs = hillslope_set(G["a23"])
            g0 = gradient_sigma(G["Z"])[hs]
            ref1 = {"hs": hs, "lidar_gradient": float(np.median(g0[np.isfinite(g0)]))}
        ops = Operators(G)
        plain = np.load(out_path("fit", f"dx{d}_plain.npy"))
        surfaces, labels = {}, {}
        for run, q0 in RUNS.items():
            x = VT[q0["smooth"]]
            A, valley, c = x["A"], x["valley"], q0["c"]
            w = np.where(valley, c * np.sqrt(A), float(d))
            if q0["exp"] == "m":
                cK = K0 * (A / w) ** M
            else:
                cK = K0 * c ** P * (A / w) ** P
                assert np.allclose(cK[valley], K0 * A[valley] ** M, rtol=1e-10)      # valley cells: plain stream power at K0 on the D-infinity area
            cK = np.where(v, cK, np.nan)
            cD = np.where(v, np.where(valley, D * d / w, D), np.nan)
            z, sol = ops.solve(cK, cD)
            Z = ops.to_grid(z)
            wide = valley & (w > d)
            q: dict[str, Any] = dict(q0) | {"run": run, "solve": sol, "n_valley": int(valley.sum()), "n_valley_w_gt_d": int(wide.sum()), "share_valley_w_gt_d": float(wide.sum() / max(valley.sum(), 1)),
                                            "w_valley_quantiles_m": [float(t) for t in np.percentile(w[valley], [5, 25, 50, 75, 95, 100])], "label": overlap(valley, net, G),
                                            "steepness": steepness(Z, G, ks_ref), "vs_plain": {"max_abs_m": float(np.nanmax(np.abs(Z - plain)[v]))}}
            # the prediction check's inputs: w on the measured channel cells (lidar D8 area >= 1e4 m2 in the study area)
            q["w_on_ks_cells"] = {"median_all": float(np.median(w[big])), "share_labeled_valley": float(valley[big].mean()),
                                  "median_valley_only": float(np.median(w[big & valley])) if (big & valley).any() else None,
                                  "quantiles_valley_only": [float(t) for t in np.percentile(w[big & valley], [5, 25, 50, 75, 95])] if (big & valley).any() else None}
            if d == 1:
                q.update(measures_1m(Z, G, ref1))
            surfaces[run] = Z.astype(np.float32)
            labels[run] = valley
            rec["runs"][run] = q
            st = q["steepness"]
            print(f"{d} m {run}: k_s ratio {st['ratio']:.4g} ({st['n_nonpositive']} S<=0); labeled {q['label']['share_labeled']:.4f}, of network labeled {q['label']['share_of_network_labeled']:.3f}, "
                  f"of labeled on network {q['label']['share_of_labeled_on_network']:.3f}; w>d {q['n_valley_w_gt_d']}; median w on channel cells {q['w_on_ks_cells']['median_all']:.3g} "
                  f"(valley only {q['w_on_ks_cells']['median_valley_only']})" + (f"; relief {q['relief_m']:.0f} m gradient ratio {q['gradient_ratio']:.3g}" if d == 1 else "") + f" [{time.time() - t0:.0f} s]", flush=True)
            dump(json_ready(rec), out_path("fit", f"dx{d}_a4s.json"))
        np.savez_compressed(out_path("fit", f"dx{d}_a4s_surfaces.npz"), **surfaces)
        np.savez_compressed(out_path("fit", f"dx{d}_a4s_labels.npz"), shape=np.array(v.shape), smoothed=np.packbits(VT[True]["valley"]), unsmoothed=np.packbits(VT[False]["valley"]))
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
