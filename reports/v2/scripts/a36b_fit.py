#!/usr/bin/env python3
"""Addendum 36, follow-up a36-2, step 3 (lemcvt environment): Pelletier's fix (A4) with D-infinity areas (richdem; a36b_dinf.py).

On each grid: f = A_Dinf(d) / (largest A_Dinf(d/2) in each 2 x 2 block); valley where f < 1.2; w = c sqrt(A_Dinf) on valley cells and d
on hillslope cells; cK = K0 (A_Dinf / w)^m; cD = D d/w on valley cells, D elsewhere. Departure from Pelletier (directive a36-2 item 3):
the slope in the incision term of the steady solve is still the drop to the lidar's D8 receiver, as in Part A, because the linear
solve needs one receiver per cell; only the area in the coefficient and the valley test are D-infinity. The channel steepness is
measured exactly as every other row (the same cells, the lidar D8 area and receivers).
Outputs <run>/fit/dx<d>_a4dinf.json, dx<d>_a4dinf_surfaces.npz, dx<d>_a4dinf_labels.npz. usage: a36b_fit.py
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

RUNS = {"A4D_c010": 0.01, "A4D_c005": 0.005}


def main() -> None:
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("fit", "x")))
    fv = field_values()
    K0, ks_ref = fv["K0"], fv["ks"]
    for d in (8, 4, 2, 1):
        assert d in SPACINGS
        G = load_grid(d)
        v, net = G["valid"], G["net_C"]
        inp = G["poly"] & v
        A = np.load(out_path("dinf", f"dx{d}_A.npy"))
        Ah = np.load(out_path("dinf", f"dx{d}_Ahalf.npy"))
        assert A.shape == G["Z"].shape and (np.isfinite(A) == v).all()
        ny, nx = A.shape
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            Amax = np.nanmax(Ah.reshape(ny, 2, nx, 2), axis=(1, 3))
        f = A / Amax
        valley = v & (f < A4_F_VALLEY)
        big = inp & (G["A"] >= KS_A_MIN)
        rec: dict[str, Any] = {"dx": d, "router": "D-infinity (richdem)", "f_quantiles": [float(q) for q in np.nanpercentile(f[v], [5, 25, 50, 75, 95])],
                               "dinf_vs_d8_area_on_ks_cells": {"median_ratio": float(np.median(A[big] / G["A"][big])), "p05": float(np.percentile(A[big] / G["A"][big], 5)),
                                                               "p95": float(np.percentile(A[big] / G["A"][big], 95)), "n": int(big.sum())}, "runs": {}}
        ref1: dict[str, Any] = {}
        if d == 1:
            from a25_common import gradient_sigma
            from a34b_measure import hillslope_set
            hs = hillslope_set(G["a23"])
            g0 = gradient_sigma(G["Z"])[hs]
            ref1 = {"hs": hs, "lidar_gradient": float(np.median(g0[np.isfinite(g0)]))}
        ops = Operators(G)
        surfaces = {}
        for run, c in RUNS.items():
            w = np.where(valley, c * np.sqrt(A), float(d))
            cK = np.where(v, K0 * (A / w) ** M, np.nan)
            cD = np.where(v, np.where(valley, D * d / w, D), np.nan)
            z, sol = ops.solve(cK, cD)
            Z = ops.to_grid(z)
            wide = valley & (w > d)
            q: dict[str, Any] = {"run": run, "c": c, "solve": sol, "n_valley": int(valley.sum()), "n_valley_w_gt_d": int(wide.sum()), "share_valley_w_gt_d": float(wide.sum() / max(valley.sum(), 1)),
                                 "w_valley_quantiles_m": [float(x) for x in np.percentile(w[valley], [5, 25, 50, 75, 95, 100])], "label": overlap(valley, net, G), "steepness": steepness(Z, G, ks_ref)}
            q["label"]["n_valley_w_gt_d_poly"] = int((wide & inp).sum())
            q["label"]["share_valley_w_gt_d_poly"] = float((wide & inp).sum() / max((valley & inp).sum(), 1))
            q["label"]["share_of_ks_cells_labeled"] = float((valley & big).sum() / big.sum())
            plain = np.load(out_path("fit", f"dx{d}_plain.npy"))
            q["vs_plain"] = {"max_abs_m": float(np.nanmax(np.abs(Z - plain)[v]))}
            if d == 1:
                q.update(measures_1m(Z, G, ref1))
            surfaces[run] = Z.astype(np.float32)
            rec["runs"][run] = q
            st = q["steepness"]
            print(f"{d} m {run}: k_s ratio {st['ratio']:.4g} ({st['n_nonpositive']} S<=0); labeled {q['label']['share_labeled']:.4f}, of network labeled {q['label']['share_of_network_labeled']:.3f}, "
                  f"of labeled on network {q['label']['share_of_labeled_on_network']:.3f}; w>d {q['n_valley_w_gt_d']} ({q['share_valley_w_gt_d']:.4f})"
                  + (f"; relief {q['relief_m']:.0f} m gradient ratio {q['gradient_ratio']:.3g}" if d == 1 else "") + f" [{time.time() - t0:.0f} s]", flush=True)
        dump(json_ready(rec), out_path("fit", f"dx{d}_a4dinf.json"))
        np.savez_compressed(out_path("fit", f"dx{d}_a4dinf_surfaces.npz"), **surfaces)
        np.savez_compressed(out_path("fit", f"dx{d}_a4dinf_labels.npz"), shape=np.array(A.shape), valley=np.packbits(valley), f=f.astype(np.float32))
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
