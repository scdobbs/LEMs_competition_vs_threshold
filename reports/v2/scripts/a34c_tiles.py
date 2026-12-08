#!/usr/bin/env python3
"""Addendum 34 scorecard (a34c-5): the stored surfaces of the two scorecards, cut to the bounding box of the M&D study area (plus
PAD m), so that the shaded-relief panels can be drawn from one small file. No solve; nothing is measured here.

Surfaces: the lidar; the AD and linear split models at K0 and Heimsath's D/U (the stored Addendum 25 surfaces at 35 m/Myr); the
nonlinear split model at D 0.005 (the stored run nearest D/U 71 m); the fitted AD model at 1 m and at 8 m (the 8 m surface on its
own grid, with that grid's origin); the fitted linear split model; the nonlinear split model with K fitted (D 0.003).
The study-area polygon mask is the only M&D layer used. Writes <A34C run>/tiles/surfaces_bbox.npz.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a34_common  # noqa: E402,F401  (sets the earlier run-id defaults)
from a23_common import load_domain, load_json, slurm_record  # noqa: E402
from a25_common import a23_path  # noqa: E402
from a25_common import out_path as a25_out  # noqa: E402
from a26_common import load_grid  # noqa: E402
from a26_common import out_path as a26_out  # noqa: E402
from a34_common import d_tag, sc_key  # noqa: E402
from a34_common import out_path as a34_out  # noqa: E402
from a34c_measure import run_dir  # noqa: E402

PAD = 50


def main() -> None:
    t0 = time.time()
    slurm_record(run_dir())
    print("ESTIMATE a34c_tiles: loading eight stored surfaces and cutting them: about 1 min on 2 CPUs.", flush=True)
    dom = load_domain()
    ny, nx = dom["shape"]
    rr, cc = np.nonzero(dom["poly"])
    r0, r1, c0, c1 = max(rr.min() - PAD, 0), min(rr.max() + 1 + PAD, ny), max(cc.min() - PAD, 0), min(cc.max() + 1 + PAD, nx)
    sm = load_json(a34_out("parta", "summary.json"))
    sc5 = sm["per_D"][d_tag(0.0050)]["sc_1pct"]["S_c"]
    full = {"lidar": dom["Z"],
            "AD_scaled": np.load(a25_out("fits", "AD_field_surfaces.npz"))["AD_f35_25"],
            "LS_scaled": np.load(a25_out("fits", "split_field_surfaces.npz"))["SP_f35_25"],
            "NL_D0.0050": np.load(a34_out("ladder", f"{d_tag(0.0050)}_sc{sc_key(sc5)}.npy")),
            "AD_1m": np.load(a23_path("fits", "AD_surfaces.npz"))["AD"],
            "LS_fit": np.load(a23_path("fits", "fixed_surfaces.npz"))["PF_C"],
            "NL_Kcheck": np.load(a34_out("kcheck", "K0.950.npy"))}
    out = {k: np.asarray(v, dtype=np.float32)[r0:r1, c0:c1] for k, v in full.items()}
    out["poly"] = dom["poly"][r0:r1, c0:c1]
    G8 = load_grid(8)
    out["AD_8m_own_grid"] = np.load(a26_out("fits", "dx8_AD_surface.npz"))["AD"].astype(np.float32)
    assert out["AD_8m_own_grid"].shape == tuple(G8["shape"])
    # box = rows and columns of the cut on the 1 m lattice; origin = upper-left corner of the 1 m lattice; origin8 = the same for the 8 m grid
    out["box"] = np.array([r0, r1, c0, c1])
    out["origin"] = np.array([dom["x0"], dom["y1"]])
    out["origin8"] = np.array([G8["x0"], G8["y1"]])
    os.makedirs(os.path.join(run_dir(), "tiles"), exist_ok=True)
    np.savez_compressed(os.path.join(run_dir(), "tiles", "surfaces_bbox.npz"), **out)
    print(f"box rows {r0}:{r1}, columns {c0}:{c1}; origin {dom['x0']}, {dom['y1']}; 8 m origin {G8['x0']}, {G8['y1']}, shape {G8['shape']}; S_c at D 0.005 {sc5}", flush=True)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
