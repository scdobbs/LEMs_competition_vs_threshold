#!/usr/bin/env python3
"""Addendum 36, follow-up a36-2, step 2 (richdem environment): D-infinity contributing area (Tarboton 1997) by richdem, not hand
written: rd.FillDepressions(epsilon=True) then rd.FlowAccumulation(method="Dinf"), on each grid's surface at d and on its bilinear
d/2 surface (a36b_prep.py). Areas in m2 (cells x cell area), NaN outside the domain. A tilted-plane check runs first: on a plane
dipping along a grid axis the area of a cell must be (its distance from the top edge in cells) x cell area.
Outputs <run>/dinf/dx<d>_A.npy, dx<d>_Ahalf.npy, dinf.json. usage: a36b_dinf.py [s]
With the argument "s" (paste a36-3) the inputs are the smoothed surfaces dx<d>_Zs.npy, dx<d>_Zshalf.npy of a36c_prep.py and the
outputs dx<d>_As.npy, dx<d>_Ashalf.npy, dinf_s.json.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import richdem as rd

RUN = os.path.join(os.environ.get("LEMCVT_RESULTS", "/home/groups/hilley/lemcvt_results"), os.environ["A36_RUN"], "dinf")
NODATA = -9999.0


def dinf_area(Z: np.ndarray, dx: float) -> np.ndarray:
    v = np.isfinite(Z)
    dem = rd.rdarray(np.where(v, Z, NODATA).astype(np.float64), no_data=NODATA)
    dem.geotransform = (0.0, dx, 0.0, 0.0, 0.0, -dx)
    filled = rd.FillDepressions(dem, epsilon=True, in_place=False)
    acc = np.array(rd.FlowAccumulation(filled, method="Dinf"), dtype=np.float64)
    A = acc * dx * dx
    A[~v] = np.nan
    assert np.nanmin(A) > 0, np.nanmin(A)
    edge = np.zeros(v.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    assert not (edge & v).any(), "valid cells on the array edge: richdem passes no flow from them"
    return A


def main() -> None:
    t0 = time.time()
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    # check: a plane dipping to the south (row index increasing), inside a margin of no-data cells as the domains are; flow goes
    # straight down the columns. (Without the margin richdem's array-edge cells pass no flow and every area is one cell short.)
    yy = np.full((44, 34), np.nan)
    yy[2:-2, 2:-2] = np.arange(40, 0, -1.0)[:, None] * np.ones((1, 30)) * 0.1
    Ap = dinf_area(yy, 2.0)[2:-2, 2:-2]
    want = (np.arange(1, 41)[:, None] * np.ones((1, 30))) * 4.0
    err = float(np.abs(Ap - want).max())
    assert err < 1e-6, err
    # check: a V-shaped valley; the outlet row must collect every cell
    r, c = np.indices((60, 60))
    zv = np.full((64, 64), np.nan)
    zv[2:-2, 2:-2] = np.abs(c - 30) * 0.2 + (60 - r) * 0.05
    Av = dinf_area(zv, 1.0)
    assert abs(np.nanmax(Av[-3]) / 3600.0 - 1) < 1e-5, np.nanmax(Av[-3])
    rec = {"richdem": getattr(rd, "__version__", "unknown"), "method": "rd.FillDepressions(epsilon=True); rd.FlowAccumulation(method='Dinf')", "plane_check_max_error_m2": err, "grids": {}}
    print(f"richdem {rec['richdem']}; plane check error {err:.2e} m2", flush=True)
    for d in (8, 4, 2, 1):
        q = {}
        for key, dx in (("Z" + tag, float(d)), ("Z" + tag + "half", d / 2.0)):
            t1 = time.time()
            Z = np.load(os.path.join(RUN, f"dx{d}_{key}.npy"))
            A = dinf_area(Z, dx)
            np.save(os.path.join(RUN, f"dx{d}_A{key[1:]}.npy"), A)
            q[key] = {"shape": list(Z.shape), "n_valid": int(np.isfinite(Z).sum()), "A_max_m2": float(np.nanmax(A)), "wall_s": time.time() - t1}
            print(f"{d} m {key}: A max {q[key]['A_max_m2']:.4g} m2; {time.time() - t1:.0f} s [{time.time() - t0:.0f} s]", flush=True)
        rec["grids"][d] = q
    with open(os.path.join(RUN, f"dinf{'_' + tag if tag else ''}.json"), "w") as f:
        json.dump(rec, f, indent=1)


if __name__ == "__main__":
    main()
