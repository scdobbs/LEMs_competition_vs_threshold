#!/usr/bin/env python3
"""Addendum 36, paste a36-3, step 1 (lemcvt environment): Pelletier's lidar smoothing, for the valley test only.

The full-site filled 1 m lidar is diffused with D t = 10 m2 (Pelletier 2010, p. 96: 1 m2/kyr for 10 kyr): explicit steps of
D dt / dx^2 = 0.25 (40 steps, stable), no flux at the data edge (a missing neighbour takes the cell's own value). It is done on a
window of the full-site grid, the union of the four domain boxes plus at least 256 m on every side (the smoothing length sqrt(2 D t)
is 4.5 m, so the domain cells are the same as from the whole site to rounding); the window's corners are multiples of 8 m on the
full-site lattice, so the 2, 4 and 8 m block means fall on each grid's own cells. Coarse grids: the block mean of the smoothed 1 m
surface (our grid convention; Pelletier subsampled). Each surface is cut to its grid's box and domain; the bilinear d/2 surface is
a36_common.bilinear_half of it. Filling is richdem's, in a36b_dinf.py.
Outputs <run>/dinf/dx<d>_Zs.npy, dx<d>_Zshalf.npy, smooth.json. usage: a36c_prep.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a21_common import block_mean  # noqa: E402
from a23_common import TTV_FULL, read_window  # noqa: E402
from a36_common import SPACINGS, bilinear_half, dump, json_ready, load_grid, out_path  # noqa: E402

DT_TOTAL = 10.0                      # D t, m2
R_STEP = 0.25                        # D dt / dx^2 per explicit step
WIN = (6656, 9056, 9408, 12840)      # full-site rows and columns (1 m), multiples of 8


def diffuse_noflux(Z: np.ndarray, n_steps: int, r: float) -> np.ndarray:
    Z = Z.copy()
    v = np.isfinite(Z)
    for _ in range(n_steps):
        P = np.pad(Z, 1, constant_values=np.nan)
        lap = np.zeros_like(Z)
        for sl in ((slice(0, -2), slice(1, -1)), (slice(2, None), slice(1, -1)), (slice(1, -1), slice(0, -2)), (slice(1, -1), slice(2, None))):
            nb = P[sl]
            lap += np.where(np.isfinite(nb), nb, Z) - Z
        Z = np.where(v, Z + r * lap, np.nan)
    return Z


def main() -> None:
    t0 = time.time()
    r0, r1, c0, c1 = WIN
    Z1 = read_window(TTV_FULL["filled"], r0, r1, c0, c1).astype(float)
    Z1[Z1 < -1e4] = np.nan
    n_steps = int(round(DT_TOTAL / R_STEP))
    Zs = diffuse_noflux(Z1, n_steps, R_STEP)
    rec = {"window_full_rows_cols": list(WIN), "D_t_m2": DT_TOTAL, "steps": n_steps, "r_per_step": R_STEP, "n_valid": int(np.isfinite(Z1).sum()), "mean_before": float(np.nanmean(Z1)),
           "mean_after": float(np.nanmean(Zs)), "grids": {}}
    assert abs(rec["mean_after"] - rec["mean_before"]) < 1e-6, (rec["mean_before"], rec["mean_after"])     # no flux: the mean is kept
    print(f"smoothed {Z1.shape} in {n_steps} steps; mean {rec['mean_before']:.6f} -> {rec['mean_after']:.6f}; [{time.time() - t0:.0f} s]", flush=True)
    for d in SPACINGS:
        G = load_grid(d)
        if d == 1:
            fr, fc = G["rec"]["box"]["full_rows"], G["rec"]["box"]["full_cols"]
        else:
            fr, fc = G["rec"]["box"]["full_rows_b"], G["rec"]["box"]["full_cols_b"]
        assert r0 % d == 0 and c0 % d == 0
        b0r, b0c = fr[0] - r0 // d, fc[0] - c0 // d
        ny, nx = G["Z"].shape
        # the unsmoothed block mean must reproduce the grid's own lidar where no pit was filled (a check of the alignment)
        raw = block_mean(Z1, d)[b0r: b0r + ny, b0c: b0c + nx]
        dz = np.abs(raw - G["Z"])[G["valid"]]
        same = float(np.mean(dz < 1e-3))
        assert same > 0.9, same
        Zd = np.where(G["valid"], block_mean(Zs, d)[b0r: b0r + ny, b0c: b0c + nx], np.nan)
        assert np.isfinite(Zd[G["valid"]]).all()
        np.save(out_path("dinf", f"dx{d}_Zs.npy"), Zd)
        np.save(out_path("dinf", f"dx{d}_Zshalf.npy"), bilinear_half(Zd))
        ch = np.abs(Zd - G["Z"])[G["valid"]]
        rec["grids"][d] = {"share_of_cells_equal_to_grid_before_smoothing": same, "smoothing_change_median_m": float(np.median(ch)), "smoothing_change_p95_m": float(np.percentile(ch, 95)),
                           "smoothing_change_max_m": float(ch.max())}
        print(f"{d} m: alignment check {same:.4f} of cells within 1 mm; smoothing moved the surface by a median {np.median(ch):.3f} m (95th percentile {np.percentile(ch, 95):.3f} m)", flush=True)
    dump(json_ready(rec), out_path("dinf", "smooth.json"))


if __name__ == "__main__":
    main()
