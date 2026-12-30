#!/usr/bin/env python3
"""Coos Bay step 1: hillshade (light from the northwest) with contours of a window of a ground raster, for locating the map.
usage: cb1_view.py TIF OUT.png [x0 y0 x1 y1] [--contour 5] [--grid 1000] [--pt x y]"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt, gaussian_filter


def hillshade(Z, dx, az=315.0, alt=45.0):
    """Light from the northwest (upper left); rows run north to south. Tested on a dome in main()."""
    gy, gx = np.gradient(Z, dx)                 # gy: d/d(row) = -d/d(north)
    dzdx, dzdn = gx, -gy
    azr, altr = np.radians(az), np.radians(alt)
    lx, ly, lz = np.sin(azr) * np.cos(altr), np.cos(azr) * np.cos(altr), np.sin(altr)
    return np.clip((-dzdx * lx - dzdn * ly + lz) / np.sqrt(1 + dzdx**2 + dzdn**2), 0, 1)


def dome_test():
    y, x = np.mgrid[-50:51, -50:51]
    h = hillshade(2500.0 - (x**2 + y**2) * 0.5, 1.0)
    assert h[20, 20] > h[80, 80] + 0.2, "the dome's northwest face must be the lit one"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tif")
    ap.add_argument("out")
    ap.add_argument("box", nargs="*", type=float)
    ap.add_argument("--contour", type=float, default=0)
    ap.add_argument("--grid", type=float, default=1000)
    ap.add_argument("--pt", nargs=2, type=float)
    ap.add_argument("--smooth", type=float, default=0)
    ap.add_argument("--size", type=float, default=14)
    a = ap.parse_args()
    dome_test()
    with rasterio.open(a.tif) as ds:
        b = a.box if a.box else list(ds.bounds)
        w = from_bounds(*b, ds.transform).round_offsets().round_lengths()
        Z = ds.read(1, window=w).astype(float)
        tr = ds.window_transform(w)
        nod = ds.nodata
    if nod is not None and not np.isnan(nod):
        Z[Z == nod] = np.nan
    bad = ~np.isfinite(Z)
    if bad.any():
        _, (ir, ic) = distance_transform_edt(bad, return_indices=True)
        Z = Z[ir, ic]
    if a.smooth > 0:
        Z = gaussian_filter(Z, a.smooth)
    dx = tr.a
    ext = [tr.c, tr.c + Z.shape[1] * dx, tr.f - Z.shape[0] * dx, tr.f]
    fig, ax = plt.subplots(figsize=(a.size, a.size * Z.shape[0] / Z.shape[1]))
    ax.imshow(hillshade(Z, dx), cmap="gray", extent=ext, vmin=0, vmax=1)
    if a.contour > 0:
        lev = np.arange(np.floor(Z.min() / a.contour) * a.contour, Z.max(), a.contour)
        xs = ext[0] + (np.arange(Z.shape[1]) + 0.5) * dx
        ys = ext[3] - (np.arange(Z.shape[0]) + 0.5) * dx
        ax.contour(xs, ys, Z, levels=lev, colors="tab:blue", linewidths=0.3)
    if a.pt:
        ax.plot(*a.pt, "r*", ms=14)
    ax.set_xticks(np.arange(np.ceil(ext[0] / a.grid) * a.grid, ext[1], a.grid))
    ax.set_yticks(np.arange(np.ceil(ext[2] / a.grid) * a.grid, ext[3], a.grid))
    ax.grid(color="yellow", lw=0.4, alpha=0.7)
    ax.tick_params(labelsize=7)
    ax.ticklabel_format(style="plain", useOffset=False)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("wrote", a.out, Z.shape, "z", float(Z.min()), float(Z.max()))


if __name__ == "__main__":
    main()
