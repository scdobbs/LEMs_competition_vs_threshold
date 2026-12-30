#!/usr/bin/env python3
"""Coos Bay step 1, item 2: find where the Berkeley map (figure2b.gif) sits on the lidar, by its drawn channels.

The map's blue channel pixels are the template. The coarse lidar surface is filled and D8-routed (a14_bigroute); its
channel cells are those above --area m2. For each rotation and scale of the template, every translation is scored by the
mean distance (capped at CAP_M) from the template's channel pixels to the nearest lidar channel cell (FFT correlation of the
distance grid with the template). The best placements are printed; they are candidates to be checked by eye and then by
control points, not a registration. usage: cb1_locate.py --dem TIF --rgb NPY --out JSON
"""
import argparse
import json
import os
import sys

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.signal import fftconvolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a14_bigroute import d8_area_big, d8_chunked, priority_flood  # noqa: E402

CAP_M = 80.0
BAR_PX = (49.0, 740.0)          # the 0 and 800 m ends of the scale bar (pixel columns), read from the image
BAR_M = 800.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dem", required=True)
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--area", type=float, nargs="+", default=[4000.0, 10000.0])
    a = ap.parse_args()
    with rasterio.open(a.dem) as ds:
        Z = ds.read(1).astype(np.float64)
        tr = ds.transform
    dx = tr.a
    bad = ~np.isfinite(Z)
    _, (ir, ic) = distance_transform_edt(bad, return_indices=True)
    Z = Z[ir, ic]
    valid = np.ones(Z.shape, bool)
    Zf = priority_flood(Z, valid, dx)
    fd = d8_chunked(Zf)
    count, _ = d8_area_big(fd, Zf, valid)
    A = count.astype(np.float64) * dx * dx
    np.save(os.path.splitext(a.out)[0] + "_area.npy", A.astype(np.float32))
    rgb = np.load(a.rgb)
    blue = (rgb[..., 2] == 255) & (rgb[..., 0] == 0) & (rgb[..., 1] == 0)
    py, px = np.nonzero(blue)
    keep = py < 700                                   # the legend's sample line is below the map
    py, px = py[keep].astype(float), px[keep].astype(float)
    m_per_px = BAR_M / (BAR_PX[1] - BAR_PX[0])
    cx, cy = px.mean(), py.mean()
    res = []
    for a_c in a.area:
        dist = np.minimum(distance_transform_edt(A < a_c, sampling=dx), CAP_M)
        for scale in (0.94, 0.97, 1.0, 1.03, 1.06):
            for rot in np.arange(-30, 31, 3.0):
                th = np.radians(rot)                  # counter-clockwise rotation of the map on the ground
                e = (px - cx) * m_per_px * scale
                n = -(py - cy) * m_per_px * scale
                E = e * np.cos(th) - n * np.sin(th)
                N = e * np.sin(th) + n * np.cos(th)
                c = np.round(E / dx).astype(int)
                r = np.round(-N / dx).astype(int)
                c0, r0 = c.min(), r.min()
                T = np.zeros((r.max() - r0 + 1, c.max() - c0 + 1))
                T[r - r0, c - c0] = 1.0
                nT = T.sum()
                S = fftconvolve(dist, T[::-1, ::-1], mode="valid") / nT     # S[i, j]: template's top-left at (i, j)
                loc = (S == -maximum_filter(-S, size=25)) & (S < np.partition(S.ravel(), 50)[50])
                for i, j in zip(*np.nonzero(loc)):
                    # ground position of the template centroid (cx, cy)
                    x = tr.c + (j - c0 + 0.5) * dx
                    y = tr.f - (i - r0 + 0.5) * dx
                    res.append({"A_c": a_c, "scale": scale, "rot_deg": float(rot), "score_m": float(S[i, j]), "x_centroid": float(x), "y_centroid": float(y),
                                "field_median_m": float(np.median(S))})
        print("done", a_c, flush=True)
    res.sort(key=lambda d: d["score_m"])
    json.dump({"m_per_px": m_per_px, "centroid_px": [cx, cy], "n_template_px": int(px.size), "cap_m": CAP_M, "candidates": res[:400]}, open(a.out, "w"), indent=1)
    seen = []
    for d in res:
        if all(np.hypot(d["x_centroid"] - s["x_centroid"], d["y_centroid"] - s["y_centroid"]) > 300 for s in seen):
            seen.append(d)
            print(d, flush=True)
        if len(seen) >= 12:
            break


if __name__ == "__main__":
    main()
