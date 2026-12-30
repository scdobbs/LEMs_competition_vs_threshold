#!/usr/bin/env python3
"""Coos Bay step 1, item 3: the 1 m bare-earth grid from the ground points, by the Addendum 14 rule used at Tennessee Valley.

Rule (a14_grid_route.stage_grid, decision 9): 1 m cells on an integer-metre lattice; each cell = the mean of the class-2
(ground) points inside it; empty cells within --max-fill m of a ground cell take the nearest ground cell's value and are
flagged; no TIN. That surface is written as "nn". Differences from TTV, all stated in the report: the lattice stays in the
files' own CRS (EPSG:3717, NAD83(NSRS2007) / UTM 10N; no reprojection); the highest return of any class is kept per cell so
that the canopy height (highest return minus ground) can separate forest from open ground for the density table; and, because
only about a fifth of the 1 m cells hold a ground point here, a second surface "tin" is written: the cell mean where a cell
holds ground points, linear interpolation on the Delaunay triangulation of the ground points elsewhere (cells farther than
--max-fill m from a ground point are interpolated too and counted, so that no hole swallows flow). "tin" is the main surface
(decided 2026-12-30 before any Coos Bay steepness was computed); "nn" is the sensitivity.
Every file's header must state the horizontal CRS and the vertical unit (a14 file_crs / z_scale_for); a file that does not,
or whose horizontal EPSG is not 3717 or whose units are not metres, stops the run.
Then: priority flood, D8, drainage area (a14_bigroute), as at TTV (a14_grid_route.stage_route).

usage: cb1_grid.py --files LIST.txt --box x0 y0 x1 y1 --out DIR
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import rasterio
from rasterio.transform import Affine

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a14_common import write_tif  # noqa: E402
from a14_grid_route import file_crs, z_scale_for  # noqa: E402

NODATA = -9999.0
EPSG = 3717


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True)
    ap.add_argument("--box", nargs=4, type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-fill", type=float, default=10.0)
    a = ap.parse_args()
    import laspy
    x0, y0, x1, y1 = [float(round(v)) for v in a.box]
    nx, ny = int(x1 - x0), int(y1 - y0)
    n = nx * ny
    tr = Affine(1.0, 0, x0, 0, -1.0, y1)
    ssum = np.zeros(n)
    cnt = np.zeros(n, np.uint16)
    zmax = np.full(n, -np.inf, np.float32)
    call = np.zeros(n, np.uint16)
    recs = []
    gx, gy, gz = [], [], []
    t_all = time.time()
    for path in [s.strip() for s in open(a.files) if s.strip()]:
        t0 = time.time()
        with laspy.open(path) as f:
            h = f.header
            crs, horiz, hu, vu = file_crs(h)
            zs, how = z_scale_for(vu, hu)
            rec = {"file": os.path.basename(path), "bytes": os.path.getsize(path), "las_version": str(h.version), "point_format": int(h.point_format.id), "points": int(h.point_count),
                   "crs_name": crs.name if crs is not None else None, "horizontal_unit": hu, "vertical_unit": vu, "horizontal_epsg": horiz.to_epsg() if horiz is not None else None,
                   "z_scale": zs, "z_conversion": how, "header_min": [float(v) for v in h.mins], "header_max": [float(v) for v in h.maxs], "software": h.generating_software}
            if zs != 1.0 or rec["horizontal_epsg"] != EPSG or hu not in ("metre", "meter"):
                print("STOP: header does not state EPSG:3717 with metres:", rec, flush=True)
                return 2
            n2 = nall = 0
            classes = {}
            for pts in f.chunk_iterator(4_000_000):
                x, y, z = np.asarray(pts.x), np.asarray(pts.y), np.asarray(pts.z)
                c = np.asarray(pts.classification)
                col = np.floor(x - x0).astype(np.int64)
                row = np.floor(y1 - y).astype(np.int64)
                ok = (row >= 0) & (row < ny) & (col >= 0) & (col < nx)
                idx = row[ok] * nx + col[ok]
                zz, cc = z[ok], c[ok]
                for k, v in zip(*np.unique(cc, return_counts=True)):
                    classes[int(k)] = classes.get(int(k), 0) + int(v)
                nall += int(ok.sum())
                np.maximum.at(zmax, idx, zz.astype(np.float32))
                call += np.minimum(np.bincount(idx, minlength=n), 60000).astype(np.uint16)
                g = cc == 2
                n2 += int(g.sum())
                gx.append(x[ok][g])
                gy.append(y[ok][g])
                gz.append(zz[g])
                ssum += np.bincount(idx[g], weights=zz[g], minlength=n)
                cnt += np.minimum(np.bincount(idx[g], minlength=n), 60000).astype(np.uint16)
            rec.update({"points_in_box": nall, "class2_in_box": n2, "classes_in_box": classes, "seconds": time.time() - t0})
        recs.append(rec)
        print(rec["file"], nall, n2, classes, f"{rec['seconds']:.0f} s", flush=True)
    has = (cnt > 0).reshape(ny, nx)
    mean = np.full(n, NODATA, np.float32)
    hh = cnt > 0
    mean[hh] = (ssum[hh] / cnt[hh]).astype(np.float32)
    mean = mean.reshape(ny, nx)
    cnt, call, zmax = cnt.reshape(ny, nx), call.reshape(ny, nx), zmax.reshape(ny, nx)
    from scipy.ndimage import distance_transform_edt
    dist, (ir, ic) = distance_transform_edt(~has, return_indices=True)
    fill_ok = ~has & (dist <= a.max_fill)
    gap = ~has & ~fill_ok
    mean[fill_ok] = mean[ir[fill_ok], ic[fill_ok]]
    filled = np.zeros((ny, nx), np.uint8)
    filled[fill_ok] = 1
    filled[gap] = 2
    canopy = np.where(np.isfinite(zmax) & (mean != NODATA), zmax - mean, 0.0).astype(np.float32)
    stats = {"box": [x0, y0, x1, y1], "shape": [ny, nx], "epsg": EPSG, "n_files": len(recs), "max_fill_m": a.max_fill,
             "n_cells": n, "n_cells_with_ground": int(has.sum()), "share_cells_with_ground": float(has.mean()), "n_filled": int(fill_ok.sum()), "n_gap_nodata": int(gap.sum()),
             "ground_density_pts_per_m2": float(cnt.sum() / n), "all_returns_density_pts_per_m2": float(call.astype(np.float64).sum() / n),
             "nn_fill_distance_pct_50_95_99_max_m": [float(v) for v in np.percentile(dist[fill_ok], [50, 95, 99, 100])] if fill_ok.any() else None,
             "seconds": time.time() - t_all}
    crs = rasterio.crs.CRS.from_epsg(EPSG)
    os.makedirs(a.out, exist_ok=True)
    write_tif(os.path.join(a.out, "CB_1m_nn_mean.tif"), mean, tr, crs, nodata=NODATA)
    write_tif(os.path.join(a.out, "CB_1m_class2_count.tif"), cnt, tr, crs)
    write_tif(os.path.join(a.out, "CB_1m_filled_mask.tif"), filled, tr, crs)
    write_tif(os.path.join(a.out, "CB_1m_canopy_height.tif"), canopy, tr, crs)
    print("grid stats", json.dumps(stats, indent=1), flush=True)
    # ---- the TIN surface
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay
    t0 = time.time()
    gx, gy, gz = np.concatenate(gx), np.concatenate(gy), np.concatenate(gz)
    key = np.round(gx * 100).astype(np.int64) * 1_000_000_000 + np.round(gy * 100).astype(np.int64)
    _, first = np.unique(key, return_index=True)                 # duplicate positions (tile overlaps) dropped
    tri = Delaunay(np.c_[gx[first] - x0, gy[first] - y1])
    f = LinearNDInterpolator(tri, gz[first])
    tin = mean.copy()
    rr, cc = np.nonzero(~has)
    for k in range(0, rr.size, 2_000_000):
        sl = slice(k, k + 2_000_000)
        v = f(np.c_[cc[sl] + 0.5, -(rr[sl] + 0.5)])
        tin[rr[sl], cc[sl]] = np.where(np.isfinite(v), v, NODATA).astype(np.float32)
    stats["tin"] = {"n_ground_points": int(gx.size), "n_after_dropping_duplicates": int(first.size), "n_cells_interpolated": int(rr.size),
                    "n_cells_farther_than_max_fill_from_ground": int(gap.sum()), "n_outside_hull_nodata": int((tin == NODATA).sum()), "seconds": time.time() - t0}
    write_tif(os.path.join(a.out, "CB_1m_tin_mean.tif"), tin, tr, crs, nodata=NODATA)
    write_tif(os.path.join(a.out, "CB_1m_ground_distance.tif"), np.minimum(dist, 255).astype(np.uint8), tr, crs)
    print("tin", json.dumps(stats["tin"]), flush=True)
    # ---- routing, as a14_grid_route.stage_route
    from a14_bigroute import d8_area_big, d8_chunked, priority_flood
    from scipy.ndimage import binary_erosion
    stats["route"] = {}
    for name, surf in (("nn", mean), ("tin", tin)):
        valid = surf != NODATA
        Z = np.where(valid, surf.astype(np.float64), np.nan)
        Zf = priority_flood(Z.copy(), valid, 1.0)
        write_tif(os.path.join(a.out, f"CB_1m_{name}_filled.tif"), np.where(valid, Zf, NODATA).astype(np.float32), tr, crs, nodata=NODATA)
        fd = d8_chunked(Zf)
        fd[~valid] = 0
        edge = valid & ~binary_erosion(valid, structure=np.ones((3, 3), bool), border_value=0)
        fd[edge] = 0
        write_tif(os.path.join(a.out, f"CB_1m_{name}_fd.tif"), fd, tr, crs)
        count, _ = d8_area_big(fd, Zf, valid)
        write_tif(os.path.join(a.out, f"CB_1m_{name}_area_cells.tif"), count, tr, crs)
        depth = np.where(valid, Zf - Z, 0.0)
        stats["route"][name] = {"n_valid": int(valid.sum()), "n_edge_outlets": int(edge.sum()), "max_area_km2": float(count.max() / 1e6),
                                "n_cells_raised_by_fill_over_0.1m": int((depth > 0.1).sum()), "n_cells_raised_over_1m": int((depth > 1).sum()), "max_fill_depth_m": float(depth.max())}
        print("route", name, json.dumps(stats["route"][name]), flush=True)
    json.dump({"files": recs, "stats": stats}, open(os.path.join(a.out, "CB_grid.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
