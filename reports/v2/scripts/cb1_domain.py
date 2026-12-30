#!/usr/bin/env python3
"""Coos Bay step 1, item 3: the domain, cut as at Tennessee Valley (a23_domain.build_domain), then extended to 3 km2.

  - exits: mapped-area cells with drainage area >= 1e4 m2 whose D8 receiver lies outside the mapped area (the TTV rule);
  - extension (fixed here, before any steepness): every exit's outlet is moved down its own flow path for as long as the
    next cell's drainage area does not exceed a cap C; C is the smallest value, among the areas met on those paths, for which
    the union of the basins is at least 3 km2. Outlets that drain to another outlet are nested and dropped;
  - the domain is the union of the cells draining to the fixed outlets; it must not touch the grid edge or a no-data cell
    (complete basins), and every domain cell's receiver is a domain cell unless the cell is a fixed outlet (asserted);
  - ground-point density, in forest (highest return >= 5 m above the ground surface) and in the open;
  - TIGER/Line 2024 roads (Coos County): share of the drainage lines within 5 m of a road line.
Writes domain_<surface>.npz in the layout of the Addendum 23 domain.npz (Z = filled surface, NaN outside the domain; A in
m2; FD with 0 at the fixed outlets; packed masks), and domain_<surface>.json.
usage: cb1_domain.py --grid DIR --register DIR --surface tin|nn --tiger ZIP --out DIR
"""
import argparse
import json
import os
import sys

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cb1_ks import label_upstream  # noqa: E402
from lemcvt.hydro import d8_receiver_arrays  # noqa: E402

OUTLET_A_MIN_M2 = 1.0e4
TARGET_M2 = 3.0e6
FOREST_M = 5.0
NODATA = -9999.0


def tiger_cells(zip_path, x0, y1, nx, ny):
    from osgeo import ogr, osr
    ogr.UseExceptions()
    src = ogr.Open(f"/vsizip/{zip_path}/tl_2024_41011_roads.shp")
    lyr = src.GetLayer(0)
    srs = lyr.GetSpatialRef()
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(3717)
    dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ct = osr.CoordinateTransformation(srs, dst)
    hit = np.zeros((ny, nx), bool)
    feats = []
    for f in lyr:
        g = f.GetGeometryRef().Clone()
        g.Transform(ct)
        e = g.GetEnvelope()
        if e[1] < x0 or e[0] > x0 + nx or e[3] < y1 - ny or e[2] > y1:
            continue
        g.Segmentize(0.5)
        lines = [g] if g.GetGeometryType() in (ogr.wkbLineString, ogr.wkbLineString25D) else [g.GetGeometryRef(i) for i in range(g.GetGeometryCount())]
        n_in = 0
        for ln in lines:
            pts = np.array(ln.GetPoints())
            if pts.size == 0:
                continue
            c = np.floor(pts[:, 0] - x0).astype(int)
            r = np.floor(y1 - pts[:, 1]).astype(int)
            ok = (c >= 0) & (c < nx) & (r >= 0) & (r < ny)
            hit[r[ok], c[ok]] = True
            n_in += int(ok.sum())
        if n_in:
            feats.append({"FULLNAME": f.GetField("FULLNAME"), "MTFCC": f.GetField("MTFCC"), "n_cells": n_in})
    return hit, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--register", required=True)
    ap.add_argument("--surface", default="tin")
    ap.add_argument("--tiger", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    def read(name):
        with rasterio.open(os.path.join(a.grid, name)) as ds:
            return ds.read(1), ds.transform
    Zf, tr = read(f"CB_1m_{a.surface}_filled.tif")
    FD, _ = read(f"CB_1m_{a.surface}_fd.tif")
    Ac, _ = read(f"CB_1m_{a.surface}_area_cells.tif")
    ny, nx = Zf.shape
    x0f, y1f = tr.c, tr.f
    valid = Zf != NODATA
    A = np.where(valid, Ac.astype(np.float64), np.nan)
    R = np.load(os.path.join(a.register, "register.npz"))
    shp = tuple(int(v) for v in R["shape"])
    in_w = np.unpackbits(R["in_map"])[: shp[0] * shp[1]].reshape(shp).astype(bool)
    c0, r0 = int(round(float(R["x0"]) - x0f)), int(round(y1f - float(R["y1"])))
    poly = np.zeros((ny, nx), bool)
    poly[r0:r0 + shp[0], c0:c0 + shp[1]] = in_w
    r_to, c_to, good = d8_receiver_arrays(FD)
    rc, cc = np.clip(r_to, 0, ny - 1), np.clip(c_to, 0, nx - 1)
    exits = poly & valid & (A >= OUTLET_A_MIN_M2) & ~(good & poly[rc, cc])
    er, ec = np.nonzero(exits)
    print(f"grid {ny} x {nx}; mapped area {int(poly.sum())} cells at rows {r0}-{r0 + shp[0]}, cols {c0}-{c0 + shp[1]}; exits {er.size}", flush=True)
    paths = []
    for r, c in zip(er.tolist(), ec.tolist()):
        p = [(r, c)]
        # a path is followed one cell past the target area: no outlet can be needed farther down
        while good[r, c] and valid[r_to[r, c], c_to[r, c]] and A[r, c] <= TARGET_M2:
            r, c = int(r_to[r, c]), int(c_to[r, c])
            p.append((r, c))
            assert len(p) < 50000, "a flow path does not end"
        paths.append(p)
    # diagnostic: does the flow path below every exit reach the grid edge? (a first version of this script found one that did not)
    downstream = []
    for p in paths:
        r, c = p[-1]
        seen = set()
        k = 0
        while good[r, c] and valid[r_to[r, c], c_to[r, c]] and (r, c) not in seen:
            seen.add((r, c))
            r, c = int(r_to[r, c]), int(c_to[r, c])
            k += 1
        loop = (r, c) in seen
        d = {"exit_area_m2": float(A[p[0]]), "steps_followed": k, "ends_in_a_loop": bool(loop), "end_xy": [float(x0f + c + 0.5), float(y1f - r - 0.5)],
             "end_elevation_m": float(Zf[r, c]), "end_fd": int(FD[r, c]), "end_area_km2": float(A[r, c] / 1e6) if np.isfinite(A[r, c]) else None}
        if loop:
            rr, cc2 = int(r_to[r, c]), int(c_to[r, c])
            d["loop_next_xy_elevation_fd"] = [float(x0f + cc2 + 0.5), float(y1f - rr - 0.5), float(Zf[rr, cc2]), int(FD[rr, cc2])]
        downstream.append(d)
        print("downstream:", d, flush=True)
    path_area = [np.array([A[q] for q in p]) for p in paths]

    def outlets_for(C):
        outs = set()
        for p, pa in zip(paths, path_area):
            k = 0
            while k + 1 < len(p) and pa[k + 1] <= C:
                k += 1
            outs.add(p[k])
        fixed = []
        for o in outs:                                   # nested if another outlet lies downstream
            r, c = o
            nested = False
            seen = set()
            while good[r, c] and valid[r_to[r, c], c_to[r, c]] and (r, c) not in seen:
                seen.add((r, c))
                r, c = int(r_to[r, c]), int(c_to[r, c])
                if (r, c) in outs:
                    nested = True
                    break
            if not nested:
                fixed.append(o)
        return fixed, len(outs) - len(fixed), float(sum(A[o] for o in fixed))

    base_fixed, base_nested, base_total = outlets_for(0.0)
    Cs = np.unique(np.concatenate(path_area))
    lo, hi = 0, Cs.size - 1
    assert outlets_for(Cs[hi])[2] >= TARGET_M2, "the flow paths leave the grid before 3 km2 is reached"
    while lo < hi:
        mid = (lo + hi) // 2
        if outlets_for(Cs[mid])[2] >= TARGET_M2:
            hi = mid
        else:
            lo = mid + 1
    C = float(Cs[lo]) if base_total < TARGET_M2 else 0.0
    fixed, n_nested, total = outlets_for(C)
    below = outlets_for(float(Cs[lo - 1]))[2] if lo > 0 else None
    print(f"cap {C:g} m2, {len(fixed)} fixed outlets, {total / 1e6:.3f} km2", flush=True)
    seeds = np.array([r * nx + c for r, c in fixed])
    lab = label_upstream(FD, seeds)
    dom = lab >= 0
    area_mismatch_cells = int(dom.sum() - total)             # cells labelled upstream of the outlets minus the routed area at the outlets
    assert abs(area_mismatch_cells) < 1e-4 * total, (dom.sum(), total)
    assert not (dom[0].any() or dom[-1].any() or dom[:, 0].any() or dom[:, -1].any()), "the domain touches the grid edge"
    assert valid[dom].all()
    fixed_m = np.zeros((ny, nx), bool)
    fixed_m[[o[0] for o in fixed], [o[1] for o in fixed]] = True
    leak = dom & ~fixed_m & ~(good & dom[rc, cc])
    assert not leak.any(), int(leak.sum())
    rows, cols = np.nonzero(dom)
    br0, br1, bc0, bc1 = rows.min() - 1, rows.max() + 2, cols.min() - 1, cols.max() + 2
    box = (slice(br0, br1), slice(bc0, bc1))
    x0, y1 = x0f + bc0, y1f - br0
    Zd = np.where(dom, Zf.astype(np.float64), np.nan)[box]
    Ad = np.where(dom, A, np.nan)[box]
    FDd = np.where(dom, FD, 0).astype(np.uint8)[box]
    FDd[fixed_m[box]] = 0
    domb, polyb, outb = dom[box], poly[box], fixed_m[box]
    # ---- density
    cnt, _ = read("CB_1m_class2_count.tif")
    can, _ = read("CB_1m_canopy_height.tif")
    gd, _ = read("CB_1m_ground_distance.tif")
    cnt, can, gd = cnt[box], can[box], gd[box]
    forest = domb & (can >= FOREST_M)
    opn = domb & ~forest
    def dens(m):
        return {"n_cells": int(m.sum()), "share_of_domain": float(m.sum() / domb.sum()), "ground_points_per_m2": float(cnt[m].sum() / max(m.sum(), 1)),
                "share_of_cells_with_a_ground_point": float((cnt[m] > 0).mean()) if m.any() else None,
                "distance_to_nearest_ground_cell_pct_50_90_99_m": [float(np.percentile(gd[m], q)) for q in (50, 90, 99)] if m.any() else None}
    chan = domb & (Ad >= 1e3)
    density = {"forest_rule": f"highest return >= {FOREST_M:g} m above the ground surface in the cell", "forest": dens(forest), "open": dens(opn), "domain": dens(domb),
               "mapped_area": dens(domb & polyb), "drainage_lines_above_1e3_m2": dens(chan), "n_domain_cells_over_10_m_from_ground": int((gd[domb] > 10).sum())}
    # ---- roads
    hit, feats = tiger_cells(a.tiger, x0, y1, Zd.shape[1], Zd.shape[0])
    rd = distance_transform_edt(~hit) if hit.any() else np.full(Zd.shape, np.inf)
    trunk = domb & (Ad >= 1e5)
    roads = {"source": "TIGER/Line 2024 ROADS, Coos County (tl_2024_41011_roads)", "n_features_on_box": len(feats), "features": feats,
             "n_road_line_cells_in_domain": int((hit & domb).sum()), "n_road_line_cells_in_mapped_area": int((hit & domb & polyb).sum()),
             "share_of_lines_above_1e3_within_5_m": float((rd[chan] <= 5).mean()), "share_of_lines_above_1e5_within_5_m": float((rd[trunk] <= 5).mean()) if trunk.any() else None,
             "share_of_lines_above_1e3_within_15_m": float((rd[chan] <= 15).mean())}
    rec = {"surface": a.surface, "box": {"x0": float(x0), "y1": float(y1), "shape": list(Zd.shape), "epsg": 3717},
           "mapped_area": {"n_cells": int(poly.sum()), "n_valid": int((poly & valid).sum())},
           "exits": {"A_min_m2": OUTLET_A_MIN_M2, "n": int(er.size), "areas_m2": sorted(A[exits].tolist(), reverse=True)},
           "before_extension": {"n_fixed": len(base_fixed), "n_nested": base_nested, "area_km2": base_total / 1e6},
           "extension": {"target_km2": TARGET_M2 / 1e6, "cap_C_m2": C, "area_at_next_lower_cap_km2": (below / 1e6) if below is not None else None},
           "outlets": {"n_fixed": len(fixed), "n_nested": n_nested, "areas_m2": sorted((float(A[o]) for o in fixed), reverse=True),
                       "xy": [[float(x0f + o[1] + 0.5), float(y1f - o[0] - 0.5)] for o in fixed]},
           "domain": {"n_cells": int(dom.sum()), "area_km2": float(dom.sum() / 1e6), "share_of_mapped_area_covered": float((dom & poly).sum() / (poly & valid).sum()),
                      "labelled_cells_minus_routed_area_at_outlets": area_mismatch_cells, "share_of_domain_outside_mapped_area": float((dom & ~poly).sum() / dom.sum()),
                      "elevation_min_max_m": [float(np.nanmin(Zd)), float(np.nanmax(Zd))]},
           "downstream_path_check": downstream, "density": density, "roads": roads}
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, f"domain_{a.surface}.npz"), Z=Zd.astype(np.float32), A=Ad.astype(np.float32), FD=FDd, domain_bits=np.packbits(domb),
                        poly_bits=np.packbits(polyb), outlets_bits=np.packbits(outb), road_cells_bits=np.packbits(hit), forest_bits=np.packbits(forest),
                        x0=float(x0), y1=float(y1))
    json.dump(rec, open(os.path.join(a.out, f"domain_{a.surface}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "roads"}, indent=1))
    print("roads", {k: v for k, v in roads.items() if k != "features"}, [(f["FULLNAME"], f["MTFCC"], f["n_cells"]) for f in feats])
    return 0


if __name__ == "__main__":
    sys.exit(main())
