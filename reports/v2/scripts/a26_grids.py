#!/usr/bin/env python3
"""Addendum 26, Part B item 3.1: the 2, 4 and 8 m grids and their domains.

For one spacing b: the full-site filled 1 m lidar block-meaned to b m (NaN-aware, remainder rows and columns dropped, lattice origin the
full-site origin), pit-filled (the Addendum 14 numba priority flood, lemcvt conventions) and D8-routed over the full site (data-edge
cells as outlets), areas in m2; the window around the M&D polygon (Addendum 23 margin), the polygon rasterised with cell centres on the
b m lattice; outlets = polygon cells with A >= 1e4 m2 whose receiver is outside the polygon; the domain = the union of their upstream
basins; nested exits are domain cells; the box cut with one NaN cell; FD = 0 at the fixed outlets. The 876 m2 network: the Addendum 23
1 m seeds (the largest-area 1 m domain cell of each 12 m head cell's block) mapped to the b m cell holding them, everything downstream.
k_s by chi-z (theta = m = 0.33, A >= 1e3 m2, basins by fixed outlet) as the sensitivity K0. The domain's area and its overlap with the 1 m
domain. Outputs <run>/grids/dx<b>/grid.npz, grid.json. usage: a26_grids.py --dx 2|4|8
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a14_bigroute import priority_flood  # noqa: E402
from a21_common import block_mean, criterion_sets, mask_from_entries  # noqa: E402
from a23_common import (  # noqa: E402
    BLOCK_M,
    WINDOW_MARGIN_M,
    U,
    a21_path,
    channel_heads,
    full_grid_meta,
    label_upstream,
    receiver_rc,
)
from a23_domain import polygon_extent  # noqa: E402
from a26_common import (  # noqa: E402
    C_F,
    FULL_ORIGIN,
    KS_A_C,
    OUTLET_A_MIN_M2,
    SEED,
    TTV_FULL,
    M,
    a23_path,
    dump,
    grid_dir,
    json_ready,
    load_domain,
    load_json,
    md_polygon_on_lattice,
    slurm_record,
)

from lemcvt.hydro.d8 import d8_area, d8_flow_direction  # noqa: E402
from lemcvt.measure.phase6_inputs import ks_at_theta  # noqa: E402


def read_full_filled() -> np.ndarray:
    import rasterio
    with rasterio.open(TTV_FULL["filled"]) as ds:
        Z = ds.read(1).astype(np.float64)
        nod = ds.nodata
    if nod is not None:
        Z[Z == nod] = np.nan
    Z[Z < -1e4] = np.nan
    return Z


def seeds_1m() -> dict[str, Any]:
    """The Addendum 23 construction of the 876 m2 network's seeds in full-grid 1 m coordinates: for each 12 m head cell of the
    full-site statistic, the largest-area 1 m cell of its block inside the 1 m domain."""
    dom = load_domain()
    fr0, fc0 = dom["rec"]["box"]["full_rows"][0], dom["rec"]["box"]["full_cols"][0]
    ny, nx = dom["shape"]
    A = dom["A"]
    g12 = np.load(a21_path("grid12", "grid12_arrays.npz"))
    _ch, hd = criterion_sets(g12["M_a2"], g12["Mdon_a2"], C_F)
    R, Cc = np.nonzero(hd)
    rows_f, cols_f = [], []
    for rb, cb in zip(R.tolist(), Cc.tolist(), strict=True):
        fr, fc = rb * BLOCK_M, cb * BLOCK_M
        r_lo, r_hi, c_lo, c_hi = fr - fr0, fr - fr0 + BLOCK_M, fc - fc0, fc - fc0 + BLOCK_M
        if r_hi <= 0 or c_hi <= 0 or r_lo >= ny or c_lo >= nx:
            continue
        r_lo, r_hi, c_lo, c_hi = max(r_lo, 0), min(r_hi, ny), max(c_lo, 0), min(c_hi, nx)
        sub = A[r_lo:r_hi, c_lo:c_hi]
        if not np.isfinite(sub).any():
            continue
        k = int(np.nanargmax(sub))
        rows_f.append(fr0 + r_lo + k // sub.shape[1])
        cols_f.append(fc0 + c_lo + k % sub.shape[1])
    return {"rows_full": np.array(rows_f, dtype=int), "cols_full": np.array(cols_f, dtype=int), "n_12m_heads_full_site": int(hd.sum()),
            "dom1": {"full_rows": dom["rec"]["box"]["full_rows"], "full_cols": dom["rec"]["box"]["full_cols"], "domain": dom["domain"], "n_cells": int(dom["domain"].sum()),
                     "n_poly": int((dom["domain"] & dom["poly"]).sum()), "net_C_cells": int(dom["net_C"].sum()), "rec": dom["rec"]}}


def build(b: int, t0: float) -> None:
    out_dir = grid_dir(b)
    os.makedirs(out_dir, exist_ok=True)
    full_grid_meta()                                            # asserts the full-site grid is readable
    x0f, y1f = FULL_ORIGIN
    Z1 = read_full_filled()
    print(f"full-site 1 m grid {Z1.shape}, valid {np.isfinite(Z1).sum():,} [{time.time() - t0:.0f} s]", flush=True)
    Zb = block_mean(Z1, b)
    del Z1
    valid = np.isfinite(Zb)
    nyb, nxb = Zb.shape
    print(f"block mean to {b} m: {Zb.shape}, valid {valid.sum():,} [{time.time() - t0:.0f} s]", flush=True)
    Zf = priority_flood(np.where(valid, Zb, np.nan), valid, float(b))
    FD = d8_flow_direction(Zf, border="outlets")
    A = d8_area(FD, Zf, float(b))
    A[~valid] = np.nan
    print(f"fill, D8 and area on the full site at {b} m: A max {np.nanmax(A):.4g} m2 [{time.time() - t0:.0f} s]", flush=True)
    # the window around the polygon
    xmin, xmax, ymin, ymax = polygon_extent()
    c0 = max(int(math.floor((xmin - x0f - WINDOW_MARGIN_M) / b)), 0)
    c1 = min(int(math.ceil((xmax - x0f + WINDOW_MARGIN_M) / b)), nxb)
    r0 = max(int(math.floor((y1f - ymax - WINDOW_MARGIN_M) / b)), 0)
    r1 = min(int(math.ceil((y1f - ymin + WINDOW_MARGIN_M) / b)), nyb)
    Zw, Aw, FDw, vw = Zf[r0:r1, c0:c1], A[r0:r1, c0:c1], FD[r0:r1, c0:c1], valid[r0:r1, c0:c1]
    x0w, y1w = x0f + c0 * b, y1f - r0 * b
    poly_w = md_polygon_on_lattice(Zw.shape, x0w, y1w, float(b))
    nr, nc, good = receiver_rc(FDw)
    nr_c, nc_c = np.clip(nr, 0, Zw.shape[0] - 1), np.clip(nc, 0, Zw.shape[1] - 1)
    recv_in_poly = good & poly_w[nr_c, nc_c]
    exits = poly_w & vw & (Aw >= OUTLET_A_MIN_M2) & ~recv_in_poly
    seeds = np.flatnonzero(exits.ravel())
    lab = label_upstream(FDw, seeds)
    domain_w = lab >= 0
    nested = exits & good & domain_w[nr_c, nc_c]
    fixed = exits & ~nested
    if domain_w[0, :].any() or domain_w[-1, :].any() or domain_w[:, 0].any() or domain_w[:, -1].any():
        raise RuntimeError("the domain touches the window edge")
    leak = domain_w & good & ~domain_w[nr_c, nc_c] & ~fixed
    assert not leak.any(), int(leak.sum())
    rows, cols = np.nonzero(domain_w)
    br0, br1, bc0, bc1 = int(rows.min()) - 1, int(rows.max()) + 2, int(cols.min()) - 1, int(cols.max()) + 2
    box = (slice(br0, br1), slice(bc0, bc1))
    Z = np.where(domain_w, Zw, np.nan)[box]
    Ab = np.where(domain_w, Aw, np.nan)[box]
    FDb = np.where(domain_w, FDw, 0).astype(np.uint8)[box]
    FDb[fixed[box]] = 0
    domain = domain_w[box]
    poly = poly_w[box]
    outlets = fixed[box]
    x0, y1 = x0w + bc0 * b, y1w - br0 * b
    full_r0, full_c0 = r0 + br0, c0 + bc0                    # the box's origin on the full-site b m lattice
    ny, nx = Z.shape
    # cells of a 4-connected component of the domain that holds no outlet (connected to the rest only diagonally, through the D8) have
    # no anchor in the 5-point Laplacian with no-flux divides (a singular block); they are held at their observed elevation in the
    # model's fixed set, which is recorded beside the true outlets
    from scipy.ndimage import label as nd_label
    lab4, n4 = nd_label(domain, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    with_outlet = set(np.unique(lab4[outlets]).tolist())
    unanchored = domain & ~np.isin(lab4, list(with_outlet))
    fixed_model = outlets | unanchored
    n_unanchored_components = int(len({k for k in np.unique(lab4[unanchored]).tolist() if k > 0}))
    print(f"domain at {b} m: {domain.sum():,} cells ({domain.sum() * b * b / 1e6:.3f} km2), {fixed.sum()} fixed outlets ({nested.sum()} nested), {(domain & poly).sum():,} in the polygon; "
          f"box {Z.shape} [{time.time() - t0:.0f} s]", flush=True)
    # the 876 m2 network from the 1 m seeds
    sd = seeds_1m()
    rs, cs = sd["rows_full"] // b - full_r0, sd["cols_full"] // b - full_c0
    on = (rs >= 0) & (rs < ny) & (cs >= 0) & (cs < nx)
    on &= domain[np.clip(rs, 0, ny - 1), np.clip(cs, 0, nx - 1)]
    net_C = mask_from_entries(rs[on], cs[on], Ab, FDb)
    net_1e4 = np.isfinite(Ab) & (Ab >= 1e4)
    # overlap with the 1 m domain: the 1 m domain mask block-aggregated onto this lattice (share of the b x b block inside the 1 m domain)
    d1 = sd["dom1"]
    m1 = np.zeros((nyb * b, nxb * b), dtype=np.float32)
    fr, fc = d1["full_rows"], d1["full_cols"]
    r_end, c_end = min(fr[1], m1.shape[0]), min(fc[1], m1.shape[1])
    m1[fr[0]: r_end, fc[0]: c_end] = d1["domain"][: r_end - fr[0], : c_end - fc[0]]
    frac1 = m1.reshape(nyb, b, nxb, b).mean(axis=(1, 3))[full_r0: full_r0 + ny, full_c0: full_c0 + nx]
    del m1
    in1 = frac1 >= 0.5
    inter = int((domain & in1).sum())
    union = int((domain | in1).sum())
    overlap = {"share_of_this_domain_inside_1m_domain": float(inter / domain.sum()), "share_of_1m_domain_covered": float((frac1 * domain).sum() / (d1["n_cells"] / (b * b))),
               "jaccard": float(inter / union), "n_cells_1m_domain": d1["n_cells"], "area_km2_1m_domain": d1["n_cells"] / 1e6}
    # k_s on this grid (sensitivity K0)
    labels = label_upstream(FDb, np.flatnonzero(outlets.ravel()))
    ks = ks_at_theta(Z, Ab, FDb, float(b), float(b), M, KS_A_C, labels, n_boot=200, seed=SEED)
    ks.pop("_moments", None)
    rec: dict[str, Any] = {"dx": b, "window": {"full_rows_b": [r0, r1], "full_cols_b": [c0, c1], "x0": x0w, "y1": y1w, "margin_m": WINDOW_MARGIN_M},
                           "unanchored": {"n_components_4conn": int(n4), "n_components_without_outlet": n_unanchored_components, "n_cells": int(unanchored.sum()),
                                          "areas_m2": sorted(Ab[unanchored].tolist(), reverse=True)[:20], "n_in_polygon": int((unanchored & poly).sum()), "n_in_net_C": int((unanchored & net_C).sum()),
                                          "treatment": "held at the observed elevation in the model's fixed set (fixed_bits); not outlets"},
                           "box": {"full_rows_b": [full_r0, full_r0 + ny], "full_cols_b": [full_c0, full_c0 + nx], "x0": x0, "y1": y1, "shape": [ny, nx], "epsg": 6339},
                           "full_site": {"shape_b": [nyb, nxb], "n_valid": int(valid.sum()), "A_max_m2": float(np.nanmax(A))},
                           "polygon": {"n_cells": int(poly_w.sum()), "area_m2_raster": float(poly_w.sum() * b * b), "n_valid_cells": int((poly_w & vw).sum())},
                           "outlets": {"A_min_m2": OUTLET_A_MIN_M2, "n_exits": int(exits.sum()), "n_fixed": int(fixed.sum()), "n_nested": int(nested.sum()),
                                       "outlet_areas_m2": sorted(Aw[fixed].tolist(), reverse=True)},
                           "domain": {"n_cells": int(domain.sum()), "area_km2": float(domain.sum() * b * b / 1e6), "n_cells_in_polygon": int((domain & poly).sum()),
                                      "share_of_polygon_covered": float((domain & poly).sum() / max((poly_w & vw).sum(), 1)), "share_outside_polygon": float((domain & ~poly).sum() / domain.sum()),
                                      "largest_area_cell_is_fixed": bool(outlets.ravel()[int(np.nanargmax(np.where(np.isfinite(Ab), Ab, -1)))])},
                           "overlap_with_1m_domain": overlap,
                           "networks": {"net_C": {"threshold": C_F, "n_seeds_1m": int(sd["rows_full"].size), "n_seeds_in_domain": int(on.sum()), "n_channel": int(net_C.sum()),
                                                  "n_heads": int(channel_heads(net_C, FDb).sum()), "n_12m_heads_full_site": sd["n_12m_heads_full_site"], "n_channel_1m": d1["net_C_cells"]},
                                        "net_1e4": {"n_channel": int(net_1e4.sum())}},
                           "measured": {"U": U, "m": M, "ks": ks | {"K0": (U / ks["ks"]) if ks.get("ks") else None}, "K0_1m_reference": d1["rec"]["measured"]["K0"],
                                        "ks_1m": d1["rec"]["measured"]["ks"], "D_relief_1m": d1["rec"]["measured"]["D_relief"]},
                           "bounds_rescaled": d1["rec"]["bounds_rescaled"], "wall_s": time.time() - t0}
    np.savez_compressed(os.path.join(out_dir, "grid.npz"), Z=Z.astype(np.float32), A=Ab.astype(np.float32), FD=FDb, domain_bits=np.packbits(domain), poly_bits=np.packbits(poly),
                        outlets_bits=np.packbits(outlets), fixed_bits=np.packbits(fixed_model), net_C_bits=np.packbits(net_C), net_1e4_bits=np.packbits(net_1e4), seed_rows=rs[on], seed_cols=cs[on])
    dump(json_ready(rec), os.path.join(out_dir, "grid.json"))
    print(f"grid {b} m: {n4} 4-connected components, {n_unanchored_components} without an outlet ({unanchored.sum()} cells held fixed)", flush=True)
    print(f"grid {b} m done: k_s {ks.get('ks')} (K0 {rec['measured']['ks']['K0']}; 1 m {d1['rec']['measured']['ks']:.3f}); net_C {net_C.sum():,} cells from {on.sum()} seeds; "
          f"overlap with the 1 m domain {overlap['share_of_this_domain_inside_1m_domain']:.3f} / {overlap['share_of_1m_domain_covered']:.3f} [{time.time() - t0:.0f} s]", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dx", type=int, required=True, choices=[2, 4, 8])
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(os.path.join(grid_dir(a.dx), "x")))
    _ = (a23_path, load_json)
    build(a.dx, t0)


if __name__ == "__main__":
    main()
