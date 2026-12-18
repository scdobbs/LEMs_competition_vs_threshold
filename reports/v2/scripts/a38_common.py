#!/usr/bin/env python3
"""Addendum 38 (Allegheny Plateau and Gabilan Mesa: the Tennessee Valley field-value test repeated): shared constants and
helpers for the a38_* scripts. Directive `reports/directives/2026-12-17T0900PST_v2_addendum_38_ap_gm_field_value_figures.md`.
No package code and no earlier addendum's file or output is changed; the TTV scripts are reused by import.

Choices fixed here before any result of this addendum was looked at (each is listed in the report's appendix):
  - Tiles. The original paper's Figure 1 caption names "AP Tile 1" and "GM Tile 2". The study area at AP is the AP1 footprint as
    registered on the 1 m 3DEP grid (tile AP1_3dep; the original PAMAP tile is 0.975 m cells with elevations in feet); at GM it
    is the GM2 footprint on the 1 m NCALM grid. The full-site 1 m grids (filled, D8, area) are those of Addendum 15 stage B.
  - Domain (Addendum 23's way, a23_domain.build_domain with the tile's square in place of the M&D polygon): outlets are the
    tile cells with drainage area >= 1e4 m2 whose D8 receiver is outside the tile; the domain is every cell draining to them;
    outlets whose receiver is itself a domain cell are nested (not held); the held cells are the others, at the lidar's
    elevations; every other edge is a no-flux divide. The study area is the tile inside the domain. The window read from the
    full grid starts at the tile plus 1,500 m and is doubled until no domain cell lies on its edge (or it is the full grid).
  - Concavity: lemcvt.measure.concavity.fit_chi (per-basin through-origin chi-elevation fits, total squared residual
    minimised over theta on a 0.01 grid, 200-draw basin bootstrap) on the domain's channel network at A >= 1e4 m2 (the area the
    outlets and the steepness measure use). The same fit at A >= 1e3 m2 is reported beside it, not used.
  - k_s (Addendum 36 measure): study-area cells with A >= 1e4 m2 that are not held and have a receiver; S the drop to the D8
    receiver over the step length on the lidar; k_s = exp(mean(ln S + theta ln A)), cells with S <= 0 dropped and counted.
    m = theta, n = 1, K0 = E / k_s. Beside it, not used: the pooled chi-elevation k_s at the same theta (the estimator behind
    TTV's K0, at A >= 1e3 and 1e4 m2) and the measure at Perron et al.'s theta.
  - D check (not used): the Addendum 23 crest set (hilltop set on the A >= 1e3 m2 network, slope <= 0.4, 5.5 m from the network,
    10 m from a TIGER 2024 road, convex), curvature over an 11 m window, D = E / median, segment bootstrap.
  - Slope against area on the lidar: exactly a35_compute.stage_sa (study area, own filled D8 area, steepest drop to a
    neighbour, 0.1-decade bins of at least 50 cells), at 1 m and smoothed at 2 m, with the Addendum 35 lidar check.
  - The head threshold rule (directive 1.5): on the lidar's 2 m binned medians, x = log10(bin mid area), y = log10(median
    slope), fit the continuous two-segment line y = a + b x + c max(x - x0, 0) by least squares for every break x0 on a 0.01
    grid that leaves at least three bins on each side; the break with the smallest squared residual gives A_t = 10^x0.
    S_t is the lidar's binned median slope interpolated (linearly in log-log) at A_t. C_site = A_t x S_t^2. Beside it, not
    used: S_t read from the fitted line. The same code on TTV's stored 2 m bins (Addendum 35 sa.json) is the validation.
  - Heads: a27_heads.mask_from_surface (area x slope2 on 12 m blocks aligned to the full-site lattice, seeded on the lidar's
    1 m D8) at C_site and at TTV's 876.3 m2; heads counted inside the study area.
  - S_c: a26_erstar.network_result (Addendum 26 section 2.2) on the crest pixels inside the study area, hillslope length and
    relief traced on the lidar's D8 to the lidar's own network under C_site (primary; there are no mapped heads). The 876 m2
    network and the A >= 1e3 and 1e4 m2 networks are sensitivities. 2,000-draw segment bootstrap, 68 % interval.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a35_common  # noqa: E402,F401  (sets the earlier run-id defaults)
from a23_common import RESULTS_ROOT, SCRATCH, dump, json_ready, label_upstream, load_json, read_window, receiver_rc, slurm_record  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
DIRECTIVE = "reports/directives/2026-12-17T0900PST_v2_addendum_38_ap_gm_field_value_figures.md"
FIG_DIR = os.path.join(REPO, "reports", "v2", "figures", "a38")
JOB_DIR = os.path.join(SCRATCH, "lemcvt_jobs", "a38")
A15 = os.path.join(RESULTS_ROOT, "20261118T160326Z_a15_stage_b")
A35_TTV = os.path.join(RESULTS_ROOT, "20261210T183455Z_a35_ttv_slope_area_heads_map")
A23_TTV = os.path.join(RESULTS_ROOT, "20261124T173105Z_a23_ttv_domain_roads_heads_channelization")
TIGER_DIR = os.path.join(os.environ.get("GROUP_HOME", "/home/groups/hilley"), "lemcvt_data", "source", "TIGER2024_roads")

SITES: dict[str, dict[str, Any]] = {
    "AP": {"name": "Allegheny Plateau", "tile": "AP1_3dep", "paper_tile": "AP Tile 1", "lidar": "3DEP 2019-20, 1 m", "epsg": 6346,
           "E": 5.5e-5, "D": 1.0e-2, "K_perron": 1.25e-5, "theta_perron": 0.37, "tiger": "tl_2024_42059_roads"},
    "GM": {"name": "Gabilan Mesa", "tile": "GM2", "paper_tile": "GM Tile 2", "lidar": "NCALM, 1 m", "epsg": 32610,
           "E": 1.47e-4, "D": 1.24e-2, "K_perron": 1.0e-4, "theta_perron": 0.35, "tiger": "tl_2024_06053_roads"},
}
TTV = {"C_field": 876.3, "C_self": 453.0, "E": 6.5e-5}

OUTLET_A_MIN_M2 = 1.0e4
WINDOW_MARGIN_M = 1500.0
WINDOW_MARGIN_MAX_M = 6000.0
KS_A_MIN = 1.0e4
THETA_A_C = 1.0e4
THETA_A_C_SENS = 1.0e3
HILLTOP_A_C = 1.0e3
W_F = 5
ROAD_BUFFER_HILLTOP_M = 10.0
N_BOOT_SEG = 2000
SEED = 20261217
B_STAR = 12
BREAK_STEP = 0.01
BREAK_MIN_BINS = 3


def full_paths(site: str) -> dict[str, str]:
    return {k: os.path.join(A15, f"grid_{site}", f"{site}_1m_{k}.tif") for k in ("filled", "fd", "area_cells", "gapfill_mask")}


def run_dir() -> str:
    rid = os.environ.get("A38_RUN")
    if not rid:
        raise SystemExit("A38_RUN is not set")
    assert rid.endswith("_a38_ap_gm"), rid
    path = os.path.join(RESULTS_ROOT, rid)
    os.makedirs(path, exist_ok=True)
    return path


def out_path(*parts: str) -> str:
    p = os.path.join(run_dir(), *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


# ----------------------------------------------------------------------------- the domain

def full_meta(site: str) -> dict[str, Any]:
    import rasterio
    with rasterio.open(full_paths(site)["filled"]) as ds:
        return {"shape": (ds.height, ds.width), "x0": float(ds.transform[2]), "y1": float(ds.transform[5]), "nodata": ds.nodata, "epsg": ds.crs.to_epsg(), "res": ds.res}


def build_domain(site: str, t0: float, hold_trunk: bool = False) -> dict[str, Any]:
    from a19_common import tile_bounds
    cfg = SITES[site]
    meta = full_meta(site)
    assert meta["res"] == (1.0, 1.0) and meta["epsg"] == cfg["epsg"], meta
    nyf, nxf = meta["shape"]
    x0f, y1f = meta["x0"], meta["y1"]
    b = tile_bounds(cfg["tile"])
    tr0, tc0 = int(round(y1f - b["top"])), int(round(b["left"] - x0f))
    th, tw = int(b["height"]), int(b["width"])
    assert abs((y1f - b["top"]) - tr0) < 1e-6 and abs((b["left"] - x0f) - tc0) < 1e-6, "the tile is not on the full-site lattice"
    paths = full_paths(site)
    margin = WINDOW_MARGIN_M
    while True:
        m = int(margin)
        r0, r1, c0, c1 = max(tr0 - m, 0), min(tr0 + th + m, nyf), max(tc0 - m, 0), min(tc0 + tw + m, nxf)
        Zw = read_window(paths["filled"], r0, r1, c0, c1).astype(np.float64)
        if meta["nodata"] is not None:
            Zw[Zw == meta["nodata"]] = np.nan
        Aw = read_window(paths["area_cells"], r0, r1, c0, c1).astype(np.float64)
        FDw = read_window(paths["fd"], r0, r1, c0, c1).astype(np.uint8)
        valid_w = np.isfinite(Zw) & (Aw > 0)
        Aw[~valid_w] = np.nan
        poly_w = np.zeros(Zw.shape, dtype=bool)
        poly_w[tr0 - r0:tr0 - r0 + th, tc0 - c0:tc0 - c0 + tw] = True
        nr, nc, good = receiver_rc(FDw)
        nr_c, nc_c = np.clip(nr, 0, Zw.shape[0] - 1), np.clip(nc, 0, Zw.shape[1] - 1)
        recv_in_poly = good & poly_w[nr_c, nc_c]
        exits = poly_w & valid_w & (Aw >= OUTLET_A_MIN_M2) & ~recv_in_poly
        lab = label_upstream(FDw, np.flatnonzero(exits.ravel()))
        domain_w = lab >= 0
        touch = bool(domain_w[0, :].any() or domain_w[-1, :].any() or domain_w[:, 0].any() or domain_w[:, -1].any())
        whole = (r0, r1, c0, c1) == (0, nyf, 0, nxf)
        print(f"{site}: window margin {m} m, rows {r0}-{r1} cols {c0}-{c1}, domain {int(domain_w.sum()):,} cells, on the window edge {touch} [{time.time() - t0:.0f} s]", flush=True)
        if not touch or whole:
            break
        if margin >= WINDOW_MARGIN_MAX_M:
            raise RuntimeError(f"{site}: the domain still reaches the window edge at a {margin:.0f} m margin (a trunk stream crosses the tile); report and stop")
        margin *= 2
    nested = exits & good & domain_w[nr_c, nc_c]
    fixed = exits & ~nested
    trunk_rec = None
    if hold_trunk:
        # paste a38-4 item 2: the trunk is the path up the largest-area donors from the largest tile outlet, cells with A >= 1e4 m2;
        # its cells inside the tile (up to where it first leaves the tile going upstream) are held; everything above the first
        # trunk cell outside the tile is left out; the domain is the held trunk plus every cell draining to it or to another outlet.
        from a21_common import max_area_donor
        best = max_area_donor(Aw, FDw)
        nxw = Zw.shape[1]
        k = int(np.flatnonzero(fixed.ravel())[np.argmax(Aw.ravel()[np.flatnonzero(fixed.ravel())])])
        trunk, top_out = [], -1
        while k >= 0 and Aw.ravel()[k] >= OUTLET_A_MIN_M2:
            if not poly_w.ravel()[k]:
                top_out = k
                break
            trunk.append(k)
            k = int(best[k])
        trunk_a = np.array(trunk, dtype=np.int64)
        other = np.flatnonzero((exits & ~nested).ravel())
        other = other[~np.isin(other, trunk_a)]
        seeds = np.concatenate([trunk_a, other] + ([np.array([top_out])] if top_out >= 0 else []))
        labels = np.concatenate([np.zeros(trunk_a.size, dtype=np.int64), np.ones(other.size, dtype=np.int64)] + ([np.array([9])] if top_out >= 0 else []))
        lab = label_upstream(FDw, seeds, labels)
        domain_w = (lab == 0) | (lab == 1)
        fixed = np.zeros_like(fixed)
        fixed.ravel()[trunk_a] = True
        nested_other = np.zeros(other.size, dtype=bool)
        for i, o in enumerate(other.tolist()):       # another outlet whose flow re-enters the domain is nested, not held
            r_, c_ = divmod(o, nxw)
            nested_other[i] = bool(good[r_, c_] and domain_w[nr_c[r_, c_], nc_c[r_, c_]])
        fixed.ravel()[other[~nested_other]] = True
        nested = np.zeros_like(fixed)
        nested.ravel()[other[nested_other]] = True
        touch = bool(domain_w[0, :].any() or domain_w[-1, :].any() or domain_w[:, 0].any() or domain_w[:, -1].any())
        assert not touch or whole, "the held-trunk domain reaches the window edge"
        trunk_rec = {"n_held_trunk_cells": int(trunk_a.size), "trunk_area_at_outlet_m2": float(Aw.ravel()[trunk_a[0]]), "trunk_area_at_top_held_cell_m2": float(Aw.ravel()[trunk_a[-1]]),
                     "area_left_out_above_the_tile_m2": float(Aw.ravel()[top_out]) if top_out >= 0 else 0.0, "trunk_leaves_tile_upstream": bool(top_out >= 0),
                     "n_other_outlets_held": int((~nested_other).sum()), "n_other_outlets_nested": int(nested_other.sum()),
                     "trunk_path_ended_below_A_min_inside_tile": bool(top_out < 0)}
        print(f"{site}: held trunk {trunk_rec} [{time.time() - t0:.0f} s]", flush=True)
    leak = domain_w & good & ~domain_w[nr_c, nc_c] & ~fixed
    assert not leak.any(), int(leak.sum())
    from scipy.ndimage import binary_dilation
    next_missing = domain_w & binary_dilation(~valid_w, structure=np.ones((3, 3), dtype=bool))
    rr_d, cc_d = np.nonzero(domain_w)
    n_grid_edge = int(((rr_d + r0 <= 1) | (rr_d + r0 >= nyf - 2) | (cc_d + c0 <= 1) | (cc_d + c0 >= nxf - 2)).sum())
    gap = read_window(paths["gapfill_mask"], r0, r1, c0, c1) > 0
    rows, cols = np.nonzero(domain_w | poly_w)
    br0, br1, bc0, bc1 = max(int(rows.min()) - 1, 0), min(int(rows.max()) + 2, Zw.shape[0]), max(int(cols.min()) - 1, 0), min(int(cols.max()) + 2, Zw.shape[1])
    box = (slice(br0, br1), slice(bc0, bc1))
    Z = np.where(domain_w, Zw, np.nan)[box]
    A = np.where(domain_w, Aw, np.nan)[box]
    FD = np.where(domain_w, FDw, 0).astype(np.uint8)[box]
    FD[fixed[box]] = 0
    x0, y1 = x0f + c0 + bc0, y1f - r0 - br0
    fr, fc = np.nonzero(fixed)
    order = np.argsort(-Aw[fr, fc])
    outlets_list = [{"row": int(fr[i] - br0), "col": int(fc[i] - bc0), "x": float(x0f + c0 + fc[i] + 0.5), "y": float(y1f - r0 - fr[i] - 0.5), "area_m2": float(Aw[fr[i], fc[i]]),
                     "z_m": float(Zw[fr[i], fc[i]])} for i in order.tolist()]
    n_poly_valid = int((poly_w & valid_w).sum())
    rec: dict[str, Any] = {
        "site": site, "tile": cfg["tile"], "paper_tile": cfg["paper_tile"], "lidar": cfg["lidar"],
        "tile_bounds": {k: b[k] for k in ("left", "bottom", "right", "top")}, "tile_full_rows": [tr0, tr0 + th], "tile_full_cols": [tc0, tc0 + tw],
        "window": {"full_rows": [r0, r1], "full_cols": [c0, c1], "margin_m": margin, "is_whole_grid": whole, "domain_on_window_edge": touch},
        "box": {"full_rows": [r0 + br0, r0 + br1], "full_cols": [c0 + bc0, c0 + bc1], "x0": x0, "y1": y1, "shape": list(Z.shape), "epsg": cfg["epsg"]},
        "tile_box": {"r0": tr0 - r0 - br0, "r1": tr0 - r0 - br0 + th, "c0": tc0 - c0 - bc0, "c1": tc0 - c0 - bc0 + tw},
        "outlets": {"A_min_m2": OUTLET_A_MIN_M2, "n_exits_at_or_above_A_min": int(exits.sum()), "n_fixed": int(fixed.sum()), "n_nested": int(nested.sum()),
                    "n_fixed_without_receiver": int((fixed & ~good).sum()), "list": outlets_list},
        "domain": {"n_cells": int(domain_w.sum()), "area_km2": float(domain_w.sum()) / 1e6, "n_cells_in_tile": int((domain_w & poly_w).sum()), "n_tile_cells_valid": n_poly_valid,
                   "share_of_tile_covered": float((domain_w & poly_w).sum() / n_poly_valid), "share_of_domain_outside_tile": float((domain_w & ~poly_w).sum() / max(domain_w.sum(), 1)),
                   "hillslope_fringe_share_of_tile": float((poly_w & valid_w & ~domain_w).sum() / n_poly_valid),
                   "n_domain_cells_next_to_missing_lidar": int(next_missing.sum()), "n_domain_cells_on_or_next_to_grid_edge": n_grid_edge, "n_gapfilled_cells_in_domain": int((gap & domain_w).sum()),
                   "relief_domain_m": float(np.nanmax(Z) - np.nanmin(Z))},
    }
    rec["held_trunk"] = trunk_rec
    print(f"{site}: domain {rec['domain']['n_cells']:,} cells ({rec['domain']['area_km2']:.3f} km2), {rec['outlets']['n_fixed']} held outlets ({rec['outlets']['n_nested']} nested), covers "
          f"{rec['domain']['share_of_tile_covered']:.3f} of the tile, {rec['domain']['share_of_domain_outside_tile']:.3f} of the domain outside it; box {Z.shape} [{time.time() - t0:.0f} s]", flush=True)
    return {"site": site, "Z": Z, "A": A, "FD": FD, "domain": domain_w[box], "poly": poly_w[box], "outlets": fixed[box], "Z_all": Zw[box], "x0": x0, "y1": y1, "shape": Z.shape, "rec": rec}


def save_domain(D: dict[str, Any], extra: dict[str, np.ndarray] | None = None, sub: str = "") -> None:
    site = os.path.join(sub, D["site"]) if sub else D["site"]
    arrays = {"Z": D["Z"].astype(np.float32), "A": D["A"].astype(np.float32), "FD": D["FD"], "Z_all": D["Z_all"].astype(np.float32), "domain_bits": np.packbits(D["domain"]),
              "poly_bits": np.packbits(D["poly"]), "outlets_bits": np.packbits(D["outlets"])}
    for k, v in (extra or {}).items():
        arrays[f"{k}_bits" if v.dtype == bool else k] = np.packbits(v) if v.dtype == bool else v
    np.savez_compressed(out_path(site, "domain.npz"), **arrays)
    dump(json_ready(D["rec"]), out_path(site, "domain.json"))


def load_domain(site: str, sub: str = "") -> dict[str, Any]:
    """The site's domain as the TTV scripts expect it (a23_common.load_domain's keys), Z and A as float32-stored like TTV's.
    sub = "setup" is the domain of paste a38-4 (the one Part A uses); "" is the Part 0 domain."""
    d = os.path.join(sub, site) if sub else site
    z = dict(np.load(out_path(d, "domain.npz")))
    rec = load_json(out_path(d, "domain.json"))
    shape = tuple(z["Z"].shape)

    def bits(k: str) -> np.ndarray:
        return np.unpackbits(z[k])[: shape[0] * shape[1]].reshape(shape).astype(bool)
    out: dict[str, Any] = {"site": site, "rec": rec, "shape": shape, "Z": z["Z"].astype(float), "A": z["A"].astype(float), "FD": z["FD"].astype(np.uint8), "Z_all": z["Z_all"].astype(float),
                           "domain": bits("domain_bits"), "poly": bits("poly_bits"), "outlets": bits("outlets_bits"), "x0": float(rec["box"]["x0"]), "y1": float(rec["box"]["y1"])}
    for k in z:
        if k.endswith("_bits") and k not in ("domain_bits", "poly_bits", "outlets_bits"):
            out[k[:-5]] = bits(k)
    return out


def tiger_roads(zip_name: str, epsg: int, x0: float, y1: float, nx: int, ny: int) -> dict[str, Any]:
    """TIGER/Line 2024 roads of one county on a 1 m lattice (a23_common.tiger_roads_in_box with the file and EPSG as arguments)."""
    from osgeo import ogr, osr
    ogr.UseExceptions()
    osr.UseExceptions()
    path = f"/vsizip/{os.path.join(TIGER_DIR, zip_name + '.zip')}/{zip_name}.shp"
    src = ogr.Open(path)
    lyr = src.GetLayer(0)
    srs = lyr.GetSpatialRef()
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(epsg)
    dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    ct = osr.CoordinateTransformation(srs, dst)
    inv = osr.CoordinateTransformation(dst, srs)
    pad = 50.0
    x1, y0 = x0 + nx, y1 - ny
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for X, Y in ((x0 - pad, y0 - pad), (x1 + pad, y0 - pad), (x1 + pad, y1 + pad), (x0 - pad, y1 + pad), (x0 - pad, y0 - pad)):
        ring.AddPoint(X, Y)
    box = ogr.Geometry(ogr.wkbPolygon)
    box.AddGeometry(ring)
    box.Transform(inv)
    lyr.SetSpatialFilter(box)
    hit = np.zeros((ny, nx), dtype=bool)
    feats = []
    for f in lyr:
        g = f.GetGeometryRef().Clone()
        g.Transform(ct)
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
    return {"cells": hit, "n_features": len(feats), "mtfcc": {k: sum(1 for q in feats if q["MTFCC"] == k) for k in sorted({q["MTFCC"] for q in feats})}, "source": path}


# ----------------------------------------------------------------------------- the head threshold rule (directive 1.5)

def two_segment_break(area_mid: np.ndarray, median: np.ndarray) -> dict[str, Any]:
    """The continuous two-segment least-squares fit of log10(median slope) on log10(area) and its break (see the module text)."""
    x, y = np.log10(np.asarray(area_mid, dtype=float)), np.log10(np.asarray(median, dtype=float))
    assert x.size >= 2 * BREAK_MIN_BINS + 1 and np.all(np.diff(x) > 0)
    p1 = np.polyfit(x, y, 1)
    ssr1 = float(((np.polyval(p1, x) - y) ** 2).sum())
    lo, hi = x[BREAK_MIN_BINS - 1] + 1e-9, x[-BREAK_MIN_BINS] - 1e-9
    best: dict[str, Any] | None = None
    for x0 in np.arange(np.ceil(lo / BREAK_STEP) * BREAK_STEP, hi, BREAK_STEP):
        G = np.column_stack([np.ones_like(x), x, np.maximum(x - x0, 0.0)])
        coef, *_ = np.linalg.lstsq(G, y, rcond=None)
        ssr = float(((G @ coef - y) ** 2).sum())
        if best is None or ssr < best["ssr"]:
            best = {"x0": float(x0), "coef": coef.tolist(), "ssr": ssr}
    assert best is not None
    a, b, c = best["coef"]
    A_t = 10 ** best["x0"]
    S_med = float(10 ** np.interp(best["x0"], x, y))
    S_fit = float(10 ** (a + b * best["x0"]))
    return {"A_t_m2": float(A_t), "log10_A_t": best["x0"], "S_t_binned_median": S_med, "S_t_fitted_line": S_fit, "C_m2": float(A_t * S_med ** 2), "C_m2_with_fitted_S": float(A_t * S_fit ** 2),
            "slope_below_break": float(b), "slope_above_break": float(b + c), "intercept": float(a), "ssr_two_segments": best["ssr"], "ssr_one_line": ssr1, "n_bins": int(x.size),
            "n_bins_below": int((x < best["x0"]).sum()), "n_bins_above": int((x >= best["x0"]).sum())}


# ----------------------------------------------------------------------------- the rollover rule (paste a38-4 item 1)

ROLL_A_RANGE = (10.0, 1.0e4)
ROLL_N_BOOT = 200
ROLL_PASS_C = (438.0, 1752.0)
ROLL_PASS_A = (1.0e2, 1.0e4)


def rollover(A: np.ndarray, S: np.ndarray, n_boot: int = ROLL_N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """A_r = the mid area of the 0.1-decade bin (at least 50 cells) with the largest median slope among bins whose mid area is
    in ROLL_A_RANGE; S_r that median; C = A_r S_r^2. The 68 % range of A_r: cells resampled with replacement within each bin."""
    from a35_common import BIN_DEC, MIN_CELLS
    from a35_compute import bin_index
    k = bin_index(A)
    order = np.argsort(k, kind="stable")
    ks, Ss = k[order], S[order]
    cut = np.flatnonzero(np.diff(ks)) + 1
    groups = []
    for i0, i1 in zip(np.concatenate([[0], cut]), np.concatenate([cut, [ks.size]]), strict=True):
        mid = 10 ** ((int(ks[i0]) + 0.5) * BIN_DEC)
        if i1 - i0 >= MIN_CELLS and ROLL_A_RANGE[0] <= mid <= ROLL_A_RANGE[1]:
            groups.append((mid, Ss[i0:i1]))
    mids = np.array([g[0] for g in groups])
    med = np.array([np.median(g[1]) for g in groups])
    j = int(np.argmax(med))
    rng = np.random.default_rng(seed)
    a_bs = np.empty(n_boot)
    for b in range(n_boot):
        mb = np.array([np.median(g[1][rng.integers(0, g[1].size, g[1].size)]) for g in groups])
        a_bs[b] = mids[int(np.argmax(mb))]
    lo, hi = float(np.percentile(a_bs, 16)), float(np.percentile(a_bs, 84))
    C = float(mids[j] * med[j] ** 2)
    return {"A_r_m2": float(mids[j]), "S_r": float(med[j]), "C_m2": C, "A_r_ci68": [lo, hi], "A_r_bootstrap_min_max": [float(a_bs.min()), float(a_bs.max())], "n_bins_searched": int(mids.size),
            "peak_at_end_of_search_range": bool(j == 0 or j == mids.size - 1), "n_boot": n_boot,
            "C_within_factor_2_of_876": bool(ROLL_PASS_C[0] <= C <= ROLL_PASS_C[1]), "A_r_range_inside_1e2_1e4": bool(lo >= ROLL_PASS_A[0] and hi <= ROLL_PASS_A[1])}


_ = (slurm_record,)
