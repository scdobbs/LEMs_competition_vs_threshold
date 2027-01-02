#!/usr/bin/env python3
"""Addendum 48: the Coos Bay 4 m grid and 12 m blocks (a48_common's docstring, "The Coos Bay 4 m grid"), the check of the site's
location (directive 1), and the channel networks of every case and ladder threshold with the count of channel cells and the
"same test" flag (directive 3.1). No solve. No mapped head is read.

  --grid       build <run>/grids/CB_dx4.npz, CB_dx4.json, CB_grid12.npz (refuses to rebuild)
  --networks   <run>/networks/<key>.npz, .json and <run>/networks/table_<case>.json for every case (ladder and added thresholds)
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Any

import numpy as np

import a48_common as c
from a48_common import dump, json_ready, load_json, out_path

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
OUTLET_A_MIN_M2 = 1.0e4          # cb1_domain.py
TARGET_M2 = 3.0e6                # cb1_domain.py


def read_full() -> np.ndarray:
    import rasterio
    with rasterio.open(c.CB1_FULL_FILLED) as ds:
        Z = ds.read(1).astype(np.float64)
        nod = ds.nodata
        tr = ds.transform
        assert abs(tr.c - c.CB1_FULL_BOX[0]) < 1e-6 and abs(tr.f - c.CB1_FULL_BOX[3]) < 1e-6 and abs(tr.a) == 1.0 and abs(tr.e) == 1.0, tr
    if nod is not None:
        Z[Z == nod] = np.nan
    Z[Z < -1e4] = np.nan
    return Z


def build_grid(t0: float) -> None:
    from a14_bigroute import priority_flood
    from a21_common import block_mean, coarse_grid, donor_slope, head_statistic_coarse
    from a23_common import label_upstream, receiver_rc
    from scipy.ndimage import label as nd_label

    from lemcvt.hydro.d8 import d8_area, d8_flow_direction
    pz = out_path("grids", "CB_dx4.npz")
    if os.path.exists(pz):
        raise SystemExit("the Coos Bay 4 m grid exists; it is not rebuilt")
    b = c.DX
    x0f, _y0f, _x1f, y1f = c.CB1_FULL_BOX
    Z1 = read_full()
    print(f"step 1 box, 1 m filled TIN surface {Z1.shape}, valid {np.isfinite(Z1).sum():,} [{time.time() - t0:.0f} s]", flush=True)
    # ---- 12 m blocks (Addendum 21's construction)
    g = coarse_grid(Z1, c.B12, 1.0)
    S1 = donor_slope(g["Zf"], g["A"], g["FD"], float(c.B12), 1)
    st = head_statistic_coarse(g["A"], S1["S"], g["FD"], 2.0)
    np.savez_compressed(out_path("grids", "CB_grid12.npz"), Zf=g["Zf"].astype(np.float32), A=g["A"].astype(np.float32), FD=g["FD"], S1=S1["S"].astype(np.float32), M_a2=st["M"], Mdon_a2=st["Mdon"])
    print(f"12 m blocks {g['A'].shape}: filled, routed, area x slope^2 and its upstream maximum [{time.time() - t0:.0f} s]", flush=True)
    # ---- 4 m grid (as a26_grids.py)
    Zb = block_mean(Z1, b)
    valid = np.isfinite(Zb)
    nyb, nxb = Zb.shape
    Zf = priority_flood(np.where(valid, Zb, np.nan), valid, float(b))
    FD = d8_flow_direction(Zf, border="outlets")
    A = d8_area(FD, Zf, float(b))
    A[~valid] = np.nan
    print(f"4 m block means {Zb.shape}: filled, D8, area (largest {np.nanmax(A):.4g} m2) [{time.time() - t0:.0f} s]", flush=True)
    d1 = np.load(os.path.join(c.CB1_DIR, "domain", "domain_tin.npz"))
    r1 = load_json(os.path.join(c.CB1_DIR, "domain", "domain_tin.json"))
    s1 = tuple(d1["Z"].shape)
    fr0, fc0 = int(round(y1f - float(d1["y1"]))), int(round(float(d1["x0"]) - x0f))

    def to_b(name: str) -> np.ndarray:
        """Share of each 4 m cell inside a 1 m mask of the step 1 domain record."""
        m1 = np.zeros((nyb * b, nxb * b), dtype=np.float32)
        m1[fr0: fr0 + s1[0], fc0: fc0 + s1[1]] = np.unpackbits(d1[name])[: s1[0] * s1[1]].reshape(s1)
        return m1.reshape(nyb, b, nxb, b).mean(axis=(1, 3))

    frac_dom, frac_map = to_b("domain_bits"), to_b("poly_bits")
    n_dom1, n_map1 = float(frac_dom.sum() * b * b), float(frac_map.sum() * b * b)
    # ---- the domain: step 1's rule (cb1_domain.py) on the 4 m grid. Exits: mapped-area cells (at least half of the 4 m cell inside
    # the registered map) with area >= 1e4 m2 whose receiver is outside it; every exit's outlet is moved down its own flow path
    # for as long as the next cell's area does not exceed a cap; the cap is the smallest area met on those paths for which the
    # basins total at least 3 km2; outlets that drain to another outlet are dropped.
    from a21_common import receiver_flat
    recv = receiver_flat(FD)
    Af = A.ravel()
    poly_f = (frac_map >= 0.5).ravel()
    has = recv >= 0
    exits = np.flatnonzero(poly_f & np.isfinite(Af) & (Af >= OUTLET_A_MIN_M2) & ~(has & poly_f[np.where(has, recv, 0)]))
    paths = []
    for k in exits.tolist():
        pth = [k]
        while recv[k] >= 0 and np.isfinite(Af[recv[k]]) and Af[k] <= TARGET_M2:
            k = int(recv[k])
            pth.append(k)
            assert len(pth) < 50000, "a flow path does not end"
        paths.append(pth)
    path_area = [Af[np.array(q)] for q in paths]

    def outlets_for(C: float) -> tuple[list[int], float]:
        ends = set()
        for q, pa in zip(paths, path_area, strict=True):
            k = 0
            while k + 1 < len(q) and pa[k + 1] <= C:
                k += 1
            ends.add(q[k])
        fixed = []
        for o in ends:
            k, nested, n = recv[o], False, 0
            while k >= 0 and n < 100000:
                if int(k) in ends:
                    nested = True
                    break
                k = recv[k]
                n += 1
            if not nested:
                fixed.append(o)
        return fixed, float(sum(Af[o] for o in fixed))

    Cs = np.unique(np.concatenate(path_area))
    lo_i, hi_i = 0, Cs.size - 1
    assert outlets_for(float(Cs[hi_i]))[1] >= TARGET_M2, "the flow paths leave the box before 3 km2 is reached"
    while lo_i < hi_i:
        mid = (lo_i + hi_i) // 2
        if outlets_for(float(Cs[mid]))[1] >= TARGET_M2:
            hi_i = mid
        else:
            lo_i = mid + 1
    cap = float(Cs[lo_i])
    seeds_l, total = outlets_for(cap)
    below = outlets_for(float(Cs[lo_i - 1]))[1] if lo_i > 0 else None
    seeds = np.array(sorted(seeds_l, key=lambda o: -Af[o]))
    outs = []
    xy1 = np.array(r1["outlets"]["xy"])
    for o in seeds.tolist():
        r4, c4 = o // nxb, o % nxb
        x, y = x0f + (c4 + 0.5) * b, y1f - (r4 + 0.5) * b
        j = int(np.argmin(np.hypot(xy1[:, 0] - x, xy1[:, 1] - y)))
        a1 = float(d1["A"][int(float(d1["y1"]) - xy1[j, 1]), int(xy1[j, 0] - float(d1["x0"]))])
        outs.append({"row": int(r4), "col": int(c4), "xy": [float(x), float(y)], "area_4m_m2": float(Af[o]), "nearest_1m_outlet_xy": xy1[j].tolist(), "distance_m": float(np.hypot(xy1[j, 0] - x, xy1[j, 1] - y)),
                     "area_1m_m2": a1, "ratio": float(Af[o] / a1)})
        print(f"outlet at {x:.0f}, {y:.0f}: 4 m area {Af[o]:,.0f} m2; nearest step 1 outlet {outs[-1]['distance_m']:.0f} m away with {a1:,.0f} m2 (ratio {Af[o] / a1:.3f})", flush=True)
    print(f"exits {exits.size} (areas {sorted((Af[exits] / 1e3).round().tolist(), reverse=True)} x 1e3 m2); cap {cap:,.0f} m2 (step 1: {r1['extension']['cap_C_m2']:,.0f}); total {total / 1e6:.3f} km2; at the next lower cap {None if below is None else round(below / 1e6, 3)} km2", flush=True)
    lab = label_upstream(FD, seeds)
    dom_f = lab >= 0
    fixed_f = np.zeros_like(dom_f)
    fixed_f.ravel()[seeds] = True
    nr, nc, good = receiver_rc(FD)
    nr_c, nc_c = np.clip(nr, 0, nyb - 1), np.clip(nc, 0, nxb - 1)
    assert not (fixed_f & good & dom_f[nr_c, nc_c]).any(), "an outlet drains into another outlet's basin"
    if dom_f[0, :].any() or dom_f[-1, :].any() or dom_f[:, 0].any() or dom_f[:, -1].any():
        raise RuntimeError("the domain touches the edge of the step 1 box")
    leak = dom_f & good & ~dom_f[nr_c, nc_c] & ~fixed_f
    assert not leak.any(), int(leak.sum())
    area_km2 = float(dom_f.sum() * b * b / 1e6)
    a1_km2 = float(r1["domain"]["area_km2"])
    cover = {"share_of_1m_domain_covered": float((frac_dom * dom_f).sum() * b * b / n_dom1), "share_of_4m_domain_inside_1m_domain": float((frac_dom * dom_f).sum() / dom_f.sum()),
             "share_of_mapped_area_covered": float((frac_map * dom_f).sum() * b * b / n_map1), "share_of_4m_domain_outside_mapped_area": float(1.0 - (frac_map * dom_f).sum() / dom_f.sum())}
    print(f"domain at 4 m: {dom_f.sum():,} cells, {area_km2:.3f} km2 (step 1: {a1_km2:.3f} km2; ratio {area_km2 / a1_km2:.4f}); {cover}", flush=True)
    if abs(area_km2 / a1_km2 - 1.0) > 0.03 or cover["share_of_1m_domain_covered"] < 0.95 or cover["share_of_mapped_area_covered"] < 0.95:
        raise SystemExit("the 4 m domain is not the step 1 domain (area within 3 %, 95 % of the domain and of the mapped area covered); stopped")
    rows, cols = np.nonzero(dom_f)
    br0, br1, bc0, bc1 = int(rows.min()) - 1, int(rows.max()) + 2, int(cols.min()) - 1, int(cols.max()) + 2
    box = (slice(br0, br1), slice(bc0, bc1))
    domain = dom_f[box]
    Z = np.where(dom_f, Zf, np.nan)[box]
    Ab = np.where(dom_f, A, np.nan)[box]
    FDb = np.where(dom_f, FD, 0).astype(np.uint8)[box]
    outlets = fixed_f[box]
    FDb[outlets] = 0
    ny, nx = Z.shape
    lab4, n4 = nd_label(domain, structure=CROSS)
    with_outlet = set(np.unique(lab4[outlets]).tolist())
    unanchored = domain & ~np.isin(lab4, list(with_outlet))
    fixed_model = outlets | unanchored
    in1 = frac_dom[box] >= 0.5
    overlap = cover | {"jaccard": float((domain & in1).sum() / (domain | in1).sum())}
    mapped = (frac_map >= 0.5)[box] & domain
    # lidar fill on this grid, and the channel steepness on it (for the record; the model uses the 1 m value, as at TTV)
    raised = (Zf - Zb)[box][domain]
    ks4: dict[str, Any] = {}
    try:
        from lemcvt.measure.phase6_inputs import ks_at_theta
        labels = label_upstream(FDb, np.flatnonzero(outlets.ravel()))
        for a_c in (1.0e3, 1.0e5):
            q = ks_at_theta(Z, Ab, FDb, float(b), float(b), c.M, a_c, labels, n_boot=0, seed=c.SEED)
            ks4[f"{a_c:g}"] = float(q["ks"])
    except Exception as e:  # noqa: BLE001
        ks4["error"] = repr(e)
    # where the site is (directive 1)
    from osgeo import osr
    osr.UseExceptions()

    def _ct(e_from: int, e_to: int):
        a_, b_ = osr.SpatialReference(), osr.SpatialReference()
        a_.ImportFromEPSG(e_from)
        b_.ImportFromEPSG(e_to)
        a_.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        b_.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        ct = osr.CoordinateTransformation(a_, b_)
        return lambda x_, y_: ct.TransformPoint(float(x_), float(y_))[:2]

    class _TF:
        transform = staticmethod(_ct(3717, 4326))

    tf = _TF()
    rr, cc = np.nonzero(domain)
    xc = x0f + (bc0 + cc.mean() + 0.5) * b
    yc = y1f - (br0 + rr.mean() + 0.5) * b
    lon, lat = tf.transform(xc, yc)
    reg = load_json(os.path.join(c.CB1_DIR, "register", "register.json"))
    xm, ym = 409783.0, 4812889.0                                # centre of the registered Mettman Ridge map (step 1 report, section 4)
    lon_m, lat_m = tf.transform(xm, ym)
    corners = [tf.transform(x0f + (bc0 + cc.min()) * b, y1f - (br0 + rr.max() + 1) * b), tf.transform(x0f + (bc0 + cc.max() + 1) * b, y1f - (br0 + rr.min()) * b)]
    lon_h, lat_h = -124.03, 43.46                               # the planner's reading of Heimsath et al. (2001), Fig. 1
    xh, yh = _ct(4326, 3717)(lon_h, lat_h)
    where = {"domain_centroid_xy": [float(xc), float(yc)], "domain_centroid_lonlat": [float(lon), float(lat)], "map_centre_xy": [xm, ym], "map_centre_lonlat": [float(lon_m), float(lat_m)],
             "domain_lonlat_sw_ne": [[float(v) for v in corners[0]], [float(v) for v in corners[1]]], "planner_reading_lonlat": [lon_h, lat_h], "planner_reading_xy": [float(xh), float(yh)],
             "planner_reading_minus_domain_centroid_km": [float((xh - xc) / 1e3), float((yh - yc) / 1e3)], "register_keys": sorted(reg.keys())[:40]}
    print(f"domain centroid {xc:.0f} E, {yc:.0f} N = {lat:.4f} N, {-lon:.4f} W; map centre {lat_m:.4f} N, {-lon_m:.4f} W; the planner's reading (43.46 N, 124.03 W) is {(xh - xc) / 1e3:+.1f} km east and {(yh - yc) / 1e3:+.1f} km north of the centroid", flush=True)
    rec: dict[str, Any] = {"dx": b, "source": c.CB1_FULL_FILLED, "box": {"full_rows_b": [br0, br1], "full_cols_b": [bc0, bc1], "x0": x0f + bc0 * b, "y1": y1f - br0 * b, "shape": [ny, nx], "epsg": 3717},
                           "outlets": outs, "rule": {"exits": int(exits.size), "exit_areas_m2": sorted(Af[exits].tolist(), reverse=True), "cap_m2": cap, "step1_cap_m2": r1["extension"]["cap_C_m2"],
                                                     "total_m2": total, "total_at_next_lower_cap_m2": below, "target_m2": TARGET_M2, "outlet_area_min_m2": OUTLET_A_MIN_M2},
                           "domain": {"n_cells": int(domain.sum()), "area_km2": area_km2, "step1_area_km2": a1_km2, "elevation_min_max_m": [float(np.nanmin(Z)), float(np.nanmax(Z))]},
                           "overlap_with_1m_domain": overlap, "unanchored": {"n_components_4conn": int(n4), "n_cells": int(unanchored.sum())},
                           "fill": {"share_raised_over_0.1_m": float((raised > 0.1).mean()), "share_raised_over_1_m": float((raised > 1.0).mean()), "largest_m": float(raised.max())},
                           "ks_on_this_grid": ks4, "where": where, "grid12_shape": list(g["A"].shape), "time": c.stamp(), "wall_s": time.time() - t0}
    tmp = pz + ".tmp.npz"
    np.savez_compressed(tmp, Z=Z.astype(np.float32), A=Ab.astype(np.float32), FD=FDb, domain_bits=np.packbits(domain), outlets_bits=np.packbits(outlets), fixed_bits=np.packbits(fixed_model), mapped_bits=np.packbits(mapped))
    os.replace(tmp, pz)
    dump(json_ready(rec), out_path("grids", "CB_dx4.json"))
    print(f"Coos Bay 4 m grid {Z.shape}: {domain.sum():,} domain cells, {outlets.sum()} outlets, {unanchored.sum()} other held cells; overlap with the 1 m domain {overlap}; k_s on this grid {ks4} [{time.time() - t0:.0f} s]", flush=True)


def network_table(S: dict[str, Any], case: str) -> dict[str, Any]:
    """Every threshold of a case: its network record, and the share of cells by which it differs from the next higher one."""
    thr = c.thresholds_of(case)
    nets = {t: c.network(S, case, t) for t in thr}
    rows = []
    for i, t in enumerate(thr):
        r = dict(nets[t]["rec"])
        r["added"] = t not in c.LADDER[case]
        if i + 1 < len(thr):
            a, b = nets[t]["net"], nets[thr[i + 1]]["net"]
            r["differs_from_next_share"] = float((a ^ b).sum() / max(int(a.sum()), int(b.sum()), 1))
            r["same_as_next"] = bool(r["differs_from_next_share"] < c.SAME_NETWORK_SHARE)
        rows.append(r)
    out = {"case": case, "values": c.case_values(case), "rows": rows, "time": c.stamp()}
    dump(json_ready(out), out_path("networks", f"table_{case}.json"))
    return out


def differs(S: dict[str, Any], case: str, t_a: float, t_b: float) -> float:
    a, b = c.network(S, case, t_a)["net"], c.network(S, case, t_b)["net"]
    return float((a ^ b).sum() / max(int(a.sum()), int(b.sum()), 1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--grid", action="store_true")
    p.add_argument("--networks", action="store_true")
    p.add_argument("--cases", nargs="*", default=list(c.CASES))
    a = p.parse_args()
    t0 = time.time()
    led = c.Ledger("prep")
    c.slurm_record(out_path("grids", "x")[:-2])
    if a.grid:
        build_grid(t0)
    if a.networks:
        sites: dict[str, Any] = {}
        for case in a.cases:
            site = c.site_of(case)
            if site not in sites:
                sites[site] = c.load_site(site)
            T = network_table(sites[site], case)
            v = T["values"]
            print(f"\n{case}: k_s {v['ks']:.4f}, K {v['K0']:.5e}, D {v['D']:.6g}, U {v['U']:.3g}, S_c {v['S_c']}, minimum area {v['A_min']:.1f} m2")
            print("  threshold  starts  start area  start slope  channel cells  removed by min area  differs from next")
            for r in T["rows"]:
                print(f"  {r['A_crit']:9,.0f}  {r['n_starts']:6d}  {r['A_start']:10,.0f}  {r['S_start'] if r['S_start'] is None else round(r['S_start'], 3)!s:>11}  {r['n_channel']:13,d}  {r['share_removed']:19.1%}  "
                      + (f"{r['differs_from_next_share']:.1%}{' (same test)' if r['same_as_next'] else ''}" if "differs_from_next_share" in r else ""), flush=True)
    led.tick()
    print(f"done [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
