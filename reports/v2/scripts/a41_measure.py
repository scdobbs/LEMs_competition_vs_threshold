#!/usr/bin/env python3
"""Addendum 41 (28 December): Tennessee Valley, why do the split models have too little relief? Channels or hillslopes?
Post-processing of stored 1 m surfaces only; nothing is solved. Directive
`reports/directives/2026-12-28_v2_addendum_41_ttv_relief_channel_profiles.md`; its section 5 readings are constants here.

Surfaces (1 m, the Addendum 23 domain lattice)
  LID   the lidar as the models were solved on (pit-filled; a23 domain.npz Z)
  RAW   the lidar before filling (Addendum 14 TTV_1m_mean.tif, the same lattice, read on the domain box)
  NLo   nonlinear split, own network (a34c du71/NL71_it5.npy, network NL71_masks it5)      primary
  LSo   linear split, own network (du71/LS71_it20.npy, network LS71_masks it20)            primary
  NLc   nonlinear split control on the lidar's network less cells under A_min (Addendum 37 NSmin, S_c 0.50)   secondary
  LSc   linear split control on the lidar's network (Addendum 36)                           secondary
e = model minus LID. Trunk cells: channel in all four split networks and lidar 1 m D8 area >= 1e4 m2.

Choices made in applying the directive (all listed in the report's appendix):
  - Figure D window: a35h_pub_map3d.WINDOW (rows 580 to 979, columns 520 to 919 of the domain lattice).
  - "Reproduced to 1 m": lowest, highest and relief of each surface in the window each within 1.0 m of the directive's table.
  - Outlet basins: every domain cell labeled by the held outlet it drains to along the lidar's D8 (a23_common.label_upstream).
  - Main stem of a basin: from the outlet upstream along the largest-area donor while the cell is a trunk cell.
  - Flow path through the window: through the window's trunk cell of largest area; downstream to its outlet, upstream along
    the largest-area donor to the divide.
  - Filled stretches: 8-connected groups of trunk cells with fill depth (LID minus RAW) over 1 m.
  - chi: chi(c) = chi(receiver) + dL x A^-m, A in m2 (reference area 1 m2), dL 1 or sqrt(2) m; A is the cell's own or its
    receiver's, whichever reproduces the stored channel elevations (tested, reported).
  - A3: the channel set is the study-area cells with lidar area >= 1e3 m2. A chain runs downstream from cell to receiver while
    the cell is the receiver's largest-area donor, the receiver's area is at most twice the cell's, and both are in the same
    area bin. A chain of length L is cut into max(1, round(L / 100 m)) reaches of equal length; chains under 50 m are left out
    (their share of length is reported). k_s of a reach: least-squares slope of RAW elevation against chi (m = 0.33).
    Medians and middle halves are weighted by reach length.
  - A4: fitted to LID on the trunk cells of the study area (so that F0's error is the models' trunk error); RAW as a
    sensitivity. z = z(base) + k_s x (chi(c) - chi(base)), base = the basin's outlet. Held out: leave one basin out.
  - Part B: paths follow the lidar's D8 inside the domain. c2 = the first trunk cell at or below x (trunk cells are in every
    network, so this is the first trunk cell at or below c1).
  - Set 4 (hillslope cells): study-area cells that are a channel in none of the four networks.
  - R-3: read on the median of the per-cell sum trunk + headwater channel = e(c1) against the median of e; the sum of the two
    medians and the squared-error shares are reported beside it.
  - Slope limit: steps end at the first cell where the path length since the step's start reaches 10 m (10 to 11.4 m), or at
    c1; the step's slope is the LID drop over its length.
Outputs <A41 run>/measure.json, tables.md, arrays.npz.
usage: a41_measure.py [--estimate]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A34C_RUN", "20261208T203543Z_a34c_ttv_K_D_scorecard")
os.environ.setdefault("A35_RUN", "20261210T183455Z_a35_ttv_slope_area_heads_map")
from a40_measure import c36, dump, json_ready, rpath, slurm_record  # noqa: E402

WINDOW = (580, 520, 400)
TABLE_02 = {"LID": (84.0, 253.0, 169.0), "LSo": (102.0, 216.0, 114.0), "NLo": (102.0, 196.0, 94.0)}
KS_REF = 4.859
M_REF = 0.33
S_C = 0.50
TRUNK_A = 1.0e4
BINS = [(1.0e3, 1.0e4, "1e3 to 1e4 (not read)"), (1.0e4, 3.0e4, "1e4 to 3e4"), (3.0e4, 1.0e5, "3e4 to 1e5"), (1.0e5, np.inf, "at least 1e5")]
REACH_M = 100.0
REACH_MIN_M = 50.0
STEP_M = 10.0
NAMES = {"LID": "Real landscape (filled lidar)", "NLo": "Nonlinear split, own network", "LSo": "Linear split, own network",
         "NLc": "Nonlinear split control, lidar's network", "LSc": "Linear split control, lidar's network"}
MODELS = ("NLo", "LSo", "NLc", "LSc")
RAW_TIF = os.path.join(os.environ.get("LEMCVT_RESULTS", "/home/groups/hilley/lemcvt_results"), "20261118T002225Z_a14_stage_a", "grid_TTV", "TTV_1m_mean.tif")


def outp(*parts: str) -> str:
    from a23_common import RESULTS_ROOT
    rid = os.environ.get("A41_RUN")
    if not rid:
        raise SystemExit("A41_RUN is not set")
    p = os.path.join(RESULTS_ROOT, rid, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def st(v: Any) -> dict[str, Any]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None, "min": None, "max": None, "mean": None, "rms": None}
    q = np.percentile(v, [25, 50, 75])
    return {"n": int(v.size), "median": float(q[1]), "q25": float(q[0]), "q75": float(q[2]), "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()), "rms": float(np.sqrt((v * v).mean()))}


def wq(v: np.ndarray, w: np.ndarray) -> dict[str, Any]:
    """Weighted quartiles (the value at which the cumulative weight first reaches the share)."""
    ok = np.isfinite(v) & (w > 0)
    v, w = v[ok], w[ok]
    if v.size == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None, "length_m": 0.0}
    o = np.argsort(v)
    v, w = v[o], w[o]
    cw = np.cumsum(w) / w.sum()
    pick = lambda p: float(v[min(int(np.searchsorted(cw, p)), v.size - 1)])  # noqa: E731
    return {"n": int(v.size), "median": pick(0.5), "q25": pick(0.25), "q75": pick(0.75), "length_m": float(w.sum()), "share_negative_by_length": float(w[v < 0].sum() / w.sum())}


def first_at_or_below(mask: np.ndarray, recv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every cell, the first cell of `mask` at or below it along recv (pointer doubling); and whether one is reached."""
    idx = np.arange(recv.size)
    nxt = np.where(mask | (recv < 0), idx, recv)
    while True:
        n2 = nxt[nxt]
        if np.array_equal(n2, nxt):
            break
        nxt = n2
    return nxt, mask[nxt]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    if ap.parse_args().estimate:
        print("ESTIMATE a41: post-processing only at 1 m. Six stored surfaces, four networks, pointer doubling over 3.1 million cells (a few seconds per network), chi on about 65,000 channel cells, "
              "about 60 chi integrations for the fits, about 20,000 hillslope walks, two figures: about 6 min on 2 CPUs = 0.2 core-hours; job limit 30 min (1 core-hour); stop and report at 5 core-hours.", flush=True)
        return
    t0 = time.time()
    slurm_record(os.path.dirname(outp("x")))
    from a21_common import max_area_donor, receiver_flat
    from a23_common import label_upstream, read_window
    from a25_common import crest_sets
    from a28_common import unpack
    from scipy import ndimage
    from scipy.optimize import minimize_scalar
    fv = c36.field_values()
    assert abs(fv["ks"] - KS_REF) < 5e-4 and abs(c36.M - M_REF) < 1e-12, fv
    ks0 = fv["ks"]
    G = c36.load_grid(1)
    dom = G["a23"]
    ny, nx = dom["shape"]
    n = ny * nx
    x0, y1 = dom["x0"], dom["y1"]
    domain, poly = dom["domain"], dom["poly"] & dom["domain"]
    Zl = np.where(domain, dom["Z"], np.nan)
    A = np.where(domain, dom["A"], np.nan)
    FD = dom["FD"]
    am = (ks0 / S_C) ** (1.0 / c36.M)
    du = lambda *p: rpath("A34C_RUN", "du71", *p)  # noqa: E731
    fr, fc = dom["rec"]["box"]["full_rows"], dom["rec"]["box"]["full_cols"]
    import rasterio
    with rasterio.open(RAW_TIF) as ds:
        nod = ds.nodata
    raw = read_window(RAW_TIF, int(fr[0]), int(fr[1]), int(fc[0]), int(fc[1])).astype(float)
    assert raw.shape == (ny, nx), raw.shape
    if nod is not None:
        raw[raw == nod] = np.nan
    raw[~np.isfinite(raw) | (raw < -1000)] = np.nan
    Zr = np.where(domain, raw, np.nan)
    fill = Zl - Zr
    rec: dict[str, Any] = {"fixed": {"U": c36.U, "K0": fv["K0"], "ks": ks0, "m": c36.M, "D": c36.D, "S_c": S_C, "A_min": am, "window": list(WINDOW)}}
    rec["raw"] = {"path": RAW_TIF, "n_domain": int(domain.sum()), "n_raw_missing_in_domain": int((domain & ~np.isfinite(Zr)).sum()), "n_filled_below_raw_by_1mm": int((fill < -1e-3).sum()),
                  "share_domain_filled_over_1cm": float((fill[domain & np.isfinite(Zr)] > 0.01).mean()), "max_fill_domain": float(np.nanmax(fill))}
    print(f"raw lidar: {rec['raw']} [{time.time() - t0:.0f} s]", flush=True)

    # ---- surfaces and networks
    S: dict[str, dict[str, Any]] = {}
    S["NLo"] = {"Z": np.load(du("NL71_it5.npy")).astype(float), "net": unpack(np.load(du("NL71_masks.npz"))["it5"], (ny, nx))}
    S["LSo"] = {"Z": np.load(du("LS71_it20.npy")).astype(float), "net": unpack(np.load(du("LS71_masks.npz"))["it20"], (ny, nx))}
    zn = np.load(rpath("A37_RUN", "solve2", "NSmin_dx1_last.npz"))
    assert abs(float(zn["S_c"]) - S_C) < 1e-9
    S["NLc"] = {"Z": zn["Z"].astype(float), "net": G["net_C"] & G["valid"] & ~(G["A"] < am)}
    S["LSc"] = {"Z": np.load(rpath("A36_RUN", "fit", "dx1_surfaces.npz"))["split"].astype(float), "net": G["net_C"] & G["valid"]}
    for k, s in S.items():
        s["net"] = s["net"] & domain
        s["n_missing"] = int((domain & ~np.isfinite(s["Z"])).sum())
        s["e"] = np.where(domain, s["Z"] - Zl, np.nan)
    recv = receiver_flat(FD).astype(np.int64)
    df = domain.ravel()
    recv[~df] = -1
    recv[(recv >= 0) & ~df[np.clip(recv, 0, None)]] = -1
    rr, cc = np.divmod(np.arange(n), nx)
    rc = np.clip(recv, 0, None)
    dL = np.where(recv >= 0, np.hypot(rr - rc // nx, cc - rc % nx), 0.0)
    Af, Zlf, Zrf = A.ravel(), Zl.ravel(), Zr.ravel()
    outl = np.flatnonzero((dom["outlets"] & domain).ravel())
    labels = label_upstream(FD, outl).ravel()
    labels[~df] = -1
    nb = outl.size
    trunk = (S["NLo"]["net"] & S["LSo"]["net"] & S["NLc"]["net"] & S["LSc"]["net"] & (A >= TRUNK_A)).ravel()
    tr = np.flatnonzero(trunk)
    polyf = poly.ravel()
    wr, wc, wn = WINDOW
    win = np.zeros((ny, nx), dtype=bool)
    win[wr:wr + wn, wc:wc + wn] = True
    winf = (win & domain).ravel()
    E = {k: S[k]["e"].ravel() for k in MODELS}
    Zm = {k: S[k]["Z"].ravel() for k in MODELS}
    rec["networks"] = {k: {"n_cells": int(S[k]["net"].sum()), "n_cells_A_ge_1e4": int((S[k]["net"].ravel() & (Af >= TRUNK_A)).sum()), "n_missing_in_domain": S[k]["n_missing"]} for k in MODELS}
    rec["trunk"] = {"n": int(tr.size), "n_in_study_area": int((trunk & polyf).sum()), "n_in_window": int((trunk & winf).sum()), "n_lidar_cells_A_ge_1e4_domain": int((Af >= TRUNK_A).sum()),
                    "n_outlets": int(nb), "outlets_in_trunk": int(trunk[outl].sum()), "outlet_area_m2": Af[outl].tolist(), "outlet_easting": (x0 + outl % nx + 0.5).tolist(), "outlet_northing": (y1 - outl // nx - 0.5).tolist(),
                    "per_basin": [int((trunk & (labels == b)).sum()) for b in range(nb)], "per_basin_in_study_area": [int((trunk & polyf & (labels == b)).sum()) for b in range(nb)]}
    nt_poly = max(rec["trunk"]["n_in_study_area"], 1)
    rec["trunk"]["largest_basin_share_in_study_area"] = max(rec["trunk"]["per_basin_in_study_area"]) / nt_poly
    notclosed = int((trunk & (recv >= 0) & ~trunk[rc]).sum())
    rec["trunk"]["n_cells_whose_receiver_is_not_trunk"] = notclosed
    print(f"trunk: {rec['trunk']} [{time.time() - t0:.0f} s]", flush=True)

    # ---- check 1: e at the held outlets
    rec["check1"] = {k: {"max_abs_e_at_outlets": float(np.nanmax(np.abs(E[k][outl]))), "e_at_outlets": E[k][outl].tolist()} for k in MODELS}
    rec["check1"]["ok"] = bool(all(v["max_abs_e_at_outlets"] < 1e-3 for v in rec["check1"].values()))
    # ---- check 2: the Figure D table
    c2: dict[str, Any] = {}
    ok2 = True
    for k, Zs in (("LID", Zl), ("LSo", S["LSo"]["Z"]), ("NLo", S["NLo"]["Z"])):
        w = Zs[wr:wr + wn, wc:wc + wn]
        lo, hi = float(np.nanmin(w)), float(np.nanmax(w))
        t = TABLE_02[k]
        good = bool(abs(lo - t[0]) <= 1.0 and abs(hi - t[1]) <= 1.0 and abs((hi - lo) - t[2]) <= 1.0)
        ok2 &= good
        i = int(np.nanargmin(w))
        j = int(np.nanargmax(w))
        c2[k] = {"lowest": lo, "highest": hi, "relief": hi - lo, "table": list(t), "ok": good, "n_missing": int((~np.isfinite(w)).sum()),
                 "lowest_cell": [wr + i // wn, wc + i % wn], "highest_cell": [wr + j // wn, wc + j % wn]}
    lo_cell = c2["LID"]["lowest_cell"][0] * nx + c2["LID"]["lowest_cell"][1]
    hi_cell = c2["LID"]["highest_cell"][0] * nx + c2["LID"]["highest_cell"][1]
    c2["at_lidar_lowest_cell"] = {"is_trunk": bool(trunk[lo_cell]), "area_m2": float(Af[lo_cell]), "raw_lidar": float(Zrf[lo_cell]), "e": {k: float(E[k][lo_cell]) for k in MODELS}}
    c2["at_lidar_highest_cell"] = {"e": {k: float(E[k][hi_cell]) for k in MODELS}}
    c2["window_in_domain_share"] = float(domain[wr:wr + wn, wc:wc + wn].mean())
    c2["window_in_study_area_share"] = float(poly[wr:wr + wn, wc:wc + wn].mean())
    c2["ok"] = bool(ok2)
    rec["check2"] = c2
    print(f"check 1 {rec['check1']['ok']}; check 2 {c2} [{time.time() - t0:.0f} s]", flush=True)
    if not ok2:
        dump(json_ready(rec), outp("measure.json"))
        raise SystemExit("STOP: the Figure D table is not reproduced to 1 m (directive section 1, check 2)")

    # ---- check 3: the filling on the trunk cells
    ft = fill[trunk.reshape(ny, nx)]
    lab, nl = ndimage.label((trunk.reshape(ny, nx)) & (fill > 1.0), structure=np.ones((3, 3), bool))
    runs = []
    for i in range(1, nl + 1):
        cells = np.flatnonzero((lab == i).ravel())
        low = cells[np.argmax(Af[cells])]                       # the downstream end
        r_ = int(recv[low])
        runs.append({"n_cells": int(cells.size), "max_fill_m": float(fill.ravel()[cells].max()), "area_m2": [float(Af[cells].min()), float(Af[cells].max())], "basin": int(labels[low]),
                     "easting": float(x0 + low % nx + 0.5), "northing": float(y1 - low // nx - 0.5), "in_study_area": bool(polyf[low]), "in_window": bool(winf[cells].any()),
                     "filled_elevation_m": float(Zlf[low]), "raw_drop_over_next_10_cells_m": None if r_ < 0 else float(Zrf[low] - Zrf[_walk(recv, low, 10)])})
    runs.sort(key=lambda q: -q["max_fill_m"])
    rec["check3"] = {"fill_on_trunk": st(ft), "n_trunk_raw_missing": int((~np.isfinite(ft)).sum()), "n_trunk_over_1m": int((ft > 1.0).sum()), "n_trunk_over_10cm": int((ft > 0.1).sum()), "n_runs_over_1m": len(runs), "runs": runs}
    print(f"check 3: fill on trunk median {rec['check3']['fill_on_trunk']['median']}, max {rec['check3']['fill_on_trunk']['max']}, over 1 m {rec['check3']['n_trunk_over_1m']} cells in {len(runs)} stretches [{time.time() - t0:.0f} s]", flush=True)

    # ---- A1: do the split models share their channel elevations?
    zt = np.stack([Zm[k][tr] for k in MODELS])
    spread = zt.max(0) - zt.min(0)
    pair = {f"{a}-{b}": {"max_abs": float(np.abs(Zm[a][tr] - Zm[b][tr]).max()), "median_abs": float(np.median(np.abs(Zm[a][tr] - Zm[b][tr])))} for i, a in enumerate(MODELS) for b in MODELS[i + 1:]}
    iw = int(np.argmax(spread))
    rec["A1"] = {"largest": float(spread.max()), "median": float(np.median(spread)), "n_over_0p5": int((spread > 0.5).sum()), "n_over_0p01": int((spread > 0.01).sum()), "pairs": pair,
                 "largest_at": {"easting": float(x0 + tr[iw] % nx + 0.5), "northing": float(y1 - tr[iw] // nx - 0.5), "area_m2": float(Af[tr[iw]]), "z": {k: float(Zm[k][tr[iw]]) for k in MODELS}}}
    print(f"A1: {rec['A1']} [{time.time() - t0:.0f} s]", flush=True)

    # ---- A2: e on the trunk cells
    best = max_area_donor(A, FD)

    def stem_from(start: int, only_trunk: bool) -> np.ndarray:
        path = [start]
        c = start
        while True:
            b_ = int(best[c])
            if b_ < 0 or not df[b_] or (only_trunk and not trunk[b_]):
                break
            path.append(b_)
            c = b_
        return np.array(path, dtype=np.int64)

    def downstream(start: int) -> np.ndarray:
        path = [start]
        c = start
        while recv[c] >= 0:
            c = int(recv[c])
            path.append(c)
        return np.array(path, dtype=np.int64)

    def along(path: np.ndarray) -> np.ndarray:
        d = np.zeros(path.size)
        d[1:] = np.cumsum(np.hypot(np.diff(path // nx), np.diff(path % nx)))
        return d

    A2: dict[str, Any] = {"study_area": {}, "domain": {}, "window": {}, "basins": {}, "stems": {}}
    arr: dict[str, np.ndarray] = {}
    for k in MODELS:
        A2["study_area"][k] = st(E[k][trunk & polyf])
        A2["domain"][k] = st(E[k][trunk])
        A2["window"][k] = st(E[k][trunk & winf])
        A2["basins"][k] = [st(E[k][trunk & polyf & (labels == b)]) for b in range(nb)]
    for b in range(nb):
        p = stem_from(int(outl[b]), True) if trunk[outl[b]] else np.array([int(outl[b])])
        d = along(p)
        arr[f"stem{b}_cell"], arr[f"stem{b}_d"], arr[f"stem{b}_A"], arr[f"stem{b}_zl"], arr[f"stem{b}_zr"] = p, d, Af[p], Zlf[p], Zrf[p]
        q: dict[str, Any] = {"length_m": float(d[-1]), "n": int(p.size), "area_top_m2": float(Af[p[-1]]), "share_in_study_area": float(polyf[p].mean())}
        for k in MODELS:
            arr[f"stem{b}_z_{k}"] = Zm[k][p]
            ev = E[k][p]
            q[k] = {"e_at_quarters": [float(ev[min(int(np.searchsorted(d, f_ * d[-1])), p.size - 1)]) for f_ in (0.0, 0.25, 0.5, 0.75, 1.0)], "e_max": float(ev.max()), "e_min": float(ev.min()), "d_at_e_max": float(d[int(np.argmax(ev))]),
                    "slope_m_per_km": float(np.polyfit(d, ev, 1)[0] * 1000.0) if p.size > 2 else None}
        A2["stems"][str(b)] = q
    wt = np.flatnonzero(trunk & winf)
    w0 = int(wt[np.argmax(Af[wt])])
    dn, up = downstream(w0), stem_from(w0, False)
    p = np.concatenate([dn[::-1], up[1:]])
    d = along(p)
    arr["wp_cell"], arr["wp_d"], arr["wp_A"], arr["wp_zl"], arr["wp_zr"], arr["wp_trunk"], arr["wp_win"] = p, d, Af[p], Zlf[p], Zrf[p], trunk[p], winf[p]
    for k in MODELS:
        arr[f"wp_z_{k}"] = Zm[k][p]
        arr[f"wp_net_{k}"] = S[k]["net"].ravel()[p]
    dwin = d[winf[p]]
    tp = trunk[p]
    q = {"length_m": float(d[-1]), "outlet_basin": int(labels[w0]), "window_from_m": float(dwin.min()), "window_to_m": float(dwin.max()), "trunk_to_m": float(d[tp].max()), "start_cell_area_m2": float(Af[w0]),
         "passes_lidar_lowest_cell": bool(lo_cell in set(p.tolist())), "reaches_outlet": bool(p[0] in set(outl.tolist()))}
    for k in MODELS:
        ev = E[k][p]
        q[k] = {"e_trunk_in_window": st(ev[tp & winf[p]]), "e_trunk_below_window": st(ev[tp & (d < dwin.min())]), "e_trunk_above_window": st(ev[tp & (d > dwin.max())]), "e_max_trunk": float(ev[tp].max()), "d_at_e_max_trunk": float(d[tp][int(np.argmax(ev[tp]))]),
                "head_at_m": float(d[S[k]["net"].ravel()[p]].max()), "e_at_head": float(ev[np.flatnonzero(S[k]["net"].ravel()[p]).max()]), "e_at_divide": float(ev[-1])}
    A2["window_path"] = q
    rec["A2"] = A2
    print(f"A2: study area {({k: (round(v['median'], 2), round(v['q25'], 2), round(v['q75'], 2)) for k, v in A2['study_area'].items()})}; window {({k: round(v['median'], 2) for k, v in A2['window'].items()})} [{time.time() - t0:.0f} s]", flush=True)

    # ---- chi machinery
    def integrate(cells_desc: np.ndarray, w: np.ndarray) -> np.ndarray:
        """chi over `cells_desc` (sorted by decreasing area, closed downstream), 0 at cells whose receiver is not in the set."""
        chi = np.zeros(n)
        inset = np.zeros(n, dtype=bool)
        inset[cells_desc] = True
        for c, r_, w_ in zip(cells_desc.tolist(), recv[cells_desc].tolist(), w[cells_desc].tolist(), strict=True):
            if r_ >= 0 and inset[r_]:
                chi[c] = chi[r_] + w_
        return chi

    trd = tr[np.argsort(-Af[tr], kind="stable")]
    Arecv = np.where(recv >= 0, Af[rc], np.nan)
    conv = {}
    for name, Aw in (("own", Af), ("receiver", Arecv), ("mean", 0.5 * (Af + Arecv))):
        with np.errstate(invalid="ignore"):
            w = np.where(recv >= 0, dL * Aw ** (-M_REF), 0.0)
        chi = integrate(trd, w)
        zp = Zlf[outl][np.clip(labels, 0, None)] + ks0 * chi
        conv[name] = {k: float(np.abs(zp[tr] - Zm[k][tr]).max()) for k in MODELS}
    use = min(conv, key=lambda c_: conv[c_]["LSc"])
    rec["chi_convention"] = {"max_abs_difference_from_stored_channel_elevations_m": conv, "used": use}
    print(f"chi convention: {conv}; used {use} [{time.time() - t0:.0f} s]", flush=True)
    Aw = {"own": Af, "receiver": Arecv, "mean": 0.5 * (Af + Arecv)}[use]

    def weights(m: float) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return np.where(recv >= 0, dL * Aw ** (-m), 0.0)

    # ---- A3: k_s on the raw lidar
    binof = np.full(n, -1, dtype=np.int64)
    for i, (lo, hi, _nm) in enumerate(BINS):
        binof[(Af >= lo) & (Af < hi)] = i
    net3 = df & polyf & (Af >= BINS[0][0])
    ch_all = np.flatnonzero(df & (Af >= BINS[0][0]))
    chi3 = integrate(ch_all[np.argsort(-Af[ch_all], kind="stable")], weights(M_REF))
    cont = net3 & (recv >= 0)
    cont &= net3[rc] & (best[rc] == np.arange(n)) & (Af[rc] <= 2.0 * Af) & (binof[rc] == binof)      # the link cell -> receiver is continuous
    has_in = np.zeros(n, dtype=bool)
    has_in[rc[cont]] = True
    starts = np.flatnonzero(net3 & ~has_in)
    reaches: list[tuple[int, int, float, float, float, float, float]] = []      # bin, basin, length, ks raw, ks filled, median area, n cells
    len_all = np.zeros(len(BINS))
    len_kept = np.zeros(len(BINS))
    for s0 in starts.tolist():
        chain = [s0]
        c = s0
        while cont[c]:
            c = int(recv[c])
            chain.append(c)
        ch = np.array(chain, dtype=np.int64)
        sd = along(ch)
        L = float(sd[-1])
        b_ = int(binof[ch[0]])
        len_all[b_] += L
        if L < REACH_MIN_M:
            continue
        len_kept[b_] += L
        k_ = max(1, int(round(L / REACH_M)))
        piece = np.minimum((sd / L * k_).astype(int), k_ - 1)
        for j in range(k_):
            sel = ch[piece == j]
            if sel.size < 5 or not np.isfinite(Zrf[sel]).all():
                continue
            x_ = chi3[sel]
            reaches.append((b_, int(labels[sel[0]]), L / k_, float(np.polyfit(x_, Zrf[sel], 1)[0]), float(np.polyfit(x_, Zlf[sel], 1)[0]), float(np.median(Af[sel])), float(sel.size)))
    R3 = np.array(reaches)
    A3: dict[str, Any] = {"n_reaches": int(R3.shape[0]), "bins": [], "basins": [], "n_chains": int(starts.size)}
    for i, (lo, hi, nm) in enumerate(BINS):
        sel = R3[:, 0] == i
        qr, qf = wq(R3[sel, 3] / ks0, R3[sel, 2]), wq(R3[sel, 4] / ks0, R3[sel, 2])
        A3["bins"].append({"bin": nm, "lo": lo, "hi": None if not np.isfinite(hi) else hi, "raw": qr, "filled": qf, "channel_length_m": float(len_all[i]), "length_in_chains_under_50m": float(len_all[i] - len_kept[i]),
                           "median_reach_length_m": float(np.median(R3[sel, 2])) if sel.any() else None})
        arr[f"A3_ratio_bin{i}"], arr[f"A3_len_bin{i}"] = R3[sel, 3] / ks0, R3[sel, 2]
    for b in range(nb):
        sel = (R3[:, 1] == b) & (R3[:, 0] >= 1)
        A3["basins"].append({"basin": b, "raw": wq(R3[sel, 3] / ks0, R3[sel, 2]), "filled": wq(R3[sel, 4] / ks0, R3[sel, 2]),
                             "by_bin_raw": [wq(R3[(R3[:, 1] == b) & (R3[:, 0] == i), 3] / ks0, R3[(R3[:, 1] == b) & (R3[:, 0] == i), 2]) for i in range(len(BINS))]})
    sel = R3[:, 0] >= 1
    A3["all_A_ge_1e4"] = {"raw": wq(R3[sel, 3] / ks0, R3[sel, 2]), "filled": wq(R3[sel, 4] / ks0, R3[sel, 2])}
    A3["all_A_ge_1e3"] = {"raw": wq(R3[:, 3] / ks0, R3[:, 2]), "filled": wq(R3[:, 4] / ks0, R3[:, 2])}
    # the pooled chi-z slope in each bin (one least-squares slope with a free intercept per reach), for comparison
    rec["A3"] = A3
    print("A3: " + "; ".join(f"{b_['bin']}: {b_['raw']['median']} ({b_['raw']['q25']} to {b_['raw']['q75']}), n {b_['raw']['n']}, {b_['raw']['length_m']:.0f} m" for b_ in A3["bins"]) + f" [{time.time() - t0:.0f} s]", flush=True)

    # ---- A4: which description of the channels removes the error?
    grp = labels.copy()                                         # the group of each trunk cell; base cell of each group
    base = {b: int(outl[b]) for b in range(nb)}
    split_note = None
    share = rec["trunk"]["largest_basin_share_in_study_area"]
    if share > 0.70:
        big = int(np.argmax(rec["trunk"]["per_basin_in_study_area"]))
        stem = stem_from(int(outl[big]), True)
        bestc, bestA = -1, -1.0
        for c in stem.tolist():
            dons = np.flatnonzero((recv == c) & trunk)
            if dons.size >= 2:
                a2 = np.sort(Af[dons])[-2]
                if a2 > bestA:
                    bestA, bestc = float(a2), int(dons[np.argsort(Af[dons])[-2]])
        if bestc >= 0:
            sub = label_upstream(FD, np.array([bestc])).ravel() == 0
            grp[sub & trunk] = nb
            base[nb] = int(recv[bestc])
            split_note = {"basin": big, "tributary_area_m2": bestA, "confluence_easting": float(x0 + base[nb] % nx + 0.5), "confluence_northing": float(y1 - base[nb] // nx - 0.5), "n_trunk_cells_in_tributary": int((sub & trunk & polyf).sum())}
    score = trunk & polyf
    sc = np.flatnonzero(score)
    gsc = grp[sc]
    groups = sorted(set(gsc.tolist()))
    basec = np.array([base[g] for g in gsc.tolist()], dtype=np.int64)

    def design(m: float) -> np.ndarray:
        chi = integrate(trd, weights(m))
        return chi[sc] - chi[basec]

    def fit_eval(target: np.ndarray, m: float, per_group: bool, train: np.ndarray | None = None) -> tuple[np.ndarray, dict[int, float] | float]:
        """Residuals (prediction minus target) on every scored cell with k_s fitted on `train` (default all)."""
        x_ = design(m)
        y = target[sc] - target[basec]
        tr_ = np.ones(sc.size, dtype=bool) if train is None else train
        if per_group:
            ks_g = {g: float((x_[tr_ & (gsc == g)] * y[tr_ & (gsc == g)]).sum() / (x_[tr_ & (gsc == g)] ** 2).sum()) for g in groups}
            pred = np.array([ks_g[g] for g in gsc.tolist()]) * x_
            return pred - y, ks_g
        ks_ = float((x_[tr_] * y[tr_]).sum() / (x_[tr_] ** 2).sum())
        return ks_ * x_ - y, ks_

    def rms(v: np.ndarray) -> float:
        return float(np.sqrt((v * v).mean()))

    def best_m(target: np.ndarray, per_group: bool, train: np.ndarray | None = None) -> float:
        tr_ = np.ones(sc.size, dtype=bool) if train is None else train
        f = lambda m: rms(fit_eval(target, m, per_group, train)[0][tr_])  # noqa: E731
        grid = np.arange(0.05, 1.21, 0.05)
        vals = [f(m) for m in grid]
        i = int(np.argmin(vals))
        lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
        r_ = minimize_scalar(f, bounds=(float(lo), float(hi)), method="bounded", options={"xatol": 1e-4})
        return float(r_.x)

    A4: dict[str, Any] = {"n_cells": int(sc.size), "groups": {str(g): int((gsc == g).sum()) for g in groups}, "split": split_note, "largest_basin_share": share, "targets": {}}
    for tname, target in (("filled", Zlf), ("raw", Zrf)):
        if not np.isfinite(target[sc]).all() or not np.isfinite(target[basec]).all():
            A4["targets"][tname] = {"skipped": "missing cells on the trunk"}
            continue
        T: dict[str, Any] = {}
        y = target[sc] - target[basec]
        r0 = ks0 * design(M_REF) - y
        T["F0"] = {"rms": rms(r0), "ks": ks0, "m": M_REF, "n_par": 0, "median_residual": float(np.median(r0)), "rms_by_group": {str(g): rms(r0[gsc == g]) for g in groups}}
        r1, k1 = fit_eval(target, M_REF, False)
        T["F1"] = {"rms": rms(r1), "ks": k1, "ks_over_ref": k1 / ks0, "m": M_REF, "n_par": 1, "rms_by_group": {str(g): rms(r1[gsc == g]) for g in groups}}
        m2 = best_m(target, False)
        r2, k2 = fit_eval(target, m2, False)
        T["F2"] = {"rms": rms(r2), "ks": k2, "m": m2, "n_par": 2, "rms_by_group": {str(g): rms(r2[gsc == g]) for g in groups}}
        r3, k3 = fit_eval(target, M_REF, True)
        T["F3"] = {"rms": rms(r3), "ks": {str(g): v for g, v in k3.items()}, "ks_over_ref": {str(g): v / ks0 for g, v in k3.items()}, "m": M_REF, "n_par": len(groups), "rms_by_group": {str(g): rms(r3[gsc == g]) for g in groups}}
        m4 = best_m(target, True)
        r4, k4 = fit_eval(target, m4, True)
        T["F4"] = {"rms": rms(r4), "ks": {str(g): v for g, v in k4.items()}, "m": m4, "n_par": len(groups) + 1, "rms_by_group": {str(g): rms(r4[gsc == g]) for g in groups}}
        h1, h2 = np.zeros(sc.size), np.zeros(sc.size)
        ho: dict[str, Any] = {}
        for g in groups:
            trn = gsc != g
            ra, ka = fit_eval(target, M_REF, False, trn)
            mb = best_m(target, False, trn)
            rb, kb = fit_eval(target, mb, False, trn)
            h1[~trn], h2[~trn] = ra[~trn], rb[~trn]
            ho[str(g)] = {"F1_ks": ka, "F1_rms": rms(ra[~trn]), "F2_ks": kb, "F2_m": mb, "F2_rms": rms(rb[~trn])}
        T["held_out"] = {"F1_rms": rms(h1), "F2_rms": rms(h2), "per_left_out_group": ho, "F0_rms": T["F0"]["rms"]}
        T["R5"] = {"in_sample_reduction": 1.0 - T["F2"]["rms"] / T["F1"]["rms"], "held_out_reduction": 1.0 - rms(h2) / rms(h1)}
        T["R6"] = {"in_sample_reduction": 1.0 - T["F3"]["rms"] / T["F1"]["rms"]}
        A4["targets"][tname] = T
        print(f"A4 ({tname}): F0 {T['F0']['rms']:.2f}, F1 {T['F1']['rms']:.2f} (ks {k1:.3f}), F2 {T['F2']['rms']:.2f} (ks {k2:.3g}, m {m2:.3f}), F3 {T['F3']['rms']:.2f}, F4 {T['F4']['rms']:.2f} (m {m4:.3f}); "
              f"held out F1 {rms(h1):.2f}, F2 {rms(h2):.2f} [{time.time() - t0:.0f} s]", flush=True)
    A4["F0_check_rms_of_model_trunk_error"] = {k: rms(E[k][sc]) for k in MODELS}
    rec["A4"] = A4

    # ---- Part B: the three parts
    cs = crest_sets(dom)
    crest = (cs["in_poly"] & domain).ravel()
    zw = np.where(winf, Zlf, np.nan)
    thr = float(np.nanpercentile(zw, 90.0))
    high = winf & (Zlf >= thr)
    anynet = np.zeros(n, dtype=bool)
    for k in MODELS:
        anynet |= S[k]["net"].ravel()
    hills = polyf & ~anynet
    c2i, ok2r = first_at_or_below(trunk, recv)
    sets = {"crest": crest, "high": high, "hill": hills}
    B: dict[str, Any] = {"n": {"crest": int(crest.sum()), "high": int(high.sum()), "hill": int(hills.sum()), "trunk_in_window": int((trunk & winf).sum())}, "high_threshold_m": thr,
                         "high_share_in_study_area": float(polyf[high].mean()), "share_not_reaching_trunk": {s_: float((~ok2r[m_]).mean()) for s_, m_ in sets.items()}, "share_domain_not_reaching_trunk": float((~ok2r[df]).mean()), "models": {}}
    parts_store: dict[str, dict[str, np.ndarray]] = {}
    # path length from every cell to the outlet along the lidar's D8 (for the mean slope between x and c1)
    order = np.flatnonzero(df)
    order = order[np.argsort(-Af[order], kind="stable")]
    dout = np.zeros(n)
    for c, r_, l_ in zip(order.tolist(), recv[order].tolist(), dL[order].tolist(), strict=True):
        if r_ >= 0:
            dout[c] = dout[r_] + l_

    def plen_to(c1i_: np.ndarray, mm_: np.ndarray) -> float:
        return float((dout - dout[c1i_])[mm_].sum())

    for k in MODELS:
        e = E[k]
        c1i, ok1 = first_at_or_below(S[k]["net"].ravel(), recv)
        okk = ok1 & ok2r & df & np.isfinite(e)
        t_ = np.where(okk, e[c2i], np.nan)
        h_ = np.where(okk, e[c1i] - e[c2i], np.nan)
        s_ = np.where(okk, e - e[c1i], np.nan)
        assert np.nanmax(np.abs(t_ + h_ + s_ - e)[okk]) < 1e-9, "the three parts do not sum to e"
        parts_store[k] = {"c1": c1i, "ok": okk}
        q = {"trunk_in_window": st(e[trunk & winf])}
        for sn, m_ in sets.items():
            mm = m_ & okk
            ee = e[mm]
            den = float((ee * ee).mean())
            q[sn] = {"n": int(mm.sum()), "n_left_out": int((m_ & ~okk).sum()), "e": st(ee), "trunk": st(t_[mm]), "headwater": st(h_[mm]), "hillslope": st(s_[mm]), "channel_sum": st((t_ + h_)[mm]),
                     "share_sq": {"trunk": float((ee * t_[mm]).mean() / den), "headwater": float((ee * h_[mm]).mean() / den), "hillslope": float((ee * s_[mm]).mean() / den)},
                     "mean": {"e": float(ee.mean()), "trunk": float(t_[mm].mean()), "headwater": float(h_[mm].mean()), "hillslope": float(s_[mm].mean())},
                     "lidar_relief_x_to_c1": st((Zlf - Zlf[c1i])[mm]), "model_relief_x_to_c1": st((Zm[k] - Zm[k][c1i])[mm]), "lidar_c1_minus_c2": st((Zlf[c1i] - Zlf[c2i])[mm]), "model_c1_minus_c2": st((Zm[k][c1i] - Zm[k][c2i])[mm]),
                     "area_at_c1_m2": st(Af[c1i][mm]), "share_c1_is_trunk": float((c1i[mm] == c2i[mm]).mean()), "path_slope_lidar": float((Zlf - Zlf[c1i])[mm].sum() / max(plen_to(c1i, mm), 1e-9)),
                     "path_slope_model": float((Zm[k] - Zm[k][c1i])[mm].sum() / max(plen_to(c1i, mm), 1e-9))}
            assert abs(sum(q[sn]["share_sq"].values()) - 1.0) < 1e-9
        B["models"][k] = q
        print(f"B {k}: " + "; ".join(f"{sn}: e {q[sn]['e']['median']:.1f} = trunk {q[sn]['trunk']['median']:.1f}, headwater {q[sn]['headwater']['median']:.1f}, hillslope {q[sn]['hillslope']['median']:.1f} (medians)" for sn in sets) + f" [{time.time() - t0:.0f} s]", flush=True)

    # ---- the slope limit
    def lost(x: int, c1: int) -> tuple[float, float, float]:
        tot, c, z0, acc, plen, steep = 0.0, x, Zlf[x], 0.0, 0.0, 0.0
        while c != c1:
            acc += dL[c]
            plen += dL[c]
            c = int(recv[c])
            if acc >= STEP_M - 1e-9 or c == c1:
                s_ = (z0 - Zlf[c]) / acc
                if s_ > S_C:
                    tot += (s_ - S_C) * acc
                    steep += acc
                z0, acc = Zlf[c], 0.0
        return tot, plen, steep

    SL: dict[str, Any] = {}
    for k in ("NLo", "NLc"):
        SL[k] = {}
        for sn in ("crest", "high"):
            cells = np.flatnonzero(sets[sn] & parts_store[k]["ok"])
            v = np.array([lost(int(x), int(parts_store[k]["c1"][x])) for x in cells.tolist()])
            e = E[k]
            hp = e[cells] - e[parts_store[k]["c1"][cells]]
            SL[k][sn] = {"lost_relief": st(v[:, 0]), "path_length_m": st(v[:, 1]), "share_of_path_steeper_than_Sc": float(v[:, 2].sum() / max(v[:, 1].sum(), 1e-9)), "hillslope_part": st(hp), "n_zero_lost": int((v[:, 0] == 0).sum()),
                         "lost_relief_over_minus_hillslope_part_medians": float(np.median(v[:, 0]) / -np.median(hp)) if np.median(hp) < 0 else None}
            arr[f"lost_{k}_{sn}"] = v[:, 0]
        print(f"slope limit {k}: " + "; ".join(f"{sn}: lost relief {SL[k][sn]['lost_relief']['median']:.1f} ({SL[k][sn]['lost_relief']['q25']:.1f} to {SL[k][sn]['lost_relief']['q75']:.1f}) beside hillslope part {SL[k][sn]['hillslope_part']['median']:.1f}" for sn in ("crest", "high")) + f" [{time.time() - t0:.0f} s]", flush=True)
    B["slope_limit"] = SL
    # the share of study-area hillslope steeper than S_c on the lidar (the directive's "about 25 %")
    from a35_compute import steepest_slope
    ssl = steepest_slope(Zl).ravel()
    B["share_lidar_hillslope_steeper_than_Sc"] = float((ssl[hills] > S_C).mean())
    B["nl_minus_ls_high_ground_median_m"] = float(np.median((Zm["NLo"] - Zm["LSo"])[high]))
    rec["B"] = B

    # ---- readings
    R: dict[str, Any] = {}
    R["R0"] = {"holds": bool(rec["A1"]["largest"] < 0.5), "largest_m": rec["A1"]["largest"], "median_m": rec["A1"]["median"]}
    R["R1"] = {"holds": bool(min(A2["window"]["NLo"]["median"], A2["window"]["LSo"]["median"]) >= 10.0), "NLo": A2["window"]["NLo"]["median"], "LSo": A2["window"]["LSo"]["median"]}
    dnm, hwm = A3["bins"][3]["raw"]["median"], A3["bins"][1]["raw"]["median"]
    d_ok, h_ok = bool(dnm <= 0.85), bool(hwm >= 1.15)
    R["R2"] = {"reading": "holds" if (d_ok and h_ok) else ("half holds" if (d_ok or h_ok) else "fails"), "downstream_ratio": dnm, "downstream_met": d_ok, "headwater_ratio": hwm, "headwater_met": h_ok, "middle_ratio": A3["bins"][2]["raw"]["median"]}
    r3 = {}
    for k in ("NLo", "LSo", "NLc", "LSc"):
        q = B["models"][k]["high"]
        me, mc = q["e"]["median"], q["channel_sum"]["median"]
        alt = q["trunk"]["median"] + q["headwater"]["median"]
        r3[k] = {"median_e": me, "median_channel_sum": mc, "sum_of_medians": alt, "median_hillslope": q["hillslope"]["median"],
                 "reading": "UNREADABLE" if me >= 0 else ("holds" if mc <= 0.5 * me else "fails"), "reading_sum_of_medians": "UNREADABLE" if me >= 0 else ("holds" if alt <= 0.5 * me else "fails"),
                 "channel_share_of_median_deficit": (mc / me) if me < 0 else None, "share_sq_channels": q["share_sq"]["trunk"] + q["share_sq"]["headwater"]}
    R["R3"] = r3
    lr = SL["NLo"]["high"]["lost_relief"]["median"]
    R["R4"] = {"holds": bool(lr >= 10.0), "median_lost_relief_m": lr, "crest_median_lost_relief_m": SL["NLo"]["crest"]["lost_relief"]["median"]}
    Tf = A4["targets"]["filled"]
    R["R5"] = {"holds": bool(Tf["R5"]["in_sample_reduction"] >= 1 / 3 and Tf["R5"]["held_out_reduction"] >= 0.2), **Tf["R5"]}
    R["R6"] = {"holds": bool(Tf["R6"]["in_sample_reduction"] >= 1 / 3), **Tf["R6"]}
    rec["readings"] = R
    rec["wall_s"] = time.time() - t0
    dump(json_ready(rec), outp("measure.json"))
    np.savez_compressed(outp("arrays.npz"), **arr)
    print("READINGS " + str(json_ready(R)), flush=True)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


def _walk(recv: np.ndarray, c: int, k: int) -> int:
    for _ in range(k):
        if recv[c] < 0:
            break
        c = int(recv[c])
    return c


if __name__ == "__main__":
    main()
