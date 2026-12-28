#!/usr/bin/env python3
"""Addendum 40, paste a40-2 (EXPLANATION TEST, designed after paste a40-1's result): Tennessee Valley, are the nonlinear split
model's hollows like the real ones? Post-processing only, 1 m surfaces only, stored surfaces only (none re-solved).

Surfaces (1 m lattice)
  LID   the 1 m lidar
  NLo   nonlinear split on its own network, scorecard section 3.4 (a34c run, du71/NL71_it5.npy, network NL71_masks it5, clip it5)
  LSo   linear split on its own network (du71/LS71_it20.npy, network LS71_masks it20)
  NLc   nonlinear split control on the lidar's network less cells under A_min (Addendum 37 NSmin, S_c 0.50)
  LSc   linear split control on the lidar's network (Addendum 36)
  AD    plain AD at field values (Addendum 36)

One measure for every surface: the package's least-squares quadratic over an 11 m window (half-width 5 cells). From the same fit
z = a x2 + b y2 + c xy + d x + e y + f:  Laplacian = 2a + 2b (checked against lemcvt.measure.hilltop_curvature.total_curvature);
second derivative along the slope direction = (2a d2 + 2c d e + 2b e2) / (d2 + e2); contour part = Laplacian minus that.
Concave: Laplacian > 0. Converging: contour part > 0.

Choices made in applying the paste (listed in the report's appendix):
  - Counted cells: in the domain, not held, with a full 11 m window inside the domain (as a40-1 measure 6), and farther than 8 m
    (centre to centre) from every channel cell of the mask's network. Masks: M_NL (the NLo network), M_LS (the LSo network), M_C
    (either control's network). AD is measured under M_NL.
  - A hollow survives a mask if at least half of its U_L cells are counted.
  - Width: on a40-1's transect 2, limited to the traced polygon's run on the transect (the run through the axis point, or the
    nearest run) plus 20 m each side, inside the 60 m half-length. Not measurable if the transect does not cross the polygon, if any
    sample inside the limit is on a cell that is not counted, or if no sample within 15 m of the axis is inside the limit. The
    starting cell is the largest-Laplacian cell among samples within 15 m of the axis, taken on each surface for itself.
  - Measure 4: a hollow "has a nearby model channel" if an NLo channel cell is within 50 m of the Addendum 28 head cell by the
    scorecard's flow-path distance on the lidar's 1 m D8 (a33_common.FlowDistance). Shares are pooled over the counted U_L cells
    of each group; the group sizes count hollows that survive M_NL.
  - Measure 5: cells at the tangent clip (the solver's stored clip mask of that surface) are dropped from the counted cells.
  - Measure 6: five-point stencil on hillslope cells (not network, not held, not on the domain edge), as a40-1 Table 2.
Outputs <A40B run>/measure.json, tables.md, per_hollow.md.
usage: a40b_measure.py [--estimate]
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
from a40_measure import (  # noqa: E402
    BLOCK,
    DROP,
    DS,
    HILL_A12_MAX,
    W_CURV,
    build_geometry,
    c36,
    dump,
    edge_cells,
    five_point,
    json_ready,
    rpath,
    run_about,
    slurm_record,
    transect,
)

MASK_M = 8.0


def outb(*parts: str) -> str:
    """<A40B run>/..., the paste's run directory (*_a40b_ttv_split_hollows)."""
    from a23_common import RESULTS_ROOT
    rid = os.environ.get("A40B_RUN")
    if not rid:
        raise SystemExit("A40B_RUN is not set")
    pth = os.path.join(RESULTS_ROOT, rid, *parts)
    os.makedirs(os.path.dirname(pth), exist_ok=True)
    return pth

LIMIT_M = 20.0
START_M = 15.0
NEAR_CHANNEL_M = 50.0
STRONG = 0.1


def fit_fields(Z: np.ndarray) -> dict[str, np.ndarray]:
    """Laplacian, along-slope second derivative and contour part from the least-squares quadratic over the 11 m window."""
    from scipy.signal import fftconvolve
    w = W_CURV
    ys, xs = np.mgrid[-w:w + 1, -w:w + 1]
    X, Y = xs.ravel().astype(float), ys.ravel().astype(float)
    P = np.linalg.pinv(np.column_stack([X * X, Y * Y, X * Y, X, Y, np.ones_like(X)]))
    zz = np.nan_to_num(Z, nan=float(np.nanmean(Z)))
    co = [fftconvolve(zz, P[i].reshape(2 * w + 1, 2 * w + 1)[::-1, ::-1], mode="same") for i in range(5)]
    a, b, c, d, e = co
    lap = 2 * a + 2 * b
    g2 = d * d + e * e
    with np.errstate(invalid="ignore", divide="ignore"):
        along = np.where(g2 > 0, (2 * a * d * d + 2 * c * d * e + 2 * b * e * e) / g2, np.nan)
    return {"lap": lap, "along": along, "contour": lap - along}


def med(v: np.ndarray) -> dict[str, Any]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"median": None, "q25": None, "q75": None, "n": 0}
    q = np.percentile(v, [25, 50, 75])
    return {"median": float(q[1]), "q25": float(q[0]), "q75": float(q[2]), "n": int(v.size), "n_zero": int((v == 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    if ap.parse_args().estimate:
        print("ESTIMATE a40b: post-processing only at 1 m. Six surfaces x five 11 m convolutions (a few seconds each), three masks, 67 transects x 12 surface-mask pairs, "
              "one flow-distance pass over about 18,000 channel cells: about 5 min on 2 CPUs = 0.2 core-hours; job limit 30 min (1 core-hour); stop and report at 5 core-hours.", flush=True)
        return
    t0 = time.time()
    slurm_record(os.path.dirname(outb("x")))
    from a25_common import full_window_mask
    from a28_common import unpack
    from scipy.ndimage import distance_transform_edt

    from lemcvt.measure.hilltop_curvature import total_curvature
    fv = c36.field_values()
    U, D = c36.U, c36.D
    UD = U / D
    G = c36.load_grid(1)
    dom = G["a23"]
    ny, nx = dom["shape"]
    x0, y1 = dom["x0"], dom["y1"]
    domain = dom["domain"]
    am = (fv["ks"] / 0.50) ** (1.0 / c36.M)
    du = lambda *p: rpath("A34C_RUN", "du71", *p)  # noqa: E731

    # ---- surfaces, networks, clips
    S: dict[str, dict[str, Any]] = {"LID": {"Z": dom["Z"], "name": "Real landscape (1 m lidar)"}}
    missing: list[str] = []

    def have(key: str, paths: list[str]) -> bool:
        ok = all(os.path.exists(p) for p in paths)
        if not ok:
            missing.append(key)
            print(f"{key}: not stored, left out ({[p for p in paths if not os.path.exists(p)]})", flush=True)
        return ok

    if have("NLo", [du("NL71_it5.npy"), du("NL71_masks.npz"), du("NL71_clip.npz")]):
        S["NLo"] = {"Z": np.load(du("NL71_it5.npy")).astype(float), "net": unpack(np.load(du("NL71_masks.npz"))["it5"], (ny, nx)), "clip": unpack(np.load(du("NL71_clip.npz"))["clip_it5"], (ny, nx)),
                    "name": "Nonlinear split, own network (pass 5)", "dtype": "float32"}
    if have("LSo", [du("LS71_it20.npy"), du("LS71_masks.npz")]):
        S["LSo"] = {"Z": np.load(du("LS71_it20.npy")).astype(float), "net": unpack(np.load(du("LS71_masks.npz"))["it20"], (ny, nx)), "name": "Linear split, own network (pass 20)", "dtype": "float32"}
    p_ns = rpath("A37_RUN", "solve2", "NSmin_dx1_last.npz")
    if have("NLc", [p_ns]):
        zn = np.load(p_ns)
        assert abs(float(zn["S_c"]) - 0.50) < 1e-9
        S["NLc"] = {"Z": zn["Z"].astype(float), "net": G["net_C"] & G["valid"] & ~(G["A"] < am), "clip": unpack(zn["clipped"], (ny, nx)), "name": "Nonlinear split control, lidar's network", "dtype": "float64"}
    p36 = rpath("A36_RUN", "fit", "dx1_surfaces.npz")
    if have("LSc", [p36]):
        S["LSc"] = {"Z": np.load(p36)["split"].astype(float), "net": G["net_C"] & G["valid"], "name": "Linear split control, lidar's network", "dtype": "float32"}
    p_ad = rpath("A36_RUN", "fit", "dx1_plain.npy")
    if have("AD", [p_ad]):
        S["AD"] = {"Z": np.load(p_ad).astype(float), "name": "Plain AD", "dtype": "float64"}
    chk = None
    for k, s in S.items():
        Z = np.where(domain, np.where(np.isfinite(s["Z"]), s["Z"], dom["Z"]), np.nan)
        s["n_filled_from_lidar"] = int((domain & ~np.isfinite(s["Z"])).sum())
        s["F"] = fit_fields(Z)
        s["Zd"] = Z
        if k == "LID":
            C = total_curvature(Z, W_CURV, 1.0, 1.0)
            okc = np.isfinite(C)
            chk = float(np.abs(C[okc] - s["F"]["lap"][okc]).max() / np.abs(C[okc]).max())
            base = full_window_mask(Z) & domain & ~dom["outlets"] & okc
        print(f"{k}: fields done; cells filled from the lidar {s['n_filled_from_lidar']} [{time.time() - t0:.0f} s]", flush=True)
    print(f"Laplacian of this fit against the package's total_curvature on the lidar: largest difference {chk:.1e} of the largest value; counted before masks {base.sum():,}", flush=True)

    def near(net: np.ndarray) -> np.ndarray:
        return distance_transform_edt(~net) <= MASK_M + 1e-9

    masks: dict[str, np.ndarray] = {}
    if "NLo" in S:
        masks["M_NL"] = base & ~near(S["NLo"]["net"])
    if "LSo" in S:
        masks["M_LS"] = base & ~near(S["LSo"]["net"])
    if "NLc" in S and "LSc" in S:
        masks["M_C"] = base & ~near(S["NLc"]["net"] | S["LSc"]["net"])
    pairs = [(k, m) for k, m in (("NLo", "M_NL"), ("LSo", "M_LS"), ("NLc", "M_C"), ("LSc", "M_C"), ("AD", "M_NL")) if k in S and m in masks]

    # ---- regions
    geo = build_geometry(dom)
    T2 = {pid: transect(g["t2_xy"], g["t2_dir"]) for pid, g in geo.items()}
    UL = np.zeros(ny * nx, dtype=bool)
    hol = np.zeros(ny * nx, dtype=np.int32)
    traced = np.zeros(ny * nx, dtype=bool)
    for pid, g in geo.items():
        UL[g["UL"]] = True
        hol[g["UL"]] = pid
        traced[g["poly"]] = True
    UL, hol, traced = UL.reshape(ny, nx) & domain, hol.reshape(ny, nx), traced.reshape(ny, nx)
    from a27_common import md_products
    fr0, fc0 = int(dom["rec"]["box"]["full_rows"][0]), int(dom["rec"]["box"]["full_cols"][0])
    off_r, off_c = (-fr0) % BLOCK, (-fc0) % BLOCK
    P12 = md_products(np.where(domain, dom["Z"], np.nan)[off_r:, off_c:], BLOCK, with_M=False)
    rr, cc = np.indices((ny, nx))
    br, bc = (rr - off_r) // BLOCK, (cc - off_c) // BLOCK
    okb = (br >= 0) & (bc >= 0) & (br < P12["A"].shape[0]) & (bc < P12["A"].shape[1])
    A12 = np.full((ny, nx), np.nan)
    A12[okb] = P12["A"][br[okb], bc[okb]]
    hill_out = domain & dom["poly"] & ~traced & np.isfinite(A12) & (A12 < HILL_A12_MAX)
    del rr, cc, br, bc
    n_ul = {pid: int(g["UL"].size) for pid, g in geo.items()}

    # ---- measure 4 groups: an NLo channel cell within 50 m of the head cell along the lidar's flow paths
    groups: dict[int, bool] = {}
    if "NLo" in S:
        from a23_common import load_json
        from a33_common import FlowDistance
        f = {int(h["pick_id"]): h for h in load_json(rpath("A28_RUN", "bracket", "field.json"))["per_hollow"]}
        pids = sorted(geo)
        fd = FlowDistance(dom, np.array([f[p]["head_cell_row"] * nx + f[p]["head_cell_col"] for p in pids], dtype=np.int64))
        best = np.full(len(pids), np.inf)
        for c in np.flatnonzero((S["NLo"]["net"] & domain).ravel()).tolist():
            best = np.minimum(best, fd.to_targets(int(c)))
        groups = {p: bool(best[i] <= NEAR_CHANNEL_M) for i, p in enumerate(pids)}
        print(f"measure 4: {sum(groups.values())} of 67 hollows have an NLo channel cell within {NEAR_CHANNEL_M:.0f} m of the head along the flow path [{time.time() - t0:.0f} s]", flush=True)

    def region_stats(F: dict[str, np.ndarray], cnt: np.ndarray, ul: np.ndarray) -> dict[str, Any]:
        u, h = ul & cnt, hill_out & cnt
        lap, con = F["lap"], F["contour"]
        out: dict[str, Any] = {"n_UL": int(u.sum()), "n_hill_out": int(h.sum())}
        for nm, fld in (("concave", lap), ("converging", con)):
            a_, b_ = float((fld[u] > 0).mean()) if u.any() else None, float((fld[h] > 0).mean()) if h.any() else None
            out[nm] = {"UL": a_, "hill_out": b_, "ratio": (a_ / b_) if (a_ is not None and b_) else None}
        lu = lap[u]
        pos = lu[lu > 0]
        out["strength"] = {"median_laplacian_concave_UL": float(np.median(pos)) if pos.size else None, "over_U_over_D": float(np.median(pos) / UD) if pos.size else None,
                           "share_UL_above_0.1_U_over_D": float((lu > STRONG * UD).mean()) if lu.size else None, "median_laplacian_all_UL": float(np.median(lu)) if lu.size else None,
                           "median_along_slope_all_UL": float(np.nanmedian(F["along"][u])) if lu.size else None, "median_contour_all_UL": float(np.nanmedian(con[u])) if lu.size else None,
                           "median_along_slope_concave_UL": float(np.nanmedian(F["along"][u][lu > 0])) if pos.size else None, "median_contour_concave_UL": float(np.nanmedian(con[u][lu > 0])) if pos.size else None}
        return out

    def widths(F: dict[str, np.ndarray], cnt: np.ndarray) -> dict[int, Any]:
        out: dict[int, Any] = {}
        lap = F["lap"]
        for pid, g in geo.items():
            pts, s = T2[pid]
            ins = g["path"].contains_points(pts)
            if not ins.any():
                out[pid] = None
                continue
            i0 = int(np.argmin(np.abs(s)))
            if not ins[i0]:
                cand = np.nonzero(ins)[0]
                i0 = int(cand[np.argmin(np.abs(s[cand]))])
            a, b = run_about(ins, i0)
            lo, hi = max(a - int(round(LIMIT_M / DS)), 0), min(b + int(round(LIMIT_M / DS)), s.size - 1)
            r = np.floor(y1 - pts[lo:hi + 1, 1]).astype(int)
            c = np.floor(pts[lo:hi + 1, 0] - x0).astype(int)
            inb = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
            if not inb.all() or not cnt[r, c].all():
                out[pid] = None
                continue
            ss = s[lo:hi + 1]
            st = np.abs(ss) <= START_M
            if not st.any():
                out[pid] = None
                continue
            v = lap[r, c]
            i = int(np.argmax(np.where(st, v, -np.inf)))
            if not v[i] > 0:
                out[pid] = 0.0
                continue
            p, q = run_about(v > 0, i)
            out[pid] = float((q - p + 1) * DS)
        return out

    rec: dict[str, Any] = {"label": "EXPLANATION TEST (designed after paste a40-1)", "fixed": {"U": U, "D": D, "U_over_D": UD, "S_c": 0.50}, "missing": missing, "kernel_check_rel": chk, "n_counted_before_masks": int(base.sum()),
                           "surfaces": {k: {"name": s["name"], "dtype": s.get("dtype"), "n_network": int(s["net"].sum()) if "net" in s else None, "n_filled_from_lidar": s["n_filled_from_lidar"]} for k, s in S.items()},
                           "masks": {}, "pairs": {}, "groups": {"n_with_nearby_channel": int(sum(groups.values())), "n_without": int(len(groups) - sum(groups.values()))}}
    for m, cnt in masks.items():
        surv = {pid: bool((cnt.ravel()[g["UL"]]).sum() >= 0.5 * n_ul[pid]) for pid, g in geo.items()}
        rec["masks"][m] = {"n_counted": int(cnt.sum()), "n_UL_total": int(UL.sum()), "n_UL_counted": int((UL & cnt).sum()), "n_hill_out_counted": int((hill_out & cnt).sum()), "n_hollows_surviving": int(sum(surv.values())),
                           "surviving": [p for p, v in surv.items() if v]}
        print(f"{m}: {rec['masks'][m]['n_UL_counted']:,} of {int(UL.sum()):,} upper-hollow cells counted; {rec['masks'][m]['n_hollows_surviving']} of 67 hollows survive", flush=True)
    for k, m in pairs:
        cnt = masks[m]
        q: dict[str, Any] = {"mask": m}
        for who, F in (("model", S[k]["F"]), ("lidar", S["LID"]["F"])):
            q[who] = {"all": region_stats(F, cnt, UL), "no28": region_stats(F, cnt, UL & (hol != DROP))}
            w = widths(F, cnt)
            q[who]["W"] = w
        wm, wl = q["model"]["W"], q["lidar"]["W"]
        for tag, ids in (("all", sorted(geo)), ("no28", [p for p in sorted(geo) if p != DROP])):
            meas = [p for p in ids if wm[p] is not None and wl[p] is not None]
            both = [p for p in meas if wm[p] > 0 and wl[p] > 0]
            q[f"width_{tag}"] = {"n_measurable": len(meas), "n_not_measurable": len(ids) - len(meas), "model": med(np.array([wm[p] for p in meas])), "lidar": med(np.array([wl[p] for p in meas])),
                                 "ratio": med(np.array([wm[p] / wl[p] for p in both])), "n_both_positive": len(both)}
        if "clip" in S[k]:
            clip = S[k]["clip"]
            u = UL & cnt
            conc = u & (S[k]["F"]["lap"] > 0)
            q["clip"] = {"share_of_concave_UL_at_clip": float(clip[conc].mean()) if conc.any() else None, "share_of_UL_at_clip": float(clip[u].mean()) if u.any() else None, "n_clip_domain": int(clip.sum()),
                         "model_without": region_stats(S[k]["F"], cnt & ~clip, UL), "lidar_without": region_stats(S["LID"]["F"], cnt & ~clip, UL)}
        if k == "NLo" and groups:
            g4 = {}
            surv = set(rec["masks"][m]["surviving"])
            for tag, want in (("with_nearby_channel", True), ("without", False)):
                ids = [p for p, v in groups.items() if v == want]
                sel = np.isin(hol, ids) & UL & cnt
                g4[tag] = {"n_hollows": len(ids), "n_hollows_surviving": len([p for p in ids if p in surv]), "n_cells": int(sel.sum()),
                           "model_concave_share": float((S[k]["F"]["lap"][sel] > 0).mean()) if sel.any() else None, "lidar_concave_share": float((S["LID"]["F"]["lap"][sel] > 0).mean()) if sel.any() else None}
            q["groups"] = g4
        if k in ("NLo", "LSo"):
            valid = G["valid"]
            hs = valid & ~G["fixed"] & ~edge_cells(valid) & ~S[k]["net"]
            l5 = five_point(S[k]["Zd"], 1.0)
            a_, b_ = float((l5[UL & hs] > 0).mean()), float((l5[hill_out & hs] > 0).mean())
            q["native_five_point"] = {"UL": a_, "hill_out": b_, "all_hillslope": float((l5[hs] > 0).mean()), "median_laplacian_hillslope": float(np.nanmedian(l5[hs])), "minus_U_over_D": -UD, "n_UL_hillslope": int((UL & hs).sum())}
        rec["pairs"][k] = q
        a = q["model"]["all"]
        print(f"{k} under {m}: concave UL {a['concave']['UL']:.3f} outside {a['concave']['hill_out']:.3f} ratio {a['concave']['ratio']:.2f} (lidar {q['lidar']['all']['concave']['UL']:.3f}, {q['lidar']['all']['concave']['hill_out']:.3f}, "
              f"{q['lidar']['all']['concave']['ratio']:.2f}); median concave Laplacian {a['strength']['median_laplacian_concave_UL']} (lidar {q['lidar']['all']['strength']['median_laplacian_concave_UL']}); "
              f"width {q['width_all']['model']['median']} against {q['width_all']['lidar']['median']} m on {q['width_all']['n_measurable']} hollows, ratio {q['width_all']['ratio']['median']} (n {q['width_all']['n_both_positive']}) [{time.time() - t0:.0f} s]", flush=True)

    # ---- readings
    R: dict[str, Any] = {}
    for key in ("NLo", "NLc"):
        if key not in rec["pairs"]:
            continue
        R[key] = {}
        for tag in ("all", "no28"):
            q = rec["pairs"][key]
            mo, li = q["model"][tag], q["lidar"][tag]
            r_m, r_l = mo["concave"]["ratio"], li["concave"]["ratio"]
            s_m, s_l = mo["strength"]["median_laplacian_concave_UL"], li["strength"]["median_laplacian_concave_UL"]
            wr = q[f"width_{tag}"]
            R[key][tag] = {"V0": {"holds": bool(r_l >= 1.25), "lidar_ratio": r_l}, "N1": {"holds": bool(r_m >= 0.75 * r_l), "model_ratio": r_m, "lidar_ratio": r_l, "model_over_lidar": r_m / r_l},
                           "N2": {"holds": bool(s_m is not None and max(s_m / s_l, s_l / s_m) <= 2), "model": s_m, "lidar": s_l, "factor": (s_m / s_l) if s_m else None},
                           "N3": {"reading": "UNREADABLE" if wr["n_both_positive"] < 20 else ("holds" if 0.67 <= wr["ratio"]["median"] <= 1.5 else "fails"), "median_ratio": wr["ratio"]["median"], "n": wr["n_both_positive"]}}
    if "NLo" in rec["pairs"]:
        g4 = rec["pairs"]["NLo"]["groups"]
        a_, b_ = g4["without"]["model_concave_share"], g4["with_nearby_channel"]["model_concave_share"]
        enough = g4["without"]["n_hollows_surviving"] >= 10 and g4["with_nearby_channel"]["n_hollows_surviving"] >= 10
        R["N5"] = {"reading": ("holds" if a_ >= 0.5 * b_ else "fails") if enough else "UNREADABLE", "without": a_, "with": b_, "share_of_with": a_ / b_,
                   "n_without": g4["without"]["n_hollows_surviving"], "n_with": g4["with_nearby_channel"]["n_hollows_surviving"]}
    if "NLc" in rec["pairs"] and "LSc" in rec["pairs"]:
        a_, b_ = rec["pairs"]["NLc"]["model"]["all"]["concave"]["UL"], rec["pairs"]["LSc"]["model"]["all"]["concave"]["UL"]
        R["N4"] = {"holds": bool(a_ - b_ >= 0.2), "nonlinear": a_, "linear": b_, "difference": a_ - b_}
    rec["readings"] = R
    rec["wall_s"] = time.time() - t0
    dump(json_ready(rec), outb("measure.json"))

    # ---- tables
    def f3(v: Any, nd: int = 3) -> str:
        return "none" if v is None else f"{v:.{nd}f}"

    def mq(s: dict[str, Any], nd: int = 1) -> str:
        return "none" if s["median"] is None else f"{s['median']:.{nd}f} ({s['q25']:.{nd}f} to {s['q75']:.{nd}f})"

    md: list[str] = []
    md.append("| Mask | Cells counted | Upper-hollow cells counted (of " + f"{int(UL.sum()):,}" + ") | Hollows that survive (of 67) | Hillslope cells outside counted |")
    md.append("|---|---|---|---|---|")
    for m, v in rec["masks"].items():
        md.append(f"| {m} | {v['n_counted']:,} | {v['n_UL_counted']:,} | {v['n_hollows_surviving']} | {v['n_hill_out_counted']:,} |")
    md.append("")
    for tag, lab in (("all", "all 67 hollows"), ("no28", "without hollow 28")):
        md.append(f"**Measures 1 and 2, {lab}.** Each model row is followed by the lidar on exactly the same cells.\n")
        md.append("| Surface | Mask | Concave share, upper hollows | outside | ratio | Converging share, upper hollows | outside | ratio | Median Laplacian of concave upper-hollow cells (1/m) | ÷ U/D | Share of upper-hollow cells above 0.1 × U/D |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for k, m in pairs:
            for who, nm in (("model", S[k]["name"]), ("lidar", "the lidar on the same cells")):
                a = rec["pairs"][k][who][tag]
                st = a["strength"]
                md.append(f"| {nm} | {m} | {f3(a['concave']['UL'])} | {f3(a['concave']['hill_out'])} | {f3(a['concave']['ratio'], 2)} | {f3(a['converging']['UL'])} | {f3(a['converging']['hill_out'])} | {f3(a['converging']['ratio'], 2)} | "
                          f"{f3(st['median_laplacian_concave_UL'], 4)} | {f3(st['over_U_over_D'], 2)} | {f3(st['share_UL_above_0.1_U_over_D'])} |")
        md.append("")
        md.append(f"**Measure 3, width at mid-hollow, {lab}.** Median (middle half), in meters.\n")
        md.append("| Surface | Mask | Hollows measurable | Not measurable | Model W | W = 0 (count) | Lidar W on the same hollows | W = 0 (count) | Per-hollow ratio model ÷ lidar | Hollows in the ratio |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for k, m in pairs:
            w = rec["pairs"][k][f"width_{tag}"]
            md.append(f"| {S[k]['name']} | {m} | {w['n_measurable']} | {w['n_not_measurable']} | {mq(w['model'])} | {w['model'].get('n_zero', 0)} | {mq(w['lidar'])} | {w['lidar'].get('n_zero', 0)} | {mq(w['ratio'], 2)} | {w['n_both_positive']} |")
        md.append("")
    if "NLo" in rec["pairs"] and "groups" in rec["pairs"]["NLo"]:
        md.append("**Measure 4, nonlinear split on its own network: hollows grouped by a model channel cell within 50 m of the mapped head.**\n")
        md.append("| Group | Hollows | that survive the mask | Upper-hollow cells counted | Concave share, model | Concave share, lidar on the same cells |")
        md.append("|---|---|---|---|---|---|")
        for tag, lab in (("with_nearby_channel", "Model channel within 50 m"), ("without", "No model channel within 50 m")):
            g = rec["pairs"]["NLo"]["groups"][tag]
            md.append(f"| {lab} | {g['n_hollows']} | {g['n_hollows_surviving']} | {g['n_cells']:,} | {f3(g['model_concave_share'])} | {f3(g['lidar_concave_share'])} |")
        md.append("")
    md.append("**Measure 5, solver check: cells at the tangent clip.**\n")
    md.append("| Surface | Share of concave upper-hollow cells at the clip | Share of all counted upper-hollow cells at the clip | Without them: concave share, upper hollows | outside | ratio | Median concave Laplacian (1/m) | ÷ U/D |")
    md.append("|---|---|---|---|---|---|---|---|")
    for k, _m in pairs:
        if "clip" in rec["pairs"][k]:
            c = rec["pairs"][k]["clip"]
            a = c["model_without"]
            md.append(f"| {S[k]['name']} | {f3(c['share_of_concave_UL_at_clip'], 4)} | {f3(c['share_of_UL_at_clip'], 4)} | {f3(a['concave']['UL'])} | {f3(a['concave']['hill_out'])} | {f3(a['concave']['ratio'], 2)} | {f3(a['strength']['median_laplacian_concave_UL'], 4)} | {f3(a['strength']['over_U_over_D'], 2)} |")
    md.append("")
    md.append("**Measure 6, native check: five-point stencil on hillslope cells (as a40-1 Table 2).**\n")
    md.append("| Surface | Positive share, upper hollows | hillslope outside | all hillslope cells | Median Laplacian (1/m) |")
    md.append("|---|---|---|---|---|")
    for k, _m in pairs:
        if "native_five_point" in rec["pairs"][k]:
            n = rec["pairs"][k]["native_five_point"]
            md.append(f"| {S[k]['name']} | {f3(n['UL'], 4)} | {f3(n['hill_out'], 4)} | {f3(n['all_hillslope'], 4)} | {f3(n['median_laplacian_hillslope'], 4)} |")
    md.append("")
    md.append("**Mechanism: the two parts of the Laplacian over all counted upper-hollow cells (medians, 1/m).**\n")
    md.append("| Surface | Mask | Laplacian | Along the slope direction | Contour part | Converging share |")
    md.append("|---|---|---|---|---|---|")
    for k, m in pairs:
        for who, nm in (("model", S[k]["name"]), ("lidar", "the lidar on the same cells")):
            a = rec["pairs"][k][who]["all"]
            st = a["strength"]
            md.append(f"| {nm} | {m} | {f3(st['median_laplacian_all_UL'], 4)} | {f3(st['median_along_slope_all_UL'], 4)} | {f3(st['median_contour_all_UL'], 4)} | {f3(a['converging']['UL'])} |")
    md.append("")
    ph = ["| Hollow | Model channel within 50 m of the head | Concave share, nonlinear own network | lidar, same cells | W nonlinear own network (m) | W lidar, same mask (m) | W nonlinear control (m) | W lidar, control mask (m) | W AD (m) |", "|---|---|---|---|---|---|---|---|---|"]

    def wv(k: str, who: str, pid: int) -> str:
        if k not in rec["pairs"]:
            return "not stored"
        v = rec["pairs"][k][who]["W"][pid]
        return "not measurable" if v is None else f"{v:.1f}"

    for pid in sorted(geo):
        sel = (hol == pid) & UL & masks["M_NL"] if "M_NL" in masks else np.zeros((ny, nx), dtype=bool)
        cm = f"{(S['NLo']['F']['lap'][sel] > 0).mean():.2f}" if sel.any() else "none"
        cl = f"{(S['LID']['F']['lap'][sel] > 0).mean():.2f}" if sel.any() else "none"
        ph.append(f"| {pid} | {'yes' if groups.get(pid) else 'no'} | {cm} | {cl} | {wv('NLo', 'model', pid)} | {wv('NLo', 'lidar', pid)} | {wv('NLc', 'model', pid)} | {wv('NLc', 'lidar', pid)} | {wv('AD', 'model', pid)} |")
    with open(outb("per_hollow.md"), "w") as fh:
        fh.write("\n".join(ph) + "\n")
    md.append("Readings: " + str(json_ready(R)))
    with open(outb("tables.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
