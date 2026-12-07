#!/usr/bin/env python3
"""Addendum 32, the scoring (directive section 3), on the scored pass of the self-consistent run. No solve.

  1. The Addendum 29 scoring with the upper hollow's flow version (U_L) at 876.3 m2: d, u, p, the classes, "too high", and
     Delta against the real landscape through the same rule, hollow by hollow (bands of 5, 10 and 15 m). The measuring
     functions are Addendum 29's (a29_hollow.stage_score's closures, copied here unchanged); before the new model is measured
     they are run on the stored channel sets of the real landscape, the AD model, the linear self-consistent model and the
     nonlinear one-pass model and must reproduce the stored Addendum 29 table exactly (asserted).
  2. The Addendum 31 area-slope band count for the new model's starts (read on the lidar's 12 m blocks, Addendum 31's rule);
     the stored Addendum 31 rows must be reproduced first (asserted).
  3. The 1 m lidar D8 area at each upper end of the scored network (a channel cell no channel cell drains into), beside the
     head-cell area of the 67 mapped heads (Addendum 28).
Choices:
  - The model's channel set is the network of the scored pass, that is the network the scored surface was solved on (found
    by the head rule on the previous pass's surface, then the minimum-area rule), as Addendum 28 scored its self-consistent
    runs. Beside it, descriptive: the network the same rule finds on the scored surface itself (the next pass's network),
    and every pass's network.
  - L-3 = Addendum 29's H-1: the too-high share (class 1 with U_L at the 10 m tolerance) exceeds the real landscape's by at
    least 0.3; "robust" as there (also with U_G and at the 5 and 15 m tolerances; U_G is not recomputed here, so robust is
    judged on the three U_L tolerances and said so).
Outputs <A32 run>/score/{score.json, per_hollow.parquet, bands.json, bands.md, points.parquet}.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import dump, json_ready, load_json, receiver_rc, slurm_record  # noqa: E402
from a24_common import load_box  # noqa: E402
from a27_heads import mask_from_surface  # noqa: E402
from a28_bracket import classify, near, walk  # noqa: E402
from a28_common import B_STAR, LATERAL_M, c_star, pct, unpack  # noqa: E402
from a29_common import DELTA_BANDS_M, H1_MARGIN, PLAIN, TOL_M, TOL_SENS_M, a28_path  # noqa: E402
from a29_common import out_path as a29_out  # noqa: E402
from a29_hollow import load_a28_field, load_geom  # noqa: E402
from a32_common import PLAIN_NAME, RUN_NAME, a_min, apply_min_area, channel_tops, out_path  # noqa: E402

A31_RUN = os.environ.get("A31_RUN", "20261203T190125Z_a31_ttv_fig4_area_slope")
ROWS_BESIDE = ["OBS", "AD1", "SCF", "NL1"]
S_FLAT = 0.005


def main() -> None:
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("score", "x")))
    dom = load_box()
    ny, nx = dom["shape"]
    C = c_star()
    am, _ks = a_min(dom)
    poly = dom["poly"] & dom["domain"]
    rec = load_json(out_path("loop", f"{RUN_NAME}.json"))
    assert rec["status"] != "running", "the run has not finished"
    scored = rec["scored_pass"]
    assert scored is not None
    zm = np.load(out_path("loop", f"{RUN_NAME}_masks.npz"))
    masks = {int(k[2:]): unpack(zm[k], dom["shape"]) for k in zm.files}
    Zs = np.load(out_path("loop", f"{RUN_NAME}_it{scored}.npy")).astype(float)
    ms = mask_from_surface(Zs, dom, B_STAR, C)
    next_mask, next_cut = apply_min_area(ms["mask"], dom, am)

    f, fz = load_a28_field()
    _g, G = load_geom()
    ids = f.index.tolist()
    nr, nc, good = receiver_rc(dom["FD"])
    H = {pid: {"path": fz[f"path_{pid}"].astype(int), "dist": fz[f"pdist_{pid}"].astype(float)} for pid in ids}
    z28 = np.load(a28_path("bracket", "masks.npz"))
    stored = {k: unpack(z28[k], dom["shape"]) for k in ROWS_BESIDE}
    ph29 = pd.read_parquet(a29_out("score", "per_hollow.parquet"))
    sc29 = load_json(a29_out("score", "score.json"))

    # ---- Addendum 29's measuring functions (a29_hollow.stage_score), unchanged except that the U_G column is not computed
    def raw(mask: np.ndarray) -> list[dict[str, Any]]:
        cn = near(mask, LATERAL_M)
        flat = mask.ravel()
        out = []
        for pid in ids:
            h, q = H[pid], G[pid]
            i = walk(cn[h["path"][:, 0], h["path"][:, 1]], h["dist"])
            d = None if i is None else float(h["dist"][i])
            ch = flat[q["UL"]]
            okc = np.zeros(ch.size, dtype=bool)
            rc = q["ULrecv"]
            for j in np.nonzero(ch)[0].tolist():
                okc[j] = rc[j] == -2 or okc[rc[j]]
            if okc.any():
                j = int(np.nonzero(okc)[0][-1])                  # sorted by flow length
                u, upos = float(q["ULflow"][j]), int(q["UL"][j])
            else:
                u, upos = 0.0, -1
            out.append({"pick_id": pid, "T_m": float(f.T_m[pid]), "d_m": np.nan if d is None else d, "i_d": -1 if i is None else int(i), "u_m": u, "u_pos": upos,
                        "UL_cells": int(ch.size), "UL_channel_cells": int(ch.sum()), "UL_connected_cells": int(okc.sum())})
        return out

    def classed(rw: list[dict[str, Any]], tol: float) -> pd.DataFrame:
        rows = []
        for r in rw:
            u, d = r["u_m"], r["d_m"]
            pos = r["u_pos"]
            if u > tol:
                p, prow, pcol = u, pos // nx, pos % nx
            elif np.isfinite(d):
                pth = H[r["pick_id"]]["path"][r["i_d"]]
                p, prow, pcol = (-d if d > 0 else 0.0), int(pth[0]), int(pth[1])
            else:
                p, prow, pcol = np.nan, -1, -1
            rows.append(r | {"p_m": p, "class": classify(p, r["T_m"], tol), "no_channel": bool(not np.isfinite(d)), "row": prow, "col": pcol})
        return pd.DataFrame(rows)

    def summarise(d: pd.DataFrame) -> dict[str, Any]:
        n = len(d)
        counts = {str(k): int((d["class"] == k).sum()) for k in (1, 2, 3, 4)}
        return {"n": n, "counts": counts, "share_1": counts["1"] / n, "p": pct(d.p_m.to_numpy()), "n_no_channel": int(d.no_channel.sum()), "n_no_p": int((~np.isfinite(d.p_m)).sum())}

    def delta(dm: pd.DataFrame, dref: pd.DataFrame) -> dict[str, Any]:
        a, b = dm.set_index("pick_id").p_m, dref.set_index("pick_id").p_m
        ok = np.isfinite(a) & np.isfinite(b)
        dl = (a - b)[ok].to_numpy()
        out: dict[str, Any] = {"n": int(ok.sum()), "n_left_out": int((~ok).sum()), **{k: v for k, v in pct(dl).items() if k != "n"}, "bands": {}}
        for w in DELTA_BANDS_M:
            out["bands"][f"{w:g}"] = {"within": int((np.abs(dl) <= w).sum()), "above": int((dl > w).sum()), "below": int((dl < -w).sum())}
        out["mixed"] = int(((a > 0) != (b > 0))[ok].sum())
        return out

    def full(mask: np.ndarray, ref: pd.DataFrame | None) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
        rw = raw(mask)
        base = classed(rw, TOL_M)
        s = summarise(base)
        s["tol"] = {f"{t:g}": summarise(classed(rw, t)) for t in TOL_SENS_M}
        s["u"], s["d"] = pct(base.u_m.to_numpy()), pct(base.d_m.to_numpy())
        if ref is not None:
            s["delta"] = delta(base, ref)
        return s, base, rw

    # ---- reproduce Addendum 29 on the stored channel sets
    tabs: dict[str, pd.DataFrame] = {}
    summ: dict[str, dict[str, Any]] = {}
    raws: dict[str, list[dict[str, Any]]] = {}
    for k in ROWS_BESIDE:
        summ[k], tabs[k], raws[k] = full(stored[k], tabs.get("OBS"))
        o = ph29[(ph29.model == k) & (ph29.threshold == "C_star")].set_index("pick_id").reindex(ids)
        assert np.allclose(o.p_m.to_numpy(), tabs[k].p_m.to_numpy(), equal_nan=True) and np.array_equal(o["class"].to_numpy(), tabs[k]["class"].to_numpy()), f"{k}: the Addendum 29 table is not reproduced"
        assert summ[k]["counts"] == sc29["models"][k]["counts"], k
        if k != "OBS":
            assert abs(summ[k]["delta"]["median"] - sc29["delta"][k]["median"]) < 1e-9 and summ[k]["delta"]["bands"] == sc29["delta"][k]["bands"], k
    print(f"the stored Addendum 29 rows are reproduced exactly ({', '.join(ROWS_BESIDE)}) [{time.time() - t0:.0f} s]", flush=True)

    def h1(mm: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
        ex = {"UL_10": mm["share_1"] - ref["share_1"]}
        for t in TOL_SENS_M:
            ex[f"UL_{t:g}"] = mm["tol"][f"{t:g}"]["share_1"] - ref["tol"][f"{t:g}"]["share_1"]
        return {"class1": mm["counts"]["1"], "class1_ref": ref["counts"]["1"], "share_1": mm["share_1"], "share_1_ref": ref["share_1"], "excess": ex, "margin": H1_MARGIN, "holds": bool(ex["UL_10"] >= H1_MARGIN),
                "holds_at_every_tolerance": bool(all(v >= H1_MARGIN for v in ex.values()))}

    # ---- the new model
    s_new, t_new, _rw = full(masks[scored], tabs["OBS"])
    s_next, t_next, _rw2 = full(next_mask, tabs["OBS"])
    by_pass = []
    for k in sorted(masks):
        s, _t, _r = full(masks[k], tabs["OBS"])
        by_pass.append({"pass": k, "n_mask": int(masks[k].sum()), "counts": s["counts"], "p_median": s["p"]["median"], "delta_median": s["delta"]["median"], "within_10": s["delta"]["bands"]["10"]["within"],
                        "within_5": s["delta"]["bands"]["5"]["within"], "within_15": s["delta"]["bands"]["15"]["within"], "n_no_channel": s["n_no_channel"]})
        print(f"pass {k}: classes {s['counts']}; p median {s['p']['median']:+.1f}; Delta median {s['delta']['median']:+.1f}, within 10 m {s['delta']['bands']['10']['within']}", flush=True)
    out: dict[str, Any] = {"scored_pass": scored, "status": rec["status"], "C_star": C, "tol_m": TOL_M, "plain": PLAIN | {RUN_NAME: PLAIN_NAME}, "models": {k: summ[k] for k in ROWS_BESIDE} | {RUN_NAME: s_new},
                           "next_network": s_next | {"n_mask": int(next_mask.sum()), "n_heads_rule": ms["n_heads"], "n_removed_min_area": int(next_cut.sum()),
                                                      "change_from_scored": float((next_mask ^ masks[scored]).sum() / max(int(masks[scored].sum()), 1))}, "by_pass": by_pass}
    out["readings"] = {"L3": h1(s_new, summ["OBS"]), "L3_next_network": h1(s_next, summ["OBS"]),
                       "P2": {"median_delta_m": s_new["delta"]["median"], "q25": s_new["delta"]["q25"], "q75": s_new["delta"]["q75"], "within_5": s_new["delta"]["bands"]["5"]["within"],
                              "within_10": s_new["delta"]["bands"]["10"]["within"], "within_15": s_new["delta"]["bands"]["15"]["within"], "n": s_new["delta"]["n"],
                              "beside": {k: {"median_delta_m": summ[k]["delta"]["median"], "within_10": summ[k]["delta"]["bands"]["10"]["within"]} for k in ("AD1", "SCF", "NL1")}}}
    frames = [tabs[k].assign(model=k) for k in ROWS_BESIDE] + [t_new.assign(model=RUN_NAME), t_next.assign(model=RUN_NAME + "_next")]
    per = pd.concat(frames, ignore_index=True)
    ref_p = tabs["OBS"].set_index("pick_id").p_m
    per["delta_m"] = per.p_m.to_numpy() - ref_p.reindex(per.pick_id).to_numpy()
    per.to_parquet(out_path("score", "per_hollow.parquet"), index=False)

    # ---- 2. the Addendum 31 band count (a31_fig4.main's reading, unchanged)
    from a27_common import head_cell, table1
    from a27_heads import box_origin, lidar_b
    Lb = lidar_b(B_STAR)
    A12, S12 = Lb["A"], Lb["S"]
    fr0, fc0 = box_origin(dom)
    Rb = (fr0 + np.arange(ny)) // B_STAR - Lb["R0"]
    Cb = (fc0 + np.arange(nx)) // B_STAR - Lb["C0"]

    def read(r: int, c: int) -> tuple[float, float]:
        hr, hc = head_cell(A12, int(Rb[r]), int(Cb[c]))
        s = float(S12[hr, hc])
        return float(A12[hr, hc]), (max(s, 0.0) if np.isfinite(s) else 0.0)

    prow = []
    for p in ids:
        a, s = read(int(f.row[p]), int(f.col[p]))
        prow.append({"row": "heads", "pick_id": p, "A": a, "S": s, "has_start": True})
    for code in ROWS_BESIDE + [RUN_NAME, RUN_NAME + "_next"]:
        d = per[per.model == code].set_index("pick_id")
        for p in ids:
            r, c = int(d.row[p]), int(d.col[p])
            has = r >= 0 and not bool(d.no_channel[p])
            a, s = read(r, c) if has else (np.nan, np.nan)
            prow.append({"row": code, "pick_id": p, "A": a, "S": s, "has_start": has})
    pts = pd.DataFrame(prow)
    pts["T"] = pts.A * pts.S ** 2
    pts.to_parquet(out_path("score", "points.parquet"), index=False)
    t1 = table1()
    T1 = t1["A"] * t1["tan"] ** 2
    lo1, hi1 = (float(x) for x in np.percentile(T1, (5.0, 95.0)))
    width = hi1 / lo1
    med_h = float(np.median(pts[pts.row == "heads"]["T"].to_numpy()))
    lo2, hi2 = med_h / np.sqrt(width), med_h * np.sqrt(width)

    def count(v: np.ndarray, lo: float, hi: float) -> dict[str, int]:
        fin = np.isfinite(v)
        return {"inside": int(np.sum(fin & (v >= lo) & (v <= hi))), "below": int(np.sum(fin & (v < lo))), "above": int(np.sum(fin & (v > hi)))}

    names = {"heads": "The 67 mapped heads"} | PLAIN | {RUN_NAME: PLAIN_NAME, RUN_NAME + "_next": PLAIN_NAME + " (the network found on the scored surface)"}
    bands: dict[str, Any] = {"table1_band": [lo1, hi1], "width": width, "centred_band": [lo2, hi2], "median_heads": med_h, "median_table1": float(np.median(T1)), "rows": {}}
    md = ["| points | inside M&D's Table 1 band | below it | above it | inside the same-width band centred on the mapped heads | below it | above it | zero slope (under 0.005) | no channel within 300 m |", "|---|---|---|---|---|---|---|---|---|"]
    for code in ["heads"] + ROWS_BESIDE + [RUN_NAME, RUN_NAME + "_next"]:
        q = pts[pts.row == code]
        v = q["T"].to_numpy()
        a, b = count(v, lo1, hi1), count(v, lo2, hi2)
        zero = q[q.has_start & (q.S < S_FLAT)].pick_id.tolist()
        none = q[~q.has_start].pick_id.tolist()
        bands["rows"][code] = {"name": names[code], "n": 67, "table1": a, "centred": b, "zero_slope_heads": [int(x) for x in zero], "no_channel_heads": [int(x) for x in none], "median_T": float(np.nanmedian(v)),
                               "median_A": float(np.nanmedian(q.A)), "median_S": float(np.nanmedian(q.S))}
        md.append(f"| {names[code]} | {a['inside']} ({a['inside'] / 67:.2f}) | {a['below']} | {a['above']} | {b['inside']} ({b['inside'] / 67:.2f}) | {b['below']} | {b['above']} | {len(zero)} | {len(none)} |")
    t31 = load_json(os.path.join(os.environ["LEMCVT_RESULTS"], A31_RUN, "fig4", "table.json"))
    assert abs(t31["table1_band"][0] - lo1) < 1e-9 and abs(t31["centred_band"][1] - hi2) < 1e-9
    for code in ["heads"] + ROWS_BESIDE:
        assert t31["rows"][code]["table1"] == bands["rows"][code]["table1"] and t31["rows"][code]["centred"] == bands["rows"][code]["centred"], f"{code}: the Addendum 31 row is not reproduced"
    print(f"the stored Addendum 31 rows are reproduced exactly [{time.time() - t0:.0f} s]", flush=True)
    dump(json_ready(bands), out_path("score", "bands.json"))
    open(out_path("score", "bands.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)

    # ---- 3. the 1 m D8 area at the upper ends of the networks
    A = dom["A"]
    areas: dict[str, Any] = {"mapped_heads_head_cell": pct(f.head_cell_area_m2.to_numpy(dtype=float)), "A_min_m2": am}
    for code, m in [(k, stored[k]) for k in ROWS_BESIDE if k != "AD1"] + [(RUN_NAME, masks[scored]), (RUN_NAME + "_next", next_mask), (RUN_NAME + "_pass0", masks[0])]:
        tops = channel_tops(m, dom)
        inp = poly.ravel()[tops]
        a_all, a_in = A.ravel()[tops], A.ravel()[tops[inp]]
        areas[code] = {"n_tops": int(tops.size), "n_tops_study_area": int(inp.sum()), "domain": pct(a_all), "study_area": pct(a_in), "share_under_1p05_A_min_study_area": float(np.mean(a_in < 1.05 * am)) if a_in.size else None,
                       "share_under_A_min_study_area": float(np.mean(a_in < am)) if a_in.size else None}
        print(f"upper ends, {code}: {tops.size} ({int(inp.sum())} inside the study area); 1 m D8 area median {areas[code]['study_area']['median']:.0f} m2 "
              f"({areas[code]['study_area']['q25']:.0f} to {areas[code]['study_area']['q75']:.0f}) inside the study area", flush=True)
    out["head_areas"] = areas
    dump(json_ready(out), out_path("score", "score.json"))
    r3, p2 = out["readings"]["L3"], out["readings"]["P2"]
    print(f"L-3 (too high): {r3['class1']} of 67 against the real landscape's {r3['class1_ref']}; excess {r3['excess']['UL_10']:+.2f} (needs {H1_MARGIN}); {'holds' if r3['holds'] else 'does not hold'}", flush=True)
    print(f"P-2: median Delta {p2['median_delta_m']:+.1f} m ({p2['q25']:+.1f} to {p2['q75']:+.1f}); within 5 / 10 / 15 m: {p2['within_5']} / {p2['within_10']} / {p2['within_15']} of {p2['n']} [{time.time() - t0:.0f} s]", flush=True)
    _ = (nr, nc, good)


if __name__ == "__main__":
    main()
