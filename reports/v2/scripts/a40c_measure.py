#!/usr/bin/env python3
"""Addendum 40, paste a40-3: Tennessee Valley, how much unchanneled ground does each model leave between the divide and its
channels? Post-processing only; stored surfaces and stored head sets; no solve.

Head sets (the scorecard section 3.4 / paper Figure B sets, <A35 run>/a35e/final.npz, checked against the paste's counts):
  LID 98 (the area x slope2 rule on the lidar), NL71 45 (nonlinear split, own network), LS71 436 (linear split, own network),
  AD 320 (plain AD), ADP 306 (AD under the Peclet rule, report only); the 67 mapped heads (version 2); M&D (1989) Table 1.

Measure 1: for each head, the longest upslope D8 path (centre to centre) from the head's 12 m block to a block with no donor, on
the lidar's 12 m block grid (a27_common.md_products on the head rule's lattice). Variants: (a) following the largest-area donor;
(b) on each model's own 12 m surface.
Measure 2: along the a40-1 axis of each mapped hollow, extended 300 m below the head line on the smoothed D8, the distance from
the divide to the first axis point that has a channel cell within 5 m and keeps one for the next 5 m of axis.
Measure 3: the same head rule on the 1, 2, 4, 8 m surfaces of plain AD, the nonlinear split control and the lidar, each brought
to the 1 m lattice first (bilinear; the 1 m surfaces as they are), then measure 1.

Choices made in applying the paste (listed in the report's appendix):
  - Model and rule-made heads are read at the 12 m block that holds the head's 1 m cell (no snap). A mapped head is read at the
    largest-area block of the 3 x 3 blocks around the block that holds the mapped point (a27_common.head_cell, the Addendum 21
    rule). The Figure B code path has no mapped-head set, so this is the paste's rule applied with the repo's function.
  - Measure 2 channel cells: every 1 m cell at or downstream (lidar 1 m D8) of a surface's heads over the whole domain (the
    stored <k>_tops; for the nonlinear split the stored network after the minimum-area rule). The count of hollows that change
    when only the study-area heads are used is reported. Mapped heads are not a channel surface: their distance is the axis
    length from the divide to the head line.
  - AD under its own rule (report only): channel cells are the cells of the 1 m plain AD surface with incision K0 A^m S at
    least half of U.
  - Measure 3, nonlinear split control: heads as the nonlinear split's are defined (the rule's network less cells under 983 m2,
    then the cells no channel cell drains into); the rule alone is reported beside it.
Outputs <A40C run>/measure.json, tables.md, per_hollow.md, arrays.npz.
usage: a40c_measure.py [--estimate]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("A34C_RUN", "20261208T203543Z_a34c_ttv_K_D_scorecard")
os.environ.setdefault("A35_RUN", "20261210T183455Z_a35_ttv_slope_area_heads_map")
from a40_measure import SPACINGS, build_geometry, c36, dump, json_ready, rpath, slurm_record  # noqa: E402

N_EXPECT = {"LID": 98, "NL71": 45, "LS71": 436, "AD": 320, "ADP": 306}
NAMES = {"MD": "Montgomery and Dietrich (1989), Table 1", "mapped": "Mapped heads (67)", "LID": "Real landscape (the rule on the lidar)", "NL71": "Nonlinear split, own network", "LS71": "Linear split, own network",
         "AD": "Plain AD", "ADP": "Plain AD, Péclet head rule (report only)", "ADown": "Plain AD, incision at least half of uplift (report only)"}
B = 12
NEAR_M = 5.0
STAY_M = 5.0
BELOW_M = 300.0
ABOVE_M = 10.0
MD_CSV = os.path.join(os.environ.get("LEMCVT_RESULTS", "/home/groups/hilley/lemcvt_results"), "20261118T185206Z_a16_tile_finish", "md_georef", "md1989_table1.csv")


def outc(*parts: str) -> str:
    from a23_common import RESULTS_ROOT
    rid = os.environ.get("A40C_RUN")
    if not rid:
        raise SystemExit("A40C_RUN is not set")
    p = os.path.join(RESULTS_ROOT, rid, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def stats(v: Any) -> dict[str, Any]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "median": None}
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(v.size), "median": float(q[2]), "q25": float(q[1]), "q75": float(q[3]), "p5": float(q[0]), "p95": float(q[4]), "share_under_50m": float((v < 50.0).mean()), "n_zero": int((v == 0).sum())}


def path_lengths(P: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """On a 12 m block grid: the longest upslope D8 path to a block with no donor, and the path up the largest-area donors."""
    from a21_common import max_area_donor, receiver_flat
    A, FD = P["A"], P["FD"]
    nyb, nxb = A.shape
    recv = receiver_flat(FD)
    af = A.ravel()
    ok = np.isfinite(af)
    recv = np.where(ok, recv, -1)
    recv[(recv >= 0) & ~ok[np.clip(recv, 0, None)]] = -1
    order = np.argsort(np.where(ok, af, np.inf), kind="stable")
    order = order[ok[order]]
    L = np.zeros(af.size)
    for c in order.tolist():
        r = int(recv[c])
        if r >= 0:
            d = L[c] + B * float(np.hypot(c // nxb - r // nxb, c % nxb - r % nxb))
            if d > L[r]:
                L[r] = d
    best = max_area_donor(np.where(ok.reshape(A.shape), A, np.nan), FD)
    Ld = np.zeros(af.size)
    for c in order.tolist():
        b_ = int(best[c])
        if b_ >= 0 and ok[b_]:
            Ld[c] = Ld[b_] + B * float(np.hypot(c // nxb - b_ // nxb, c % nxb - b_ % nxb))
    L[~ok], Ld[~ok] = np.nan, np.nan
    return {"longest": L.reshape(A.shape), "donor": Ld.reshape(A.shape)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    if ap.parse_args().estimate:
        print("ESTIMATE a40c: post-processing only. The 12 m block routing of about 16 surfaces on the 1 m domain (a few seconds each), 9 bilinear resamplings, the 1 m AD stencils (15 s), "
              "67 axes x 7 channel sets, one figure: about 6 min on 2 CPUs = 0.2 core-hours; job limit 30 min (1 core-hour); stop and report at 5.", flush=True)
        return
    t0 = time.time()
    slurm_record(os.path.dirname(outc("x")))
    from a21_common import mask_from_entries
    from a24_common import load_box, path_1m
    from a26_measures import resample_to_1m
    from a27_common import head_cell, md_products
    from a27_heads import mask_from_surface
    from a28_common import B_STAR, c_star, heads_v2, unpack
    from a32_common import apply_min_area
    from a33_common import channel_tops
    from a35_compute import surfaces
    from scipy.ndimage import distance_transform_edt
    assert int(B_STAR) == B
    C = c_star()
    fv = c36.field_values()
    K0, U = fv["K0"], c36.U
    am = (fv["ks"] / 0.50) ** (1.0 / c36.M)
    dom = load_box()
    ny, nx = dom["shape"]
    x0, y1 = dom["x0"], dom["y1"]
    domain = dom["domain"]
    poly = (dom["poly"] & domain).ravel()
    a35 = lambda *p: rpath("A35_RUN", *p)  # noqa: E731
    hz = np.load(a35("a35e", "final.npz"))
    hs = np.load(a35("heads", "heads.npz"))
    from a23_common import load_json
    off = tuple(int(v) for v in load_json(a35("heads", "heads.json"))["off"])
    heads = {k: hz[f"{k}_heads"].astype(np.int64) for k in N_EXPECT}
    counts = {k: int(v.size) for k, v in heads.items()}
    assert counts == N_EXPECT, f"head counts differ from the paste: {counts}"
    print(f"head counts as the paste: {counts}; block lattice offset {off}; C* {C:.2f}; A_min {am:.1f} [{time.time() - t0:.0f} s]", flush=True)
    with open(MD_CSV) as fh:
        md_len = np.array([float(r["source_basin_length_m"]) for r in csv.DictReader(fh)])
    assert md_len.size == 63

    Zs = surfaces(dom)                                             # LID, AD (Addendum 25 AD_f35_25 = Addendum 36 plain), LS71, NL71
    Ps = {k: md_products(np.where(domain, Zs[k], np.nan)[off[0]:, off[1]:], B) for k in ("LID", "AD", "LS71", "NL71")}
    PL = {k: path_lengths(P) for k, P in Ps.items()}
    nyb, nxb = Ps["LID"]["A"].shape

    def blocks(cells: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        R, Cc = (cells // nx - off[0]) // B, (cells % nx - off[1]) // B
        ok = (R >= 0) & (Cc >= 0) & (R < nyb) & (Cc < nxb)
        return np.clip(R, 0, nyb - 1), np.clip(Cc, 0, nxb - 1), ok

    def read(cells: np.ndarray, grid: str, which: str) -> np.ndarray:
        R, Cc, ok = blocks(cells)
        return np.where(ok, PL[grid][which][R, Cc], np.nan)

    # mapped heads: the 3 x 3 block search on the lidar's 12 m area
    hv = heads_v2()
    mr = np.array([int(np.floor(y1 - h["y"])) for h in hv])
    mc = np.array([int(np.floor(h["x"] - x0)) for h in hv])
    mR, mC, mok = blocks(mr.astype(np.int64) * nx + mc)
    assert mok.all()
    mapped_blocks = np.array([head_cell(Ps["LID"]["A"], int(r), int(c)) for r, c in zip(mR, mC, strict=True)])
    moved = int(np.sum((mapped_blocks[:, 0] != mR) | (mapped_blocks[:, 1] != mC)))

    rec: dict[str, Any] = {"fixed": {"U": U, "K0": K0, "D": c36.D, "C_star": C, "A_min": am, "block_m": B, "off": list(off)}, "head_counts": counts, "m1": {}, "m2": {}, "m3": {}}
    arr: dict[str, np.ndarray] = {"MD": md_len}
    # ---- measure 1
    m1: dict[str, Any] = {"MD": {"name": NAMES["MD"], "longest_lidar_grid": stats(md_len)}}
    q = {"name": NAMES["mapped"], "n_moved_by_3x3": moved}
    for which in ("longest", "donor"):
        v = PL["LID"][which][mapped_blocks[:, 0], mapped_blocks[:, 1]]
        q[f"{which}_lidar_grid"] = stats(v)
        arr[f"mapped_{which}"] = v
    v0 = PL["LID"]["longest"][mR, mC]
    q["longest_lidar_grid_own_block"] = stats(v0)
    m1["mapped"] = q
    for k in ("LID", "NL71", "LS71", "AD", "ADP"):
        own = "AD" if k == "ADP" else k
        q = {"name": NAMES[k], "n_outside_lattice": int((~blocks(heads[k])[2]).sum())}
        for which in ("longest", "donor"):
            v = read(heads[k], "LID", which)
            q[f"{which}_lidar_grid"] = stats(v)
            arr[f"{k}_{which}"] = v
            q[f"{which}_own_grid"] = stats(read(heads[k], own, which))
        m1[k] = q
    ref = m1["LID"]["longest_lidar_grid"]["median"]
    for k, q in m1.items():
        q["median_over_real_landscape"] = q["longest_lidar_grid"]["median"] / ref
        print(f"measure 1 {k}: n {q['longest_lidar_grid']['n']}, median {q['longest_lidar_grid']['median']:.0f} m ({q['longest_lidar_grid']['q25']:.0f} to {q['longest_lidar_grid']['q75']:.0f}), "
              f"{q['median_over_real_landscape']:.2f} x the real landscape's [{time.time() - t0:.0f} s]", flush=True)
    rec["m1"] = m1

    # ---- measure 2
    geo = build_geometry(dom)
    FDs = np.load(rpath("A24_RUN", "parta", "parta.npz"))["FD1_smoothed6"]
    A1, FD1 = np.where(domain, dom["A"], np.nan), dom["FD"]

    def downstream(cells: np.ndarray) -> np.ndarray:
        return mask_from_entries(cells // nx, cells % nx, A1, FD1) & domain

    chan: dict[str, np.ndarray] = {}
    chan_poly: dict[str, np.ndarray] = {}
    for k in ("LID", "LS71", "AD"):
        chan[k] = downstream(hs[f"{k}_tops"].astype(np.int64))
        chan_poly[k] = downstream(heads[k])
        assert np.array_equal(chan[k], unpack(hs[f"{k}_mask_bits"], (ny, nx))), f"{k}: the stored network is not reproduced from its heads"
    chan["NL71"] = unpack(hs["NL71_mask_bits"], (ny, nx))
    chan_poly["NL71"] = downstream(heads["NL71"])
    chan["ADP"] = downstream(heads["ADP"])
    G1 = c36.load_grid(1)
    ops = c36.Operators(G1)
    Zad = np.load(rpath("A36_RUN", "fit", "dx1_plain.npy")).astype(float)
    co = c36.coefficients("plain", G1, K0, {})
    inc = ops.to_grid(-co["cK"][ops.rj, ops.ri] * (ops.M_adv0 @ Zad[ops.rj, ops.ri]))
    chan["ADown"] = G1["valid"] & (inc >= 0.5 * U)
    del ops
    near = {k: distance_transform_edt(~m) <= NEAR_M + 1e-9 for k, m in chan.items()}
    near_poly = {k: distance_transform_edt(~m) <= NEAR_M + 1e-9 for k, m in chan_poly.items()}
    print(f"measure 2 channel sets: {({k: int(m.sum()) for k, m in chan.items()})}; share of the domain within 5 m of a channel cell: {({k: round(float(m[domain].mean()), 3) for k, m in near.items()})} [{time.time() - t0:.0f} s]", flush=True)
    rows: list[dict[str, Any]] = []
    for pid, g in geo.items():
        ax = g["axis_xy"][::-1]                                   # from the divide down to the head line
        d = g["L_div"] - g["axis_s"][::-1]
        r = np.floor(y1 - ax[:, 1]).astype(int)
        c = np.floor(ax[:, 0] - x0).astype(int)
        cells, dd = path_1m(FDs, int(r[-1]), int(c[-1]), max_m=BELOW_M)
        r = np.concatenate([r, cells[1:, 0].astype(int)])
        c = np.concatenate([c, cells[1:, 1].astype(int)])
        d = np.concatenate([d, g["L_div"] + dd[1:]])
        row: dict[str, Any] = {"pick_id": pid, "L_div": g["L_div"], "below_m": float(dd[-1])}

        def first(nm: np.ndarray) -> float | None:
            f_ = nm[r, c]
            for i in np.flatnonzero(f_).tolist():
                if d[-1] - d[i] < STAY_M - 1e-9:
                    break
                j = int(np.searchsorted(d, d[i] + STAY_M + 1e-9))
                if f_[i:j].all():
                    return float(d[i])
            return None

        for k in near:
            row[k] = first(near[k])
        for k in near_poly:
            row[f"{k}_poly"] = first(near_poly[k])
        rows.append(row)
    m2: dict[str, Any] = {"mapped": {"name": NAMES["mapped"], "length": stats([r_["L_div"] for r_ in rows])}}
    for k in ("LID", "NL71", "LS71", "AD", "ADP", "ADown"):
        v = np.array([np.nan if r_[k] is None else r_[k] for r_ in rows])
        Ld = np.array([r_["L_div"] for r_ in rows])
        ok = np.isfinite(v)
        m2[k] = {"name": NAMES[k], "n_no_channel": int((~ok).sum()), "length": stats(v), "ratio": stats(v[ok] / Ld[ok]), "n_above_head_by_over_10m": int((v[ok] < Ld[ok] - ABOVE_M).sum()),
                 "n_below_head_by_over_10m": int((v[ok] > Ld[ok] + ABOVE_M).sum()), "n_within_10m": int((np.abs(v[ok] - Ld[ok]) <= ABOVE_M).sum()),
                 "n_changed_with_study_area_heads_only": int(sum((r_[k] != r_[f"{k}_poly"]) for r_ in rows)) if f"{k}_poly" in rows[0] else None}
        print(f"measure 2 {k}: no channel {m2[k]['n_no_channel']}; median length {m2[k]['length']['median']}; median ratio {m2[k]['ratio']['median']}; above the head by over 10 m {m2[k]['n_above_head_by_over_10m']}; "
              f"changed with study-area heads only {m2[k]['n_changed_with_study_area_heads_only']} [{time.time() - t0:.0f} s]", flush=True)
    rec["m2"] = m2
    rec["m2_rows"] = rows

    # ---- measure 3
    m3: dict[str, Any] = {}
    for d_ in SPACINGS:
        G = G1 if d_ == 1 else c36.load_grid(d_)
        sub = "solve2" if d_ == 1 else "solve"
        srcs = {"AD": np.load(rpath("A36_RUN", "fit", f"dx{d_}_plain.npy")).astype(float), "NSc": np.load(rpath("A37_RUN", sub, f"NSmin_dx{d_}_last.npz"))["Z"].astype(float), "LID": G["Z"]}
        for k, Z in srcs.items():
            Z1 = Z if d_ == 1 else resample_to_1m(np.where(G["valid"], Z, np.nan), G, dom)
            res = mask_from_surface(np.where(domain, Z1, np.nan), dom, B, C)
            tops = res["seed_rows"].astype(np.int64) * nx + res["seed_cols"]
            hd = tops[poly[tops]]
            q = {"n_heads": int(hd.size), "n_heads_whole_domain": int(tops.size), "longest": stats(read(hd, "LID", "longest")), "donor": stats(read(hd, "LID", "donor")), "n_nan_1m_in_domain": int((domain & ~np.isfinite(Z1)).sum())}
            if k == "NSc":
                mask, _cut = apply_min_area(res["mask"], dom, am)
                t2 = channel_tops(mask, dom)
                h2 = t2[poly[t2]]
                q = {"rule_alone": q, "n_heads": int(h2.size), "n_heads_whole_domain": int(t2.size), "longest": stats(read(h2, "LID", "longest")), "donor": stats(read(h2, "LID", "donor"))}
                hd = h2
            m3.setdefault(k, {})[str(d_)] = q
            arr[f"m3_{k}_{d_}"] = read(hd, "LID", "longest")
            print(f"measure 3 {k} at {d_} m: {q['n_heads']} heads, median {q['longest']['median']} m" + (f" (rule alone: {q['rule_alone']['n_heads']} heads, {q['rule_alone']['longest']['median']} m)" if k == "NSc" else "") + f" [{time.time() - t0:.0f} s]", flush=True)
    m3["check_1m"] = {"AD": m3["AD"]["1"]["n_heads"], "LID": m3["LID"]["1"]["n_heads"], "expected": {"AD": 320, "LID": 98}, "ok": bool(m3["AD"]["1"]["n_heads"] == 320 and m3["LID"]["1"]["n_heads"] == 98)}
    rec["m3"] = m3

    # ---- readings
    R: dict[str, Any] = {}
    mm = m1["mapped"]["longest_lidar_grid"]["median"]
    R["D0"] = {"holds": bool(max(mm / 120.0, 120.0 / mm) <= 1.5), "mapped_median": mm, "md_median": float(np.median(md_len)), "factor": mm / 120.0}
    for key, k in (("D1", "AD"), ("D2", "NL71"), ("D3", "LS71")):
        x = m1[k]["median_over_real_landscape"]
        R[key] = {"ratio": x, "holds": bool(x <= 0.5) if key == "D1" else (bool(0.67 <= x <= 1.5) if key == "D2" else bool(x < 0.67)), "median": m1[k]["longest_lidar_grid"]["median"], "real_landscape": ref,
                  "ratio_to_mapped": m1[k]["longest_lidar_grid"]["median"] / mm}
    d4 = {}
    for part, k, rule in (("AD", "AD", lambda x: x <= 0.5), ("nonlinear", "NL71", lambda x: 0.67 <= x <= 1.5)):
        q = m2[k]
        d4[part] = {"reading": "UNREADABLE" if q["n_no_channel"] > 67 / 2 else ("holds" if rule(q["ratio"]["median"]) else "fails"), "median_ratio": q["ratio"]["median"], "n_no_channel": q["n_no_channel"], "n": q["ratio"]["n"]}
    R["D4"] = d4
    ad = [m3["AD"][str(d_)]["longest"]["median"] for d_ in SPACINGS]
    li = [m3["LID"][str(d_)]["longest"]["median"] for d_ in SPACINGS]
    ra, rl = max(ad) / min(ad) if min(ad) > 0 else float("inf"), max(li) / min(li) if min(li) > 0 else float("inf")
    R["D5"] = {"reading": "HOLDS" if (ra >= 1.5 and rl < 1.25) else ("DOES NOT" if ra <= 1.25 else "MIXED"), "AD_medians": ad, "AD_change": ra, "lidar_medians": li, "lidar_change": rl,
               "control_medians": [m3["NSc"][str(d_)]["longest"]["median"] for d_ in SPACINGS]}
    rec["readings"] = R
    rec["wall_s"] = time.time() - t0
    dump(json_ready(rec), outc("measure.json"))
    np.savez_compressed(outc("arrays.npz"), **arr)

    # ---- tables
    def sm(s: dict[str, Any]) -> str:
        return "none" if s.get("median") is None else f"{s['median']:.0f} ({s['q25']:.0f} to {s['q75']:.0f})"

    md: list[str] = ["**Measure 1. Divide-to-head distance on the lidar's 12 m blocks (longest upslope path).** Meters.\n",
                     "| Heads | Number | Median (middle half) | 5th to 95th percentile | Share under 50 m | Median ÷ real landscape's | (a) largest-area donor path, median (middle half) | (b) own 12 m surface, median (middle half) |", "|---|---|---|---|---|---|---|---|"]
    for k in ("MD", "mapped", "LID", "NL71", "LS71", "AD", "ADP"):
        q = m1[k]
        s = q["longest_lidar_grid"]
        md.append(f"| {q['name']} | {s['n']} | {sm(s)} | {s['p5']:.0f} to {s['p95']:.0f} | {s['share_under_50m']:.2f} | {q['median_over_real_landscape']:.2f} | {sm(q['donor_lidar_grid']) if 'donor_lidar_grid' in q else 'n/a'} | "
                  f"{sm(q['longest_own_grid']) if 'longest_own_grid' in q else 'n/a'} |")
    md += ["", "**Measure 2. Unchanneled length along the axis of the 67 mapped hollows.** Meters from the divide.\n",
           "| Surface | Hollows with a channel | No channel | Median length (middle half) | Ratio to the mapped head's distance, median (middle half) | Channel starts over 10 m above the mapped head | within 10 m | over 10 m below |", "|---|---|---|---|---|---|---|---|"]
    md.append(f"| {NAMES['mapped']} (the axis length to the head line) | 67 | 0 | {sm(m2['mapped']['length'])} | 1 | n/a | n/a | n/a |")
    for k in ("LID", "NL71", "LS71", "AD", "ADP", "ADown"):
        q = m2[k]
        md.append(f"| {q['name']} | {q['length']['n']} | {q['n_no_channel']} | {sm(q['length'])} | {q['ratio']['median']:.2f} ({q['ratio']['q25']:.2f} to {q['ratio']['q75']:.2f}) | {q['n_above_head_by_over_10m']} | {q['n_within_10m']} | {q['n_below_head_by_over_10m']} |")
    md += ["", "**Measure 3. The same head rule on the 1, 2, 4 and 8 m surfaces.** Heads in the study area; distance as measure 1, median (middle half), meters.\n",
           "| Grid spacing (m) | Plain AD: heads | distance | Nonlinear split control: heads | distance | (rule alone: heads) | (distance) | Lidar: heads | distance |", "|---|---|---|---|---|---|---|---|---|"]
    for d_ in SPACINGS:
        a_, n_, l_ = m3["AD"][str(d_)], m3["NSc"][str(d_)], m3["LID"][str(d_)]
        md.append(f"| {d_} | {a_['n_heads']} | {sm(a_['longest'])} | {n_['n_heads']} | {sm(n_['longest'])} | {n_['rule_alone']['n_heads']} | {sm(n_['rule_alone']['longest'])} | {l_['n_heads']} | {sm(l_['longest'])} |")
    md += ["", "Readings: " + str(json_ready(R)), "", "1 m check: " + str(m3["check_1m"])]
    with open(outc("tables.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")

    def cell(v: Any) -> str:
        return "no channel" if v is None else f"{v:.0f}"

    ph = ["| Hollow | Divide to mapped head line (m) | Real landscape (m) | Nonlinear split (m) | Linear split (m) | AD (m) | AD, Péclet rule (m) | AD, incision at least half of uplift (m) |", "|---|---|---|---|---|---|---|---|"]
    for r_ in rows:
        ph.append(f"| {r_['pick_id']} | {r_['L_div']:.0f} | " + " | ".join(cell(r_[k]) for k in ("LID", "NL71", "LS71", "AD", "ADP", "ADown")) + " |")
    with open(outc("per_hollow.md"), "w") as fh:
        fh.write("\n".join(ph) + "\n")
    print("\n".join(md), flush=True)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
