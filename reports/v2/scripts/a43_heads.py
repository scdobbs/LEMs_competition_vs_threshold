#!/usr/bin/env python3
"""Addendum 43, Part C (Tennessee Valley only): where does the mixed model with nonlinear creep start its channels?
Stored surfaces only; no solve.

The head rule (area x slope2 of at least 876 m2 on 12 m blocks, unsnapped) is applied to each surface exactly as
a40c_measure.py's measure 3 did for the linear mixed model on the coarser grids: the surface is brought to the 1 m lattice
(bilinear; a 1 m surface as it is), a27_heads.mask_from_surface gives the heads, and the heads inside the study area are kept.
For each head set:
  - distance from the divide: the longest upslope D8 path on the lidar's 12 m block grid at the head's block
    (a40c_measure.path_lengths);
  - drainage area and slope: the head's 12 m block on the surface itself (a27_common.md_products; a35e_heads_final's unsnapped
    reading, the one Figure B draws);
  - hit rate, accuracy and F at 50 m against the 67 mapped heads along the lidar's flow paths (a33_common.FlowDistance,
    a33b_hitrate.rates, a34c_heads.fscore);
  - the share of the field heads' density enclosed by the contour through the median (a35e_heads_final.field_density).
First the linear mixed model's stored medians are reproduced (34, 34, 24, 24 m at 1, 2, 4, 8 m; at 1 m also 320 heads, 720 m2,
1.27 and F 0.11); exit 1 if not.
Surfaces: linear creep <A36 run>/fit/dx<d>_plain.npy; nonlinear creep <A42 run>/solve/NLAD_dx<d>_last.npz where the record says
S_c 0.50 was reached.
Output <run>/heads/{heads.json, heads.npz}.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a43_common import (  # noqa: E402
    AD_HEAD_MEDIANS,
    HEAD_B,
    HEAD_C,
    STORED_HEADS,
    Ledger,
    c36,
    dump,
    json_ready,
    load_json,
    out_path,
    rpath,
    slurm_record,
)


def main() -> None:
    from a24_common import load_box
    from a26_measures import resample_to_1m
    from a27_common import md_products
    from a27_heads import mask_from_surface
    from a28_common import B_STAR, c_star
    from a29_hollow import load_a28_field
    from a33_common import FlowDistance
    from a33b_hitrate import N_MAPPED, rates
    from a34c_heads import fscore
    from a35e_heads_final import field_density
    from a40c_measure import path_lengths, stats
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("heads", "x")))
    led = Ledger("heads")
    print("ESTIMATE a43_heads: 12 m block routing of up to 9 surfaces on the 1 m domain, 6 bilinear resamplings, 9 flow-distance matrices: about 8 min on 2 CPUs = 0.3 core-h.", flush=True)
    b = int(B_STAR)
    C = c_star()
    assert b == HEAD_B and abs(C - HEAD_C) < 0.05, (b, C)
    dom = load_box()
    ny, nx = dom["shape"]
    domain = dom["domain"]
    poly = (dom["poly"] & domain).ravel()
    hj = load_json(rpath("A35_RUN", "heads", "heads.json"))
    off = tuple(int(q) for q in hj["off"])
    P_lid = md_products(np.where(domain, dom["Z"], np.nan)[off[0]:, off[1]:], b)
    PL = path_lengths(P_lid)["longest"]
    nyb, nxb = PL.shape
    f, _fz = load_a28_field()
    mapped = f.head_cell_row.to_numpy(dtype=np.int64) * nx + f.head_cell_col.to_numpy(dtype=np.int64)
    assert mapped.size == N_MAPPED
    fd = FlowDistance(dom, mapped)
    fdn = field_density()

    def one(Z: np.ndarray, G: dict[str, Any], d: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        Z1 = Z if d == 1 else resample_to_1m(np.where(G["valid"], Z, np.nan), G, dom)
        Zd = np.where(domain, Z1, np.nan)
        res = mask_from_surface(Zd, dom, b, C)
        tops = res["seed_rows"].astype(np.int64) * nx + res["seed_cols"]
        heads = tops[poly[tops]]
        R, Cc = (heads // nx - off[0]) // b, (heads % nx - off[1]) // b
        ok = (R >= 0) & (Cc >= 0) & (R < nyb) & (Cc < nxb)
        assert ok.all()
        dist = PL[R, Cc]
        P = md_products(Zd[off[0]:, off[1]:], b)
        A, S = P["A"][R, Cc], P["S"][R, Cc]
        fin = np.isfinite(A) & np.isfinite(S)
        q: dict[str, Any] = {"dx": d, "n_heads": int(heads.size), "n_heads_whole_domain": int(tops.size), "n_nan_1m_in_domain": int((domain & ~np.isfinite(Z1)).sum()), "distance": stats(dist),
                             "n_no_slope": int((~fin).sum())}
        if heads.size:
            aq = [float(x) for x in np.percentile(A[fin], [25, 50, 75])]
            sq = [float(x) for x in np.percentile(S[fin], [25, 50, 75])]
            Dm = fd.matrix(heads).astype(np.float32).astype(float)
            rt = rates(Dm)
            for r_ in rt.values():
                r_["F"] = fscore(r_["hit_rate"], r_["accuracy"])
            enc = fdn["enclosed"](aq[1], sq[1])
            q.update({"area_q": aq, "slope_q": sq, "T_median": float(np.median(A[fin] * np.where(S[fin] > 0, S[fin], 0.0) ** 2)), "rates": rt, "F50": rt["50"]["F"], "enclosed": enc,
                      "density_class": "inside 50 %" if enc <= 0.50 else ("inside 75 %" if enc <= 0.75 else ("inside 95 %" if enc <= 0.95 else "outside 95 %"))})
        return q, {"heads": heads, "area": A, "slope": S, "distance": dist}

    rec: dict[str, Any] = {"C_star": C, "block_m": b, "off": list(off), "stored_1m_rows": {k: dict(zip(("name", "n", "area", "slope", "distance", "F50"), val, strict=True)) for k, val in STORED_HEADS.items()}, "linear": {}, "nonlinear": {},
                           "lidar_grids": {}}
    arr: dict[str, np.ndarray] = {}
    for d in (1, 2, 4, 8):
        G = c36.load_grid(d)
        q, a_ = one(np.load(rpath("A36_RUN", "fit", f"dx{d}_plain.npy")).astype(float), G, d)
        rec["linear"][str(d)] = q
        arr |= {f"AD_{d}_{k}": val for k, val in a_.items()}
        print(f"mixed model, linear creep, {d} m: {q['n_heads']} heads; distance {q['distance']['median']:.0f} m ({q['distance']['q25']:.0f} to {q['distance']['q75']:.0f}); area {q.get('area_q')}; slope {q.get('slope_q')}; "
              f"F at 50 m {q.get('F50')}; enclosed {q.get('enclosed')} [{time.time() - t0:.0f} s]", flush=True)
    med = {d: rec["linear"][str(d)]["distance"]["median"] for d in (1, 2, 4, 8)}
    l1 = rec["linear"]["1"]
    rec["check"] = {"distance_medians": med, "expected": AD_HEAD_MEDIANS, "distance_ok": bool(all(round(med[d]) == AD_HEAD_MEDIANS[d] for d in med)),
                    "at_1m": {"n": l1["n_heads"], "area": l1["area_q"][1], "slope": l1["slope_q"][1], "F50": l1["F50"]},
                    "at_1m_ok": bool(l1["n_heads"] == 320 and round(l1["area_q"][1]) == 720 and round(l1["slope_q"][1], 2) == 1.27 and round(l1["F50"], 2) == 0.11)}
    print("CHECK against the stored linear mixed rows:", rec["check"], flush=True)
    if not (rec["check"]["distance_ok"] and rec["check"]["at_1m_ok"]):
        dump(json_ready(rec), out_path("heads", "heads.json"))
        print("STOP: the stored medians of the linear mixed model are not reproduced", flush=True)
        sys.exit(1)
    for d in (8, 4, 2, 1):
        jp, lp = rpath("A42_RUN", "solve", f"NLAD_dx{d}.json"), rpath("A42_RUN", "solve", f"NLAD_dx{d}_last.npz")
        r = load_json(jp) if os.path.exists(jp) else {}
        if not (r.get("reached_target") and os.path.exists(lp)):
            rec["nonlinear"][str(d)] = {"dx": d, "state": r.get("status", "not run"), "measured": False}
            print(f"mixed model, nonlinear creep, {d} m: not at S_c 0.50 ({r.get('status', 'not run')}); not measured", flush=True)
            continue
        L = np.load(lp)
        assert abs(float(L["S_c"]) - 0.5) < 1e-12
        G = c36.load_grid(d)
        q, a_ = one(L["Z"].astype(float), G, d)
        q["measured"] = True
        rec["nonlinear"][str(d)] = q
        arr |= {f"NLAD_{d}_{k}": val for k, val in a_.items()}
        print(f"mixed model, nonlinear creep, {d} m: {q['n_heads']} heads; distance {q['distance']['median']} m ({q['distance'].get('q25')} to {q['distance'].get('q75')}); area {q.get('area_q')}; slope {q.get('slope_q')}; "
              f"F at 50 m {q.get('F50')}; enclosed {q.get('enclosed')} ({q.get('density_class')}) [{time.time() - t0:.0f} s]", flush=True)
    for d in (2, 4, 8):                                              # added: the lidar of each grid through the same steps
        G = c36.load_grid(d)
        q, _a = one(G["Z"], G, d)
        rec["lidar_grids"][str(d)] = q
        print(f"lidar of the {d} m grid: {q['n_heads']} heads; distance {q['distance']['median']:.0f} m; area {q.get('area_q')}; slope {q.get('slope_q')}; F at 50 m {q.get('F50')}; enclosed {q.get('enclosed')} [{time.time() - t0:.0f} s]", flush=True)
    done = [d for d in (1, 2, 4, 8) if rec["nonlinear"][str(d)].get("measured")]
    rec["finest_nonlinear_grid"] = done[0] if done else None
    rec["wall_s"] = time.time() - t0
    dump(json_ready(rec), out_path("heads", "heads.json"))
    np.savez_compressed(out_path("heads", "heads.npz"), **arr)
    led.tick()
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
