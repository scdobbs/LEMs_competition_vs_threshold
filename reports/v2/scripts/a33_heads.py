#!/usr/bin/env python3
"""Addendum 33, the computation (directive sections 1 and 2). No solve.

  1. The incision-to-diffusion ratio R on the lidar's 12 m rule grid with the AD model's K and D; R_cal and the percentiles at
     the mapped heads; the R rule applied to the real landscape and to the AD surfaces at 1, 2, 4 and 8 m; the area x slope2
     rule applied to the AD surface at 1 m.
  2. The Addendum 29 scoring and the Addendum 31 band count of every row (the stored Addendum 29, 31 and 32 rows are reproduced
     first, asserted).
  3. The all-heads misfit by flow-path distance.
Rules and choices are in a33_common's docstring. Outputs <A33 run>/heads/{rules.json, ratio.npz, masks.npz, seeds.npz,
score.json, per_hollow.parquet, points.parquet, bands.json, misfit.json, head_sets.npz}.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import dump, json_ready, load_json, slurm_record  # noqa: E402
from a23_common import out_path as a23_out  # noqa: E402
from a24_common import load_box  # noqa: E402
from a26_common import load_grid  # noqa: E402
from a27_common import a26_path, a26_surface, head_cell, md_products, table1  # noqa: E402
from a27_heads import box_origin, lidar_b, mask_from_surface  # noqa: E402
from a28_bracket import classify, near, walk  # noqa: E402
from a28_common import B_STAR, LATERAL_M, NSC_SC, c_star, pct, unpack  # noqa: E402
from a29_common import DELTA_BANDS_M, TOL_M, TOL_SENS_M, a28_path  # noqa: E402
from a29_common import out_path as a29_out  # noqa: E402
from a29_hollow import load_a28_field, load_geom  # noqa: E402
from a33_common import (  # noqa: E402
    A31_RUN,
    AD_D_EXPECT,
    AD_K_OVER_K0_EXPECT,
    DELTA_REF,
    DXS,
    M1_AD_MIN_RATIO,
    M1_SPLIT_MAX_RATIO,
    PLAIN,
    R1_MAX_ABS_P_M,
    R2_MARGIN,
    REF,
    FlowDistance,
    a32_path,
    channel_tops,
    out_path,
    pair_misfit,
    ratio_products,
    seeds_and_mask,
    unbig,
)

S_FLAT = 0.005
B = B_STAR


def to_box(dom: dict[str, Any], G: dict[str, Any], Zg: np.ndarray, dx: int) -> np.ndarray:
    """A coarse surface on the 1 m box: each 1 m cell takes the value of the coarse cell that holds its centre."""
    ny, nx = dom["shape"]
    y = dom["y1"] - np.arange(ny) - 0.5
    x = dom["x0"] + np.arange(nx) + 0.5
    Rr = np.floor((G["y1"] - y) / dx).astype(int)
    Cc = np.floor((x - G["x0"]) / dx).astype(int)
    okr, okc = (Rr >= 0) & (Rr < G["shape"][0]), (Cc >= 0) & (Cc < G["shape"][1])
    out = np.full((ny, nx), np.nan)
    sub = Zg[np.clip(Rr, 0, G["shape"][0] - 1)][:, np.clip(Cc, 0, G["shape"][1] - 1)]
    out[np.ix_(okr, okc)] = sub[np.ix_(okr, okc)]
    return out


def main() -> None:
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("heads", "x")))
    dom = load_box()
    ny, nx = dom["shape"]
    C = c_star()
    C_self = float(load_json(a29_out("cself", "cself.json"))["C_self"])
    K0 = float(dom["rec"]["measured"]["K0"])
    poly = dom["poly"] & dom["domain"]
    fr0, fc0 = box_origin(dom)
    off_r, off_c = (-fr0) % B, (-fc0) % B
    f, fz = load_a28_field()
    _g, G = load_geom()
    ids = f.index.tolist()

    def products(Zs: np.ndarray) -> dict[str, np.ndarray]:
        return md_products(np.where(dom["domain"], Zs, np.nan)[off_r:, off_c:], B)

    def block(r: int, c: int) -> tuple[int, int]:
        return (int(r) - off_r) // B, (int(c) - off_c) // B

    # ---- the AD fits
    ad1 = load_json(a23_out("fits", "AD.json"))["optimum_poly"]
    assert abs(ad1["K"] / K0 - AD_K_OVER_K0_EXPECT) < 0.01 and abs(ad1["D"] - AD_D_EXPECT) < 1e-5, ad1
    fits: dict[int, dict[str, float]] = {1: {"K": float(ad1["K"]), "D": float(ad1["D"])}}
    surf: dict[int, np.ndarray] = {1: np.load(a23_out("fits", "AD_surfaces.npz"))["AD"].astype(float)}
    for dx in DXS:
        q = load_json(a26_path("fits", f"dx{dx}_AD.json"))["optimum_poly"]
        fits[dx] = {"K": float(q["K"]), "D": float(q["D"])}
        surf[dx] = to_box(dom, load_grid(dx), np.load(a26_path("fits", f"dx{dx}_AD_surface.npz"))["AD"].astype(float), dx)

    # ---- 1. R on the lidar, the calibration
    P_obs = products(dom["Z"])
    Q_obs = ratio_products(P_obs, B, fits[1]["K"], fits[1]["D"])
    per = []
    for pid in ids:
        q = f.loc[pid]
        Rb, Cb = block(q.head_cell_row, q.head_cell_col)
        per.append({"pick_id": int(pid), "block_row": Rb, "block_col": Cb, "MR": float(unbig(Q_obs["MR"][Rb, Cb])), "R": float(Q_obs["R"][Rb, Cb]), "lap": float(Q_obs["lap"][Rb, Cb]),
                    "A_block": float(P_obs["A"][Rb, Cb]), "S_block": float(P_obs["S"][Rb, Cb]), "M_AS2": float(P_obs["M"][Rb, Cb])})
    hd = pd.DataFrame(per)
    mr = hd.MR.to_numpy()
    defined = ~np.isnan(mr)
    assert defined.sum() >= 40, "too few heads with a value of R"
    q5, q25, q50, q75, q95 = (float(x) for x in np.percentile(mr[defined], (5, 25, 50, 75, 95)))
    assert np.isfinite(q25) and np.isfinite(q50) and np.isfinite(q75), "a calibration percentile is infinite"
    thr = {25.0: q25, 50.0: q50, 75.0: q75}
    R_cal = q50
    c_as2 = abs(float(np.nanmedian(hd.M_AS2)) - C_self) < 1e-6
    assert c_as2, "the head blocks do not reproduce the Addendum 29 self-calibrated threshold"
    # R on the AD model's own surface at the mapped heads (the planner's expectation)
    own: dict[int, dict[str, Any]] = {}
    Pq: dict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for dx in (1,) + DXS:
        Pm = products(surf[dx])
        Qm = ratio_products(Pm, B, fits[dx]["K"], fits[dx]["D"])
        Pq[dx] = (Pm, Qm)
        v = np.array([float(unbig(Qm["MR"][r, c])) for r, c in zip(hd.block_row, hd.block_col, strict=True)])
        scale = (fits[dx]["K"] / fits[dx]["D"]) / (fits[1]["K"] / fits[1]["D"])
        own[dx] = {"K_over_K0": fits[dx]["K"] / K0, "D": fits[dx]["D"], "scale_of_R_on_lidar": scale, "R_cal": R_cal * scale, "MR_at_heads_on_own_surface": pct(v) | {"n_undefined": int(np.isnan(v).sum())},
                   "R_cal_over_own_median": float(R_cal * scale / np.nanmedian(v)), "share_of_heads_own_MR_at_least_R_cal": float(np.mean(v[~np.isnan(v)] >= R_cal * scale))}
    inside = np.zeros(P_obs["A"].shape, dtype=bool)
    rr, cc = np.indices(P_obs["A"].shape)
    cr, cc2 = np.clip(off_r + rr * B + B // 2, 0, ny - 1), np.clip(off_c + cc * B + B // 2, 0, nx - 1)
    inside = poly[cr, cc2] & P_obs["valid"]
    np.savez_compressed(out_path("heads", "ratio.npz"), R_lidar=Q_obs["R"].astype(np.float32), MR_lidar=unbig(Q_obs["MR"]).astype(np.float64), inside=inside,
                        R_ad1=Pq[1][1]["R"].astype(np.float32), MR_ad1=unbig(Pq[1][1]["MR"]).astype(np.float64))
    rules: dict[str, Any] = {"R_cal": R_cal, "percentiles": {"p5": q5, "p25": q25, "p50": q50, "p75": q75, "p95": q95}, "n_heads_defined": int(defined.sum()), "heads_undefined": hd.pick_id[~defined].tolist(),
                             "heads_infinite": hd.pick_id[np.isposinf(mr)].tolist(), "per_head": per, "fits": {str(k): v for k, v in own.items()}, "C_star": C, "C_self": C_self,
                             "lidar_blocks_inside": {"n": int(inside.sum()), "R": pct(Q_obs["R"][inside & np.isfinite(Q_obs["R"])]), "n_R_undefined": int((inside & np.isnan(Q_obs["R"])).sum()),
                                                     "n_R_infinite": int((inside & np.isposinf(Q_obs["R"])).sum()), "MR": pct(unbig(Q_obs["MR"])[inside & np.isfinite(unbig(Q_obs["MR"]))]),
                                                     "share_MR_at_least_R_cal": float(np.mean(np.nan_to_num(Q_obs["MR"][inside], nan=-1.0) >= R_cal))}}
    print(f"R at the mapped heads (upstream maximum, lidar, AD's 1 m K and D): R_cal {R_cal:.3g}; middle half {q25:.3g} to {q75:.3g}; 5th to 95th {q5:.3g} to {q95:.3g}; {int(defined.sum())} heads; "
          f"undefined {rules['heads_undefined']}; infinite {rules['heads_infinite']} [{time.time() - t0:.0f} s]", flush=True)
    for dx, o in own.items():
        print(f"  AD at {dx} m: K/K0 {o['K_over_K0']:.2f}, D {o['D']:.5f}; R_cal {o['R_cal']:.3g}; on its own surface at the heads median {o['MR_at_heads_on_own_surface']['median']:.3g}; ratio {o['R_cal_over_own_median']:.2f}", flush=True)

    # ---- the networks
    nets: dict[str, dict[str, Any]] = {}

    def add(code: str, res: dict[str, Any], rule: str, thr_v: float | None) -> None:
        nets[code] = {"mask": res["mask"], "seeds": res["seed_rows"] * nx + res["seed_cols"], "rule": rule, "threshold": thr_v, "n_heads_rule": res["n_heads"]}

    z28 = np.load(a28_path("bracket", "masks.npz"))
    stored = {k: unpack(z28[k], dom["shape"]) for k in ("OBS", "AD1", "SCF", "NL1", "AD1_dx2", "AD1_dx4", "AD1_dx8")}
    ob = mask_from_surface(dom["Z"], dom, B, C)
    assert np.array_equal(ob["mask"], stored["OBS"]), "the real landscape's stored network is not reproduced"
    chk = seeds_and_mask(P_obs["M"], P_obs["Mdon"], C, dom, B, off_r, off_c)
    assert np.array_equal(chk["mask"], ob["mask"]) and np.array_equal(chk["seed_rows"], ob["seed_rows"]), "seeds_and_mask differs from the head rule"
    add("OBS", ob, "area x slope2", C)
    add("OBS453", mask_from_surface(dom["Z"], dom, B, C_self), "area x slope2", C_self)
    for p_, code in ((50.0, "OBSR"), (25.0, "OBSR25"), (75.0, "OBSR75")):
        add(code, seeds_and_mask(Q_obs["MR"], Q_obs["MRdon"], thr[p_], dom, B, off_r, off_c), "R", thr[p_])
    for dx in (1,) + DXS:
        sfx = "" if dx == 1 else f"_dx{dx}"
        sc_ = own[dx]["scale_of_R_on_lidar"]
        for p_, code in ((50.0, "ADR"), (25.0, "ADR25"), (75.0, "ADR75")):
            add(code + sfx, seeds_and_mask(Pq[dx][1]["MR"], Pq[dx][1]["MRdon"], thr[p_] * sc_, dom, B, off_r, off_c), "R", thr[p_] * sc_)
    add("ADAS", mask_from_surface(surf[1], dom, B, C), "area x slope2", C)
    add("ADAS453", mask_from_surface(surf[1], dom, B, C_self), "area x slope2", C_self)
    nl = mask_from_surface(np.load(a26_surface("A1", NSC_SC)).astype(float), dom, B, C)
    assert np.array_equal(nl["mask"], stored["NL1"]), "the nonlinear one-pass network is not reproduced"
    add("NL1", nl, "area x slope2", C)
    scf_rec = load_json(a28_path("selfcons", "SCF.json"))
    used = int(scf_rec["used_iteration"])
    scf = None
    for k in (used - 1, used):
        pth = a28_path("selfcons", f"SCF_it{k}.npy")
        if os.path.exists(pth):
            cand = mask_from_surface(np.load(pth).astype(float), dom, B, C)
            if np.array_equal(cand["mask"], stored["SCF"]):
                scf, scf_from = cand, k
                break
    assert scf is not None, "the linear self-consistent network is not reproduced from a stored pass surface"
    add("SCF", scf, "area x slope2", C)
    nets["SCF"]["seeds_from_pass_surface"] = scf_from
    zm = np.load(a32_path("loop", "NLS_masks.npz"))
    s32 = load_json(a32_path("loop", "NLS.json"))
    m32 = unpack(zm[f"it{int(s32['scored_pass'])}"], dom["shape"])
    nets["NLS"] = {"mask": m32, "seeds": channel_tops(m32, dom), "rule": "area x slope2, minimum-area rule (upper ends)", "threshold": C, "n_heads_rule": None}
    for code in ("AD1", "AD1_dx2", "AD1_dx4", "AD1_dx8"):
        nets[code] = {"mask": stored[code], "seeds": channel_tops(stored[code], dom), "rule": "share of uplift (upper ends)", "threshold": 0.5, "n_heads_rule": None}
    for code, q in nets.items():
        q["tops"] = channel_tops(q["mask"], dom)
        print(f"{code}: {int(q['mask'].sum()):,} channel cells; heads {q['seeds'].size} ({int(poly.ravel()[q['seeds']].sum())} inside the study area); upper ends {q['tops'].size} [{time.time() - t0:.0f} s]", flush=True)
    np.savez_compressed(out_path("heads", "masks.npz"), **{k: np.packbits(q["mask"]) for k, q in nets.items()})
    np.savez_compressed(out_path("heads", "seeds.npz"), **({k: q["seeds"] for k, q in nets.items()} | {k + "__tops": q["tops"] for k, q in nets.items()}))

    # ---- 2. the Addendum 29 scoring (a29_hollow.stage_score's closures, as copied in a32_score.py)
    H = {pid: {"path": fz[f"path_{pid}"].astype(int), "dist": fz[f"pdist_{pid}"].astype(float)} for pid in ids}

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
                j = int(np.nonzero(okc)[0][-1])
                u, upos = float(q["ULflow"][j]), int(q["UL"][j])
            else:
                u, upos = 0.0, -1
            out.append({"pick_id": pid, "T_m": float(f.T_m[pid]), "d_m": np.nan if d is None else d, "i_d": -1 if i is None else int(i), "u_m": u, "u_pos": upos})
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

    tabs: dict[str, pd.DataFrame] = {}
    summ: dict[str, dict[str, Any]] = {}
    order = ["OBS", "OBS453", "OBSR", "OBSR25", "OBSR75"] + [k for k in nets if not k.startswith("OBS")]
    for k in order:
        rw = raw(nets[k]["mask"])
        base = classed(rw, TOL_M)
        s = summarise(base)
        s["tol"] = {f"{t:g}": summarise(classed(rw, t)) for t in TOL_SENS_M}
        tabs[k], summ[k] = base, s
    for k in order:
        if k in DELTA_REF:
            summ[k]["delta"] = delta(tabs[k], tabs[DELTA_REF[k]]) | {"against": DELTA_REF[k]}
        if k in REF:
            ref = summ[REF[k]]
            ex = {"10": summ[k]["share_1"] - ref["share_1"]} | {f"{t:g}": summ[k]["tol"][f"{t:g}"]["share_1"] - ref["tol"][f"{t:g}"]["share_1"] for t in TOL_SENS_M}
            summ[k]["too_high"] = {"against": REF[k], "class1": summ[k]["counts"]["1"], "class1_ref": ref["counts"]["1"], "excess": ex, "holds": bool(ex["10"] >= R2_MARGIN),
                                   "holds_at_every_tolerance": bool(all(v >= R2_MARGIN for v in ex.values()))}
    # reproduce the stored rows
    ph29 = pd.read_parquet(a29_out("score", "per_hollow.parquet"))
    sc29 = load_json(a29_out("score", "score.json"))
    for k in ("OBS", "AD1", "SCF", "NL1"):
        o = ph29[(ph29.model == k) & (ph29.threshold == "C_star")].set_index("pick_id").reindex(ids)
        assert np.allclose(o.p_m.to_numpy(), tabs[k].p_m.to_numpy(), equal_nan=True) and summ[k]["counts"] == sc29["models"][k]["counts"], f"{k}: the Addendum 29 row is not reproduced"
    sc32 = load_json(a32_path("score", "score.json"))
    assert summ["NLS"]["counts"] == sc32["models"]["NLS"]["counts"] and abs(summ["NLS"]["delta"]["median"] - sc32["models"]["NLS"]["delta"]["median"]) < 1e-9, "the Addendum 32 row is not reproduced"
    print(f"the stored Addendum 29 rows (OBS, AD1, SCF, NL1) and the Addendum 32 row are reproduced exactly [{time.time() - t0:.0f} s]", flush=True)
    perh = pd.concat([tabs[k].assign(model=k) for k in order], ignore_index=True)
    perh["delta_m"] = np.nan
    for k in order:
        if k in DELTA_REF:
            refp = tabs[DELTA_REF[k]].set_index("pick_id").p_m
            sel = perh.model == k
            perh.loc[sel, "delta_m"] = perh.p_m[sel].to_numpy() - refp.reindex(perh.pick_id[sel]).to_numpy()
    perh.to_parquet(out_path("heads", "per_hollow.parquet"), index=False)
    for k in order:
        s = summ[k]
        c = s["counts"]
        d_ = s.get("delta")
        th = s.get("too_high")
        print(f"{k}: too high {c['1']}, at head {c['2']}, within fill {c['3']}, retreated {c['4']}; p median {s['p']['median']:+.0f}"
              + ("" if d_ is None else f"; Delta vs {d_['against']} median {d_['median']:+.0f}, within 10 m {d_['bands']['10']['within']}")
              + ("" if th is None else f"; too-high excess vs {th['against']} {th['excess']['10']:+.2f}"), flush=True)

    # ---- the Addendum 31 band count (a31_fig4's reading, as in a32_score.py)
    Lb = lidar_b(B)
    A12, S12 = Lb["A"], Lb["S"]
    Rb_ = (fr0 + np.arange(ny)) // B - Lb["R0"]
    Cb_ = (fc0 + np.arange(nx)) // B - Lb["C0"]

    def read(r: int, c: int) -> tuple[float, float]:
        hr, hc = head_cell(A12, int(Rb_[r]), int(Cb_[c]))
        s = float(S12[hr, hc])
        return float(A12[hr, hc]), (max(s, 0.0) if np.isfinite(s) else 0.0)

    prow = []
    for p in ids:
        a, s = read(int(f.row[p]), int(f.col[p]))
        prow.append({"row": "heads", "pick_id": p, "A": a, "S": s, "has_start": True})
    for code in order:
        d = tabs[code].set_index("pick_id")
        for p in ids:
            r, c = int(d.row[p]), int(d.col[p])
            has = r >= 0 and not bool(d.no_channel[p])
            a, s = read(r, c) if has else (np.nan, np.nan)
            prow.append({"row": code, "pick_id": p, "A": a, "S": s, "has_start": has})
    pts = pd.DataFrame(prow)
    pts["T"] = pts.A * pts.S ** 2
    pts.to_parquet(out_path("heads", "points.parquet"), index=False)
    t1 = table1()
    T1 = t1["A"] * t1["tan"] ** 2
    lo1, hi1 = (float(x) for x in np.percentile(T1, (5.0, 95.0)))
    width = hi1 / lo1
    med_h = float(np.median(pts[pts.row == "heads"]["T"].to_numpy()))
    lo2, hi2 = med_h / np.sqrt(width), med_h * np.sqrt(width)

    def count(v: np.ndarray, lo: float, hi: float) -> dict[str, int]:
        fin = np.isfinite(v)
        return {"inside": int(np.sum(fin & (v >= lo) & (v <= hi))), "below": int(np.sum(fin & (v < lo))), "above": int(np.sum(fin & (v > hi)))}

    bands: dict[str, Any] = {"table1_band": [lo1, hi1], "width": width, "centred_band": [lo2, hi2], "median_heads": med_h, "median_table1": float(np.median(T1)), "rows": {}}
    for code in ["heads"] + order:
        q = pts[pts.row == code]
        v = q["T"].to_numpy()
        bands["rows"][code] = {"name": PLAIN[code], "n": 67, "table1": count(v, lo1, hi1), "centred": count(v, lo2, hi2), "zero_slope_heads": [int(x) for x in q[q.has_start & (q.S < S_FLAT)].pick_id],
                               "no_channel_heads": [int(x) for x in q[~q.has_start].pick_id], "median_T": float(np.nanmedian(v)), "median_A": float(np.nanmedian(q.A)), "median_S": float(np.nanmedian(q.S))}
    t31 = load_json(os.path.join(os.environ["LEMCVT_RESULTS"], A31_RUN, "fig4", "table.json"))
    for code in ("heads", "OBS", "AD1", "SCF", "NL1"):
        assert t31["rows"][code]["table1"] == bands["rows"][code]["table1"] and t31["rows"][code]["centred"] == bands["rows"][code]["centred"], f"{code}: the Addendum 31 row is not reproduced"
    print(f"the stored Addendum 31 rows are reproduced exactly [{time.time() - t0:.0f} s]", flush=True)
    dump(json_ready(bands), out_path("heads", "bands.json"))

    # ---- 3. the all-heads misfit
    mapped = (f.head_cell_row.to_numpy(dtype=np.int64) * nx + f.head_cell_col.to_numpy(dtype=np.int64))
    assert bool(dom["domain"].ravel()[mapped].all())
    n_mapped_in_poly = int(poly.ravel()[mapped].sum())
    fd = FlowDistance(dom, mapped)
    mis: dict[str, Any] = {}
    sets: dict[str, np.ndarray] = {"mapped": mapped}
    for code in order:
        q = nets[code]
        out_c: dict[str, Any] = {"name": PLAIN[code], "rule": q["rule"], "threshold": q["threshold"], "n_channel_cells": int(q["mask"].sum())}
        for kind in ("seeds", "tops"):
            hs = np.asarray(q[kind], dtype=np.int64)
            hs_in = hs[poly.ravel()[hs]]
            Dm = fd.matrix(hs_in)
            src = "model" if hs_in.size >= mapped.size else "mapped"
            a = pair_misfit(Dm, src)
            b_ = pair_misfit(Dm, "mapped" if src == "model" else "model")
            out_c[kind] = {"n_model_heads_all": int(hs.size), "n_model_heads": int(hs_in.size), "n_mapped": int(mapped.size), "primary": a, "other_direction": b_}
            if kind == "seeds":
                sets[code] = hs_in
                np.save(out_path("heads", f"dist_{code}.npy"), Dm.astype(np.float32))
        mis[code] = out_c
        a = out_c["seeds"]["primary"]
        print(f"all-heads misfit, {code}: {out_c['seeds']['n_model_heads']} heads inside the study area; source {a['source']}; pairs {a['n_pairs']} (no partner {a['n_no_partner']}); H {a['H_m2']:.0f} m2, "
              f"root {a['rms_m']:.0f} m, median {a['median_m']:.0f} m; other direction root {out_c['seeds']['other_direction']['rms_m']:.0f} m [{time.time() - t0:.0f} s]", flush=True)
    np.savez_compressed(out_path("heads", "head_sets.npz"), **sets)

    def Hof(code: str) -> float:
        return float(mis[code]["seeds"]["primary"]["H_m2"])

    ad_rows = {"AD1": "OBS", "ADR": "OBSR", "ADAS": "OBS"} | {f"AD1_dx{dx}": "OBS" for dx in DXS} | {f"ADR_dx{dx}": "OBSR" for dx in DXS}
    m1_ad = {k: {"H": Hof(k), "H_ref": Hof(r), "against": r, "ratio": Hof(k) / Hof(r), "ok": bool(Hof(k) >= M1_AD_MIN_RATIO * Hof(r))} for k, r in ad_rows.items()}
    m1_split = {k: {"H": Hof(k), "H_ref": Hof("OBS"), "ratio": Hof(k) / Hof("OBS"), "ok": bool(Hof(k) <= M1_SPLIT_MAX_RATIO * Hof("OBS"))} for k in ("SCF", "NL1", "NLS")}
    readings = {
        "R1": {"median_p_m": summ["OBSR"]["p"]["median"], "max_abs_m": R1_MAX_ABS_P_M, "holds": bool(abs(summ["OBSR"]["p"]["median"]) <= R1_MAX_ABS_P_M),
               "at_percentiles": {"25": summ["OBSR25"]["p"]["median"], "75": summ["OBSR75"]["p"]["median"]}},
        "R2": {"primary": summ["ADR"]["too_high"], "sensitivity": {k: summ[k]["too_high"] for k in summ if k.startswith("ADR") and k != "ADR"}},
        "R3": {"primary": summ["ADAS"]["too_high"], "at_453": summ["ADAS453"]["too_high"]},
        "M1": {"AD": m1_ad, "split": m1_split, "AD_clause": bool(all(v["ok"] for v in m1_ad.values())), "AD_clause_1m": bool(all(m1_ad[k]["ok"] for k in ("AD1", "ADR", "ADAS"))),
               "split_clause": bool(all(v["ok"] for v in m1_split.values()))},
    }
    readings["M1"]["holds"] = bool(readings["M1"]["AD_clause"] and readings["M1"]["split_clause"])
    dump(json_ready(rules | {"networks": {k: {"rule": q["rule"], "threshold": q["threshold"], "n_heads_rule": q["n_heads_rule"], "n_mask": int(q["mask"].sum()), "n_seeds": int(q["seeds"].size),
                                              "n_seeds_study_area": int(poly.ravel()[q["seeds"]].sum()), "n_tops": int(q["tops"].size), "seeds_from_pass_surface": q.get("seeds_from_pass_surface")} for k, q in nets.items()},
                             "n_mapped_heads_in_study_area": n_mapped_in_poly}), out_path("heads", "rules.json"))
    dump(json_ready({"models": summ, "plain": PLAIN, "order": order, "readings": readings, "tol_m": TOL_M}), out_path("heads", "score.json"))
    dump(json_ready(mis), out_path("heads", "misfit.json"))
    r1, r2, r3, m1 = readings["R1"], readings["R2"]["primary"], readings["R3"]["primary"], readings["M1"]
    print(f"R-1: the real landscape under the R rule, median p {r1['median_p_m']:+.1f} m (needs within {R1_MAX_ABS_P_M:g}): {'holds' if r1['holds'] else 'does not hold'}", flush=True)
    print(f"R-2: AD under the R rule too high {r2['class1']} of 67 against {r2['class1_ref']}; excess {r2['excess']['10']:+.2f} (needs {R2_MARGIN}): {'holds' if r2['holds'] else 'does not hold'}", flush=True)
    print(f"R-3: AD under area x slope2 too high {r3['class1']} of 67 against {r3['class1_ref']}; excess {r3['excess']['10']:+.2f}: {'holds' if r3['holds'] else 'does not hold'}", flush=True)
    print(f"M-1: AD clause {m1['AD_clause']} ({ {k: round(v['ratio'], 2) for k, v in m1['AD'].items()} }); split clause {m1['split_clause']} ({ {k: round(v['ratio'], 2) for k, v in m1['split'].items()} }) "
          f"[{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
