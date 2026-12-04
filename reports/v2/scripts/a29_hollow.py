#!/usr/bin/env python3
"""Addendum 29, sections 2 to 4 of the directive: the upper hollow measured to a line, the self-calibrated threshold, and the
re-scored channel starts with the hollow-by-hollow comparison.

  --stage geom    per hollow: the head line (supercover cells), U_L (flow version), U_G (geometric check), the upslope extent;
                  the comparison with the Addendum 28 strip and the hollows to list.
  --stage cself   C_self (the rule's own statistic at the 67 head cells), the rule at C_self on the lidar and on the Addendum 26
                  A1 surface, and the linear self-consistent loop with K and D held at C_self.
  --stage score   d, u (U_L and U_G), p and the class of every model in every hollow at C* and at C_self; Delta against the real
                  landscape through the same rule; readings H-1, P-1, C-1, C-2.
Outputs <A29 run>/hollow/{geom.json,geom.npz}, cself/{cself.json,masks.npz}, selfcons/SCF* (the C_self loop),
score/{score.json,per_hollow.parquet}. The choices made in applying the directive are in a29_common.py.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import dump, json_ready, load_json, receiver_rc, slurm_record  # noqa: E402
from a24_common import load_box  # noqa: E402
from a27_common import a26_surface, md_products  # noqa: E402
from a27_heads import box_origin, mask_from_surface  # noqa: E402
from a28_bracket import classify, near, walk  # noqa: E402
from a28_common import B_STAR, HOLD_M, LATERAL_M, NO_CHANNEL_M, NSC_SC, a27_path, c_star, heads_v2, hollows, pct, unpack  # noqa: E402
from a29_common import (  # noqa: E402
    C1_MAX_ABS_M,
    C2_MIN_SPAN_M,
    CSELF_A24,
    CSELF_MODELS,
    CSELF_TOL,
    DELTA_BANDS_M,
    H1_MARGIN,
    LIST_RATIO,
    LIST_UL_SHARE,
    MODELS,
    PLAIN,
    PRIMARY,
    TOL_M,
    TOL_SENS_M,
    UG_MAX_STEPS,
    a28_path,
    out_path,
)

_ = HOLD_M


def supercover(r0: float, c0: float, r1: float, c1: float) -> list[tuple[int, int]]:
    """Every unit cell the segment from (r0, c0) to (r1, c1) (continuous index coordinates) passes through, in order."""
    dr, dc = r1 - r0, c1 - c0
    ts = [0.0, 1.0]
    if abs(dr) > 1e-12:
        ts += [(k - r0) / dr for k in range(math.ceil(min(r0, r1)), math.floor(max(r0, r1)) + 1)]
    if abs(dc) > 1e-12:
        ts += [(k - c0) / dc for k in range(math.ceil(min(c0, c1)), math.floor(max(c0, c1)) + 1)]
    ts = sorted(t for t in ts if 0.0 <= t <= 1.0)
    cells: list[tuple[int, int]] = []
    for a, b in zip(ts[:-1], ts[1:], strict=True):
        if b - a < 1e-12:
            continue
        tm = 0.5 * (a + b)
        cell = (math.floor(r0 + tm * dr), math.floor(c0 + tm * dc))
        if not cells or cells[-1] != cell:
            cells.append(cell)
    if not cells:
        cells = [(math.floor(r0), math.floor(c0))]
    return list(dict.fromkeys(cells))


def load_a28_field() -> tuple[pd.DataFrame, Any]:
    heads_v2()
    hollows()                      # both loaders stop on a checksum mismatch
    rec = load_json(a28_path("bracket", "field.json"))
    return pd.DataFrame(rec["per_hollow"]).set_index("pick_id"), np.load(a28_path("bracket", "field.npz"))


# ----------------------------------------------------------------------------- stage: geom

def stage_geom(dom: dict[str, Any], t0: float) -> None:
    from scipy.ndimage import binary_dilation, label
    f, fz = load_a28_field()
    ny, nx = dom["shape"]
    x0, y1 = dom["x0"], dom["y1"]
    nr, nc, good = receiver_rc(dom["FD"])
    arrays: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    for pid in f.index.tolist():
        q = f.loc[pid]
        pf = fz[f"poly_{pid}"].astype(np.int64)
        pr, pc = pf // nx, pf % nx
        px, py = float(q.width_dir_east), float(q.width_dir_north)
        vx, vy = py, -px                                           # the downslope path direction (east, north), unit
        path = fz[f"path_{pid}"].astype(int)
        dist = fz[f"pdist_{pid}"].astype(float)
        j20 = min(max(int(np.searchsorted(dist, 20.0 - 1e-9)), 1), len(dist) - 1)
        chord = (float(path[j20, 1] - path[0, 1]), float(-(path[j20, 0] - path[0, 0])))
        assert chord[0] * vx + chord[1] * vy > 0, f"hollow {pid}: the path direction is reversed"
        X0, Y0 = q.x + q.width_t0 * px, q.y + q.width_t0 * py
        X1, Y1 = q.x + q.width_t1 * px, q.y + q.width_t1 * py
        line = [(r, c) for r, c in supercover(y1 - Y0, X0 - x0, y1 - Y1, X1 - x0) if 0 <= r < ny and 0 <= c < nx]
        lr = np.array([r for r, _c in line])
        lc = np.array([c for _r, c in line])
        # a window that holds the polygon and the line
        r_lo, r_hi = int(min(pr.min(), lr.min())) - 2, int(max(pr.max(), lr.max())) + 3
        c_lo, c_hi = int(min(pc.min(), lc.min())) - 2, int(max(pc.max(), lc.max())) + 3
        r_lo, c_lo, r_hi, c_hi = max(r_lo, 0), max(c_lo, 0), min(r_hi, ny), min(c_hi, nx)
        sh = (r_hi - r_lo, c_hi - c_lo)
        poly = np.zeros(sh, dtype=bool)
        poly[pr - r_lo, pc - c_lo] = True
        isline = np.zeros(sh, dtype=bool)
        isline[lr - r_lo, lc - c_lo] = True
        # U_L: polygon cells whose D8 path reaches a line cell before it leaves the polygon
        state = np.zeros(sh, dtype=np.int8)                        # 0 unknown, 1 reaches the line inside the polygon, 2 does not
        flow = np.full(sh, np.nan)
        state[isline] = 1
        flow[isline] = 0.0
        for a, b in zip((pr - r_lo).tolist(), (pc - c_lo).tolist(), strict=True):
            if state[a, b]:
                continue
            chain = []
            ca, cb = a, b
            while True:
                if not (0 <= ca < sh[0] and 0 <= cb < sh[1]):
                    res = 2
                    break
                if state[ca, cb]:
                    res = int(state[ca, cb])
                    break
                if not poly[ca, cb]:
                    res = 2
                    state[ca, cb] = 2
                    break
                chain.append((ca, cb))
                ga, gb = ca + r_lo, cb + c_lo
                if not good[ga, gb]:
                    res = 2
                    break
                ca, cb = int(nr[ga, gb]) - r_lo, int(nc[ga, gb]) - c_lo
            nxt = (ca, cb)
            for qa, qb in reversed(chain):
                state[qa, qb] = res
                if res == 1:
                    flow[qa, qb] = flow[nxt] + math.hypot(qa - nxt[0], qb - nxt[1])
                nxt = (qa, qb)
        UL = poly & (state == 1) & ~isline
        ur, uc = np.nonzero(UL)
        fl = flow[ur, uc]
        order = np.argsort(fl, kind="stable")
        ur, uc, fl = ur[order], uc[order], fl[order]
        idx = np.full(sh, -1, dtype=np.int64)
        idx[ur, uc] = np.arange(ur.size)
        rr_, rc_ = nr[ur + r_lo, uc + c_lo] - r_lo, nc[ur + r_lo, uc + c_lo] - c_lo
        rcv = np.where(isline[rr_, rc_], -2, idx[rr_, rc_])       # -2: the receiver is a line cell
        assert not np.any(rcv == -1), f"hollow {pid}: a U_L cell's receiver is neither U_L nor a line cell"
        # U_G: polygon cells on the upslope side of the line, in the connected pieces that touch it
        gr, gc = np.indices(sh)
        Xc, Yc = x0 + gc + c_lo + 0.5, y1 - (gr + r_lo) - 0.5
        mX, mY = 0.5 * (X0 + X1), 0.5 * (Y0 + Y1)
        upside = ((Xc - mX) * (-vx) + (Yc - mY) * (-vy)) > 0
        cand = poly & ~isline & upside
        lab, _n = label(cand, structure=np.ones((3, 3), dtype=int))
        touch = np.unique(lab[binary_dilation(isline, structure=np.ones((3, 3), dtype=bool)) & cand])
        UG = cand & np.isin(lab, touch[touch > 0])
        # diagnostic only (not a rule): polygon cells outside U_L whose D8 path does reach a line cell, after leaving the polygon
        line_set = set((lr.astype(np.int64) * nx + lc).tolist())
        memo: dict[int, bool] = {}
        n_back = 0
        back: list[int] = []
        for a_, b_ in zip(*np.nonzero(poly & ~UL & ~isline), strict=True):
            cur = int(a_ + r_lo) * nx + int(b_ + c_lo)
            chain2: list[int] = []
            hit = False
            for _ in range(5000):
                if cur in memo:
                    hit = memo[cur]
                    break
                if cur in line_set:
                    hit = True
                    break
                chain2.append(cur)
                rr2, cc2 = cur // nx, cur % nx
                if not good[rr2, cc2]:
                    break
                cur = int(nr[rr2, cc2]) * nx + int(nc[rr2, cc2])
            for k in chain2:
                memo[k] = hit
            n_back += int(hit)
            if hit:
                back.append(int(a_ + r_lo) * nx + int(b_ + c_lo))
        strip = np.zeros(sh, dtype=bool)
        sf = fz[f"upper_{pid}"].astype(np.int64)
        strip[sf // nx - r_lo, sf % nx - c_lo] = True
        n_poly, n_ul, n_ug, n_strip = int(poly.sum()), int(UL.sum()), int(UG.sum()), int(strip.sum())
        rows.append({"pick_id": int(pid), "polygon_cells": n_poly, "line_cells": int(isline.sum()), "line_cells_in_polygon": int((isline & poly).sum()), "line_len_m": float(q.fill_width_m),
                     "line_total_in_polygon_m": float(q.fill_width_total_m), "n_width_pieces": int(q.n_width_pieces), "head_in_polygon": bool(q.head_in_polygon),
                     "UL_cells": n_ul, "UG_cells": n_ug, "strip_cells": n_strip, "UL_share": n_ul / n_poly, "UG_share": n_ug / n_poly, "strip_share": n_strip / n_poly,
                     "UL_over_UG": (n_ul / n_ug) if n_ug else None, "extent_UL_m": float(fl.max()) if fl.size else 0.0, "extent_a28_m": float(q.upslope_extent_m), "T_m": float(q.T_m),
                     "lower_cells": n_poly - n_ul, "strip_in_UL": int((strip & UL).sum()), "upslope_side_cells": int((poly & ~isline & upside).sum()),
                     "UG_not_UL": int((UG & ~UL).sum()), "UL_not_UG": int((UL & ~UG).sum()), "UL_on_downslope_side": int((UL & ~upside).sum()),
                     "upslope_side_not_connected": int((cand & ~UG).sum()), "reach_line_after_leaving": n_back, "downslope_side_cells": int((poly & ~isline & ~upside).sum())})
        arrays[f"line_{pid}"] = ((lr.astype(np.int64)) * nx + lc).astype(np.int32)
        arrays[f"UL_{pid}"] = ((ur + r_lo).astype(np.int64) * nx + uc + c_lo).astype(np.int32)
        arrays[f"ULflow_{pid}"] = fl.astype(np.float32)
        arrays[f"ULrecv_{pid}"] = rcv.astype(np.int32)
        gr2, gc2 = np.nonzero(UG)
        arrays[f"UG_{pid}"] = ((gr2 + r_lo).astype(np.int64) * nx + gc2 + c_lo).astype(np.int32)
        arrays[f"lineseg_{pid}"] = np.array([X0, Y0, X1, Y1])
        arrays[f"back_{pid}"] = np.array(back, dtype=np.int32)
    df = pd.DataFrame(rows)
    listed = df[(df.UL_over_UG.isna()) | (df.UL_over_UG < LIST_RATIO[0]) | (df.UL_over_UG > LIST_RATIO[1]) | (df.UL_share < LIST_UL_SHARE)].pick_id.tolist()
    rat = df.UL_over_UG.dropna().to_numpy()
    rec = {"n": len(rows), "per_hollow": rows, "listed": listed,
           "summary": {k: pct(df[k].to_numpy()) for k in ("polygon_cells", "UL_cells", "UG_cells", "strip_cells", "UL_share", "UG_share", "strip_share", "extent_UL_m", "extent_a28_m", "lower_cells", "line_len_m")}
           | {"UL_over_UG": pct(rat)},
           "counts": {"UL_share_under_10pct": int((df.UL_share < LIST_UL_SHARE).sum()), "strip_share_under_10pct": int((df.strip_share < 0.10).sum()), "ratio_below_half": int((rat < LIST_RATIO[0]).sum()),
                      "ratio_above_two": int((rat > LIST_RATIO[1]).sum()), "ratio_within_factor_2": int(((rat >= LIST_RATIO[0]) & (rat <= LIST_RATIO[1])).sum()), "UG_empty": int((df.UG_cells == 0).sum()),
                      "UL_empty": int((df.UL_cells == 0).sum()), "UL_larger_than_strip": int((df.UL_cells > df.strip_cells).sum()), "extent_UL_exceeds_a28": int((df.extent_UL_m > df.extent_a28_m).sum()),
                      "UL_share_at_least_half": int((df.UL_share >= 0.5).sum())},
           "head_28": next(r for r in rows if r["pick_id"] == 28),
           "largest_gain": df.assign(gain=df.UL_share - df.strip_share).sort_values("gain", ascending=False).pick_id.head(6).tolist()}
    np.savez_compressed(out_path("hollow", "geom.npz"), **arrays)
    dump(json_ready(rec), out_path("hollow", "geom.json"))
    s = rec["summary"]
    print(f"upper hollow, {len(rows)} hollows: U_L median {s['UL_cells']['median']:,.0f} m2 = {s['UL_share']['median']:.2f} of the polygon ({s['UL_share']['q25']:.2f}-{s['UL_share']['q75']:.2f}); U_G "
          f"{s['UG_cells']['median']:,.0f} m2 = {s['UG_share']['median']:.2f}; strip {s['strip_cells']['median']:,.0f} m2 = {s['strip_share']['median']:.2f}; U_L / U_G median {s['UL_over_UG']['median']:.2f}; "
          f"extent {s['extent_UL_m']['median']:.0f} m (Addendum 28: {s['extent_a28_m']['median']:.0f}); counts {rec['counts']}; listed {listed}; head 28: {rec['head_28']} [{time.time() - t0:.0f} s]", flush=True)


def load_geom() -> tuple[pd.DataFrame, dict[int, dict[str, np.ndarray]]]:
    rec = load_json(out_path("hollow", "geom.json"))
    z = np.load(out_path("hollow", "geom.npz"))
    g = pd.DataFrame(rec["per_hollow"]).set_index("pick_id")
    G = {int(pid): {"line": z[f"line_{pid}"].astype(np.int64), "UL": z[f"UL_{pid}"].astype(np.int64), "ULflow": z[f"ULflow_{pid}"].astype(float), "ULrecv": z[f"ULrecv_{pid}"].astype(np.int64),
                    "UG": z[f"UG_{pid}"].astype(np.int64)} for pid in g.index}
    return g, G


# ----------------------------------------------------------------------------- stage: cself

def stage_cself(dom: dict[str, Any], t0: float) -> None:
    import a28_selfcons as s28
    C = c_star()
    f, _fz = load_a28_field()
    fr0, fc0 = box_origin(dom)
    off_r, off_c = (-fr0) % B_STAR, (-fc0) % B_STAR
    P = md_products(np.where(dom["domain"], dom["Z"], np.nan)[off_r:, off_c:], B_STAR)

    def block(r: int, c: int) -> tuple[int, int]:
        R, Cc = (int(r) - off_r) // B_STAR, (int(c) - off_c) // B_STAR
        assert 0 <= R < P["M"].shape[0] and 0 <= Cc < P["M"].shape[1], (r, c)
        return R, Cc

    per = []
    for pid in f.index.tolist():
        q = f.loc[pid]
        R, Cc = block(q.head_cell_row, q.head_cell_col)
        Rp, Cp = block(q.row, q.col)
        per.append({"pick_id": int(pid), "M_head_cell_block": float(P["M"][R, Cc]), "T_head_cell_block": float(P["T"][R, Cc]), "A_head_cell_block": float(P["A"][R, Cc]),
                    "M_pick_block": float(P["M"][Rp, Cp]), "same_block": bool((R, Cc) == (Rp, Cp))})
    d = pd.DataFrame(per)
    Mh = d.M_head_cell_block.to_numpy()
    C_self = float(np.nanmedian(Mh))
    ob = mask_from_surface(dom["Z"], dom, B_STAR, C)
    m27 = np.load(a27_path("heads", "masks.npz"))
    same_obs = bool(np.array_equal(ob["mask"], unpack(m27["obs_rule"], dom["shape"])))
    Znl = np.load(a26_surface("A1", NSC_SC)).astype(float)
    nl = mask_from_surface(Znl, dom, B_STAR, C)
    same_nl = bool(np.array_equal(nl["mask"], unpack(m27["NL1"], dom["shape"])))
    assert same_obs and same_nl, (same_obs, same_nl)
    ob_s = mask_from_surface(dom["Z"], dom, B_STAR, C_self)
    nl_s = mask_from_surface(Znl, dom, B_STAR, C_self)
    rel = C_self / CSELF_A24 - 1.0
    rec: dict[str, Any] = {"C_star": C, "C_self": C_self, "M_at_heads": pct(Mh), "n_heads_with_M": int(np.isfinite(Mh).sum()), "T_at_heads_block": pct(d.T_head_cell_block.to_numpy()),
                           "M_at_pick_blocks": pct(d.M_pick_block.to_numpy()), "head_cell_in_pick_block": int(d.same_block.sum()), "share_heads_M_at_least_C_star": float(np.mean(Mh >= C)),
                           "C_self_a24": CSELF_A24, "rel_diff_to_a24": rel, "differs_more_than_15pct": bool(abs(rel) > CSELF_TOL), "per_head": per,
                           "rule_reproduces_a27": {"OBS": same_obs, "NL1": same_nl},
                           "OBS": {"C_star": {"n_heads": ob["n_heads"], "n_mask": int(ob["mask"].sum())}, "C_self": {"n_heads": ob_s["n_heads"], "n_mask": int(ob_s["mask"].sum())}},
                           "NL1": {"C_star": {"n_heads": nl["n_heads"], "n_mask": int(nl["mask"].sum())}, "C_self": {"n_heads": nl_s["n_heads"], "n_mask": int(nl_s["mask"].sum())}}}
    dump(json_ready(rec), out_path("cself", "cself.json"))
    print(f"C_self = {C_self:.1f} m2 (middle half {rec['M_at_heads']['q25']:.0f}-{rec['M_at_heads']['q75']:.0f}; C* {C:.1f}); Addendum 24's {CSELF_A24:.0f}: {rel:+.1%}; M at the picks' own blocks median "
          f"{rec['M_at_pick_blocks']['median']:.0f}; T at the head-cell blocks median {rec['T_at_heads_block']['median']:.0f}; OBS {rec['OBS']}; NL1 {rec['NL1']} [{time.time() - t0:.0f} s]", flush=True)
    # the linear self-consistent loop, K and D held, every pass at C_self (Addendum 28's code, written into this run's directory)
    s28.out_path = out_path
    s28.run_scf(dom, C_self, t0)
    scf = load_json(out_path("selfcons", "SCF.json"))
    zs = np.load(out_path("selfcons", "SCF_masks.npz"))
    used = scf.get("used_iteration")
    np.savez_compressed(out_path("cself", "masks.npz"), OBS=np.packbits(ob_s["mask"]), NL1=np.packbits(nl_s["mask"]), SCF=zs[f"it{used}"])
    rec["SCF"] = {"status": scf["status"], "used_iteration": used, "n_iterations": scf["n_iterations"], "cycle_length": scf.get("cycle_length"), "flagged": scf["flagged"], "iterations": scf["iterations"]}
    dump(json_ready(rec), out_path("cself", "cself.json"))
    print(f"SCF at C_self: {scf['status']} after {scf['n_iterations']} passes; scored pass {used} [{time.time() - t0:.0f} s]", flush=True)


# ----------------------------------------------------------------------------- stage: score

def stage_score(dom: dict[str, Any], t0: float) -> None:
    f, fz = load_a28_field()
    g, G = load_geom()
    ids = f.index.tolist()
    ny, nx = dom["shape"]
    nr, nc, good = receiver_rc(dom["FD"])
    recv_flat = np.where(good, nr * nx + nc, -1).ravel()
    H = {pid: {"path": fz[f"path_{pid}"].astype(int), "dist": fz[f"pdist_{pid}"].astype(float)} for pid in ids}
    line_sets = {pid: set(G[pid]["line"].tolist()) for pid in ids}
    z28 = np.load(a28_path("bracket", "masks.npz"))
    cond: dict[str, np.ndarray] = {k: unpack(z28[k], dom["shape"]) for k in MODELS}
    zc = np.load(out_path("cself", "masks.npz"))
    cs = load_json(out_path("cself", "cself.json"))
    for k in CSELF_MODELS:
        cond[k + "@Cself"] = unpack(zc[k], dom["shape"])
    old = pd.read_parquet(a28_path("bracket", "per_hollow.parquet"))

    def raw(mask: np.ndarray) -> list[dict[str, Any]]:
        """d, u with U_L and u with U_G for one channel set (none depends on the tolerance)."""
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
            # the geometric check: U_G cells that are channel and whose D8 path reaches the line through channel cells
            ls = line_sets[pid]
            memo: dict[int, float] = {}
            ug, ugpos = 0.0, -1
            for c0 in q["UG"][flat[q["UG"]]].tolist():
                chain: list[int] = []
                cur, res = c0, -1.0
                for _ in range(UG_MAX_STEPS):
                    if cur in memo:
                        res = memo[cur]
                        break
                    if cur in ls:
                        res = 0.0
                        break
                    if cur < 0 or not flat[cur]:
                        res = -1.0
                        break
                    chain.append(cur)
                    cur = int(recv_flat[cur])
                nxt = cur
                for k in reversed(chain):
                    if res >= 0:
                        res = res + math.hypot(k // nx - nxt // nx, k % nx - nxt % nx)
                    memo[k] = res
                    nxt = k
                if memo.get(c0, -1.0) > ug:
                    ug, ugpos = memo[c0], c0
            out.append({"pick_id": pid, "T_m": float(f.T_m[pid]), "d_m": np.nan if d is None else d, "i_d": -1 if i is None else int(i), "u_m": u, "u_pos": upos, "uG_m": ug, "uG_pos": ugpos,
                        "UL_cells": int(ch.size), "UL_channel_cells": int(ch.sum()), "UL_connected_cells": int(okc.sum())})
        return out

    def classed(rw: list[dict[str, Any]], tol: float, ukey: str = "u_m") -> pd.DataFrame:
        rows = []
        for r in rw:
            u, d = r[ukey], r["d_m"]
            pos = r["u_pos" if ukey == "u_m" else "uG_pos"]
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
        out["mixed"] = int(((a > 0) != (b > 0))[ok].sum())          # one start above the line and the other at or below it
        return out

    raws = {k: raw(m) for k, m in cond.items()}
    print(f"measured d and u for {len(raws)} channel sets [{time.time() - t0:.0f} s]", flush=True)
    # d must reproduce Addendum 28 for the C* networks
    for k in MODELS:
        o = old[old.model == k].set_index("pick_id").d_m.reindex(ids).to_numpy()
        n_ = np.array([r["d_m"] for r in raws[k]])
        assert np.allclose(o, n_, equal_nan=True), f"{k}: d differs from Addendum 28"
    out: dict[str, Any] = {"C_star": cs["C_star"], "C_self": cs["C_self"], "tol_m": TOL_M, "lateral_m": LATERAL_M, "plain": PLAIN, "models": {}, "cself": {}, "sens": {}, "delta": {}, "delta_cself": {}}
    frames = []
    tabs: dict[str, pd.DataFrame] = {}
    for k in cond:
        base = classed(raws[k], TOL_M)
        tabs[k] = base
        s = summarise(base)
        s["UG"] = summarise(classed(raws[k], TOL_M, "uG_m"))
        s["tol"] = {f"{t:g}": summarise(classed(raws[k], t)) for t in TOL_SENS_M}
        s["tol_UG"] = {f"{t:g}": summarise(classed(raws[k], t, "uG_m")) for t in TOL_SENS_M}
        s["u"], s["uG"], s["d"] = pct(base.u_m.to_numpy()), pct(base.uG_m.to_numpy()), pct(base.d_m.to_numpy())
        s["UL_channel_share"] = {"pooled": float(base.UL_channel_cells.sum() / max(base.UL_cells.sum(), 1)), "median_per_hollow": float(np.median(base.UL_channel_cells / np.maximum(base.UL_cells, 1))),
                                 "connected_pooled": float(base.UL_connected_cells.sum() / max(base.UL_cells.sum(), 1))}
        # Addendum 28's classes with the strip, for the comparison
        if "@" not in k:
            o = old[old.model == k]
            s["a28_strip_counts"] = {str(c): int((o["class"] == c).sum()) for c in (1, 2, 3, 4)}
            s["a28_strip_p"] = pct(o.p_m.to_numpy())
        (out["cself"] if "@" in k else out["models"])[k.split("@")[0]] = s
        gk = classed(raws[k], TOL_M, "uG_m")
        frames.append(base.assign(model=k.split("@")[0], threshold="C_self" if "@" in k else "C_star", p_UG=gk.p_m.to_numpy(), class_UG=gk["class"].to_numpy()))
        c = s["counts"]
        print(f"{k}: classes 1/2/3/4 = {c['1']}/{c['2']}/{c['3']}/{c['4']} (U_G class 1: {s['UG']['counts']['1']}; Addendum 28 strip: {s.get('a28_strip_counts', {}).get('1', '-')}); p median "
              f"{s['p']['median']:+.1f} ({s['p']['q25']:+.1f} to {s['p']['q75']:+.1f}); no channel {s['n_no_channel']}", flush=True)
    for k in MODELS:
        out["delta"][k] = delta(tabs[k], tabs["OBS"])
    for k in CSELF_MODELS:
        out["delta_cself"][k] = delta(tabs[k + "@Cself"], tabs["OBS@Cself"])
    out["delta_cself"]["OBS_vs_OBS_at_C_star"] = delta(tabs["OBS@Cself"], tabs["OBS"])
    for k in ("SCF", "NL1"):
        out["delta_cself"][k + "_vs_OBS_at_C_star"] = delta(tabs[k + "@Cself"], tabs["OBS"])
    # the C_self loop by iteration (it did or did not settle; classes of every pass)
    zs = np.load(out_path("selfcons", "SCF_masks.npz"))
    by_it = []
    for key in sorted(zs.files, key=lambda s_: int(s_[2:])):
        it = int(key[2:])
        if it == 0:
            continue
        s = summarise(classed(raw(unpack(zs[key], dom["shape"])), TOL_M))
        by_it.append({"iteration": it, "counts": s["counts"], "p_median": s["p"]["median"]})
    out["SCF_cself_by_iteration"] = by_it
    # ---- readings
    md, mc = out["models"], out["cself"]
    rd: dict[str, Any] = {"H1": {}, "H1_cself": {}, "P1": {}, "P1_cself": {}}

    def h1(mm: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
        ex = {"UL_10": mm["share_1"] - ref["share_1"], "UG_10": mm["UG"]["share_1"] - ref["UG"]["share_1"]}
        for t in TOL_SENS_M:
            ex[f"UL_{t:g}"] = mm["tol"][f"{t:g}"]["share_1"] - ref["tol"][f"{t:g}"]["share_1"]
        return {"class1": mm["counts"]["1"], "class1_ref": ref["counts"]["1"], "share_1": mm["share_1"], "share_1_ref": ref["share_1"], "excess": ex, "holds": bool(ex["UL_10"] >= H1_MARGIN),
                "robust": bool(all(v >= H1_MARGIN for v in ex.values()))}

    for k in MODELS:
        if k != "OBS":
            rd["H1"][k] = h1(md[k], md["OBS"])
        rd["P1"][k] = {"median_delta_m": out["delta"][k]["median"], "within_10": out["delta"][k]["bands"]["10"]["within"], "n": out["delta"][k]["n"]}
    for k in ("SCF", "NL1"):
        rd["H1_cself"][k] = h1(mc[k], mc["OBS"])
        rd["P1_cself"][k] = {"median_delta_m": out["delta_cself"][k]["median"], "within_10": out["delta_cself"][k]["bands"]["10"]["within"], "n": out["delta_cself"][k]["n"]}
    po = mc["OBS"]["p"]
    rd["C1"] = {"median_p_m": po["median"], "max_abs_m": C1_MAX_ABS_M, "holds": bool(abs(po["median"]) <= C1_MAX_ABS_M), "median_p_at_C_star": md["OBS"]["p"]["median"]}
    rd["C2"] = {"q25": po["q25"], "q75": po["q75"], "span_m": po["q75"] - po["q25"], "min_span_m": C2_MIN_SPAN_M, "holds": bool(po["q75"] - po["q25"] >= C2_MIN_SPAN_M),
                "span_at_C_star": md["OBS"]["p"]["q75"] - md["OBS"]["p"]["q25"]}
    out["readings"] = rd
    out["primary"] = PRIMARY
    pd.concat(frames, ignore_index=True).to_parquet(out_path("score", "per_hollow.parquet"), index=False)
    dump(json_ready(out), out_path("score", "score.json"))
    print("H-1: " + "; ".join(f"{k} {'holds' if v['holds'] else 'fails'}{' (robust)' if v['robust'] else ''} (excess {v['excess']['UL_10']:+.2f})" for k, v in rd["H1"].items()), flush=True)
    print("P-1: " + "; ".join(f"{k} median {v['median_delta_m']:+.0f} m, {v['within_10']}/{v['n']} within 10 m" for k, v in rd["P1"].items()), flush=True)
    print(f"C-1 {rd['C1']}; C-2 {rd['C2']} [{time.time() - t0:.0f} s]", flush=True)
    _ = (g, NO_CHANNEL_M)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["geom", "cself", "score", "all"])
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("hollow", "x")))
    dom = load_box()
    print(f"domain {dom['shape']}: {dom['domain'].sum():,} cells [{time.time() - t0:.0f} s]", flush=True)
    if a.stage in ("geom", "all"):
        stage_geom(dom, t0)
    if a.stage in ("cself", "all"):
        stage_cself(dom, t0)
    if a.stage in ("score", "all"):
        stage_score(dom, t0)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
