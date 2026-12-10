#!/usr/bin/env python3
"""Addendum 35: everything the two figures and the viewer need, from the four stored surfaces (a35_common). No solve; 2 CPUs.

Stage "sa" (directive section 1): on each surface, fill, D8 area on its own 1 m grid, the steepest-descent slope on the surface
as stored, the cells of the study area with slope > 0, binned by 0.1 decade of area (median, 25th and 75th percentile, bins of
at least 50 cells) and a 2D histogram for the density panels. Done at 1 m and again on the surfaces smoothed at 2 m (the
directive's fallback), so the lidar check can be applied without a second job. The check and the table numbers are written.

Stage "heads" (directive section 2): each surface's heads by the area x slope2 rule on itself, its network, the flow-path
distance of every head to the 67 mapped heads, and the hit rate and accuracy at 50 m. The stored distance matrices and Table 8
of the scorecard report (a34e_one_surface) are reproduced exactly or the script stops. The same heads, networks and matches are
then recomputed by a plain-loop emulation of the viewer page (from the arrays the page will embed) and must agree.

Writes <A35 run>/sa/{sa.json, hist.npz} and <A35 run>/heads/{heads.json, heads.npz}.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a35_common import (  # noqa: E402
    BIN_DEC,
    EXPECT,
    FALL_MAX,
    HIST_A,
    HIST_S,
    MIN_CELLS,
    NAMES,
    ORDER,
    RISE_MIN,
    SMOOTH_M,
    SPLIT_AREA_M2,
    TABLE8,
    X_M,
    out_path,
)
from a23_common import dump, fill_and_route, gaussian_smooth_nan, json_ready, load_json, slurm_record  # noqa: E402

NB8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def surfaces(dom: dict[str, Any]) -> dict[str, np.ndarray]:
    """The four surfaces exactly as a34e_one_surface loaded them."""
    from a25_common import out_path as a25_out
    from a34d_loops import out_path as du71
    S = load_json(du71("score", "table.json"))
    kl, kn = int(S["rows"]["LS71"]["scored_pass"]), int(S["rows"]["NL71"]["scored_pass"])
    assert (kl, kn) == (20, 5), (kl, kn)
    return {"LID": dom["Z"], "AD": np.load(a25_out("fits", "AD_field_surfaces.npz"))["AD_f35_25"].astype(float),
            "LS71": np.load(du71(f"LS71_it{kl}.npy")).astype(float), "NL71": np.load(du71(f"NL71_it{kn}.npy")).astype(float)}


def steepest_slope(Z: np.ndarray) -> np.ndarray:
    """The largest drop per unit distance to any of the eight neighbours (m/m); missing neighbours are not used; NaN where Z is."""
    Zp = np.pad(Z, 1, constant_values=np.nan)
    ny, nx = Z.shape
    S = np.full(Z.shape, -np.inf)
    for dr, dc in NB8:
        zn = Zp[1 + dr:1 + dr + ny, 1 + dc:1 + dc + nx]
        with np.errstate(invalid="ignore"):
            S = np.fmax(S, (Z - zn) / float(np.hypot(dr, dc)))
    S[~np.isfinite(Z)] = np.nan
    return S


def bin_index(A: np.ndarray) -> np.ndarray:
    """Bin k holds 10^(k BIN_DEC) <= A < 10^((k + 1) BIN_DEC); the small nudge keeps whole powers of ten in their own bin."""
    return np.floor(np.log10(A) / BIN_DEC + 1e-9).astype(np.int64)


def binned(A: np.ndarray, S: np.ndarray) -> list[dict[str, Any]]:
    k = bin_index(A)
    order = np.argsort(k, kind="stable")
    ks, Ss = k[order], S[order]
    cut = np.flatnonzero(np.diff(ks)) + 1
    out = []
    for i0, i1 in zip(np.concatenate([[0], cut]), np.concatenate([cut, [ks.size]]), strict=True):
        n = int(i1 - i0)
        if n < MIN_CELLS:
            continue
        q25, q50, q75 = np.percentile(Ss[i0:i1], [25, 50, 75])
        kk = int(ks[i0])
        out.append({"bin": kk, "log10_area_lo": kk * BIN_DEC, "area_mid_m2": float(10 ** ((kk + 0.5) * BIN_DEC)), "n": n, "q25": float(q25), "median": float(q50), "q75": float(q75)})
    return out


def lidar_check(bins: list[dict[str, Any]]) -> dict[str, Any]:
    med = np.array([b["median"] for b in bins])
    ip = int(np.argmax(med))
    rises = bool(ip > 0 and med[ip] >= RISE_MIN * med[0])
    falls = bool(med[-1] <= FALL_MAX * med[ip])
    return {"peak_bin": bins[ip]["bin"], "peak_area_mid_m2": bins[ip]["area_mid_m2"], "peak_median": float(med[ip]), "lowest_bin_median": float(med[0]), "highest_bin_median": float(med[-1]),
            "peak_over_lowest": float(med[ip] / med[0]), "highest_over_peak": float(med[-1] / med[ip]), "rises": rises, "falls": falls, "pass": bool(rises and falls),
            "rule": f"the peak is not the lowest-area bin and is at least {RISE_MIN:g} x its median; the highest-area bin's median is at most {FALL_MAX:g} x the peak"}


def table_numbers(model: list[dict[str, Any]], lidar: list[dict[str, Any]]) -> dict[str, Any]:
    lm = {b["bin"]: b["median"] for b in lidar}
    d = {b["bin"]: abs(np.log10(b["median"]) - np.log10(lm[b["bin"]])) for b in model if b["bin"] in lm}
    ksplit = int(round(np.log10(SPLIT_AREA_M2) / BIN_DEC))
    lo = [v for k, v in d.items() if k < ksplit]
    hi = [v for k, v in d.items() if k >= ksplit]
    above = {b["bin"]: bool(b["median"] > lm[b["bin"]]) for b in model if b["bin"] in lm}
    return {"n_shared_bins": len(d), "below": {"n_bins": len(lo), "median_abs_dlog10": float(np.median(lo)) if lo else None}, "above": {"n_bins": len(hi), "median_abs_dlog10": float(np.median(hi)) if hi else None},
            "n_bins_model_above_lidar": int(sum(above.values())), "bins_model_not_above_lidar": [k for k, v in above.items() if not v]}


def stage_sa(dom: dict[str, Any], Zs: dict[str, np.ndarray], t0: float) -> None:
    cells = dom["poly"] & dom["domain"]
    ea = np.arange(HIST_A[0], HIST_A[1] + 1e-9, HIST_A[2])
    es = np.arange(HIST_S[0], HIST_S[1] + 1e-9, HIST_S[2])
    rec: dict[str, Any] = {"n_study_area_cells": int(cells.sum()), "versions": {}}
    hist: dict[str, np.ndarray] = {"edges_log10_area": ea, "edges_log10_slope": es}
    for ver, sigma in (("1m", 0.0), ("2m", SMOOTH_M)):
        per: dict[str, Any] = {}
        for k in ORDER:
            Z = np.where(dom["domain"], Zs[k], np.nan)
            if sigma > 0:
                Z = gaussian_smooth_nan(Z, sigma)
            fr = fill_and_route(Z, 1.0)
            S = steepest_slope(Z)
            ok = cells & np.isfinite(fr["A"]) & np.isfinite(S) & (S > 0)
            A, Sv = fr["A"][ok], S[ok]
            b = binned(A, Sv)
            H, _, _ = np.histogram2d(np.log10(A) + 1e-9, np.log10(Sv), bins=[ea, es])
            hist[f"{ver}_{k}"] = H.astype(np.int32)
            per[k] = {"name": NAMES[k], "n_cells": int(ok.sum()), "n_cells_slope_not_positive": int((cells & np.isfinite(S) & ~(S > 0)).sum()), "n_filled_cells_in_study_area": int((cells & (fr["Zf"] > Z + 1e-9)).sum()),
                      "area_max_m2": float(A.max()), "slope_max": float(Sv.max()), "slope_min": float(Sv.min()), "n_outside_histogram": int(ok.sum() - H.sum()), "bins": b}
            if k == "LID" and sigma == 0:
                same = np.isfinite(fr["A"]) & np.isfinite(dom["A"]) & dom["domain"]
                per[k]["share_of_cells_with_the_stored_lidar_area"] = float(np.mean(fr["A"][same] == dom["A"][same]))
            print(ver, k, {q: per[k][q] for q in per[k] if q != "bins"}, f"bins {len(b)} [{time.time() - t0:.0f} s]", flush=True)
        chk = lidar_check(per["LID"]["bins"])
        nums = {k: table_numbers(per[k]["bins"], per["LID"]["bins"]) for k in ORDER[1:]}
        rec["versions"][ver] = {"smoothing_m": sigma, "per_surface": per, "lidar_check": chk, "table": nums}
        print(ver, "lidar check", chk, flush=True)
        print(ver, "table", nums, flush=True)
    rec["used"] = "1m" if rec["versions"]["1m"]["lidar_check"]["pass"] else "2m"
    u = rec["versions"][rec["used"]]
    peak_bin = u["lidar_check"]["peak_bin"]
    rec["SA1"] = {"nonlinear": u["table"]["NL71"]["below"]["median_abs_dlog10"], "linear": u["table"]["LS71"]["below"]["median_abs_dlog10"],
                  "holds": bool(u["table"]["NL71"]["below"]["median_abs_dlog10"] < u["table"]["LS71"]["below"]["median_abs_dlog10"]), "lidar_peak_bin": peak_bin}
    rec["SA2"] = {"n_shared_bins": u["table"]["AD"]["n_shared_bins"], "n_bins_AD_above_lidar": u["table"]["AD"]["n_bins_model_above_lidar"], "bins_not_above": u["table"]["AD"]["bins_model_not_above_lidar"],
                  "holds": bool(u["table"]["AD"]["n_bins_model_above_lidar"] == u["table"]["AD"]["n_shared_bins"])}
    print("used", rec["used"], "SA-1", rec["SA1"], "SA-2", rec["SA2"], flush=True)
    dump(json_ready(rec), out_path("sa", "sa.json"))
    np.savez_compressed(out_path("sa", "hist.npz"), **hist)


# ----------------------------------------------------------------------------- heads

def page_arrays(dom: dict[str, Any]) -> dict[str, Any]:
    """What the viewer embeds of the lidar: the D8 code of every cell with the flow-path rule applied (0 where the cell is
    outside the domain or its receiver is), the study-area mask, and the seed cell of every 12 m block (its largest-area 1 m cell)."""
    from a21_common import DCOL, DROW, receiver_flat
    from a27_heads import box_origin
    from a28_common import B_STAR
    ny, nx = dom["shape"]
    recv = receiver_flat(dom["FD"]).astype(np.int64)
    d = dom["domain"].ravel()
    recv[(recv >= 0) & ~d[np.clip(recv, 0, None)]] = -1
    recv[~d] = -1
    code = np.where(recv >= 0, dom["FD"].ravel(), 0).astype(np.uint8)
    off = (DROW * nx + DCOL)[code]
    assert np.array_equal(np.where(code > 0, np.arange(ny * nx) + off, -1), recv)
    fr0, fc0 = box_origin(dom)
    off_r, off_c = (-fr0) % B_STAR, (-fc0) % B_STAR
    return {"code": code, "recv": recv, "inside": (dom["poly"] & dom["domain"]).ravel(), "off": (off_r, off_c)}


def block_seeds(dom: dict[str, Any], off: tuple[int, int], nb: tuple[int, int]) -> np.ndarray:
    """The seed cell of every 12 m block: its largest-area 1 m cell on the lidar inside the domain (flat index; -1 where none),
    the rule of a27_heads.mask_from_surface."""
    from a28_common import B_STAR
    ny, nx = dom["shape"]
    A1 = np.where(dom["domain"], dom["A"], np.nan)
    seed = np.full(nb, -1, dtype=np.int32)
    for rb in range(nb[0]):
        for cb in range(nb[1]):
            r_lo, c_lo = off[0] + rb * B_STAR, off[1] + cb * B_STAR
            sub = A1[r_lo:min(r_lo + B_STAR, ny), c_lo:min(c_lo + B_STAR, nx)]
            if sub.size == 0 or not np.isfinite(sub).any():
                continue
            j = int(np.nanargmax(sub))
            seed[rb, cb] = (r_lo + j // sub.shape[1]) * nx + (c_lo + j % sub.shape[1])
    return seed


def page_emulation(pg: dict[str, Any], M: np.ndarray, Mdon: np.ndarray, C: float, mapped: np.ndarray, nx: int, min_area: float | None, area_of: dict[int, float] | None) -> dict[str, Any]:
    """The viewer page's own computation in plain loops: heads from the 12 m arrays, the network by walking down the lidar's D8,
    the nonlinear model's minimum-area cut, and top-down flow-path distances to the mapped heads."""
    recv = pg["recv"]
    hd = np.isfinite(M) & (M >= C) & ~(Mdon >= C)
    seeds = [int(s) for s in pg["seed"][hd].tolist() if s >= 0]
    mask = np.zeros(recv.size, dtype=bool)
    for s in seeds:
        c = s
        while c >= 0 and not mask[c]:
            mask[c] = True
            c = int(recv[c])
    if min_area is not None:
        assert area_of is not None
        keep = np.zeros_like(mask)
        cells = np.flatnonzero(mask)
        keep[cells] = np.array([area_of[int(c)] >= min_area for c in cells.tolist()])
        has = np.zeros_like(mask)
        r = recv[np.flatnonzero(keep)]
        has[r[r >= 0]] = True
        tops = np.flatnonzero(keep & ~has)
        mask = keep
    else:
        tops = np.array(seeds, dtype=np.int64)
    heads = tops[pg["inside"][tops]]
    on: dict[int, list[tuple[int, float]]] = {}
    for j, t in enumerate(mapped.tolist()):
        c, dist = int(t), 0.0
        while c >= 0:
            on.setdefault(c, []).append((j, dist))
            r = int(recv[c])
            if r < 0:
                break
            dist += 1.0 if (c // nx == r // nx or c % nx == r % nx) else float(np.sqrt(2.0))
            c = r
    Dm = np.full((heads.size, mapped.size), np.inf)
    for i, h in enumerate(heads.tolist()):
        c, dist = int(h), 0.0
        while c >= 0:
            for j, dj in on.get(c, ()):
                if not np.isfinite(Dm[i, j]):
                    Dm[i, j] = dist + dj
            r = int(recv[c])
            if r < 0:
                break
            dist += 1.0 if (c // nx == r // nx or c % nx == r % nx) else float(np.sqrt(2.0))
            c = r
    return {"heads": heads, "tops": tops, "mask": mask.reshape(-1), "Dm": Dm}


def stage_heads(dom: dict[str, Any], Zs: dict[str, np.ndarray], t0: float) -> None:
    from a27_common import md_products
    from a27_heads import mask_from_surface
    from a28_common import B_STAR, c_star
    from a29_hollow import load_a28_field
    from a32_common import apply_min_area
    from a33_common import FlowDistance, channel_tops
    from a33_common import out_path as a33_out
    from a33b_hitrate import N_MAPPED, rates
    from a34c_measure import run_dir as a34c_run
    from a34d_loops import out_path as du71
    ny, nx = dom["shape"]
    C = c_star()
    poly = (dom["poly"] & dom["domain"]).ravel()
    f, _fz = load_a28_field()
    mapped = f.head_cell_row.to_numpy(dtype=np.int64) * nx + f.head_cell_col.to_numpy(dtype=np.int64)
    assert mapped.size == N_MAPPED
    fd = FlowDistance(dom, mapped)
    T8 = load_json(du71("one_surface", "table.json"))["rows"]
    a_min = float(load_json(du71("NL71.json"))["A_min_m2"])
    stored = {"LID": a33_out("heads", "dist_OBS.npy"), "AD": os.path.join(a34c_run(), "heads", "dist_ADF_AS.npy"), "LS71": du71("score", "dist_LS71_next.npy"), "NL71": du71("score", "dist_NL71_next.npy")}
    pg = page_arrays(dom)
    Ps = {k: md_products(np.where(dom["domain"], Zs[k], np.nan)[pg["off"][0]:, pg["off"][1]:], B_STAR) for k in ORDER}
    pg["nb"] = tuple(int(v) for v in Ps["LID"]["M"].shape)
    pg["seed"] = block_seeds(dom, pg["off"], pg["nb"])
    print(f"page arrays: blocks {pg['nb']}, offset {pg['off']}, cells with a receiver {int((pg['code'] > 0).sum()):,} [{time.time() - t0:.0f} s]", flush=True)
    rec: dict[str, Any] = {"C_star": C, "block_m": B_STAR, "A_min_m2": a_min, "x_m": X_M, "n_mapped": int(mapped.size), "off": list(pg["off"]), "nb": list(pg["nb"]), "surfaces": {}}
    arr: dict[str, np.ndarray] = {"mapped": mapped, "code": pg["code"], "inside_bits": np.packbits(pg["inside"]), "seed": pg["seed"]}
    for k in ORDER:
        res = mask_from_surface(Zs[k], dom, B_STAR, C)
        if k == "NL71":
            mask, _cut = apply_min_area(res["mask"], dom, a_min)
            tops = channel_tops(mask, dom)
        else:
            mask = res["mask"]
            tops = res["seed_rows"].astype(np.int64) * nx + res["seed_cols"]
        heads = tops[poly[tops]]
        Dm = fd.matrix(heads).astype(np.float32).astype(float)
        old = np.load(stored[k]).astype(float)
        assert old.shape == Dm.shape and same_distances(old, Dm) < 1e-3, f"{k}: the stored distance matrix is not reproduced ({old.shape} against {Dm.shape})"
        q = rates(Dm)
        t8 = T8[TABLE8[k]]
        assert heads.size == t8["n_heads"] and all(q[x]["mapped_hit"] == t8["rates"][x]["mapped_hit"] and q[x]["heads_within"] == t8["rates"][x]["heads_within"] for x in q), f"{k}: Table 8 is not reproduced"
        n_e, hit_e, acc_e = EXPECT[k]
        assert heads.size == n_e and round(q["50"]["hit_rate"], 2) == hit_e and round(q["50"]["accuracy"], 2) == acc_e, f"{k}: the directive's section 0.2 values are not reproduced: {heads.size}, {q['50']}"
        # the 12 m arrays the page embeds, and the page's computation from them
        P = Ps[k]
        assert P["M"].shape == tuple(pg["nb"]), (P["M"].shape, pg["nb"])
        area_of = {int(c): float(dom["A"].ravel()[c]) for c in np.flatnonzero(res["mask"]).tolist()} if k == "NL71" else None
        em = page_emulation(pg, P["M"], P["Mdon"], C, mapped, nx, a_min if k == "NL71" else None, area_of)
        assert np.array_equal(np.sort(em["heads"]), np.sort(heads)), f"{k}: the page's heads differ from the rule's"
        assert np.array_equal(em["mask"], mask.ravel()), f"{k}: the page's network differs"
        order = np.argsort(em["heads"])
        ref = Dm[np.argsort(heads)]
        dmax = same_distances(em["Dm"][order], ref)
        assert dmax < 1e-3, f"{k}: the page's flow-path distances differ by {dmax}"
        q2 = rates(em["Dm"].astype(np.float32).astype(float))
        assert q2 == q, f"{k}: the page's matches differ"
        near_model = Dm.min(axis=1)
        near_mapped = Dm.min(axis=0)
        in_view_all = int(tops.size)
        rec["surfaces"][k] = {"name": NAMES[k], "n_heads": int(heads.size), "n_heads_whole_domain": in_view_all, "n_network_cells": int(mask.sum()), "rates": q,
                              "n_heads_no_shared_path": int(np.sum(~np.isfinite(near_model))), "page_max_abs_distance_difference_m": dmax,
                              "n_network_cells_in_study_area": int((mask.ravel() & poly).sum()),
                              "n_network_cells_in_study_area_below_a_counted_head": int((page_trace(pg["recv"], heads) & poly).sum())}
        arr |= {f"{k}_heads": heads, f"{k}_tops": tops, f"{k}_within": near_model <= X_M, f"{k}_near_mapped": near_mapped, f"{k}_mask_bits": np.packbits(mask.ravel()), f"{k}_M": P["M"], f"{k}_Mdon": P["Mdon"]}
        if k == "NL71":
            cells = np.flatnonzero(res["mask"])
            arr |= {"NL71_raw_cells": cells.astype(np.int32), "NL71_raw_area": dom["A"].ravel()[cells].astype(np.float64)}
        print(k, {q_: rec["surfaces"][k][q_] for q_ in rec["surfaces"][k] if q_ != "rates"}, q["50"], f"[{time.time() - t0:.0f} s]", flush=True)
    rec["picks"] = [{"id": int(pid), "row": int(r), "col": int(c)} for pid, r, c in zip(f.index.tolist(), f.head_cell_row.tolist(), f.head_cell_col.tolist(), strict=True)]
    dump(json_ready(rec), out_path("heads", "heads.json"))
    np.savez_compressed(out_path("heads", "heads.npz"), **arr)


def same_distances(a: np.ndarray, b: np.ndarray) -> float:
    """The largest absolute difference of two distance matrices; infinite where one has a distance and the other has none."""
    fa, fb = np.isfinite(a), np.isfinite(b)
    if not np.array_equal(fa, fb):
        return float("inf")
    return float(np.abs(a[fa] - b[fb]).max()) if fa.any() else 0.0


def page_trace(recv: np.ndarray, starts: np.ndarray) -> np.ndarray:
    m = np.zeros(recv.size, dtype=bool)
    for s in np.asarray(starts).tolist():
        c = int(s)
        while c >= 0 and not m[c]:
            m[c] = True
            c = int(recv[c])
    return m


def main() -> None:
    from a24_common import load_box
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("x")))
    print("ESTIMATE a35_compute: fill and D8 on eight 5.4 million cell grids (four surfaces, at 1 m and smoothed at 2 m), the head rule on four surfaces, flow-path distances "
          "and the page emulation: about 15 min on 2 CPUs.", flush=True)
    dom = load_box()
    Zs = surfaces(dom)
    stages = sys.argv[1:] or ["sa", "heads"]
    if "sa" in stages:
        stage_sa(dom, Zs, t0)
    if "heads" in stages:
        stage_heads(dom, Zs, t0)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
