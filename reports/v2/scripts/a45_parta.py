#!/usr/bin/env python3
"""Addendum 45, section 1 (the check) and Part A (S_c on the side slopes, away from the hollows). a45_common.py has the rules.

Stage `blocks`: reproduces the Addendum 42 numbers (67 usable paths, median H 152 m, median head area 6,048 m2; exit 2 if any
differs), then selects the Part A blocks and writes <run>/parta/blocks.npz, blocks.json and a map. No slope is fitted.
Stage `fit`: A1, A2, A3 and the bootstrap on those blocks; writes <run>/parta/partA_sc.json once, with a time stamp. It refuses
to run if the file is there: Part A is not changed afterward.

usage: a45_parta.py blocks | fit
"""
from __future__ import annotations

import sys
import time
from typing import Any

import numpy as np

import a45_common as c
from a45_common import B, dump, json_ready, load_json, out_path


def stage_blocks() -> None:
    from scipy.ndimage import binary_dilation
    t0 = time.time()
    import os
    c.slurm_record(os.path.dirname(out_path("parta", "x")))
    dom, P, paths = c.grid_and_paths()
    use = [p for p in paths if p["usable"]]
    A = P["A"]
    nyb, nxb = A.shape
    af = A.ravel()
    head = np.array([p["nodes"][p["ih"]] for p in paths])
    H = np.array([p["H"] for p in use])
    chk = {"n_paths": len(paths), "n_usable": len(use), "median_H_m": float(np.median(H)), "median_head_area_m2": float(np.median(af[head])), "expected": c.CHECK}
    chk["passed"] = bool(chk["n_usable"] == c.CHECK["n_usable"] and round(chk["median_H_m"]) == c.CHECK["median_H_m"] and round(chk["median_head_area_m2"]) == c.CHECK["median_head_area_m2"])
    dump(json_ready(chk), out_path("check.json"))
    print(f"CHECK: {chk['n_usable']} usable paths of {chk['n_paths']}; median H {chk['median_H_m']:.1f} m; median head area {chk['median_head_area_m2']:.0f} m2: {'passed' if chk['passed'] else 'FAILED'}", flush=True)
    if not chk["passed"]:
        sys.exit(2)

    # ---- the block grid's lattice in the domain's 1 m index
    off = P["off"]
    domain, poly = dom["domain"], dom["poly"]

    def all_cells(mask: np.ndarray) -> np.ndarray:
        m = mask[off[0]:off[0] + nyb * B, off[1]:off[1] + nxb * B]
        return m.reshape(nyb, B, nxb, B).all(axis=(1, 3))

    def any_cell(mask: np.ndarray) -> np.ndarray:
        return ~all_cells(~mask)

    valid = np.isfinite(A)
    inside = all_cells(domain & poly) & valid
    recv = c.receivers(P)

    # catchment above every head: blocks in order of falling area, a block is in if its receiver is in
    catch = np.zeros(af.size, dtype=bool)
    catch[head] = True
    order = np.argsort(-np.where(valid.ravel(), af, -np.inf), kind="stable")
    order = order[valid.ravel()[order]]
    for b_ in order.tolist():
        r = int(recv[b_])
        if r >= 0 and catch[r]:
            catch[b_] = True
    # hollow polygons on the 1 m lattice
    from a28_common import hollows
    from matplotlib.path import Path
    hol1 = np.zeros(domain.shape, dtype=bool)
    for h in hollows():
        ring = h["ring"]
        c0, c1 = int(np.floor(ring[:, 0].min() - dom["x0"])), int(np.ceil(ring[:, 0].max() - dom["x0"]))
        r0, r1 = int(np.floor(dom["y1"] - ring[:, 1].max())), int(np.ceil(dom["y1"] - ring[:, 1].min()))
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, domain.shape[0]), min(c1, domain.shape[1])
        if r1 <= r0 or c1 <= c0:
            continue
        rr, cc = np.mgrid[r0:r1, c0:c1]
        pts = np.column_stack([dom["x0"] + cc.ravel() + 0.5, dom["y1"] - rr.ravel() - 0.5])
        hol1[r0:r1, c0:c1] |= Path(ring).contains_points(pts).reshape(rr.shape)
    hollow = any_cell(hol1)
    # channels: at or downstream of a head block
    chan = np.zeros(af.size, dtype=bool)
    for h_ in head.tolist():
        u = int(h_)
        while u >= 0 and not chan[u]:
            chan[u] = True
            u = int(recv[u])
    chan2 = chan.reshape(nyb, nxb)
    near_chan = binary_dilation(chan2, structure=np.ones((3, 3), dtype=bool))
    road = any_cell(dom["road_dist"] <= c.ROAD_BUFFER_M)
    road0 = any_cell(dom["road_dist"] <= 0.0)
    # planar: D-infinity specific catchment area over the longest upslope distance
    from a40c_measure import path_lengths
    from lemcvt.hydro.dinf import compute_dinf_area, compute_dinf_flow_direction
    L = path_lengths(P)["longest"]
    ang, rf, fi = compute_dinf_flow_direction(P["Zf"], float(B), FD_d8=P["FD"])
    Adinf = compute_dinf_area(P["Zf"], float(B), ang, rf, fi)
    Adinf[~valid] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (Adinf / B) / L
    planar = np.isfinite(ratio) & (ratio >= c.PLANAR[0]) & (ratio <= c.PLANAR[1])
    long_enough = np.isfinite(L) & (L >= c.L_MIN - 1e-9)
    S = P["S"]
    s_pos = np.isfinite(S) & (S > 0)

    conds = [("in the catchment above a mapped head", catch.reshape(nyb, nxb)), ("in a mapped hollow polygon", hollow), ("on or next to a channel", near_chan), ("on a road (10 m buffer)", road),
             ("not nearly planar (a / L outside 0.67 to 1.5)", ~planar), ("L under 24 m", ~long_enough), ("slope not above 0", ~s_pos)]
    keep = inside.copy()
    rows = []
    for name, bad in conds:
        alone = int((inside & bad).sum())
        seq = int((keep & bad).sum())
        keep &= ~bad
        rows.append({"condition": name, "removes_alone": alone, "removes_in_sequence": seq, "left": int(keep.sum())})
    # ---- hillslopes: the channel link each block drains to
    ndon = np.zeros(af.size, dtype=np.int64)
    cf = np.flatnonzero(chan)
    rc = recv[cf]
    np.add.at(ndon, rc[(rc >= 0)], 1)                                # channel donors of each block (the receiver of a channel block is a channel block)
    link = np.full(af.size, -1, dtype=np.int64)
    n_link = 0
    for b_ in cf[np.argsort(af[cf], kind="stable")].tolist():       # rising area: donors before receivers
        if link[b_] < 0:
            link[b_] = n_link
            n_link += 1
        r = int(recv[b_])
        if r >= 0 and ndon[r] == 1:
            link[r] = link[b_]
    grp = np.full(af.size, -1, dtype=np.int64)
    kf = np.flatnonzero(keep.ravel())
    for b_ in kf.tolist():
        u, n = b_, 0
        while True:
            r = int(recv[u])
            if r < 0:
                grp[b_] = n_link + u                                 # leaves the grid without meeting a channel: grouped by where it leaves
                break
            if chan[r]:
                grp[b_] = link[r]
                break
            u = r
            n += 1
            assert n < af.size
    g = grp[kf]
    ids, counts = np.unique(g, return_counts=True)
    rec: dict[str, Any] = {"check": chk, "n_blocks_valid": int(valid.sum()), "n_blocks_inside_study_area": int(inside.sum()), "conditions": rows, "n_used": int(keep.sum()),
                           "n_hillslopes": int(ids.size), "n_hillslopes_on_a_link": int((ids < n_link).sum()), "n_blocks_not_reaching_a_channel": int((g >= n_link).sum()), "n_channel_links": int(n_link),
                           "blocks_per_hillslope": c.quart(counts) | {"max": int(counts.max()) if counts.size else 0, "min": int(counts.min()) if counts.size else 0},
                           "road_no_buffer_removes_alone": int((inside & road0).sum()), "L_used_m": c.quart(L.ravel()[kf]), "a_over_L_inside": c.quart(ratio[inside & long_enough]),
                           "stop": bool(keep.sum() < c.MIN_BLOCKS or ids.size < c.MIN_HILLSLOPES), "written": c.stamp()}
    dump(json_ready(rec), out_path("parta", "blocks.json"))
    xb = P["x0"] + (np.arange(nxb) + 0.5) * B
    yb = P["y1"] - (np.arange(nyb) + 0.5) * B
    np.savez_compressed(out_path("parta", "blocks.npz"), flat=kf, L=L.ravel()[kf], S=S.ravel()[kf], group=g, A=af[kf], a_over_L=ratio.ravel()[kf], x=xb[kf % nxb], y=yb[kf // nxb],
                        keep=keep, inside=inside, chan=chan2, catch=catch.reshape(nyb, nxb), hollow=hollow, road=road, x0=P["x0"], y1=P["y1"], shape=np.array([nyb, nxb]))
    for r_ in rows:
        print(f"  {r_['condition']}: removes {r_['removes_alone']} alone, {r_['removes_in_sequence']} in sequence; {r_['left']} left", flush=True)
    print(f"BLOCKS: {rec['n_blocks_inside_study_area']} inside the study area; {rec['n_used']} used in {rec['n_hillslopes']} hillslopes ({rec['n_blocks_not_reaching_a_channel']} blocks do not reach a mapped channel); "
          f"stop rule {'TRIGGERED' if rec['stop'] else 'not triggered'} [{time.time() - t0:.0f} s]", flush=True)

    # ---- a map to look at (not a report figure)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from a17_common import hillshade
    hs = hillshade(np.where(domain, dom["Z"], np.nan), 1.0)
    ext = (dom["x0"], dom["x0"] + domain.shape[1], dom["y1"] - domain.shape[0], dom["y1"])
    extb = (P["x0"], P["x0"] + nxb * B, P["y1"] - nyb * B, P["y1"])
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(hs, cmap="gray", extent=ext, vmin=0, vmax=1)
    for mask, col in ((catch.reshape(nyb, nxb) & inside, "#0072B2"), (chan2, "#56B4E9"), (keep, "#D55E00")):
        rgba = np.zeros((nyb, nxb, 4))
        rgba[mask] = matplotlib.colors.to_rgba(col, 0.45)
        ax.imshow(rgba, extent=extb, interpolation="nearest")
    ax.set_title(f"Part A blocks (orange, {int(keep.sum())}); catchments above heads (blue); channels (light blue)")
    fig.savefig(out_path("parta", "blocks_map.png"), dpi=150)
    c.cost("blocks", t0)


def fit_block(L: np.ndarray, S: np.ndarray, lam: float, grid: np.ndarray) -> np.ndarray:
    """|ln(S observed / S predicted)| for every block (rows) and every S_c of the grid (columns)."""
    q = (L / lam)[:, None]
    return np.abs(np.log(S[:, None] / c.s_nonlinear(q, grid[None, :]))).astype(np.float32)


def stage_fit() -> None:
    import os
    t0 = time.time()
    target = out_path("parta", "partA_sc.json")
    if os.path.exists(target):
        raise SystemExit(f"{target} exists: Part A is not changed afterward")
    rec0 = load_json(out_path("parta", "blocks.json"))
    if rec0["stop"]:
        raise SystemExit("the stop rule of section 2 is triggered: no fit")
    Z = np.load(out_path("parta", "blocks.npz"))
    L, S, g = Z["L"].astype(float), Z["S"].astype(float), Z["group"]
    n = L.size
    ids, inv = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(ids.size)]
    rng = np.random.default_rng(c.SEED)
    draws = rng.integers(0, ids.size, size=(c.N_BOOT, ids.size))
    grid = c.sc_grid()

    def one(lam: float, label: str) -> dict[str, Any]:
        E = fit_block(L, S, lam, grid)
        med = np.median(E, axis=0)
        k = int(np.argmin(med))
        boot = np.empty(c.N_BOOT)
        for i in range(c.N_BOOT):
            idx = np.concatenate([members[j] for j in draws[i]])
            boot[i] = grid[int(np.argmin(np.median(E[idx], axis=0)))]
        lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
        edge = bool(k == 0 or k == grid.size - 1)
        out = {"label": label, "D_over_U_m": lam, "S_c": float(grid[k]), "error_median_abs_ln": float(med[k]), "error_as_factor": float(np.exp(med[k])), "at_edge": edge, "interval95": [lo, hi],
               "interval_ratio": hi / lo, "interval_end_at_edge": bool(lo <= grid[0] or hi >= grid[-1]), "share_of_draws_at_an_edge": float(((boot <= grid[0]) | (boot >= grid[-1])).mean()),
               "boot_median": float(np.median(boot)), "error_at": {f"{v:g}": float(np.median(np.abs(np.log(S / c.s_nonlinear(L / lam, v))))) for v in (0.345, 0.5, 1.0, 3.0)},
               "signed_median_ln_obs_over_pred": float(np.median(np.log(S / c.s_nonlinear(L / lam, float(grid[k])))))}
        print(f"{label}: S_c {out['S_c']:.3f} (95 % {lo:.3f} to {hi:.3f}; ratio {hi / lo:.2f}); error {out['error_median_abs_ln']:.3f}; at an edge {edge} [{time.time() - t0:.0f} s]", flush=True)
        return out

    a1 = one(c.LAM, "A1: D/U held at 71.4 m")
    e2 = np.abs(np.log(S / c.s_linear(L / c.LAM)))
    a2 = {"label": "A2: linear law, nothing fitted", "D_over_U_m": c.LAM, "error_median_abs_ln": float(np.median(e2)), "error_as_factor": float(np.exp(np.median(e2))),
          "signed_median_ln_obs_over_pred": float(np.median(np.log(S / (L / c.LAM))))}
    print(f"A2: error {a2['error_median_abs_ln']:.3f}", flush=True)
    a1r = one(c.LAM_SENS, "report only: as A1 with D/U held at 38.5 m")

    # A3: both fitted
    g3 = c.sc_grid(c.SC_STEP_A3)
    lam3 = c.DU_GRID
    E3 = np.concatenate([np.abs(np.log(S[:, None] / c.s_nonlinear((L / lam_)[:, None], g3[None, :]))).astype(np.float32) for lam_ in lam3], axis=1)
    med3 = np.median(E3, axis=0)
    k3 = int(np.argmin(med3))
    b3 = np.empty((c.N_BOOT, 2))
    for i in range(c.N_BOOT):
        idx = np.concatenate([members[j] for j in draws[i]])
        kk = int(np.argmin(np.median(E3[idx], axis=0)))
        b3[i] = lam3[kk // g3.size], g3[kk % g3.size]
    a3 = {"label": "A3 (report only): D/U and S_c both fitted", "D_over_U_m": float(lam3[k3 // g3.size]), "S_c": float(g3[k3 % g3.size]), "error_median_abs_ln": float(med3[k3]),
          "D_over_U_interval95": [float(v) for v in np.percentile(b3[:, 0], [2.5, 97.5])], "S_c_interval95": [float(v) for v in np.percentile(b3[:, 1], [2.5, 97.5])],
          "S_c_at_edge": bool(k3 % g3.size in (0, g3.size - 1)), "D_over_U_at_edge": bool(k3 // g3.size in (0, lam3.size - 1)), "grid": {"D_over_U": [float(lam3[0]), float(lam3[-1]), int(lam3.size)], "S_c_step": c.SC_STEP_A3}}
    print(f"A3: D/U {a3['D_over_U_m']:.1f} m ({a3['D_over_U_interval95'][0]:.1f} to {a3['D_over_U_interval95'][1]:.1f}), S_c {a3['S_c']:.2f} ({a3['S_c_interval95'][0]:.2f} to {a3['S_c_interval95'][1]:.2f}); error {a3['error_median_abs_ln']:.3f} [{time.time() - t0:.0f} s]", flush=True)

    # binned medians for figure 1 (slope against distance)
    edges = np.arange(c.L_MIN - 6.0, L.max() + 12.0, 12.0)
    bins = []
    for lo_, hi_ in zip(edges[:-1], edges[1:], strict=True):
        mk = (L >= lo_) & (L < hi_)
        if mk.sum() >= 5:
            q = np.percentile(S[mk], [25, 50, 75])
            bins.append({"L_lo": float(lo_), "L_hi": float(hi_), "L_median": float(np.median(L[mk])), "n": int(mk.sum()), "S_q25": float(q[0]), "S_median": float(q[1]), "S_q75": float(q[2])})
    measured = bool((not a1["at_edge"]) and (not a1["interval_end_at_edge"]))
    t1 = bool(measured and a1["interval_ratio"] <= c.T1_RATIO and a1["error_median_abs_ln"] < a2["error_median_abs_ln"])
    rec = {"written": c.stamp(), "written_epoch": time.time(), "job": os.environ.get("SLURM_JOB_ID"), "n_blocks": int(n), "n_hillslopes": int(ids.size), "seed": c.SEED, "n_boot": c.N_BOOT,
           "search": {"S_c": list(c.SC_RANGE), "step": c.SC_STEP}, "A1": a1, "A2": a2, "A3": a3, "A1_at_38.5_report_only": a1r, "beside_not_used": c.SC_REPORTED,
           "slope_blocks": c.quart(S), "L_blocks": c.quart(L), "bins": bins,
           "T1": {"measured_not_at_edge": measured, "interval_ratio": a1["interval_ratio"], "limit": c.T1_RATIO, "A1_error": a1["error_median_abs_ln"], "A2_error": a2["error_median_abs_ln"], "holds": t1}}
    with open(target, "x") as fh:
        import json
        json.dump(json_ready(rec), fh, indent=1)
    os.chmod(target, 0o444)
    print(f"T-1 {'holds' if t1 else 'fails'}; partA_sc.json written {rec['written']} [{time.time() - t0:.0f} s]", flush=True)
    c.cost("fit", t0)


if __name__ == "__main__":
    {"blocks": stage_blocks, "fit": stage_fit}[sys.argv[1]]()
