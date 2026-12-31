#!/usr/bin/env python3
"""Addendum 46, Part C (directive section 4): the fitted start area beside the mapped heads. This is the only a46 script that reads
Steve's heads, and it refuses to run until <run>/fit.json exists and is read-only.

  1. Area at the 67 heads on the 12 m full-site blocks (Addendum 21's grid, the grid the thresholds were applied on): the
     largest-area block of the 3 x 3 blocks around each head (a21_common.pick_area_cell). Median, middle half, and a 95 % interval
     of the median from 2,000 draws of the heads with replacement (default_rng(46)).
  2. The same at the valley start: the point on each head's divide-to-head path (Addendum 42's paths, rebuilt by
     a45_common.grid_and_paths) at the distance V where the smoothed lidar turns concave (Addendum 42's stored V of the real
     landscape, main case). Paths with no V are left out and counted.
  3. Fitted A_start / median area at the heads (F-2), and / the median at the valley start.
  4. Version 2 (if it was run): the fitted threshold / the median over the heads of the area x slope^2 statistic the threshold was
     applied to (the upstream maximum M at the head's block); the block's own area x slope^2 is given beside it (F-4).
  5. Placement, report only: the starts (study area) of the ladder network with the lowest main misfit against the 67 heads along
     the lidar's flow paths, as a43_heads.py scored head sets (a33_common.FlowDistance, a33b_hitrate.rates, a34c_heads.fscore).
Output <run>/heads/heads.json, heads.npz.
"""
from __future__ import annotations

import os
import stat
import time
from typing import Any

import numpy as np

import a46_common as c
from a46_common import dump, json_ready, load_json, out_path


def summary(v: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    q = np.percentile(v, [25, 50, 75])
    b = np.median(v[rng.integers(0, v.size, size=(c.N_BOOT, v.size))], axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"n": int(v.size), "median": float(q[1]), "q25": float(q[0]), "q75": float(q[2]), "median_ci95": [float(lo), float(hi)]}


def main() -> None:
    fit_path = os.path.join(c.run_dir(), "fit.json")
    if not os.path.exists(fit_path) or (os.stat(fit_path).st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)):
        raise SystemExit("fit.json is missing or writable: Part B is not closed, the heads are not read")
    fit = load_json(fit_path)
    t0 = time.time()
    c.slurm_record(out_path("heads", "x")[:-2])
    from a21_common import pick_area_cell
    from a23_common import FULL_ORIGIN
    from a28_common import heads_v2
    g12 = c.grid12()
    A12 = g12["A"].astype(float)
    x0f, y1f = FULL_ORIGIN
    rng = np.random.default_rng(c.SEED)

    def block_of(x: float, y: float) -> tuple[int, int, int, int]:
        R0, C0 = int(np.floor((y1f - y) / c.B12)), int(np.floor((x - x0f) / c.B12))
        R, C, _a = pick_area_cell(A12, R0, C0)
        return R, C, R0, C0

    heads = heads_v2()
    assert len(heads) == 67
    hb = np.array([block_of(h["x"], h["y"]) for h in heads])
    a_head = A12[hb[:, 0], hb[:, 1]]
    a_head_plain = A12[hb[:, 2], hb[:, 3]]
    T_block = a_head * np.where(g12["S1"][hb[:, 0], hb[:, 1]] > 0, g12["S1"][hb[:, 0], hb[:, 1]], 0.0) ** 2
    M_head = g12["M_a2"][hb[:, 0], hb[:, 1]]
    rec: dict[str, Any] = {"fit_written": fit["written"], "heads": {"area": summary(a_head, rng), "area_block_of_the_point": summary(a_head_plain, rng), "area_x_slope2_block": summary(T_block, rng),
                                                                   "area_x_slope2_upstream_max": summary(M_head, rng), "n_moved_by_3x3": int(((hb[:, 0] != hb[:, 2]) | (hb[:, 1] != hb[:, 3])).sum())}}
    print(f"67 heads on the 12 m full-site blocks: area {rec['heads']['area']}; area x slope2 (upstream maximum) {rec['heads']['area_x_slope2_upstream_max']} [{time.time() - t0:.0f} s]", flush=True)

    # ---- valley start
    import a45_common as c45
    dom, P, paths = c45.grid_and_paths()
    m42 = load_json(c.rpath("A42_RUN", "measure", "measure.json"))
    # Addendum 42 stores V of each path in measure/arrays.npz (pick_id, V_LID: main case, NaN where the path has no V), not in
    # measure.json. (The first run of this script, job 57569974 on 31 December, looked for it in measure.json and stopped here,
    # after the head areas above had been printed and after fit.json was closed. Only this lookup was changed.)
    a42 = np.load(c.rpath("A42_RUN", "measure", "arrays.npz"))
    V = {int(i): (float(v) if np.isfinite(v) else None) for i, v in zip(a42["pick_id"], a42["V_LID"], strict=True)}
    a_valley, a_valley_plain, v_used, ids = [], [], [], []
    for p in paths:
        v = V.get(int(p["pick_id"]))
        if v is None or not p["usable"]:
            continue
        x, y = float(np.interp(v, p["s"], p["x"])), float(np.interp(v, p["s"], p["y"]))
        R, C, R0, C0 = block_of(x, y)
        a_valley.append(A12[R, C])
        a_valley_plain.append(A12[R0, C0])
        v_used.append(v)
        ids.append(int(p["pick_id"]))
    rec["valley_start"] = {"area": summary(np.array(a_valley), rng), "area_block_of_the_point": summary(np.array(a_valley_plain), rng), "n_paths_with_V": len(v_used), "n_paths": len(paths),
                           "median_V_m": float(np.median(v_used)), "a42_median_V": m42["V_vs_H"]["V"]}
    print(f"valley start ({len(v_used)} of {len(paths)} paths, median V {np.median(v_used):.0f} m): area {rec['valley_start']['area']} [{time.time() - t0:.0f} s]", flush=True)

    # ---- the fitted values beside them
    def beside(grp: str, kind: str = "nonlinear") -> dict[str, Any] | None:
        g = fit["groups"].get(grp)
        if not g or not g[kind]:
            return None
        o = g[kind]["main"]
        return {"best_threshold": o["best_threshold"], "A_start": o["best_A_start"], "interval_A_start": o.get("interval_A_start"), "A_start_over_heads": o["best_A_start"] / rec["heads"]["area"]["median"],
                "interval_over_heads": [q / rec["heads"]["area"]["median"] for q in o["interval_A_start"]] if o.get("interval_A_start") else None,
                "A_start_over_valley_start": o["best_A_start"] / rec["valley_start"]["area"]["median"], "second_misfit_A_start": g[kind]["second"]["best_A_start"],
                "second_misfit_A_start_over_heads": g[kind]["second"]["best_A_start"] / rec["heads"]["area"]["median"]}

    rec["fitted"] = {grp: {"nonlinear": beside(grp), "linear": beside(grp, "linear")} for grp in fit["groups"]}
    m = rec["fitted"].get("v1_dx1_main", {}).get("nonlinear")
    if m:
        r = m["A_start_over_heads"]
        rec["F2"] = {"ratio": r, "range": list(c.F2_RANGE), "holds": bool(c.F2_RANGE[0] <= r <= c.F2_RANGE[1]), "side": "in range" if c.F2_RANGE[0] <= r <= c.F2_RANGE[1] else ("low" if r < c.F2_RANGE[0] else "high"),
                     "nearer_in_log": "heads" if abs(np.log(r)) <= abs(np.log(m["A_start_over_valley_start"])) else "valley start"}
    g2 = fit["groups"].get("v2_dx1_main")
    if g2 and g2["nonlinear"]:
        t = g2["nonlinear"]["main"]["best_threshold"]
        r = t / rec["heads"]["area_x_slope2_upstream_max"]["median"]
        rec["F4"] = {"fitted_threshold": t, "ratio": r, "ratio_to_block_value": t / rec["heads"]["area_x_slope2_block"]["median"], "range": list(c.F4_RANGE), "holds": bool(c.F4_RANGE[0] <= r <= c.F4_RANGE[1])}
    else:
        rec["F4"] = {"holds": None, "note": "version 2 was not run"}
    print(f"F-2: {rec.get('F2')}; F-4: {rec['F4']}", flush=True)

    # ---- placement (report only)
    from a29_hollow import load_a28_field
    from a33_common import FlowDistance
    from a33b_hitrate import N_MAPPED, rates
    from a34c_heads import fscore
    from a43_common import STORED_HEADS
    ny, nx = dom["shape"]
    f, _fz = load_a28_field()
    mapped = f.head_cell_row.to_numpy(dtype=np.int64) * nx + f.head_cell_col.to_numpy(dtype=np.int64)
    assert mapped.size == N_MAPPED
    fd = FlowDistance(dom, mapped)
    G = c.load_grid(1)
    poly = (G["poly"] & G["domain"]).ravel()
    from a32_common import channel_tops
    place: dict[str, Any] = {}
    arr: dict[str, np.ndarray] = {"head_area": a_head, "valley_area": np.array(a_valley), "valley_pick_id": np.array(ids)}
    for grp in ("v1_dx1_main", "v2_dx1_main"):
        g = fit["groups"].get(grp)
        if not g or not g["nonlinear"]:
            continue
        thr = g["nonlinear"]["main"]["lowest_ladder_threshold"]
        nets = np.load(out_path("networks", f"{grp}.npz"))
        net = np.unpackbits(nets[f"T{thr:g}"])[: ny * nx].reshape(ny, nx).astype(bool)
        tops = channel_tops(net, G)
        starts = tops[poly[tops]]
        rt = rates(fd.matrix(starts).astype(np.float32).astype(float))
        for r_ in rt.values():
            r_["F"] = fscore(r_["hit_rate"], r_["accuracy"])
        place[grp] = {"ladder_threshold": thr, "n_starts": int(starts.size), "rates": rt, "F50": rt["50"]["F"]}
        arr[f"starts_{grp}"] = starts
        print(f"placement, {grp} at {thr:g}: {starts.size} starts; at 50 m hit rate {rt['50']['hit_rate']:.2f}, accuracy {rt['50']['accuracy']:.2f}, F {rt['50']['F']:.2f} [{time.time() - t0:.0f} s]", flush=True)
    rec["placement"] = place
    rec["placement_stored"] = {k: dict(zip(("name", "n", "area", "slope", "distance", "F50"), val, strict=True)) for k, val in STORED_HEADS.items()}
    rec["time"] = c.stamp()
    dump(json_ready(rec), out_path("heads", "heads.json"))
    np.savez_compressed(out_path("heads", "heads.npz"), head_x=np.array([h["x"] for h in heads]), head_y=np.array([h["y"] for h in heads]), **arr)


if __name__ == "__main__":
    main()
