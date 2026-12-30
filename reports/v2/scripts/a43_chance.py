#!/usr/bin/env python3
"""Addendum 43, follow-up (second paste of 2026-12-29). No solve.

1. Chance baseline for F at 50 m at Tennessee Valley. For each model the same number of heads is placed at random and scored
   exactly as the model's heads are (a43_headmaps.py: flow-path distance on the lidar's 1 m D8 to the 67 mapped heads, 50 m,
   precision = heads within 50 m of a mapped head / heads, recall = mapped heads with a head within 50 m / 67, F their harmonic
   mean). A random head is a 12 m block drawn without replacement; its cell is the block's cell of largest 1 m lidar area, as
   a27_heads.mask_from_surface places a rule-found head, and the block counts as inside the study area if that cell is.
     (a) any block inside the study area
     (b) only blocks whose lidar D8 area (12 m blocks) lies within the 5th to 95th percentile of that of the 67 mapped heads,
         each mapped head read at the largest-area block of the 3 x 3 around its point (the Addendum 40 rule)
   1,000 draws each, seed 43. Reported: median and 2.5th to 97.5th percentile of F, and the share of draws with F at least the
   model's own.
2. headmaps_on_own_topography_paper.png: the figure without a title, the white patch in panel C labelled (a43_headmaps.fig2).
Writes <run>/heads/chance.json, <run>/post/chance_table.md.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a35_pubstyle as ps  # noqa: E402
from a43_common import HEAD_B, c36, dump, json_ready, load_json, out_path, rpath  # noqa: E402
from a43_headmaps import NAME, X_MATCH, compute, fig2  # noqa: E402

SEED = 43
N_DRAWS = 1000
ROWS = ("ML", "MN", "LS", "NL", "LID")


def main() -> None:
    from a27_common import head_cell, md_products
    from a27_heads import box_origin
    from a33_common import FlowDistance
    from a34c_heads import fscore
    t0 = time.time()
    ps.apply()
    print("ESTIMATE a43_chance: the head rule on 6 surfaces again (30 s), flow-path distances from about 9,000 block cells to 67 heads, 10 x 1,000 draws by indexing, one figure: about 5 min on 2 CPUs = 0.2 core-h.", flush=True)
    rec, arr, ctx = compute()
    assert rec["check_ok"]
    dom, nx = ctx["dom"], ctx["nx"]
    ny = dom["shape"][0]
    # ---- 2. the paper version of the figure, and what the white patch in panel C is
    gap = dom["domain"] & ~np.isfinite(ctx["Z1"]["MN"])
    G2 = c36.load_grid(rec["mn_grid_m"])
    rr, cc = np.nonzero(gap)
    d = int(rec["mn_grid_m"])
    R2 = np.clip(((G2["y1"] - (dom["y1"] - rr - 0.5)) / d).astype(int), 0, G2["valid"].shape[0] - 1)
    C2 = np.clip((((dom["x0"] + cc + 0.5) - G2["x0"]) / d).astype(int), 0, G2["valid"].shape[1] - 1)
    gap_rec = {"n_cells_in_domain": int(gap.sum()), "n_cells_in_study_area": int((gap & dom["poly"]).sum()), "share_whose_2m_cell_is_not_in_the_2m_domain": float((~G2["valid"][R2, C2]).mean()) if rr.size else None,
               "share_whose_2m_cell_is_held": float(G2["fixed"][R2, C2].mean()) if rr.size else None}
    print("the white patch of panel C:", gap_rec, flush=True)
    f2, interval = fig2(rec, arr, ctx, os.path.dirname(out_path("pub", "x")), paper=True)
    print(f2["png"], interval, flush=True)
    # ---- 1. chance
    b = HEAD_B
    fr0, fc0 = box_origin(dom)
    off_r, off_c = (-fr0) % b, (-fc0) % b
    hj = load_json(rpath("A35_RUN", "heads", "heads.json"))
    assert (off_r, off_c) == tuple(int(q) for q in hj["off"])
    domain = dom["domain"]
    poly = dom["poly"] & domain
    P = md_products(np.where(domain, dom["Z"], np.nan)[off_r:, off_c:], b)
    A1 = np.where(domain, dom["A"], np.nan)
    nyb, nxb = P["A"].shape
    cells, areas, blocks = [], [], []
    for rb in range(nyb):
        for cb in range(nxb):
            r_lo, c_lo = off_r + rb * b, off_c + cb * b
            sub = A1[r_lo:min(r_lo + b, ny), c_lo:min(c_lo + b, nx)]
            if sub.size == 0 or not np.isfinite(sub).any() or not np.isfinite(P["A"][rb, cb]):
                continue
            k = int(np.nanargmax(sub))
            r, c = r_lo + k // sub.shape[1], c_lo + k % sub.shape[1]
            if poly[r, c]:
                cells.append(r * nx + c)
                areas.append(float(P["A"][rb, cb]))
                blocks.append((rb, cb))
    cells_a, areas_a = np.array(cells, dtype=np.int64), np.array(areas)
    mapped = arr["mapped"]
    # every model head must be one of the candidate cells, or the baseline is not scored on the same footing
    cand = set(cells_a.tolist())
    inside = {k: float(np.mean([int(h) in cand for h in arr[f"{k}_heads"].tolist()])) for k in ROWS}
    mb = np.array([head_cell(P["A"], int((m // nx - off_r) // b), int((m % nx - off_c) // b)) for m in mapped.tolist()])
    a_map = P["A"][mb[:, 0], mb[:, 1]]
    lo, hi = (float(q) for q in np.percentile(a_map, [5, 95]))
    in_b = (areas_a >= lo) & (areas_a <= hi)
    print(f"candidate blocks inside the study area: {cells_a.size:,}; mapped heads' lidar block area: median {np.median(a_map):,.0f} m2, 5th to 95th percentile {lo:,.0f} to {hi:,.0f} m2; blocks in that range: {int(in_b.sum()):,}; "
          f"share of each model's heads that are candidate cells: {inside} [{time.time() - t0:.0f} s]", flush=True)
    fd = FlowDistance(dom, mapped)
    Dm = fd.matrix(cells_a).astype(np.float32).astype(float)
    near = Dm <= X_MATCH                                           # [candidate, mapped]
    any_near = near.any(axis=1)
    print(f"distances from {cells_a.size:,} cells done; {int(any_near.sum()):,} candidate blocks are within 50 m of a mapped head ({any_near.mean():.3f} of all; {any_near[in_b].mean():.3f} of the area-limited ones) "
          f"[{time.time() - t0:.0f} s]", flush=True)
    rng = np.random.default_rng(SEED)
    out: dict[str, Any] = {"seed": SEED, "n_draws": N_DRAWS, "x_match_m": X_MATCH, "n_candidates": {"a": int(cells_a.size), "b": int(in_b.sum())}, "area_range_m2": [lo, hi], "mapped_area_median_m2": float(np.median(a_map)),
                           "share_of_candidates_within_50m": {"a": float(any_near.mean()), "b": float(any_near[in_b].mean())}, "share_of_model_heads_that_are_candidates": inside, "white_patch": gap_rec, "rows": {}}
    pools = {"a": np.arange(cells_a.size), "b": np.nonzero(in_b)[0]}
    for k in ROWS:
        s = rec["surfaces"][k]
        n = s["n_heads"]
        row: dict[str, Any] = {"name": NAME[k], "grid_m": s["grid_m"], "n_heads": n, "F": s["F"], "precision": s["precision"], "recall": s["recall"]}
        for way, pool in pools.items():
            assert pool.size >= n, (k, way, pool.size, n)
            F = np.empty(N_DRAWS)
            Pr = np.empty(N_DRAWS)
            Rc = np.empty(N_DRAWS)
            for i in range(N_DRAWS):
                idx = rng.choice(pool, size=n, replace=False)
                Pr[i] = any_near[idx].mean()
                Rc[i] = near[idx].any(axis=0).mean()
                F[i] = fscore(Rc[i], Pr[i])
            row[way] = {"F_median": float(np.median(F)), "F_lo": float(np.percentile(F, 2.5)), "F_hi": float(np.percentile(F, 97.5)), "share_reaching_model_F": float(np.mean(F >= s["F"])),
                        "precision_median": float(np.median(Pr)), "recall_median": float(np.median(Rc))}
        out["rows"][k] = row
        print(f"{NAME[k]}: {n} heads, F {s['F']:.3f}; (a) {row['a']}; (b) {row['b']}", flush=True)
    only = [a for a in sys.argv[1:] if a in ROWS]                 # e.g. "MN": keep the stored rows of every other surface
    if only and os.path.exists(out_path("heads", "chance.json")):
        # the draws above are made for every row in the same order with the same generator, so a named row gets the numbers
        # the full run gives it; the other rows are put back as stored, because a changed head count before them in the
        # sequence shifts their random draws in the third decimal
        stored = load_json(out_path("heads", "chance.json"))
        for k in ROWS:
            if k not in only:
                out["rows"][k] = stored["rows"][k]
    dump(json_ready(out), out_path("heads", "chance.json"))
    md = ["| Surface | Grid (m) | Heads | F | Chance (a), anywhere: median F (95 % range) | Share of draws reaching F | Chance (b), area-limited: median F (95 % range) | Share of draws reaching F |", "|---|---|---|---|---|---|---|---|"]
    for k in ROWS:
        r = out["rows"][k]
        md.append(f"| {r['name']} | {r['grid_m']} | {r['n_heads']} | {r['F']:.3f} | {r['a']['F_median']:.3f} ({r['a']['F_lo']:.3f} to {r['a']['F_hi']:.3f}) | {r['a']['share_reaching_model_F']:.3f} | "
                  f"{r['b']['F_median']:.3f} ({r['b']['F_lo']:.3f} to {r['b']['F_hi']:.3f}) | {r['b']['share_reaching_model_F']:.3f} |")
    with open(out_path("post", "chance_table.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
