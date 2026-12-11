#!/usr/bin/env python3
"""Addendum 36: Table 1 (one row per run), the per-grid detail tables and the readings F-1 to F-4, from <run>/fit/dx*.json and,
when present, <run>/space/dx*.json. Writes <run>/post/tables.json and tables.md. The verdict words follow directive sections 4 and 5:

  F-1  (A1, A3): the 1 m coefficients and surface equal plain AD's.
  F-2  converges = max/min of the ratio over the grids run < 1.2 and the ratio at the finest grid run within 0.8 to 1.2.
  F-3  partition = the fix assigns channel treatment by a per-cell label (A4, A5): the verdict word is "partition" whatever F-2 gives;
       F-2 is reported beside it.
  verdict: A1, A3 -> "no change at 1 m" when F-1 holds and F-2 fails; A2 -> "converges with a length scale" when F-2 holds, else
       "diverges"; plain, split, SPACE -> "converges" or "diverges" by F-2.
usage: a36_tables.py
"""
from __future__ import annotations

import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a36_common import F2_AT_1M, F2_VARIATION, PLAIN_NAME, RUN_ORDER, SPACINGS, dump, json_ready, load_json, out_path  # noqa: E402


def f2(r: dict[int, float]) -> dict[str, Any]:
    ds = sorted(r)
    vals = [r[d] for d in ds]
    var = max(vals) / min(vals)
    fine = r[ds[0]]
    return {"max_over_min": var, "finest_dx": ds[0], "ratio_finest": fine, "varies_lt_20pct": bool(var < F2_VARIATION), "finest_within_20pct_of_1": bool(F2_AT_1M[0] <= fine <= F2_AT_1M[1]),
            "converges": bool(var < F2_VARIATION and F2_AT_1M[0] <= fine <= F2_AT_1M[1]), "log_slope_1_to_8": None}


def fmt(x: float | None, nd: int = 2) -> str:
    if x is None:
        return ""
    if abs(x) >= 100:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.{nd}f}"


def main() -> None:
    import math
    R = {d: load_json(out_path("fit", f"dx{d}.json")) for d in SPACINGS}
    rows: dict[str, Any] = {}
    for run in RUN_ORDER:
        q = {d: R[d]["runs"][run] for d in SPACINGS}
        ratio = {d: q[d]["steepness"]["ratio"] for d in SPACINGS}
        row: dict[str, Any] = {"run": run, "name": PLAIN_NAME[run], "ratio": ratio, "ratio_median": {d: q[d]["steepness"]["ratio_median"] for d in SPACINGS},
                               "ratio_on_network": {d: q[d]["steepness"]["on_network"]["ratio"] for d in SPACINGS},
                               "ratio_package": {d: q[d]["steepness"].get("ratio_package_domain") for d in SPACINGS},
                               "n_nonpositive": {d: q[d]["steepness"]["n_nonpositive"] for d in SPACINGS}, "n_cells": {d: q[d]["steepness"]["n_cells"] for d in SPACINGS},
                               "relief_1m": q[1]["relief_m"], "gradient_ratio_1m": q[1]["gradient_ratio"], "F2": f2(ratio)}
        row["F2"]["log_slope_1_to_8"] = math.log(ratio[8] / ratio[1]) / math.log(8.0)
        if run != "split":
            vp = q[1]["vs_plain"]
            row["vs_plain_1m"] = {"max_abs_m": vp["max_abs_m"], "identical": bool(vp["identical_bits"]), "coefficients_identical": bool(vp["cK_identical_bits"]),
                                  "ratio_over_plain": ratio[1] / R[1]["runs"]["plain"]["steepness"]["ratio"]}
        else:
            row["vs_plain_1m"] = {"max_abs_m": None, "identical": False, "coefficients_identical": False, "ratio_over_plain": ratio[1] / R[1]["runs"]["plain"]["steepness"]["ratio"]}
        if "label" in q[1]:
            row["label"] = {d: q[d]["label"] for d in SPACINGS}
        if run.startswith("A2_"):
            row["filter_cells"] = {d: q[d]["filter_cells"] for d in SPACINGS}
        if run.startswith("A5_"):
            row["factor"] = {d: q[d]["factor"] for d in SPACINGS}
        if run.startswith("A4_"):
            row["valley_w_gt_d"] = {d: {"n": q[d]["n_valley_w_gt_d"], "share": q[d]["share_valley_w_gt_d"], "n_valley": q[d]["n_valley"], "w_quantiles": q[d]["w_valley_quantiles_m"]} for d in SPACINGS}
        c = row["F2"]["converges"]
        if run in ("A1", "A3", "A3L"):
            f1 = row["vs_plain_1m"]["identical"]
            row["F1"] = f1
            row["verdict"] = "no change at 1 m" if (f1 and not c) else ("converges" if c else "diverges")
        elif run.startswith("A2_"):
            row["verdict"] = "converges with a length scale" if c else "diverges"
        elif run.startswith(("A4_", "A5_")):
            row["verdict"] = "partition"
        else:
            row["verdict"] = "converges" if c else "diverges"
        rows[run] = row
    # SPACE (Part B), when run
    space: dict[str, Any] = {}
    for d in SPACINGS:
        p = out_path("space", f"dx{d}.json")
        if os.path.exists(p):
            space[str(d)] = load_json(p)
    out = {"rows": rows, "lidar": {d: R[d]["lidar"] for d in SPACINGS}, "network": {d: R[d]["network"] for d in SPACINGS}, "n_cells": {d: R[d]["n_cells"] for d in SPACINGS},
           "n_poly": {d: R[d]["n_poly"] for d in SPACINGS}, "check_a25": R[1].get("check_a25_AD_f35_25"), "fixed": R[1]["fixed"], "space": space,
           "solve": {d: {r: R[d]["runs"][r].get("solve") for r in RUN_ORDER if r != "split"} for d in SPACINGS}, "wall_s": {d: R[d].get("wall_s") for d in SPACINGS}}
    dump(json_ready(out), out_path("post", "tables.json"))
    L: list[str] = []
    L.append("| run | δ = 1 m | 2 m | 4 m | 8 m | largest ÷ smallest | at 1 m: ratio ÷ plain AD's | at 1 m: largest elevation difference from plain AD (m) | relief at 1 m (m) | hillslope gradient ÷ lidar at 1 m | cells labeled channel at 1 m | F-2 | verdict |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for run in RUN_ORDER:
        r = rows[run]
        vp = r["vs_plain_1m"]
        dz = "" if vp["max_abs_m"] is None else ("0 (identical)" if vp["identical"] else fmt(vp["max_abs_m"]))
        lab = f"{100 * r['label'][1]['share_labeled']:.2f} %" if "label" in r else ""
        L.append(f"| {r['name']} | " + " | ".join(fmt(r["ratio"][d]) for d in SPACINGS) + f" | {fmt(r['F2']['max_over_min'])} | {fmt(vp['ratio_over_plain'])} | {dz} | {fmt(r['relief_1m'])} | {fmt(r['gradient_ratio_1m'])} | {lab} | "
                 f"{'holds' if r['F2']['converges'] else 'fails'} | {r['verdict']} |")
    lid = out["lidar"]
    L.append("| For reference: the lidar, measured the same way | " + " | ".join(fmt(lid[d]["ratio"]) for d in SPACINGS) + f" | {fmt(max(lid[d]['ratio'] for d in SPACINGS) / min(lid[d]['ratio'] for d in SPACINGS))} | | | {fmt(lid[1]['relief_m'])} | 1.00 | | | |")
    L.append("")
    L.append("| run | filter in cells at 1, 2, 4, 8 m |")
    L.append("|---|---|")
    for run in RUN_ORDER:
        if run.startswith("A2_"):
            L.append(f"| {rows[run]['name']} | " + ", ".join(("1 (no filter)" if rows[run]["filter_cells"][d] == 1 else str(rows[run]["filter_cells"][d])) for d in SPACINGS) + " |")
    L.append("")
    L.append("| run | δ (m) | cells labeled channel, share of the study area | share of the split network's cells that are labeled | share of the labeled cells on the split network | valley cells with w > δ (count, share of valley cells) | Hergarten's factor |")
    L.append("|---|---|---|---|---|---|---|")
    for run in RUN_ORDER:
        if "label" in rows[run] and run != "split":
            for d in SPACINGS:
                lb = rows[run]["label"][d]
                wd = rows[run].get("valley_w_gt_d", {}).get(d)
                L.append(f"| {rows[run]['name']} | {d} | {100 * lb['share_labeled']:.2f} % ({lb['n_labeled']:,} of {lb['n_poly']:,}) | {lb['share_of_network_labeled']:.2f} | {lb['share_of_labeled_on_network']:.2f} | "
                         + (f"{wd['n']:,} ({100 * wd['share']:.2f} %)" if wd else "") + f" | {fmt(rows[run]['factor'][d]) if 'factor' in rows[run] else ''} |")
    L.append("")
    L.append("| run | on the split network's cells only: 1 m | 2 m | 4 m | 8 m | median of S·A^m ÷ k_s: 1 m | 2 m | 4 m | 8 m | cells with S ≤ 0 dropped: 1 m | 2 m | 4 m | 8 m |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for run in RUN_ORDER:
        r = rows[run]
        L.append(f"| {r['name']} | " + " | ".join(fmt(r["ratio_on_network"][d]) for d in SPACINGS) + " | " + " | ".join(fmt(r["ratio_median"][d]) for d in SPACINGS) + " | "
                 + " | ".join(f"{r['n_nonpositive'][d]:,} of {r['n_cells'][d]:,}" for d in SPACINGS) + " |")
    with open(out_path("post", "tables.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
