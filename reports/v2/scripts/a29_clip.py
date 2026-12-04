#!/usr/bin/env python3
"""Addendum 29, the pilot's summary (directive section 5, items 3 to 5): one table of solves per network, S_c,1%, where the clipped
interior cells are, and readings N-1 and N-2. No solve. Output <A29 run>/pilot/pilot.json.

Classes of an interior hillslope cell, in this order (a cell takes the first that applies): in U_L of any hollow; in the lower fill
(any traced polygon, not U_L); in the rest of the polygons' 20 m buffer; within 20 m of a channel cell of that network; elsewhere.
A hollow "lost channel" on N1 or N2 when at least one cell of its polygon is channel on N0 and not on that network; a polygon cell
that lies in polygons of both kinds counts with the hollows that lost channel.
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
from a24_common import load_box  # noqa: E402
from a28_common import unpack  # noqa: E402
from a29_common import (  # noqa: E402
    BUFFER_M,
    CLIP_RULE,
    N1_MAX_SC,
    N2_MIN_ENRICHMENT,
    NETWORKS,
    PILOT_GUARD_CORE_H,
    SC_LADDER,
    a28_path,
    network_mask,
    out_path,
)

CLASSES = ["U_L", "lower_fill", "polygon_buffer", "near_channel", "elsewhere"]


def main() -> None:
    from scipy.ndimage import distance_transform_edt
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("pilot", "x")))
    dom = load_box()
    ny, nx = dom["shape"]
    fz = np.load(a28_path("bracket", "field.npz"))
    gz = np.load(out_path("hollow", "geom.npz"))
    ids = [int(q["pick_id"]) for q in load_json(out_path("hollow", "geom.json"))["per_hollow"]]
    UL = np.zeros((ny, nx), dtype=bool)
    poly = np.zeros((ny, nx), dtype=bool)
    polys = {}
    for pid in ids:
        UL.ravel()[gz[f"UL_{pid}"].astype(np.int64)] = True
        polys[pid] = fz[f"poly_{pid}"].astype(np.int64)
        poly.ravel()[polys[pid]] = True
    buf = distance_transform_edt(~poly) <= BUFFER_M
    masks = {k: network_mask(k, dom) for k in NETWORKS}
    out: dict[str, Any] = {"networks": {}, "ladder": list(SC_LADDER), "clip_rule": CLIP_RULE, "buffer_m": BUFFER_M, "classes": CLASSES}
    total_s = 0.0
    for tag in ("N0", "N1", "N2", "N1_cap"):
        p = out_path("pilot", f"{tag}_rows.parquet")
        if not os.path.exists(p):
            continue
        d = pd.read_parquet(p).sort_values("order")
        total_s += float(d.wall_s.sum())
        net = tag.split("_")[0]
        rows = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in d.to_dict("records")]
        rec: dict[str, Any] = {"rows": rows, "n_solves": len(rows), "n_converged": int(d.converged.sum()), "core_h": float(d.wall_s.sum() / 3600.0), "complete": len(rows) == (2 if tag.endswith("cap") else len(SC_LADDER))}
        conv = d[d.converged]
        ok = conv[conv.frac_clipped_interior <= CLIP_RULE]
        rec["lowest_converged"] = None if conv.empty else float(conv.S_c.min())
        rec["Sc_1pct"] = None if ok.empty else float(ok.S_c.min())
        if not ok.empty:
            below = d[d.S_c < ok.S_c.min()]
            rec["Sc_1pct_bracket_below"] = None if below.empty else {"S_c": float(below.S_c.max()), "converged": bool(below.loc[below.S_c.idxmax(), "converged"]),
                                                                    "frac_clipped_interior": float(below.loc[below.S_c.idxmax(), "frac_clipped_interior"])}
        if tag.endswith("cap"):
            out["networks"][tag] = rec
            continue
        cz = np.load(out_path("pilot", f"{tag}_clip.npz"))
        interior = unpack(cz["interior"], (ny, nx))
        near_ch = distance_transform_edt(~masks[net]) <= BUFFER_M
        cls = np.full((ny, nx), 4, dtype=np.int8)
        cls[near_ch] = 3
        cls[buf] = 2
        cls[poly] = 1
        cls[UL] = 0
        lost_h = [pid for pid in ids if (masks["N0"].ravel()[polys[pid]] & ~masks[net].ravel()[polys[pid]]).any()] if net != "N0" else []
        lost = np.zeros((ny, nx), dtype=bool)
        for pid in lost_h:
            lost.ravel()[polys[pid]] = True
        rec["hollows_that_lost_channel"] = lost_h
        rec["where"] = {}
        keys = []
        if rec["lowest_converged"] is not None:
            keys.append(("lowest_converged", rec["lowest_converged"]))
        if rec["Sc_1pct"] is not None and rec["Sc_1pct"] != rec["lowest_converged"]:
            keys.append(("Sc_1pct", rec["Sc_1pct"]))
        n_int = int(interior.sum())
        area_share = [float((interior & (cls == i)).sum() / n_int) for i in range(5)]
        for lab, S_c in keys:
            clip = unpack(cz[f"clip_{S_c:.6g}"], (ny, nx)) & interior
            n_clip = int(clip.sum())
            counts = [int((clip & (cls == i)).sum()) for i in range(5)]
            w: dict[str, Any] = {"S_c": S_c, "n_clipped_interior": n_clip, "n_interior": n_int, "share_clipped": n_clip / n_int,
                                 "classes": {c: {"count": counts[i], "share_of_clipped": counts[i] / max(n_clip, 1), "share_of_interior_area": area_share[i],
                                                 "enrichment": (counts[i] / max(n_clip, 1)) / area_share[i] if area_share[i] > 0 else None} for i, c in enumerate(CLASSES)}}
            in_poly = interior & poly
            w["hollows"] = {"share_of_clipped": float((clip & poly).sum() / max(n_clip, 1)), "share_of_interior_area": float(in_poly.sum() / n_int),
                            "enrichment": float(((clip & poly).sum() / max(n_clip, 1)) / (in_poly.sum() / n_int))}
            if net != "N0":
                a, b = interior & poly & lost, interior & poly & ~lost
                ca, cb = int((clip & a).sum()), int((clip & b).sum())
                w["lost_vs_other"] = {"n_hollows_lost": len(lost_h), "n_hollows_other": len(ids) - len(lost_h),
                                      "lost": {"clipped": ca, "share_of_clipped": ca / max(n_clip, 1), "share_of_interior_area": float(a.sum() / n_int), "clipped_share_of_its_cells": ca / max(int(a.sum()), 1)},
                                      "other": {"clipped": cb, "share_of_clipped": cb / max(n_clip, 1), "share_of_interior_area": float(b.sum() / n_int), "clipped_share_of_its_cells": cb / max(int(b.sum()), 1)}}
            rec["where"][lab] = w
            if lab == "lowest_converged":
                np.save(out_path("pilot", f"{tag}_clipped_interior_lowest.npy"), np.flatnonzero(clip).astype(np.int32))
        out["networks"][tag] = rec
        print(f"{tag}: {rec['n_converged']} of {rec['n_solves']} converged; lowest converged S_c {rec['lowest_converged']}; S_c,1% {rec['Sc_1pct']}; "
              + "; ".join(f"{lab}: hollows enrichment {w['hollows']['enrichment']:.2f}, classes " + ", ".join(f"{c} {w['classes'][c]['enrichment']:.2f}" for c in CLASSES) for lab, w in rec["where"].items())
              + f" [{time.time() - t0:.0f} s]", flush=True)
    n1 = out["networks"].get("N1", {})
    rd: dict[str, Any] = {}
    if n1:
        sc1 = n1.get("Sc_1pct")
        rd["N1"] = {"Sc_1pct_N1": sc1, "max": N1_MAX_SC, "holds": bool(sc1 is not None and sc1 <= N1_MAX_SC), "complete": n1["complete"], "Sc_1pct_N2": out["networks"].get("N2", {}).get("Sc_1pct"),
                    "Sc_1pct_N0": out["networks"].get("N0", {}).get("Sc_1pct")}
        w = n1.get("where", {}).get("lowest_converged")
        if w:
            rd["N2"] = {"S_c": w["S_c"], "enrichment_UL_plus_lower_fill": w["hollows"]["enrichment"], "min": N2_MIN_ENRICHMENT, "holds": bool(w["hollows"]["enrichment"] >= N2_MIN_ENRICHMENT)}
    out["readings"] = rd
    out["core_h"] = total_s / 3600.0
    out["guard_core_h"] = PILOT_GUARD_CORE_H
    dump(json_ready(out), out_path("pilot", "pilot.json"))
    print(f"readings {rd}; pilot core-h {out['core_h']:.1f} [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
