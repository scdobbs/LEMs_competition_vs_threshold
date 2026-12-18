#!/usr/bin/env python3
"""Addendum 39, Part 2 (directive section 2): which cells make the dip near 400 to 500 m2 in the nonlinear split model's
slope-area curves? Stored Addendum 38 surfaces only; nothing is solved and nothing is fixed.

Per site, for the lidar, the linear split model (scored pass) and the stored nonlinear split surfaces (scored pass; at AP also
the D = 0.0033 run), the slope-area cells are computed exactly as a38_measure / a35_compute.stage_sa (study area; the surface
smoothed at 2 m, the version Addendum 38 used; area on the surface's own filled D8; steepest drop to a neighbour; slope > 0),
and the cells of the 0.1-decade bins from 10^2.3 to 10^3.0 m2 (200 to 1,000 m2, bins 23 to 29) are split into four classes,
in this order of precedence:
  channel      channel cells of the surface's own network (the scored pass's mask; for the lidar, its network under C_site);
  held         held cells and cells next to one (8 neighbours);
  near         hillslope cells within 2 cells (Chebyshev) of the network;
  other        every other hillslope cell.
Per bin and class: cell count and median slope. The unsmoothed 1 m version is stored beside it.

Added diagnostics (mine, to say why): every cell of those bins is followed down the surface's own D8 (the smoothed, filled
surface the areas come from) to the first cell of the network; "entry at an upper end" means that cell is within ENTRY_TOP_CELLS
cells along the lidar's D8 below one of the network's upper ends (the cell arrives down the valley axis above a channel head);
"entry at the side" is any other network cell; "no entry" leaves the domain or stops at a held cell first. Also per cell: the
distance to the network, the lidar's drainage area and the profile position. Per bin: counts and median slopes by entry type.

"Low" cells (item 2) are those whose slope is below half the lidar's median slope for their bin; they are saved for the map.
Outputs <A39 run>/dip/<site>/{dip.json, low_<surface>.npz}.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a38_common import SITES, dump, json_ready, load_json, slurm_record  # noqa: E402
from a38_common import out_path as a38_out  # noqa: E402
from a38_parta import SUB, model_domain  # noqa: E402
from a38_parta import pa as pa38  # noqa: E402
from a39_common import DIP_BINS, LOW_FACTOR, NEAR_NETWORK_CELLS, out_path  # noqa: E402

ENTRY_TOP_CELLS = 5
CLASSES = ("channel", "held", "near", "other")
ENTRIES = ("upper_end", "side", "none")
PLAIN = {"LID": "Real landscape (lidar), its network under C_site", "LS": "Linear split model, own network", "NL": "Nonlinear split model, own network",
         "NLD": "Nonlinear split model, D 0.0033, own network"}


def load_mask(site: str, run: str, k: int, shape: tuple[int, int]) -> np.ndarray:
    z = np.load(pa38(site, f"{run}_masks.npz"))
    return np.unpackbits(z[f"it{k}"])[: shape[0] * shape[1]].reshape(shape).astype(bool)


def surfaces(site: str, dom: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {"LID": {"Z": dom["Z"], "mask": dom["net_C_site"], "pass": None}}
    for run in ("LS", "NL", "NLD"):
        p = pa38(site, f"{run}.json")
        if not os.path.exists(p):
            continue
        r = load_json(p)
        k = int(r["scored_pass"])
        out[run] = {"Z": np.load(pa38(site, f"{run}_it{k}.npy")).astype(float), "mask": load_mask(site, run, k, dom["shape"]), "pass": k, "status": r["status"], "S_c": r.get("S_c"), "A_min_m2": r.get("A_min_m2")}
    return out


def top_zone(mask: np.ndarray, dom: dict[str, Any], n_cells: int) -> tuple[np.ndarray, np.ndarray]:
    """(upper ends of the network, network cells within n_cells along the lidar's D8 below an upper end), both as masks."""
    from a21_common import receiver_flat
    from a32_common import channel_tops
    recv = receiver_flat(dom["FD"])
    tops = channel_tops(mask, dom)
    zone = np.zeros(mask.size, dtype=bool)
    cur = tops.copy()
    for _ in range(n_cells + 1):
        zone[cur] = True
        nxt = recv[cur]
        nxt = nxt[nxt >= 0]
        cur = nxt[mask.ravel()[nxt]]
        if cur.size == 0:
            break
    tm = np.zeros(mask.size, dtype=bool)
    tm[tops] = True
    return tm.reshape(mask.shape), zone.reshape(mask.shape)


def entry_cell(start: np.ndarray, recv: np.ndarray, stop: np.ndarray, max_steps: int = 20000) -> np.ndarray:
    """For each start cell (flat index): the first cell with stop = True on its downstream path (itself included), or -1."""
    cur = start.copy()
    out = np.full(start.size, -1, dtype=np.int64)
    live = np.ones(start.size, dtype=bool)
    for _ in range(max_steps):
        hit = live & stop[np.where(cur >= 0, cur, 0)] & (cur >= 0)
        out[hit] = cur[hit]
        live &= ~hit
        live &= cur >= 0
        if not live.any():
            break
        cur = np.where(live, recv[np.where(cur >= 0, cur, 0)], -1)
    return out


def main() -> None:
    from a21_common import receiver_flat
    from a23_common import fill_and_route, gaussian_smooth_nan
    from a35_common import BIN_DEC, SMOOTH_M
    from a35_compute import bin_index, steepest_slope
    from scipy.ndimage import binary_dilation, distance_transform_edt
    p = argparse.ArgumentParser()
    p.add_argument("--site", required=True, choices=list(SITES))
    a = p.parse_args()
    site = a.site
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("dip", site, "x")))
    dom = model_domain(site)
    fv = load_json(a38_out(SUB, site, "setup.json"))["field_values"]
    cells = dom["poly"] & dom["domain"]
    held = dom["outlets"]
    held_zone = binary_dilation(held, structure=np.ones((3, 3), dtype=bool)) & dom["domain"]
    sa38 = load_json(a38_out("partb", site, "sa.json"))
    S = surfaces(site, dom)
    k3 = np.ones((2 * NEAR_NETWORK_CELLS + 1,) * 2, dtype=bool)
    rec: dict[str, Any] = {"site": site, "bins": list(DIP_BINS), "bin_edges_m2": [float(10 ** (k * BIN_DEC)) for k in list(DIP_BINS) + [DIP_BINS[-1] + 1]], "classes": CLASSES, "entries": ENTRIES,
                           "entry_top_cells": ENTRY_TOP_CELLS, "near_network_cells": NEAR_NETWORK_CELLS, "low_factor": LOW_FACTOR, "field_values": fv, "versions": {}}
    for ver, sigma in (("2m", SMOOTH_M), ("1m", 0.0)):
        per: dict[str, Any] = {}
        lid_med: dict[int, float] = {}
        for key, s in S.items():
            mask = s["mask"] & dom["domain"]
            Z = np.where(dom["domain"], s["Z"], np.nan)
            if sigma > 0:
                Z = gaussian_smooth_nan(Z, sigma)
            fr = fill_and_route(Z, 1.0)
            Sl = steepest_slope(Z)
            ok = cells & np.isfinite(fr["A"]) & np.isfinite(Sl) & (Sl > 0)
            kb = np.full(Z.shape, -999, dtype=np.int64)
            kb[ok] = bin_index(fr["A"][ok])
            # regression: the whole-bin medians must be the stored Addendum 38 ones
            stored = {b["bin"]: b for b in sa38["versions"][ver]["per_surface"][key]["bins"]}
            cls = np.full(Z.shape, 3, dtype=np.int8)
            cls[binary_dilation(mask, structure=k3)] = 2
            cls[held_zone] = 1
            cls[mask & ~held] = 0
            tops, zone = top_zone(mask, dom, ENTRY_TOP_CELLS)
            recv = receiver_flat(fr["FD"])
            stop = (mask | held | ~dom["domain"]).ravel()
            dist = distance_transform_edt(~mask)
            sel = ok & (kb >= DIP_BINS[0]) & (kb <= DIP_BINS[-1])
            idx = np.flatnonzero(sel.ravel())
            ent = entry_cell(idx, recv, stop)
            e_type = np.full(idx.size, 2, dtype=np.int8)
            has = ent >= 0
            on_net = np.zeros(idx.size, dtype=bool)
            on_net[has] = mask.ravel()[ent[has]]
            e_type[on_net] = 1
            up = np.zeros(idx.size, dtype=bool)
            up[on_net] = zone.ravel()[ent[on_net]]
            e_type[up] = 0
            kk, sl, cl = kb.ravel()[idx], Sl.ravel()[idx], cls.ravel()[idx]
            a_own, a_lid, dn = fr["A"].ravel()[idx], dom["A"].ravel()[idx], dist.ravel()[idx]
            rows = []
            for k in DIP_BINS:
                inb = kk == k
                n = int(inb.sum())
                med = float(np.median(sl[inb])) if n else None
                st = stored.get(k)
                if st is not None:
                    assert n == st["n"] and abs(med - st["median"]) <= 1e-12 * max(1.0, st["median"]), (site, ver, key, k, n, med, st)
                if key == "LID":
                    lid_med[k] = med
                row: dict[str, Any] = {"bin": k, "area_mid_m2": float(10 ** ((k + 0.5) * BIN_DEC)), "n": n, "median": med, "matches_a38": st is not None, "lidar_median": lid_med.get(k),
                                       "channel_law_slope_at_mid": float(fv["ks"] * (10 ** ((k + 0.5) * BIN_DEC)) ** (-fv["m"])), "classes": {}, "entries": {}}
                for ci, cname in enumerate(CLASSES):
                    q = inb & (cl == ci)
                    row["classes"][cname] = {"n": int(q.sum()), "median": float(np.median(sl[q])) if q.any() else None, "median_lidar_area_m2": float(np.median(a_lid[q])) if q.any() else None,
                                             "median_dist_to_network_m": float(np.median(dn[q])) if q.any() else None}
                for ei, ename in enumerate(ENTRIES):
                    q = inb & (e_type == ei) & (cl != 0)
                    row["entries"][ename] = {"n": int(q.sum()), "median": float(np.median(sl[q])) if q.any() else None, "median_dist_to_network_m": float(np.median(dn[q])) if q.any() else None}
                if lid_med.get(k) is not None:
                    low = inb & (sl < LOW_FACTOR * lid_med[k])
                    row["low"] = {"n": int(low.sum()), "share": float(low.mean()) if n else None, "by_class": {c: int((low & (cl == ci)).sum()) for ci, c in enumerate(CLASSES)},
                                  "by_entry_not_channel": {e: int((low & (e_type == ei) & (cl != 0)).sum()) for ei, e in enumerate(ENTRIES)},
                                  "median_dist_to_network_m": float(np.median(dn[low])) if low.any() else None, "median_lidar_area_m2": float(np.median(a_lid[low])) if low.any() else None}
                rows.append(row)
            lowsel = np.array([lid_med.get(int(k)) is not None and s_ < LOW_FACTOR * lid_med[int(k)] for k, s_ in zip(kk, sl, strict=True)], dtype=bool)
            per[key] = {"name": PLAIN[key], "pass": s["pass"], "S_c": s.get("S_c"), "A_min_m2": s.get("A_min_m2"), "n_network": int(mask.sum()), "n_network_study_area": int((mask & cells).sum()),
                        "n_upper_ends": int(tops.sum()), "n_cells_in_bins": int(idx.size), "n_low": int(lowsel.sum()), "rows": rows}
            np.savez_compressed(out_path("dip", site, f"low_{key}_{ver}.npz"), idx=idx[lowsel], bin=kk[lowsel].astype(np.int16), slope=sl[lowsel].astype(np.float32), cls=cl[lowsel], entry=e_type[lowsel],
                                area_own=a_own[lowsel].astype(np.float32), area_lidar=a_lid[lowsel].astype(np.float32), dist=dn[lowsel].astype(np.float32), tops=np.flatnonzero(tops.ravel()))
            print(site, ver, key, "cells in bins", idx.size, "low", int(lowsel.sum()), f"[{time.time() - t0:.0f} s]", flush=True)
            for r in rows:
                print("   bin", r["bin"], f"A {r['area_mid_m2']:.0f}", "n", r["n"], "median", None if r["median"] is None else round(r["median"], 4),
                      "| " + "; ".join(f"{c} {v['n']} {'' if v['median'] is None else round(v['median'], 3)}" for c, v in r["classes"].items()),
                      "| " + "; ".join(f"{e} {v['n']} {'' if v['median'] is None else round(v['median'], 3)}" for e, v in r["entries"].items()), flush=True)
        rec["versions"][ver] = {"smoothing_m": sigma, "per_surface": per}
    rec["used"] = "2m"
    dump(json_ready(rec), out_path("dip", site, "dip.json"))
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
