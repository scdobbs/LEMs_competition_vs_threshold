#!/usr/bin/env python3
"""Addendum 46, directive 2.2: the channel network of every threshold, both versions, on the 1 m domain and the 4 m grid, for
every case (the minimum area changes with the case). No mapped head is read.

Writes <run>/networks/<group>.npz (packed channel masks, one per threshold) and <group>.json (the report's columns per threshold
and the share of channel cells by which neighbouring thresholds differ). Also the check that the Addendum 27 slope rule on 12 m
blocks is the slope of the Addendum 21 grid (version 2's statistic).
usage: a46_networks.py [--groups v1_dx1_main ...]
"""
from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np

import a46_common as c
from a46_common import dump, json_ready, out_path


def groups_all() -> list[tuple[str, int, str]]:
    g = [("v1", 1, "main"), ("v2", 1, "main")]
    g += [("v1", c.SENS_DX, case) for case in c.CASES]
    return g


def slope_rule_check(g12: dict[str, np.ndarray]) -> dict[str, Any]:
    """Version 2's statistic: Addendum 27's stored 12 m lidar products (10 m reach) against the Addendum 21 grid, on Addendum 27's window."""
    l27 = np.load(c.rpath("A27_RUN", "scale", "lidar_b12.npz"))
    R0, C0 = int(l27["R0"]), int(l27["C0"])
    ny, nx = l27["A"].shape
    A21, S21 = g12["A"][R0:R0 + ny, C0:C0 + nx], g12["S1"][R0:R0 + ny, C0:C0 + nx]
    ok = np.isfinite(A21) & np.isfinite(l27["A"])
    okS = ok & np.isfinite(S21) & np.isfinite(l27["S"])
    return {"window_blocks": [ny, nx], "n_blocks": int(ok.sum()), "area_max_abs_diff_m2": float(np.max(np.abs(A21[ok] - l27["A"][ok]))), "n_slope_compared": int(okS.sum()),
            "slope_max_abs_diff": float(np.max(np.abs(S21[okS] - l27["S"][okS]))), "n_slope_defined_in_one_only": int((ok & (np.isfinite(S21) != np.isfinite(l27["S"]))).sum())}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="*", default=None)
    a = p.parse_args()
    t0 = time.time()
    c.slurm_record(out_path("networks", "x")[:-2])
    g12 = c.grid12()
    chk = slope_rule_check(g12)
    dump(json_ready(chk), out_path("networks", "slope_rule_check.json"))
    print(f"Addendum 27 slope rule on 12 m blocks against the Addendum 21 grid: {chk}", flush=True)
    grids = {d: c.load_grid(d) for d in (1, c.SENS_DX)}
    dom1 = grids[1]["a23"]
    for version, dx, case in groups_all():
        grp = c.group_of(version, dx, case)
        if a.groups and grp not in a.groups:
            continue
        v = c.case_values(case)
        G = grids[dx]
        rows, masks, nets = [], {}, []
        for thr in c.thresholds_of(version, dx, case):
            N = c.build_network(G, dom1, g12, version, thr, v["A_min"])
            rows.append(N["rec"])
            nets.append(N["net"])
            masks[f"T{thr:g}"] = np.packbits(N["net"])
            r = N["rec"]
            print(f"{grp} threshold {thr:g}: A_start {r['A_start']:.0f} m2 ({r['n_starts']} starts in the study area; before the minimum area {r['A_start_before_min_area']} at {r['n_starts_before_min_area']}); "
                  f"{r['n_channel']:,} channel cells, {r['share_removed']:.1%} removed by A_min {v['A_min']:.0f} [{time.time() - t0:.0f} s]", flush=True)
        for i in range(len(rows) - 1):
            diff = int((nets[i] ^ nets[i + 1]).sum())
            sh = diff / max(int(nets[i].sum()), int(nets[i + 1].sum()), 1)
            rows[i]["differs_from_next_share"] = float(sh)
            rows[i]["same_as_next"] = bool(sh < c.SAME_NETWORK_SHARE)
        np.savez_compressed(out_path("networks", f"{grp}.npz"), shape=np.array(G["Z"].shape), **masks)
        dump(json_ready({"group": grp, "values": v, "rows": rows, "time": c.stamp()}), out_path("networks", f"{grp}.json"))
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
