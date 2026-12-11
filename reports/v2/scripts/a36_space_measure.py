#!/usr/bin/env python3
"""Addendum 36, Part B: the channel steepness of every stored SPACE state (<run>/space/dx*_case*_state.npz), measured as in Part A
(a36_common.steepness: study-area cells with A >= 1e4 m2 along the grid's lidar D8), and beside it the same regression on the
model's own routing (Landlab's drainage area and steepest slope at the last step, cells with area >= 1e4 m2 inside the study area).
Writes <run>/space/summary.json, which a36_tables.py and a36_figs.py read. usage: a36_space_measure.py
"""
from __future__ import annotations

import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a36_common import KS_A_MIN, M, dump, field_values, json_ready, load_grid, load_json, out_path, steepness  # noqa: E402


def main() -> None:
    fv = field_values()
    rows = []
    for p in sorted(glob.glob(out_path("space", "dx*_case*_state.npz"))):
        tag = os.path.basename(p)[: -len("_state.npz")]
        mt = re.match(r"dx(\d+)_case(\d+)(_pilot)?$", tag)
        d, case, pilot = int(mt.group(1)), int(mt.group(2)), bool(mt.group(3))
        G = load_grid(d)
        S = np.load(p)
        rec = load_json(out_path("space", f"{tag}.json"))
        st = steepness(S["Z"], G, fv["ks"])
        sel = G["poly"] & G["valid"] & ~G["fixed"] & (S["area"] >= KS_A_MIN) & (S["slope"] > 0)
        own = float(np.exp(np.mean(np.log(S["slope"][sel]) + M * np.log(S["area"][sel]))) / fv["ks"]) if sel.sum() > 2 else None
        last = rec["trajectory"][-1] if rec["trajectory"] else {}
        assert last.get("ratio_lidar_d8") is None or abs(last["ratio_lidar_d8"] / st["ratio"] - 1) < 1e-9, (last.get("ratio_lidar_d8"), st["ratio"])
        rows.append({"tag": tag, "dx": d, "case": case, "pilot": pilot, "steady": rec["steady"], "t_yr": rec["t_yr"], "steps": rec["steps"], "dt_yr": rec["dt_yr"],
                     "ratio": st["ratio"], "ratio_median": st.get("ratio_median"), "n_cells": st["n_cells"], "n_nonpositive": st["n_nonpositive"], "ratio_own_routing": own,
                     "n_own_routing": int(sel.sum()), "plain_ratio": rec["plain_ratio"], "last": last, "case_parameters": rec["case_parameters"], "s_per_step": rec["s_per_step"],
                     "wall_s": rec["wall_s"], "job": rec.get("slurm_job_id"), "soil_mean_m": float(np.nanmean(S["soil"][G["valid"]]))})
        print(f"{tag}: ratio {st['ratio']:.4g} (own routing {own}); plain AD {rec['plain_ratio']:.4g}; steady {rec['steady']} at {rec['t_yr'] / 1e6:.2f} Myr", flush=True)
    dump(json_ready({"rows": rows}), out_path("space", "summary.json"))


if __name__ == "__main__":
    main()
