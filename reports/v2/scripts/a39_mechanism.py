#!/usr/bin/env python3
"""Addendum 39, Part 1, item 2 (the mechanism, checked directly; no solve): the share of the lidar's interior hillslope cells
that are steeper than S_c, at each S_c used.

  AP, GM   cells: a38_measure.hillslope_set (Addendum 38 appendix A item 8: study area, not channel under the lidar's network at
           C_site, not held, not 4-adjacent to either, valley floor excluded). S_c: the Addendum 38 value as the model used it
           (0.287991, 0.400134) and the directive's second value (0.312, 0.561).
  TTV      cells: a34b_measure.hillslope_set (the scorecard's set, 1,893,004 cells, asserted there). S_c 0.50.
Gradient: the measure behind "hillslope gradient / lidar" (a25_common.gradient_sigma: the gradient of the surface smoothed with
a 2 m Gaussian). The script first reproduces the stored lidar medians (AP and GM: <A38 run>/partb/<site>/measures.json; TTV: the
scorecard table) and stops if it does not. Beside it, not used for T-3: the same share with the unsmoothed 1 m gradient
(numpy.gradient on the lidar as stored). For AP and GM the same shares are also given for the stored Addendum 38 model surfaces
(a steady nonlinear surface should have almost none).
Output <A39 run>/mechanism/<site>.json.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a38_common import dump, json_ready, load_json, slurm_record  # noqa: E402
from a38_common import out_path as a38_out  # noqa: E402
from a39_common import SC_NEW, SC_TTV, out_path  # noqa: E402


def shares(g: np.ndarray, scs: dict[str, float]) -> dict[str, Any]:
    g = g[np.isfinite(g)]
    return {"n_cells": int(g.size), "median": float(np.median(g)), "p16": float(np.percentile(g, 16)), "p84": float(np.percentile(g, 84)), "p95": float(np.percentile(g, 95)),
            "share_steeper": {k: {"S_c": float(v), "share": float((g > v).mean()), "S_c_over_median": float(v / np.median(g))} for k, v in scs.items()}}


def raw_gradient(Z: np.ndarray) -> np.ndarray:
    zy, zx = np.gradient(Z, 1.0)
    return np.hypot(zx, zy)


def main() -> None:
    from a25_common import gradient_sigma
    p = argparse.ArgumentParser()
    p.add_argument("--site", required=True, choices=["AP", "GM", "TTV"])
    a = p.parse_args()
    site = a.site
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("mechanism", "x")))
    rec: dict[str, Any] = {"site": site}
    if site == "TTV":
        import a34b_measure
        from a23_common import load_domain
        from a34d_loops import out_path as du71
        dom = load_domain()
        hs = a34b_measure.hillslope_set(dom)
        scs = {"used": SC_TTV}
        Z = dom["Z"]
        rec["lidar"] = shares(gradient_sigma(Z)[hs], scs)
        stored = float(load_json(du71("score", "table.json"))["lidar"]["gradient"])
        rec["lidar_1m_unsmoothed"] = shares(raw_gradient(np.where(dom["domain"], Z, np.nan))[hs], scs)
    else:
        from a38_measure import hillslope_set, surfaces
        from a38_parta import SUB, model_domain
        dom = model_domain(site)
        hs = hillslope_set(dom)
        fv = load_json(a38_out(SUB, site, "setup.json"))["field_values"]
        scs = {"a38": float(fv["S_c_erstar"]), "a39": SC_NEW[site]}
        Zd = np.where(dom["domain"], dom["Z"], np.nan)
        rec["lidar"] = shares(gradient_sigma(Zd)[hs], scs)
        stored = float(load_json(a38_out("partb", site, "measures.json"))["rows"]["LID"]["gradient"])
        rec["lidar_1m_unsmoothed"] = shares(raw_gradient(Zd)[hs], scs)
        Zs, _info = surfaces(site, dom)
        rec["models"] = {k: shares(gradient_sigma(np.where(dom["domain"], Z, np.nan))[hs], scs) for k, Z in Zs.items() if k in ("LS", "NL", "NLD")}
    rec["stored_lidar_median"] = stored
    assert abs(rec["lidar"]["median"] - stored) <= 1e-9, (rec["lidar"]["median"], stored)
    dump(json_ready(rec), out_path("mechanism", f"{site}.json"))
    print(site, json_ready(rec), f"[{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
