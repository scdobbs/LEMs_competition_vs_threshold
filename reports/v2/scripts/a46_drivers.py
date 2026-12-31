#!/usr/bin/env python3
"""Addendum 46, directive section 6 ("F-1 holds, F-2 fails high: report which misfit, channels or hillslopes, drives this").
Run after Part C. For the 1 m main case (version 1, nonlinear creep) the squared error of each accepted surface is split over
three fixed sets of study-area cells, so that the same cells are compared at every threshold:
  trunk      channel cells of the network of threshold HIGH (the lowest misfit, 15,000 m2)
  between    channel cells of the network of threshold LOW (6,800 m2, the accepted ladder value whose start area, 7,416 m2, is
             nearest the mapped heads' median) that are not in trunk: the reaches the two networks disagree on
  hillslope  every other study-area cell
For each threshold and set: cells, mean error (model - lidar), mean squared error, and the set's contribution to the main misfit
(its summed squared error / all study-area cells). Also the misfit with the mean error removed (misfit - mean error^2).
Output <run>/post/drivers.json and a printed table. No solve; no head is read.
"""
from __future__ import annotations

import numpy as np

import a46_common as c
from a46_common import dump, json_ready, load_json, out_path

LOW, HIGH = 6800.0, 15000.0


def main() -> None:
    G = c.load_grid(1)
    ny, nx = G["Z"].shape
    sel = G["poly"] & G["valid"]
    nets = np.load(out_path("networks", "v1_dx1_main.npz"))
    net = lambda t: np.unpackbits(nets[f"T{t:g}"])[: ny * nx].reshape(ny, nx).astype(bool)   # noqa: E731
    hi, lo = net(HIGH), net(LOW)
    sets = {"trunk": sel & hi, "between": sel & lo & ~hi, "hillslope": sel & ~lo & ~hi}
    n_all = int(sel.sum())
    assert sum(int(m.sum()) for m in sets.values()) == n_all   # the three sets cover the study area once
    fit = load_json(out_path("x")[:-1] + "fit.json")
    rows = []
    print("threshold  A_start   misfit  mean err  misfit-mean^2 | " + " | ".join(f"{k}: cells, mean err, mse, contribution" for k in sets))
    for r in fit["groups"]["v1_dx1_main"]["rows"]:
        if "nl" not in r:
            continue
        Z = np.load(out_path("surfaces", f"{c.key_of('v1', 1, 'main', r['A_crit'])}_nl.npz"))["Z"].astype(float)
        e = Z - G["Z"]
        row = {"A_crit": r["A_crit"], "A_start": r["A_start"], "mse": float(np.mean(e[sel] ** 2)), "mean_error": float(np.mean(e[sel]))}
        row["mse_less_mean"] = row["mse"] - row["mean_error"] ** 2
        assert abs(row["mse"] - r["nl"]["mse"]) < 1e-3 * r["nl"]["mse"]
        for k, m in sets.items():
            row[k] = {"n": int(m.sum()), "mean_error": float(np.mean(e[m])), "mse": float(np.mean(e[m] ** 2)), "contribution": float(np.sum(e[m] ** 2) / n_all)}
        rows.append(row)
        print(f"{r['A_crit']:9,.0f} {r['A_start']:8,.0f} {row['mse']:8.1f} {row['mean_error']:+8.2f} {row['mse_less_mean']:10.1f}    | " + " | ".join(f"{row[k]['n']:,} {row[k]['mean_error']:+.2f} {row[k]['mse']:.1f} {row[k]['contribution']:.1f}" for k in sets), flush=True)
    dump(json_ready({"low": LOW, "high": HIGH, "n_cells": n_all, "rows": rows, "time": c.stamp()}), out_path("post", "drivers.json"))


if __name__ == "__main__":
    main()
