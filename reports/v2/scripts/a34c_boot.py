#!/usr/bin/env python3
"""Addendum 34 scorecard (a34c-2): the 68 % interval of the median hillslope gradient, by a block bootstrap, for the lidar and for
every surface of the scorecard (the stored K-check surface of Addendum 34 was added for the scorecard's fitted nonlinear row). No solve; 2 CPUs.

The rule, fixed here before any value was looked at:
  - cells: the a34b hillslope cells (interior hillslope cells inside the M&D study area, valley floor excluded; 1,893,004);
  - blocks: squares of BLOCK_M = 150 m on the 1 m domain lattice (block = (row // 150, column // 150)), about one hillslope: the
    median ridge-to-channel length on the lidar is 143 m (Addendum 34). A block holds whatever hillslope cells fall in it;
  - one resample draws as many blocks as there are, with replacement, and takes the median of the pooled cells; N_BOOT = 2,000
    resamples, seed SEED, the same draws for every surface; the interval is the 16th to 84th percentile of the resampled medians;
  - the pooled median is read from per-block histograms of the gradient in bins of 0.001 (0 to 20, one overflow bin), with linear
    interpolation inside the bin, so it is exact to well under 0.001.
Writes <A34C run>/boot.json.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a34_common  # noqa: E402,F401  (sets the earlier run-id defaults)
from a23_common import RESULTS_ROOT, dump, json_ready, load_domain, load_json, slurm_record  # noqa: E402
from a25_common import a23_path, gradient_sigma  # noqa: E402
from a25_common import out_path as a25_out  # noqa: E402
from a26_common import load_grid  # noqa: E402
from a26_common import out_path as a26_out  # noqa: E402
from a26_measures import resample_to_1m  # noqa: E402
from a27_common import a26_surface  # noqa: E402
from a28_common import NSC_SC  # noqa: E402
from a34_common import d_tag, sc_key  # noqa: E402
from a34_common import out_path as a34_out  # noqa: E402
from a34b_measure import hillslope_set  # noqa: E402
from a34c_measure import A34B_RUN, run_dir  # noqa: E402

BLOCK_M = 150
N_BOOT = 2000
SEED = 20261208
BIN = 0.001
G_MAX = 20.0


def main() -> None:
    t0 = time.time()
    slurm_record(run_dir())
    print("ESTIMATE a34c_boot: eleven surfaces, one 2 m filter and one histogram pass each: about 3 min on 2 CPUs.", flush=True)
    M = load_json(os.path.join(RESULTS_ROOT, A34B_RUN, "measures.json"))
    X = load_json(os.path.join(run_dir(), "extras.json"))
    dom = load_domain()
    hs = hillslope_set(dom)
    sm = load_json(a34_out("parta", "summary.json"))
    rr, cc = np.nonzero(hs)
    bid = (rr // BLOCK_M) * (dom["shape"][1] // BLOCK_M + 1) + cc // BLOCK_M
    ub, inv = np.unique(bid, return_inverse=True)
    nb = ub.size
    sizes = np.bincount(inv, minlength=nb)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, nb, size=(N_BOOT, nb))
    W = np.zeros((N_BOOT, nb), dtype=np.float32)
    for i in range(N_BOOT):
        W[i] = np.bincount(draws[i], minlength=nb)
    nbins = int(round(G_MAX / BIN)) + 1
    print(f"{nb} blocks of {BLOCK_M} m holding {int(sizes.sum()):,} hillslope cells (cells per block: median {int(np.median(sizes)):,}, smallest {int(sizes.min()):,}, largest {int(sizes.max()):,})", flush=True)

    def sc1(D: float) -> float:
        return sm["per_D"][d_tag(D)]["sc_1pct"]["S_c"]

    def load(key: str) -> np.ndarray:
        if key == "lidar":
            return dom["Z"]
        if key == "AD_1m":
            return np.load(a23_path("fits", "AD_surfaces.npz"))["AD"].astype(float)
        if key == "AD_8m":
            return resample_to_1m(np.load(a26_out("fits", "dx8_AD_surface.npz"))["AD"].astype(float), load_grid(8), dom)
        if key == "AD_field":
            return np.load(a25_out("fits", "AD_field_surfaces.npz"))["AD_f65_25"].astype(float)
        if key == "AD_scaled":
            return np.load(a25_out("fits", "AD_field_surfaces.npz"))["AD_f35_25"].astype(float)
        if key == "LS_fit":
            return np.load(a23_path("fits", "fixed_surfaces.npz"))["PF_C"].astype(float)
        if key == "LS_scaled":
            return np.load(a25_out("fits", "split_field_surfaces.npz"))["SP_f35_25"].astype(float)
        if key == "NL_Kcheck":
            return np.load(a34_out("kcheck", "K0.950.npy")).astype(float)
        if key == "NL_a26":
            return np.load(a26_surface("A1", NSC_SC)).astype(float)
        D = {"NL_D0.0040": 0.0040, "NL_D0.0050": 0.0050}[key]
        return np.load(a34_out("ladder", f"{d_tag(D)}_sc{sc_key(sc1(D))}.npy")).astype(float)

    out: dict[str, Any] = {}
    for key in ("lidar", "AD_1m", "AD_8m", "AD_field", "AD_scaled", "LS_fit", "LS_scaled", "NL_Kcheck", "NL_a26", "NL_D0.0040", "NL_D0.0050"):
        g = gradient_sigma(load(key))[rr, cc]
        ok = np.isfinite(g)
        med = float(np.median(g[ok]))
        stored = (X[key] if key in ("LS_scaled", "AD_scaled") else M["per_surface"][key])["gradient"]
        assert abs(med / stored - 1) < 1e-9, (key, med, stored)
        b = np.minimum((g[ok] / BIN).astype(np.int64), nbins - 1)
        H = np.zeros((nb, nbins), dtype=np.float32)
        np.add.at(H, (inv[ok], b), 1.0)
        meds = np.empty(N_BOOT)
        for i0 in range(0, N_BOOT, 250):
            cum = np.cumsum(W[i0:i0 + 250] @ H, axis=1, dtype=np.float64)
            half = 0.5 * cum[:, -1]
            j = (cum < half[:, None]).sum(axis=1)
            below = np.where(j > 0, cum[np.arange(cum.shape[0]), np.maximum(j - 1, 0)], 0.0)
            inbin = cum[np.arange(cum.shape[0]), j] - below
            meds[i0:i0 + 250] = (j + (half - below) / inbin) * BIN
        lo, hi = (float(np.percentile(meds, p)) for p in (16, 84))
        out[key] = {"median": med, "ci68": [lo, hi], "boot_median_of_medians": float(np.median(meds)), "n": int(ok.sum()), "overflow_cells": int((b == nbins - 1).sum())}
        print(f"{key}: median {med:.4f}, 68 % {lo:.4f} to {hi:.4f} [{time.time() - t0:.0f} s]", flush=True)
    dump(json_ready({"block_m": BLOCK_M, "n_blocks": int(nb), "n_boot": N_BOOT, "seed": SEED, "bin": BIN, "cells_per_block": {"median": float(np.median(sizes)), "min": int(sizes.min()), "max": int(sizes.max())},
                     "per_surface": out}), os.path.join(run_dir(), "boot.json"))
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
