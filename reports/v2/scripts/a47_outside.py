#!/usr/bin/env python3
"""Addendum 47: one test on unscored ground (Steve, 2027-01-01; fixed before looking; run once; R-1 to R-3 do not change).

Case A only, no new solves. Cells: every domain cell OUTSIDE the study area (G["valid"] & ~G["poly"]). Until this script, no
script of Addendum 46 or 47 had compared a case A surface with the lidar there: every score, the gradient measure's hillslope
set and the steep cells' share of squared error are restricted to the study-area polygon (checked by reading the scripts).
Scores: main (mean squared elevation difference) and second (main minus mean error squared), as before. Squares: 200 m, on the
domain lattice, as a46_fit.lidar_products. Draws: 2,000, seed 47.

Prediction: the mean misfit of the accepted thresholds below 400 m2 is higher than the mean of those from 440 to 1,400 m2.
Holds if at least 95 % of the draws are above zero on the main score; the second score is given beside it.
Also, same draws: the mean of 4,400 and 6,500 m2 minus the 440 to 1,400 m2 mean (can this ground detect the upper limit?).

Writes <run>/outside/outside.json, read-only, once; refuses to run again.
"""
from __future__ import annotations

import os
import stat
import time

import numpy as np

import a47_common as c
from a47_common import dump, json_ready

SEED_OUTSIDE = 47
HOLDS_SHARE = 0.95


def main() -> None:
    path = c.out_path("outside", "outside.json")
    if os.path.exists(path):
        raise SystemExit("outside.json exists; the test is run once")
    t0 = time.time()
    led = c.Ledger("outside")
    G = c.c46.load_grid(1)
    d = float(G["dx"])
    sel = G["valid"] & ~G["poly"]
    Zl = G["Z"].astype(float)
    _ny, nx = Zl.shape
    rr, cc = np.nonzero(sel)
    nsx = int(np.ceil(nx * d / c.SQUARE_M))
    ids, inv = np.unique((rr * d // c.SQUARE_M).astype(int) * nsx + (cc * d // c.SQUARE_M).astype(int), return_inverse=True)
    n_sq = int(ids.size)
    sq_count = np.bincount(inv, minlength=n_sq).astype(float)
    print(f"outside the study area: {int(sel.sum()):,} domain cells in {n_sq} squares of {c.SQUARE_M:g} m (study area: {int((G['valid'] & G['poly']).sum()):,} cells) [{time.time() - t0:.0f} s]", flush=True)
    thr, sse, se, rows = [], [], [], []
    for t in c.thresholds_of("A"):
        rec = c.solve_record("A", t)
        p = c.surface_path("A", t)
        if not rec or rec.get("status") != "done" or p is None:
            print(f"A {t:g}: not accepted ({rec.get('status') if rec else 'not run'}); left out", flush=True)
            rows.append({"threshold": t, "status": rec.get("status") if rec else "not run"})
            continue
        e = (np.load(p)["Z"].astype(float) - Zl)[sel]
        assert np.isfinite(e).all()
        mse, me = float(np.mean(e * e)), float(np.mean(e))
        thr.append(t)
        sse.append(np.bincount(inv, weights=e * e, minlength=n_sq))
        se.append(np.bincount(inv, weights=e, minlength=n_sq))
        rows.append({"threshold": t, "status": "done", "flagged": bool(rec.get("flagged")), "mse": mse, "mean_error": me, "second": mse - me * me})
        print(f"A {t:g}: main {mse:.1f} m2, mean error {me:+.2f} m, second {mse - me * me:.1f} m2", flush=True)
    thr_a = np.array(thr)
    rng = np.random.default_rng(SEED_OUTSIDE)
    dr = rng.integers(0, n_sq, size=(c.N_BOOT, n_sq))
    W = np.zeros((c.N_BOOT, n_sq))
    np.add.at(W, (np.repeat(np.arange(c.N_BOOT), n_sq), dr.ravel()), 1.0)
    nb = W @ sq_count
    mse_b = (W @ np.stack(sse).T) / nb[:, None]
    me_b = (W @ np.stack(se).T) / nb[:, None]
    groups = {"low": thr_a < 400.0, "middle": (thr_a >= 440.0) & (thr_a <= 1400.0), "high": np.isin(thr_a, [4400.0, 6500.0])}
    res: dict[str, Any] = {"what": "Addendum 47, one test on unscored ground; case A; cells outside the study area; fixed before looking; run once; R-1 to R-3 do not change",
                           "n_cells": int(sel.sum()), "n_squares": n_sq, "square_m": c.SQUARE_M, "n_draws": c.N_BOOT, "seed": SEED_OUTSIDE, "rows": rows,
                           "groups": {k: thr_a[m].tolist() for k, m in groups.items()}, "tests": {}}
    y = {"main": np.array([r["mse"] for r in rows if r["status"] == "done"]), "second": np.array([r["second"] for r in rows if r["status"] == "done"])}
    yb = {"main": mse_b, "second": mse_b - me_b * me_b}
    for name, g in (("low_minus_middle", "low"), ("high_minus_middle", "high")):
        o: dict[str, Any] = {}
        for sc in ("main", "second"):
            dd = yb[sc][:, groups[g]].mean(axis=1) - yb[sc][:, groups["middle"]].mean(axis=1)
            q = np.percentile(dd, [2.5, 97.5])
            a, b = float(y[sc][groups[g]].mean()), float(y[sc][groups["middle"]].mean())
            o[sc] = {"mean_group": a, "mean_middle": b, "difference": a - b, "ratio": a / b, "interval": [float(q[0]), float(q[1])], "share_draws_above_zero": float((dd > 0).mean())}
            print(f"{name}, {sc}: {a:.1f} against {b:.1f}; difference {a - b:+.1f} ({q[0]:+.1f} to {q[1]:+.1f}); {100 * o[sc]['share_draws_above_zero']:.1f} % of draws above zero", flush=True)
        res["tests"][name] = o
    share = res["tests"]["low_minus_middle"]["main"]["share_draws_above_zero"]
    res["prediction"] = {"statement": "mean misfit of the accepted thresholds below 400 m2 is higher than the mean of those from 440 to 1,400 m2",
                         "rule": "holds if at least 95 % of the draws are above zero on the main score", "share_main": share, "holds": bool(share >= HOLDS_SHARE),
                         "share_second": res["tests"]["low_minus_middle"]["second"]["share_draws_above_zero"]}
    res["written"] = c.stamp()
    print(f"prediction: {'HOLDS' if res['prediction']['holds'] else 'FAILS'} ({100 * share:.1f} % of draws above zero on the main score)", flush=True)
    dump(json_ready(res), path)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    led.tick()


if __name__ == "__main__":
    from typing import Any
    main()
