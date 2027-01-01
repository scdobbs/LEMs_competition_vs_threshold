#!/usr/bin/env python3
"""Addendum 47, local scoring of the stored surfaces (Steve, 2027-01-01). Case A, accepted thresholds only (250 to 6,500 m2).
No new solves. Report only: chosen after seeing results; R-1 to R-3 do not change. Run once (the result file is read-only and
the script refuses a second run). No mapped head is read.

Local error: Addendum 46's second misfit, unchanged (a46_fit.measure_surface): each surface minus its own normalised Gaussian
mean (sigma 50 m; cells outside the domain carry no weight), model minus lidar; the local misfit is its mean square.

PART 1. Local misfit against threshold, per ground (study area; the domain cells outside it): the misfit, its ratio to the
lowest, the best value (a46_common.best_threshold) and its 95 % interval (200 m squares of that ground, 2,000 draws, seed 46).
First the Addendum 46 values from 650 to 6,500 m2 are reproduced (study area; 1e-6 relative), else the script stops.
Same draws: mean of 250, 300 and 360 m2 minus the mean of 550, 650, 738 and 837 m2.

PART 2. One vote per added channel. For each pair of neighboring accepted thresholds, going down:
  1. each connected group (8 neighbors) of channel cells present at the lower threshold but not at the higher one; groups of
     at least MIN_CELLS cells are kept, the number dropped is given;
  2. a group's ground is every domain cell within GROUND_M of it; a cell near several groups goes to the nearest one;
  3. its vote is the mean squared local error on that ground at the lower threshold minus that at the higher one (negative:
     the added channel improves the fit);
  4. per step: the number of groups, the share that improve the fit, the median change, and 95 % intervals (200 m squares
     resampled, 2,000 draws, seed 47: a draw re-weights each group's ground by its squares; a group with no drawn square is
     left out of that draw).
Choices of mine, made before the run: a group belongs to the ground (study area or outside) that holds most of its channel
cells, and its vote uses only its ground cells on that side. "Steps below 440 m2" are the steps whose higher threshold is at
most 440 m2 (440 to 360, 360 to 300, 300 to 250); "steps above 1,400 m2" those whose lower threshold is at least 1,400 m2
(6,500 to 4,400, 4,400 to 3,000, 3,000 to 2,000, 2,000 to 1,400). Pooled: all groups of those steps together, same draws.

Meaning, fixed by Steve before the run:
  - lower limit supported: in the steps below 440 m2, pooled, under half of the added channels improve the fit and the 95 %
    interval stays below 50 %; and in the steps above 1,400 m2, pooled, over half improve it;
  - most added channels still improve the fit down to 250 m2: no lower limit;
  - the interval includes 50 %: the topography cannot tell at this scale.

Writes <run>/local/local.json (read-only) and reports/v2/figures/a47/figL1_*.png (study area only).
"""
from __future__ import annotations

import os
import stat
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import a35_pubstyle as ps  # noqa: E402
import a47_common as c  # noqa: E402
import a47_figs as fg  # noqa: E402
from a47_common import dump, json_ready, load_json  # noqa: E402

MIN_CELLS = 12
GROUND_M = 50.0
SEED_VOTES = 47
LOW_GROUP, MID_GROUP = (250.0, 300.0, 360.0), (550.0, 650.0, 738.0, 837.0)
LOW_STEPS_MAX_HI, HIGH_STEPS_MIN_LO = 440.0, 1400.0
REGIONS = ("study", "outside")


def weights(seed: int, n_sq: int) -> np.ndarray:
    """The draws x squares matrix of how often each square is drawn (as a46_fit and a47_fit.draws)."""
    rng = np.random.default_rng(seed)
    d = rng.integers(0, n_sq, size=(c.N_BOOT, n_sq))
    W = np.zeros((c.N_BOOT, n_sq))
    np.add.at(W, (np.repeat(np.arange(c.N_BOOT), n_sq), d.ravel()), 1.0)
    return W


def vote_stats(D: np.ndarray, N: np.ndarray, W: np.ndarray) -> dict[str, Any]:
    """D, N: groups x squares sums of the change in squared local error and cell counts. Share improving, median change, intervals."""
    n = int(D.shape[0])
    if n == 0:
        return {"n_groups": 0, "share_improve": None, "median_change": None, "share_interval": None, "median_interval": None}
    v = D.sum(axis=1) / N.sum(axis=1)
    num, den = W @ D.T, W @ N.T
    pres = den > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        vb = np.where(pres, num / den, np.nan)
        share_b = np.where(pres.sum(axis=1) > 0, ((vb < 0) & pres).sum(axis=1) / pres.sum(axis=1), np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med_b = np.nanmedian(vb, axis=1)
    return {"n_groups": n, "n_improve": int((v < 0).sum()), "share_improve": float((v < 0).mean()), "median_change": float(np.median(v)),
            "share_interval": [float(x) for x in np.nanpercentile(share_b, [2.5, 97.5])], "median_interval": [float(x) for x in np.nanpercentile(med_b, [2.5, 97.5])],
            "share_draws_under_half": float(np.nanmean(share_b < 0.5))}


def main() -> None:
    from a23_common import gaussian_smooth_nan
    from scipy.ndimage import distance_transform_edt, label
    path = c.out_path("local", "local.json")
    if os.path.exists(path):
        raise SystemExit("local.json exists; the local scoring is run once")
    t0 = time.time()
    led = c.Ledger("local")
    ps.apply()
    os.makedirs(c.FIG_DIR, exist_ok=True)
    G = c.c46.load_grid(1)
    g12 = c.c46.grid12()
    d = float(G["dx"])
    valid = G["valid"]
    ny, nx = valid.shape
    region = {"study": valid & G["poly"], "outside": valid & ~G["poly"]}
    thr = [t for t in c.thresholds_of("A") if (c.solve_record("A", t) or {}).get("status") == "done" and c.surface_path("A", t)]
    assert thr == sorted(thr) and thr[0] == 250.0 and thr[-1] == 6500.0 and len(thr) == 16, thr
    Zl = np.where(valid, G["Z"].astype(float), np.nan)
    res_l = Zl - gaussian_smooth_nan(Zl, c.c46.SIGMA_SECOND_M / d)
    E2: dict[float, np.ndarray] = {}
    for t in thr:
        Zm = np.where(valid, np.load(c.surface_path("A", t))["Z"].astype(float), np.nan)
        e2 = (Zm - gaussian_smooth_nan(Zm, c.c46.SIGMA_SECOND_M / d)) - res_l
        assert np.isfinite(e2[valid]).all()
        E2[t] = np.where(valid, e2 * e2, 0.0)
    print(f"local error of {len(thr)} accepted surfaces [{time.time() - t0:.0f} s]", flush=True)

    # squares of each ground, on the domain lattice (a46_fit.lidar_products)
    nsx = int(np.ceil(nx * d / c.SQUARE_M))
    rr_all, cc_all = np.indices((ny, nx))
    sq_glob = (rr_all * d // c.SQUARE_M).astype(int) * nsx + (cc_all * d // c.SQUARE_M).astype(int)
    sq_of: dict[str, np.ndarray] = {}
    n_sq: dict[str, int] = {}
    for R in REGIONS:
        ids, inv = np.unique(sq_glob[region[R]], return_inverse=True)
        m = np.full((ny, nx), -1, dtype=int)
        m[region[R]] = inv
        sq_of[R], n_sq[R] = m, int(ids.size)

    # ---- the check: Addendum 46's values, 650 to 6,500 m2, study area
    a46 = {float(r["A_crit"]): float(r["nl"]["mse_second"]) for r in load_json(c.p46("fit.json"))["groups"]["v2_dx1_main"]["rows"] if "nl" in r}
    worst = 0.0
    for t in c.A_REUSED:
        mine = float(E2[t][region["study"]].mean())
        worst = max(worst, abs(mine / a46[t] - 1.0))
    if worst > 1e-6:
        raise SystemExit(f"the Addendum 46 second misfits are not reproduced (largest relative difference {worst:.2e}); nothing is scored")
    print(f"CHECK: the Addendum 46 second misfits from 650 to 6,500 m2 are reproduced (largest relative difference {worst:.1e})", flush=True)

    res: dict[str, Any] = {"what": "Addendum 47, local scoring of the stored case A surfaces; report only; chosen after seeing results; R-1 to R-3 do not change; run once",
                           "sigma_m": c.c46.SIGMA_SECOND_M, "min_cells": MIN_CELLS, "ground_m": GROUND_M, "thresholds": thr, "a46_check_largest_rel_difference": worst, "part1": {}, "part2": {}}
    x = np.log(np.array(thr))
    # ---- Part 1
    for R in REGIONS:
        sel, inv, n = region[R], sq_of[R][region[R]], n_sq[R]
        cnt = np.bincount(inv, minlength=n).astype(float)
        sse = np.stack([np.bincount(inv, weights=E2[t][sel], minlength=n) for t in thr])
        y = sse.sum(axis=1) / cnt.sum()
        W = weights(c.SEED, n)
        yb = (W @ sse.T) / (W @ cnt)[:, None]
        xb, i, at_end = c.best_threshold(x, y)
        xbb, _ib, endb = c.best_threshold(x, yb)
        lo, hi = np.percentile(np.exp(xbb), [2.5, 97.5])
        il, im = np.isin(thr, LOW_GROUP), np.isin(thr, MID_GROUP)
        dd = yb[:, il].mean(axis=1) - yb[:, im].mean(axis=1)
        q = np.percentile(dd, [2.5, 97.5])
        res["part1"][R] = {"n_cells": int(sel.sum()), "n_squares": n, "misfit": {f"{t:g}": float(v) for t, v in zip(thr, y, strict=True)}, "ratio": {f"{t:g}": float(v / y.min()) for t, v in zip(thr, y, strict=True)},
                           "lowest_threshold": float(thr[int(i[0])]), "lowest_misfit": float(y.min()), "best_value": float(np.exp(xb[0])), "interval": [float(lo), float(hi)], "lowest_at_end": bool(at_end[0]),
                           "share_draws_lowest_at_end": float(endb.mean()),
                           "low_minus_middle": {"low": list(LOW_GROUP), "middle": list(MID_GROUP), "mean_low": float(y[il].mean()), "mean_middle": float(y[im].mean()), "difference": float(y[il].mean() - y[im].mean()),
                                                "interval": [float(q[0]), float(q[1])], "share_draws_above_zero": float((dd > 0).mean())}}
    # ---- Part 2
    nets = {t: c.network(G, g12, "A", t)["net"] & valid for t in thr}
    Wv = {R: weights(SEED_VOTES, n_sq[R]) for R in REGIONS}
    desc = thr[::-1]
    keep_DN: dict[str, list[tuple[float, float, np.ndarray, np.ndarray]]] = {R: [] for R in REGIONS}
    steps = []
    for hi_t, lo_t in zip(desc[:-1], desc[1:], strict=True):
        new = nets[lo_t] & ~nets[hi_t]
        lab, n_lab = label(new, structure=np.ones((3, 3)))
        sizes = np.bincount(lab.ravel(), minlength=n_lab + 1)
        kept = np.flatnonzero(sizes >= MIN_CELLS)
        kept = kept[kept > 0]
        st: dict[str, Any] = {"higher": hi_t, "lower": lo_t, "n_added_cells": int(new.sum()), "n_groups_all": int(n_lab), "n_groups_kept": int(kept.size), "n_groups_dropped": int(n_lab - kept.size),
                              "n_cells_in_dropped": int(sizes[1:][sizes[1:] < MIN_CELLS].sum())}
        dE = E2[lo_t] - E2[hi_t]
        if kept.size:
            kmask = np.isin(lab, kept)
            dist, (ir, ic) = distance_transform_edt(~kmask, return_indices=True)
            owner = lab[ir, ic]
            ground = valid & (dist <= GROUND_M)
            in_study = np.bincount(lab[kmask & G["poly"]], minlength=n_lab + 1)
            side = np.where(in_study * 2 >= sizes, 0, 1)                 # 0: study area, 1: outside (the side holding most of the group's channel cells)
        for k, R in enumerate(REGIONS):
            if kept.size:
                gl = kept[side[kept] == k]
                idx = np.full(n_lab + 1, -1, dtype=int)
                idx[gl] = np.arange(gl.size)
                cells = ground & region[R] & (idx[owner] >= 0)
                D = np.zeros((gl.size, n_sq[R]))
                N = np.zeros((gl.size, n_sq[R]))
                np.add.at(D, (idx[owner[cells]], sq_of[R][cells]), dE[cells])
                np.add.at(N, (idx[owner[cells]], sq_of[R][cells]), 1.0)
                assert (N.sum(axis=1) > 0).all()
            else:
                D = N = np.zeros((0, n_sq[R]))
            st[R] = vote_stats(D, N, Wv[R]) | {"ground_cells": int(N.sum())}
            keep_DN[R].append((hi_t, lo_t, D, N))
        steps.append(st)
        print(f"step {hi_t:g} to {lo_t:g}: {st['n_groups_kept']} groups kept, {st['n_groups_dropped']} dropped [{time.time() - t0:.0f} s]", flush=True)
    res["part2"]["steps"] = steps
    res["part2"]["pooled"] = {}
    for R in REGIONS:
        lowp = [(D, N) for h, _l, D, N in keep_DN[R] if h <= LOW_STEPS_MAX_HI]
        highp = [(D, N) for _h, lw, D, N in keep_DN[R] if lw >= HIGH_STEPS_MIN_LO]
        pl = vote_stats(np.vstack([a for a, _b in lowp]), np.vstack([b for _a, b in lowp]), Wv[R])
        ph = vote_stats(np.vstack([a for a, _b in highp]), np.vstack([b for _a, b in highp]), Wv[R])
        if pl["n_groups"] and ph["n_groups"]:
            if pl["share_improve"] < 0.5 and pl["share_interval"][1] < 0.5 and ph["share_improve"] > 0.5:
                verdict = "lower limit supported"
            elif pl["share_interval"][0] <= 0.5 <= pl["share_interval"][1]:
                verdict = "interval includes 50 %: the topography cannot tell at this scale"
            elif pl["share_improve"] > 0.5:
                verdict = "most added channels still improve the fit down to 250 m2: no lower limit"
            else:
                verdict = "under half improve the fit below 440 m2 with the interval below 50 %, but not over half above 1,400 m2: none of the three fixed meanings"
        else:
            verdict = "not computed"
        res["part2"]["pooled"][R] = {"below_440": pl, "above_1400": ph, "verdict": verdict}

    # ---- print
    for R in REGIONS:
        p1 = res["part1"][R]
        print(f"\n== {R}: {p1['n_cells']:,} cells in {p1['n_squares']} squares")
        print("PART 1  threshold  local misfit  ratio" + ("  Addendum 46" if R == "study" else ""))
        for t in thr:
            print(f"        {t:9,.0f}  {p1['misfit'][f'{t:g}']:12.3f}  {p1['ratio'][f'{t:g}']:5.3f}" + (f"  {a46[t]:.3f}" if R == "study" and t in a46 else ""))
        lm = p1["low_minus_middle"]
        print(f"  lowest {p1['lowest_misfit']:.3f} at {p1['lowest_threshold']:g}; best value {p1['best_value']:.0f} ({p1['interval'][0]:.0f} to {p1['interval'][1]:.0f}); lowest at an end in {100 * p1['share_draws_lowest_at_end']:.1f} % of draws")
        print(f"  mean of 250, 300, 360 ({lm['mean_low']:.3f}) minus mean of 550, 650, 738, 837 ({lm['mean_middle']:.3f}): {lm['difference']:+.3f} ({lm['interval'][0]:+.3f} to {lm['interval'][1]:+.3f}); {100 * lm['share_draws_above_zero']:.1f} % of draws above zero")
        print("PART 2  step              groups  improve  share (95 % interval)      median change (95 % interval)")
        for st in steps:
            s = st[R]
            if s["n_groups"]:
                print(f"        {st['higher']:6,.0f} to {st['lower']:5,.0f}  {s['n_groups']:6d}  {s['n_improve']:7d}  {100 * s['share_improve']:5.1f} % ({100 * s['share_interval'][0]:.1f} to {100 * s['share_interval'][1]:.1f})   "
                      f"{s['median_change']:+.3f} ({s['median_interval'][0]:+.3f} to {s['median_interval'][1]:+.3f})")
            else:
                print(f"        {st['higher']:6,.0f} to {st['lower']:5,.0f}       0")
        for nm, key in (("below 440 m2, pooled", "below_440"), ("above 1,400 m2, pooled", "above_1400")):
            s = res["part2"]["pooled"][R][key]
            if not s["n_groups"]:
                print(f"  {nm}: no groups")
                continue
            print(f"  {nm}: {s['n_groups']} groups, {s['n_improve']} improve the fit: {100 * s['share_improve']:.1f} % ({100 * s['share_interval'][0]:.1f} to {100 * s['share_interval'][1]:.1f}); "
                  f"median change {s['median_change']:+.3f} ({s['median_interval'][0]:+.3f} to {s['median_interval'][1]:+.3f}); {100 * s['share_draws_under_half']:.1f} % of draws under half")
        print(f"  MEANING ({R}): {res['part2']['pooled'][R]['verdict']}")
    print("\ngroups dropped (under 12 cells), per step: " + "; ".join(f"{st['higher']:g} to {st['lower']:g}: {st['n_groups_dropped']} ({st['n_cells_in_dropped']} cells)" for st in steps), flush=True)

    # ---- figure (study area only)
    p1 = res["part1"]["study"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(ps.W1, ps.W1 * 1.15), sharex=True, gridspec_kw={"hspace": 0.12, "left": 0.16, "right": 0.975, "top": 0.925, "bottom": 0.10})
    for ax in (a1, a2):
        ax.axvspan(*c.MD_RANGE, color=fg.SHADE, lw=0, zorder=0)
    r = np.array([p1["ratio"][f"{t:g}"] for t in thr])
    a1.plot(thr, r, color=fg.COL["A"], lw=ps.LW_DATA, marker="o", ms=2.8, mfc=fg.COL["A"], mec="w", mew=0.3, zorder=5)
    yb0 = 1.0 - 0.09 * (r.max() - 1.0)
    a1.errorbar([p1["best_value"]], [yb0], xerr=[[p1["best_value"] - p1["interval"][0]], [p1["interval"][1] - p1["best_value"]]], ecolor=fg.COL["A"], elinewidth=ps.LW_WHISKER, capsize=ps.CAP, capthick=ps.LW_WHISKER, ls="none", zorder=6)
    a1.plot([p1["best_value"]], [yb0], ls="none", marker="o", ms=4.2, mfc="w", mec=fg.COL["A"], mew=0.9, zorder=7)
    a1.axhline(1.0, color="0.6", lw=0.4, zorder=1)
    a1.set_ylim(1.0 - 0.18 * (r.max() - 1.0), 1.0 + 1.08 * (r.max() - 1.0))
    a1.set_ylabel("Local misfit ÷ lowest")
    a1.text(np.sqrt(c.MD_RANGE[0] * c.MD_RANGE[1]), a1.get_ylim()[1], "field range, 500 to 4,000 m$^2$", fontsize=ps.PT_TICK, ha="center", va="top", color="0.25")
    xs = np.array([np.sqrt(st["higher"] * st["lower"]) for st in steps if st["study"]["n_groups"]])
    sh = np.array([100 * st["study"]["share_improve"] for st in steps if st["study"]["n_groups"]])
    iv = np.array([[100 * v for v in st["study"]["share_interval"]] for st in steps if st["study"]["n_groups"]])
    a2.errorbar(xs, sh, yerr=[np.clip(sh - iv[:, 0], 0, None), np.clip(iv[:, 1] - sh, 0, None)], ecolor=fg.COL["A"], elinewidth=ps.LW_WHISKER, capsize=ps.CAP, capthick=ps.LW_WHISKER, ls="none", zorder=4)
    a2.plot(xs, sh, ls="none", marker="o", ms=3.2, mfc=fg.COL["A"], mec="w", mew=0.3, zorder=5)
    a2.axhline(50.0, color="0.4", lw=0.5, ls=(0, (2, 2)), zorder=1)
    a2.set_ylim(0, 100)
    a2.set_ylabel("Added channels that\nimprove the fit (%)")
    a2.set_xlabel("Area × slope$^2$ threshold (m$^2$)")
    for ax in (a1, a2):
        fg.x_axis(ax)
    ps.panel_letter(a1, "A", dx=-0.18, dy=1.0)
    ps.panel_letter(a2, "B", dx=-0.18, dy=1.0)
    fig.suptitle("Do added channels improve the local fit?", x=0.01, ha="left", fontsize=ps.PT_AXIS, y=0.995)
    pth = ps.save(fig, c.FIG_DIR, c.out_path("pub", "x")[:-2], "figL1_do_added_channels_improve_the_local_fit")
    plt.close(fig)
    res["figure"] = pth
    res["written"] = c.stamp()
    dump(json_ready(res), path)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    led.tick()
    print(pth["png"], f"[{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
