#!/usr/bin/env python3
"""Addendum 46, directive 3.3 to 3.5: misfits, the best threshold and its interval, for every group (version, grid, case).
No mapped head is read.

  --measure            every finished surface: main and second misfit, relief and hillslope gradient over the lidar's, and the
                       squared error summed in 200 m squares (cached in <run>/fit/measures/<key>.npz)
  --refine GROUP ...   after the first pass: write the four thresholds to add around the lowest main misfit of each group
                       (<run>/fit/refine_<group>.json; written once, never rewritten)
  --final              the fit of every group and the readings that need no head (F-1, F-3) to <run>/fit.json, time-stamped and
                       made read-only. Refuses if fit.json exists.
  --show               print the tables without writing fit.json
"""
from __future__ import annotations

import argparse
import os
import stat
import time
from typing import Any

import numpy as np

import a46_common as c
from a46_common import dump, json_ready, load_json, out_path
from a46_networks import groups_all

KINDS = ("nl", "lin")


def lidar_products(G: dict[str, Any], dom1: dict[str, Any], hs: np.ndarray) -> dict[str, Any]:
    from a23_common import gaussian_smooth_nan
    from a43_common import gradient_median
    d = float(G["dx"])
    sel = G["poly"] & G["valid"]
    Zl = np.where(G["valid"], G["Z"], np.nan)
    ny, nx = Zl.shape
    rr, cc = np.nonzero(sel)
    nsx = int(np.ceil(nx * d / c.SQUARE_M))
    sq = (rr * d // c.SQUARE_M).astype(int) * nsx + (cc * d // c.SQUARE_M).astype(int)
    ids, inv = np.unique(sq, return_inverse=True)
    return {"sel": sel, "Z": Zl, "res": Zl - gaussian_smooth_nan(Zl, c.SIGMA_SECOND_M / d), "relief": float(np.nanmax(Zl[sel]) - np.nanmin(Zl[sel])), "gradient": gradient_median(Zl, G, dom1, hs),
            "sq_inv": inv, "n_sq": int(ids.size), "sq_count": np.bincount(inv, minlength=ids.size)}


def measure_surface(Z: np.ndarray, G: dict[str, Any], L: dict[str, Any], dom1: dict[str, Any], hs: np.ndarray) -> dict[str, Any]:
    from a23_common import gaussian_smooth_nan
    from a43_common import gradient_median
    d = float(G["dx"])
    Zm = np.where(G["valid"], Z.astype(float), np.nan)
    sel = L["sel"]
    assert np.isfinite(Zm[sel]).all()
    e = (Zm - L["Z"])[sel]
    e2 = ((Zm - gaussian_smooth_nan(Zm, c.SIGMA_SECOND_M / d)) - L["res"])[sel]
    return {"mse": float(np.mean(e * e)), "mse_second": float(np.mean(e2 * e2)), "mean_error": float(np.mean(e)), "relief_ratio": float((np.nanmax(Zm[sel]) - np.nanmin(Zm[sel])) / L["relief"]),
            "gradient_ratio": gradient_median(Zm, G, dom1, hs) / L["gradient"], "sse_sq": np.bincount(L["sq_inv"], weights=e * e, minlength=L["n_sq"]),
            "sse2_sq": np.bincount(L["sq_inv"], weights=e2 * e2, minlength=L["n_sq"])}


def do_measure() -> None:
    from a34b_measure import hillslope_set
    t0 = time.time()
    grids = {d: c.load_grid(d) for d in (1, c.SENS_DX)}
    dom1 = grids[1]["a23"]
    hs = hillslope_set(dom1)
    lid = {d: lidar_products(grids[d], dom1, hs) for d in grids}
    for d, L in lid.items():
        np.savez_compressed(out_path("fit", f"squares_dx{d}.npz"), sq_count=L["sq_count"])
        dump({"relief_m": L["relief"], "gradient": L["gradient"], "n_cells": int(L["sel"].sum()), "n_squares": L["n_sq"]}, out_path("fit", f"lidar_dx{d}.json"))
        print(f"lidar on the {d} m grid: relief {L['relief']:.1f} m, hillslope gradient {L['gradient']:.4f}; {L['sel'].sum():,} study-area cells in {L['n_sq']} squares [{time.time() - t0:.0f} s]", flush=True)
    for version, dx, case in groups_all():
        G, L = grids[dx], lid[dx]
        for thr in c.thresholds_of(version, dx, case):
            key = c.key_of(version, dx, case, thr)
            for kind in KINDS:
                src, dst = out_path("surfaces", f"{key}_{kind}.npz"), out_path("fit", "measures", f"{key}_{kind}.npz")
                if not os.path.exists(src) or os.path.exists(dst):
                    continue
                q = measure_surface(np.load(src)["Z"], G, L, dom1, hs)
                np.savez_compressed(dst, **{k: np.asarray(v) for k, v in q.items()})
                print(f"{key} {kind}: misfit {q['mse']:.1f} m2 (second {q['mse_second']:.2f}); relief {q['relief_ratio']:.3f}, gradient {q['gradient_ratio']:.3f} x the lidar's [{time.time() - t0:.0f} s]", flush=True)


def load_group(version: str, dx: int, case: str) -> dict[str, Any]:
    grp = c.group_of(version, dx, case)
    net = {r["A_crit"]: r for r in load_json(out_path("networks", f"{grp}.json"))["rows"]}
    thr_all = c.thresholds_of(version, dx, case)
    rows = []
    M: dict[str, dict[float, Any]] = {k: {} for k in KINDS}
    for thr in thr_all:
        key = c.key_of(version, dx, case, thr)
        sp = out_path("solve", f"{key}.json")
        rec = load_json(sp) if os.path.exists(sp) else None
        row: dict[str, Any] = {"A_crit": thr, "added_after_first_pass": thr not in c.THRESHOLDS[version]} | {k: net[thr][k] for k in ("A_start", "A_start_q25", "A_start_q75", "n_starts", "n_channel", "share_removed", "same_as_next", "differs_from_next_share") if k in net[thr]}
        row["status"] = rec["status"] if rec else "not run"
        if rec:
            row.update({"last_accepted_S_c": rec.get("last_accepted_S_c"), "flagged": rec.get("flagged"), "n_newton": rec.get("n_newton"), "n_failed_solves": int(sum(s["verdict"] == "failed" for s in rec["steps"])),
                        "solve_wall_s": rec.get("solve_wall_s"), "linear_max_gradient": rec["linear"]["max_gradient"]})
        for kind in KINDS:
            mp = out_path("fit", "measures", f"{key}_{kind}.npz")
            if os.path.exists(mp) and (kind == "lin" or row["status"] == "done"):
                q = np.load(mp)
                M[kind][thr] = q
                row[kind] = {k: float(q[k]) for k in ("mse", "mse_second", "mean_error", "relief_ratio", "gradient_ratio")}
        rows.append(row)
    return {"group": grp, "version": version, "dx": dx, "case": case, "rows": rows, "M": M, "thr_all": thr_all, "values": c.case_values(case)}


def fit_kind(Gp: dict[str, Any], kind: str, rng_seed: int | None = c.SEED) -> dict[str, Any] | None:
    """The best threshold of one misfit curve (main misfit), its A_start, the 5 % range and (if rng_seed) the interval."""
    thr = np.array([t for t in Gp["thr_all"] if t in Gp["M"][kind]])
    if thr.size < 3:
        return None
    x = np.log(thr)
    a_start = np.array([next(r["A_start"] for r in Gp["rows"] if r["A_crit"] == t) for t in thr])
    la = np.log(a_start)
    out: dict[str, Any] = {"thresholds_used": thr.tolist()}
    sq_count = np.load(out_path("fit", f"squares_dx{Gp['dx']}.npz"))["sq_count"].astype(float)
    for name, mkey, skey in (("main", "mse", "sse_sq"), ("second", "mse_second", "sse2_sq")):
        y = np.array([float(Gp["M"][kind][t][mkey]) for t in thr])
        xb, i, at_end = c.best_threshold(x, y)
        i0 = int(i[0])
        full = Gp["thr_all"]
        pos = full.index(float(thr[i0]))
        nb = [full[k] for k in (pos - 1, pos + 1) if 0 <= k < len(full)]
        o: dict[str, Any] = {"lowest_ladder_threshold": float(thr[i0]), "lowest_misfit": float(y[i0]), "best_threshold": float(np.exp(xb[0])), "best_A_start": float(np.exp(np.interp(xb[0], x, la))),
                             "at_end_of_ladder": bool(pos in (0, len(full) - 1)), "next_to_failed_or_missing": bool(any(t not in Gp["M"][kind] for t in nb)), "lowest_at_end_of_accepted": bool(at_end[0])}
        near = thr[y <= (1 + c.NEAR_BEST) * y[i0]]
        o["within_5pct"] = {"thresholds": [float(near.min()), float(near.max())], "A_start": [float(a_start[thr == near.min()][0]), float(a_start[thr == near.max()][0])], "n": int(near.size)}
        if rng_seed is not None:
            S = np.stack([Gp["M"][kind][t][skey] for t in thr])                    # thresholds x squares
            rng = np.random.default_rng(rng_seed)
            n_sq = sq_count.size
            draws = rng.integers(0, n_sq, size=(c.N_BOOT, n_sq))
            W = np.zeros((c.N_BOOT, n_sq))
            np.add.at(W, (np.repeat(np.arange(c.N_BOOT), n_sq), draws.ravel()), 1.0)
            yb = (W @ S.T) / (W @ sq_count)[:, None]
            xbb, ib, endb = c.best_threshold(x, yb)
            ab = np.exp(np.interp(xbb, x, la))
            lo, hi = np.percentile(ab, [2.5, 97.5])
            tlo, thi = np.percentile(np.exp(xbb), [2.5, 97.5])
            o["interval_A_start"] = [float(lo), float(hi)]
            o["interval_ratio"] = float(hi / lo)
            o["interval_threshold"] = [float(tlo), float(thi)]
            o["share_draws_lowest_at_end"] = float(endb.mean())
            o["draws_lowest_ladder_threshold_counts"] = {f"{t:g}": int((ib == k).sum()) for k, t in enumerate(thr) if (ib == k).any()}
            o["n_squares"] = int(n_sq)
            assert abs(float(S.sum(axis=1)[i0] / sq_count.sum()) - y[i0]) < 1e-6 * max(1.0, y[i0])
        out[name] = o
    return out


def fit_all(show: bool = True) -> dict[str, Any]:
    res: dict[str, Any] = {"groups": {}}
    for version, dx, case in groups_all():
        Gp = load_group(version, dx, case)
        if not any("lin" in r for r in Gp["rows"]):
            continue
        g: dict[str, Any] = {"version": version, "dx": dx, "case": case, "values": Gp["values"], "rows": Gp["rows"], "nonlinear": fit_kind(Gp, "nl"), "linear": fit_kind(Gp, "lin")}
        g["all_run"] = bool(all(r["status"] in ("done", "failed") for r in Gp["rows"]))
        res["groups"][Gp["group"]] = g
        if show:
            print(f"\n== {Gp['group']} (S_c {Gp['values']['S_c']}, k_s {Gp['values']['ks']:.3f}, D {Gp['values']['D']:.5f}, A_min {Gp['values']['A_min']:.0f})")
            print("  A_crit  A_start starts removed status          misfit second relief grad |  linear: misfit second relief grad")
            for r in Gp["rows"]:
                nl, ln = r.get("nl"), r.get("lin")
                f4 = lambda q: f"{q['mse']:8.1f} {q['mse_second']:6.2f} {q['relief_ratio']:6.3f} {q['gradient_ratio']:5.2f}" if q else " " * 28   # noqa: E731
                st = r["status"] + (f" (S_c {r['last_accepted_S_c']:.3g})" if r["status"] not in ("done", "not run") and r.get("last_accepted_S_c") else "") + (" flagged" if r.get("flagged") else "")
                print(f"  {r['A_crit']:6g} {r['A_start']:8.0f} {r['n_starts']:5d} {r['share_removed']:6.1%} {st:15s} {f4(nl)} | {f4(ln)}{'  +' if r['added_after_first_pass'] else ''}")
            for kind, lab in (("nonlinear", "nonlinear creep"), ("linear", "linear creep")):
                if g[kind]:
                    for nm in ("main", "second"):
                        o = g[kind][nm]
                        print(f"  {lab}, {nm} misfit: best threshold {o['best_threshold']:.0f} -> A_start {o['best_A_start']:.0f} m2, interval {o.get('interval_A_start')} (ratio {o.get('interval_ratio')}); "
                              f"lowest ladder value {o['lowest_ladder_threshold']:g} ({o['lowest_misfit']:.2f} m2); at end {o['at_end_of_ladder']}; next to failed {o['next_to_failed_or_missing']}; within 5 %: {o['within_5pct']}")
    return res


def readings(res: dict[str, Any]) -> dict[str, Any]:
    """F-1 and F-3 (no head is needed). F-2 and F-4 are read in Part C."""
    out: dict[str, Any] = {}
    g = res["groups"].get("v1_dx1_main")
    if g and g["nonlinear"]:
        o = g["nonlinear"]["main"]
        out["F1"] = {"interval_ratio": o["interval_ratio"], "limit": c.F1_MAX_RATIO, "at_end_of_ladder": o["at_end_of_ladder"], "next_to_failed": o["next_to_failed_or_missing"],
                     "holds": bool(o["interval_ratio"] <= c.F1_MAX_RATIO and not o["at_end_of_ladder"] and not o["next_to_failed_or_missing"])}
    g4 = res["groups"].get(f"v1_dx{c.SENS_DX}_main")
    if g and g4 and g["nonlinear"] and g4["nonlinear"]:
        a1, a4 = g["nonlinear"]["main"]["best_A_start"], g4["nonlinear"]["main"]["best_A_start"]
        sens = {}
        for case in c.CASES:
            if case == "main":
                continue
            gs = res["groups"].get(f"v1_dx{c.SENS_DX}_{case}")
            if gs and gs["nonlinear"]:
                r = gs["nonlinear"]["main"]["best_A_start"] / a4
                sens[case] = {"A_start": gs["nonlinear"]["main"]["best_A_start"], "ratio_to_4m_main": r, "within": bool(1 / c.F3_SENS_FACTOR <= r <= c.F3_SENS_FACTOR),
                              "n_failed_thresholds": int(sum(q["status"] == "failed" for q in gs["rows"]))}
            else:
                sens[case] = {"A_start": None, "completed": False}
        rg = a4 / a1
        done = {k: v for k, v in sens.items() if v.get("A_start") is not None}
        out["F3"] = {"A_start_1m": a1, "A_start_4m": a4, "ratio_4m_to_1m": rg, "grid_within": bool(1 / c.F3_GRID_FACTOR <= rg <= c.F3_GRID_FACTOR), "sensitivities": sens,
                     "holds": bool(all(v["within"] for v in done.values()) and 1 / c.F3_GRID_FACTOR <= rg <= c.F3_GRID_FACTOR), "n_completed": len(done)}
    return out


def do_refine(groups: list[str]) -> None:
    for version, dx, case in groups_all():
        grp = c.group_of(version, dx, case)
        if grp not in groups:
            continue
        p = out_path("fit", f"refine_{grp}.json")
        if os.path.exists(p):
            print(f"{grp}: thresholds were already added: {load_json(p)['added']}")
            continue
        Gp = load_group(version, dx, case)
        assert all(r["status"] in ("done", "failed") for r in Gp["rows"]), f"{grp}: the first pass is not finished"
        ladder = list(c.THRESHOLDS[version])
        ok = [t for t in ladder if t in Gp["M"]["nl"]]
        y = np.array([float(Gp["M"]["nl"][t]["mse"]) for t in ok])
        best = ok[int(np.argmin(y))]
        k = ladder.index(best)
        added = []
        for nb in (k - 1, k + 1):
            if 0 <= nb < len(ladder):
                for fr in (1 / 3, 2 / 3):
                    added.append(float(round(float(np.exp(np.log(best) + fr * (np.log(ladder[nb]) - np.log(best)))))))
        dump({"group": grp, "lowest_first_pass": best, "first_pass_misfit": dict(zip([f"{t:g}" for t in ok], y.tolist(), strict=True)), "added": sorted(added), "time": c.stamp()}, p)
        print(f"{grp}: lowest first-pass misfit at {best:g}; thresholds added: {sorted(added)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--measure", action="store_true")
    p.add_argument("--refine", nargs="*", default=None)
    p.add_argument("--final", action="store_true")
    p.add_argument("--show", action="store_true")
    p.add_argument("--allow-unfinished", action="store_true", help="write fit.json although a solve was stopped by the cost guard (they are listed in it)")
    a = p.parse_args()
    if a.measure:
        do_measure()
    if a.refine is not None:
        do_refine(a.refine)
    if a.show or a.final:
        res = fit_all()
        res["readings"] = readings(res)
        print("\nreadings that need no head:", res["readings"])
        if a.final:
            path = os.path.join(c.run_dir(), "fit.json")
            if os.path.exists(path):
                raise SystemExit("fit.json exists; it is not rewritten")
            unfinished = [f"{k}: {r['A_crit']:g} {r['status']}" for k, g in res["groups"].items() for r in g["rows"] if r["status"] not in ("done", "failed")]
            missing = [c.group_of(*t) for t in groups_all() if c.group_of(*t) not in res["groups"]]
            if (unfinished or missing) and not a.allow_unfinished:
                raise SystemExit(f"Part B is not finished, fit.json is not written. Unfinished: {unfinished}; groups with no surface: {missing}")
            res["unfinished_at_close"] = unfinished
            res["written"] = c.stamp()
            res["note"] = "Addendum 46 Part B. Written before any mapped head was read by an a46 script. Read-only."
            dump(json_ready(res), path)
            os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            print(f"wrote {path} at {res['written']} (read-only)")


if __name__ == "__main__":
    main()
