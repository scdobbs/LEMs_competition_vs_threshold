#!/usr/bin/env python3
"""Addendum 45, Parts B and C: creep and a threshold against the 67 mapped heads, and the four rules R0 to R3, with the training
and testing of section 5 and the readings T-2 to T-5. a45_common.py has the rules. Reads <run>/parta/partA_sc.json (it must
exist and is not written here). Outputs <run>/partbc/partbc.json, tables.md, per_hollow.md, arrays.npz.

usage: a45_partbc.py
"""
from __future__ import annotations

import os
import time
from typing import Any

import numpy as np

import a45_common as c
from a45_common import dump, first_reach, json_ready, load_json, out_path, quart

RULES = {"R0": "R0, distance", "R1": "R1, area", "R2": "R2, upstream maximum of area x slope^2 (threshold)", "R3": "R3, K A^m L / D (competition)", "CL": "Linear creep and threshold", "CN": "Nonlinear creep and threshold"}
PAIRS = [("R1", "R2"), ("R3", "R2"), ("R0", "R2"), ("R0", "CN"), ("R0", "CL"), ("R0", "R1"), ("R0", "R3"), ("R2", "CN"), ("R1", "R3")]


def main() -> None:
    t0 = time.time()
    c.slurm_record(os.path.dirname(out_path("partbc", "x")))
    pa = load_json(out_path("parta", "partA_sc.json"))
    sc = float(pa["A1"]["S_c"])
    sc_lo, sc_hi = (float(v) for v in pa["A1"]["interval95"])
    sc_r = float(pa["A1_at_38.5_report_only"]["S_c"])
    print(f"Part A (written {pa['written']}): S_c {sc:.3f} ({sc_lo:.3f} to {sc_hi:.3f}); T-1 {'holds' if pa['T1']['holds'] else 'fails'}", flush=True)
    dom, P, paths = c.grid_and_paths()
    assert all(p["usable"] for p in paths) and len(paths) == 67
    n = len(paths)
    af, sf, tf, mf, zf = (P[k].ravel() for k in ("A", "S", "T", "M", "Zf"))
    field = {int(r["pick_id"]): r for r in load_json(os.path.join(c.RESULTS_ROOT, os.environ["A28_RUN"], "bracket", "field.json"))["per_hollow"]}
    W = np.array([float(field[p["pick_id"]]["fill_width_m"]) for p in paths])
    w_ok = W > 0

    # ---- what is read along each path
    PD: list[dict[str, Any]] = []
    for i, p in enumerate(paths):
        nd = p["nodes"]
        s = p["s_nodes"]
        A = af[nd]
        PD.append({"s": s, "A": A, "S": sf[nd], "T": tf[nd], "M": np.where(np.isfinite(mf[nd]), mf[nd], 0.0), "z": zf[nd], "ih": p["ih"], "H": p["H"], "end": min(float(s[-1]), p["H"] + c.BELOW_M)})
    H = np.array([d["H"] for d in PD])
    ih = [d["ih"] for d in PD]
    A_h = np.array([d["A"][k] for d, k in zip(PD, ih, strict=True)])
    S_h = np.array([d["S"][k] for d, k in zip(PD, ih, strict=True)])
    T_h = np.array([d["T"][k] for d, k in zip(PD, ih, strict=True)])
    M_h = np.array([d["M"][k] for d, k in zip(PD, ih, strict=True)])
    Pe_h = c.K * A_h ** c.M * H / c.D
    headq = {"H": H, "A": A_h, "M": M_h, "Pe": Pe_h, "T": T_h}
    xy = np.array([p["head_xy"] for p in paths])

    # ---- the quantity of every rule along every path (the constant alone depends on the split)
    def creep_slope(kind: str, lam: float, S_c: float | None, dist: Any) -> np.ndarray:
        q = np.asarray(dist, dtype=float) / lam
        return c.s_linear(q) if kind == "lin" else c.s_nonlinear(q, float(S_c))

    V: dict[str, dict[str, Any]] = {
        "R0": {"const": "H", "q": [d["s"] for d in PD]},
        "R1": {"const": "A", "q": [d["A"] for d in PD]},
        "R2": {"const": "M", "q": [d["M"] for d in PD]},
        "R3": {"const": "Pe", "q": [c.K * d["A"] ** c.M * d["s"] / c.D for d in PD]}}
    creep = {"CL": ("lin", c.LAM, None, "L"), "CN": ("nl", c.LAM, sc, "L"), "CN_lo": ("nl", c.LAM, sc_lo, "L"), "CN_hi": ("nl", c.LAM, sc_hi, "L"), "CN_050": ("nl", c.LAM, 0.50, "L"),
             "CL_385": ("lin", c.LAM_SENS, None, "L"), "CN_385": ("nl", c.LAM_SENS, sc, "L"), "CN_385r": ("nl", c.LAM_SENS, sc_r, "L"), "CL_AW": ("lin", c.LAM, None, "AW"), "CN_AW": ("nl", c.LAM, sc, "AW")}
    LABEL = dict(RULES) | {"CN_lo": f"Nonlinear creep, S_c {sc_lo:.3f} (lower end)", "CN_hi": f"Nonlinear creep, S_c {sc_hi:.3f} (upper end)", "CN_050": "Nonlinear creep, S_c 0.50 (the paper's value)",
                           "CL_385": "Linear creep, D/U 38.5 m", "CN_385": f"Nonlinear creep, D/U 38.5 m, S_c {sc:.3f}", "CN_385r": f"Nonlinear creep, D/U 38.5 m, S_c refitted at 38.5 m ({sc_r:.3f})",
                           "CL_AW": "Linear creep, flux A / W in place of L", "CN_AW": "Nonlinear creep, flux A / W in place of L"}
    for k, (kind, lam, S_c, dist) in creep.items():
        V[k] = {"const": "T", "q": [d["A"] * creep_slope(kind, lam, S_c, d["s"] if dist == "L" else (d["A"] / W[i] if w_ok[i] else np.nan * d["A"])) ** 2 for i, d in enumerate(PD)],
                "valid": w_ok if dist == "AW" else None}
    names = list(V)
    for v in V.values():
        v["q"] = [np.where(np.isfinite(q), q, 0.0) for q in v["q"]]
        if v.get("valid") is None:
            v["valid"] = np.ones(n, dtype=bool)

    # ---- Part B 1: the slope creep gives, against the slope measured
    slope: dict[str, Any] = {}
    s_ok = np.isfinite(S_h) & (S_h > 0)

    def interp_nodes(d: dict[str, Any], key: str, at: float) -> float:
        ok = np.isfinite(d[key])
        return float(np.interp(at, d["s"][ok], d[key][ok]))

    for k, (kind, lam, S_c, dist) in creep.items():
        okk = s_ok & V[k]["valid"]
        pred = creep_slope(kind, lam, S_c, H if dist == "L" else np.where(w_ok, A_h / np.where(w_ok, W, 1.0), np.nan))
        r = (pred / S_h)[okk]
        q: dict[str, Any] = {"label": LABEL[k], "at_head": quart(r) | {"predicted_median": float(np.median(pred[okk])), "measured_median": float(np.median(S_h[okk]))}, "fixed": {}}
        for dm in c.FIXED_M:
            sel = [i for i in range(n) if H[i] > dm and V[k]["valid"][i]]
            meas = np.array([interp_nodes(PD[i], "S", dm) for i in sel])
            pr = np.array([float(creep_slope(kind, lam, S_c, dm if dist == "L" else interp_nodes(PD[i], "A", dm) / W[i])) for i in sel])
            good = meas > 0
            q["fixed"][f"{dm:g}"] = quart(pr[good] / meas[good]) | {"predicted_median": float(np.median(pr[good])), "measured_median": float(np.median(meas[good])), "n_paths": len(sel)}
        slope[k] = q
        print(f"slope, {LABEL[k]}: predicted / measured at the head {q['at_head']['median']:.2f} ({q['at_head']['q25']:.2f} to {q['at_head']['q75']:.2f}; n {q['at_head']['n']}); "
              + ", ".join(f"{dm:g} m {q['fixed'][f'{dm:g}']['median']:.2f}" for dm in c.FIXED_M), flush=True)

    # ---- section 5: the splits
    def run_split(folds: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
        acc = {k: np.zeros((len(names), n)) for k in ("ln", "abs", "m", "never", "n")}
        for train, test in folds:
            cst = {k: float(np.median(v[train])) for k, v in headq.items()}
            for j, name in enumerate(names):
                v = V[name]
                cc = cst[v["const"]]
                for i in test.tolist():
                    if not v["valid"][i]:
                        continue
                    d = PD[i]
                    hp, never = first_reach(d["s"], v["q"][i], cc, d["end"])
                    hp = max(hp, 1.0)
                    lr = np.log(hp / d["H"])
                    acc["ln"][j, i] += lr
                    acc["abs"][j, i] += abs(lr)
                    acc["m"][j, i] += abs(hp - d["H"])
                    acc["never"][j, i] += never
                    acc["n"][j, i] += 1
        return acc

    rng = np.random.default_rng(c.SEED)
    main_folds = []
    for _ in range(c.N_SPLIT):
        perm = rng.permutation(n)
        main_folds.append((perm[:c.N_TRAIN], perm[c.N_TRAIN:]))
    from scipy.cluster.vq import kmeans2
    _cent, lab = kmeans2(xy - xy.mean(axis=0), c.K_GROUPS, minit="++", seed=c.SEED)
    sizes = np.bincount(lab, minlength=c.K_GROUPS)
    assert (sizes > 0).all(), sizes
    spatial_folds = [(np.flatnonzero(lab != g_), np.flatnonzero(lab == g_)) for g_ in range(c.K_GROUPS)]
    all_fold = [(np.arange(n), np.arange(n))]
    res: dict[str, Any] = {}
    per_head: dict[str, dict[str, np.ndarray]] = {}
    brng = np.random.default_rng(c.SEED)
    head_draws = brng.integers(0, n, size=(c.N_COMPARE, n))
    group_draws = brng.integers(0, c.K_GROUPS, size=(c.N_COMPARE, c.K_GROUPS))
    gmembers = [np.flatnonzero(lab == g_) for g_ in range(c.K_GROUPS)]
    for split, folds in (("main", main_folds), ("spatial", spatial_folds), ("in_sample", all_fold)):
        acc = run_split(folds)
        with np.errstate(invalid="ignore", divide="ignore"):
            e = acc["abs"] / acc["n"]
            sg = acc["ln"] / acc["n"]
            em = acc["m"] / acc["n"]
        per_head[split] = {"e": e, "signed": sg, "m": em, "never": acc["never"], "n": acc["n"]}
        rows = {}
        for j, name in enumerate(names):
            ok = acc["n"][j] > 0
            rows[name] = {"label": LABEL[name], "n_heads": int(ok.sum()), "mean_abs_ln": float(e[j, ok].mean()), "median_as_factor": float(np.exp(np.median(e[j, ok]))), "signed_median_ratio": float(np.exp(np.median(sg[j, ok]))),
                          "median_error_m": float(np.median(em[j, ok])), "predicted_H_median_m": float(np.median((H * np.exp(sg[j]))[ok])), "never_reached_share": float(acc["never"][j, ok].sum() / acc["n"][j, ok].sum()),
                          "heads_never_reached_in_any_split": int((acc["never"][j, ok] > 0).sum()), "heads_never_reached_in_most_splits": int((acc["never"][j, ok] > 0.5 * acc["n"][j, ok]).sum())}
        comp = {}
        if split != "in_sample":
            for a, b in PAIRS:
                d_ = e[names.index(a)] - e[names.index(b)]
                if split == "main":
                    bs = d_[head_draws].mean(axis=1)
                else:
                    bs = np.array([d_[np.concatenate([gmembers[g_] for g_ in dr])].mean() for dr in group_draws])
                lo, hi = (float(v) for v in np.percentile(bs, [2.5, 97.5]))
                comp[f"{a}-{b}"] = {"a": a, "b": b, "mean_difference": float(d_.mean()), "interval95": [lo, hi], "b_better_interval_above_zero": bool(lo > 0), "a_better_interval_below_zero": bool(hi < 0)}
        res[split] = {"rules": rows, "compare": comp}
        print(f"--- {split} split [{time.time() - t0:.0f} s]", flush=True)
        for name in names:
            q = rows[name]
            print(f"  {LABEL[name]}: mean |ln| {q['mean_abs_ln']:.3f}; median factor {q['median_as_factor']:.2f}; signed median {q['signed_median_ratio']:.2f}; {q['median_error_m']:.0f} m; never reached {q['never_reached_share']:.1%}", flush=True)
        for k, q in comp.items():
            print(f"  {k}: {q['mean_difference']:+.3f} ({q['interval95'][0]:+.3f} to {q['interval95'][1]:+.3f})", flush=True)

    # ---- the added check: H against the slope of the first 48 m
    from scipy.stats import spearmanr
    sel = H >= 48.0
    s48 = np.array([(d["z"][0] - interp_nodes(d, "z", 48.0)) / 48.0 for d in PD])
    rho = float(spearmanr(H[sel], s48[sel])[0])
    srng = np.random.default_rng(c.SEED)
    from scipy.stats import rankdata
    ra, rb = rankdata(H[sel]), rankdata(s48[sel])
    perm_rho = np.array([np.corrcoef(srng.permutation(ra), rb)[0, 1] for _ in range(c.N_SHUFFLE)])
    added = {"n": int(sel.sum()), "n_left_out_H_under_48m": int((~sel).sum()), "spearman": rho, "p_two_sided": float((np.abs(perm_rho) >= abs(rho) - 1e-12).mean()), "slope48": quart(s48[sel]),
             "shuffle95": [float(v) for v in np.percentile(perm_rho, [2.5, 97.5])]}
    print(f"added check: rank correlation of H with the slope of the first 48 m {rho:+.2f} (p {added['p_two_sided']:.4f}; n {added['n']})", flush=True)

    # ---- readings
    t1 = bool(pa["T1"]["holds"])
    rm, rs = res["main"], res["spatial"]

    def in_band(v: float) -> bool:
        return bool(c.BAND[0] <= v <= c.BAND[1])

    def t3_of(name: str) -> dict[str, Any]:
        a, b = rm["rules"][name]["signed_median_ratio"], rs["rules"][name]["signed_median_ratio"]
        return {"main": a, "spatial": b, "holds": bool(in_band(a) and in_band(b))}

    def t2_of(name: str) -> dict[str, Any]:
        v = slope[name]["at_head"]["median"]
        return {"median_predicted_over_measured": v, "holds": in_band(v)}

    t4 = {s_: {"R1-R2": res[s_]["compare"]["R1-R2"], "R3-R2": res[s_]["compare"]["R3-R2"]} for s_ in ("main", "spatial")}
    t4_holds = bool(all(t4[s_][k]["mean_difference"] > 0 and t4[s_][k]["interval95"][0] > 0 for s_ in t4 for k in t4[s_]))
    t5 = rm["compare"]["R0-CN"]
    readings = {"T1": pa["T1"], "T2": t2_of("CN") | {"linear": t2_of("CL"), "at_0.50": t2_of("CN_050")}, "T3": t3_of("CN") | {"linear": t3_of("CL"), "at_0.50": t3_of("CN_050")},
                "T4": t4 | {"holds": t4_holds}, "T5": {"R0-CN": t5, "holds": bool(t5["mean_difference"] > 0 and t5["interval95"][0] > 0)}, "S_c_used": sc, "T1_holds": t1}
    print(f"READINGS: T-1 {t1}; T-2 {readings['T2']['holds']} ({readings['T2']['median_predicted_over_measured']:.2f}; linear {readings['T2']['linear']['median_predicted_over_measured']:.2f}); "
          f"T-3 {readings['T3']['holds']} (main {readings['T3']['main']:.2f}, spatial {readings['T3']['spatial']:.2f}; linear {readings['T3']['linear']['main']:.2f}, {readings['T3']['linear']['spatial']:.2f}); "
          f"T-4 {t4_holds}; T-5 {readings['T5']['holds']}", flush=True)

    # ---- the typical path, for figure 2: median area against distance over the paths that reach it
    sg_ = np.arange(0.0, 402.0, 6.0)
    Ag = np.full((n, sg_.size), np.nan)
    for i, d in enumerate(PD):
        mk = sg_ <= d["end"] + 1e-9
        Ag[i, mk] = np.interp(sg_[mk], d["s"], d["A"])
    cnt = np.isfinite(Ag).sum(axis=0)
    with np.errstate(invalid="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        A_med = np.where(cnt >= 10, np.nanmedian(Ag, axis=0), np.nan)
        A_q25, A_q75 = (np.where(cnt >= 10, np.nanpercentile(Ag, p_, axis=0), np.nan) for p_ in (25, 75))
    C_all = float(np.median(T_h))
    typical = {}
    okg = np.isfinite(A_med)
    for k, (kind, lam, S_c, dist) in creep.items():
        if dist != "L":
            continue
        qq = A_med[okg] * creep_slope(kind, lam, S_c, sg_[okg]) ** 2
        hp, never = first_reach(sg_[okg], qq, C_all, float(sg_[okg][-1]))
        typical[k] = {"crossing_m": hp, "never": never, "slope_at_crossing": float(creep_slope(kind, lam, S_c, hp))}
    rec = {"written": c.stamp(), "partA_written": pa["written"], "S_c": {"A1": sc, "interval95": [sc_lo, sc_hi], "refit_38.5": sc_r}, "fixed": {"U": c.U, "D": c.D, "D_over_U": c.LAM, "D_over_U_sens": c.LAM_SENS, "K": c.K, "m": c.M},
           "heads": {"H": quart(H), "A": quart(A_h), "S": quart(S_h), "T": quart(T_h), "M": quart(M_h), "Pe": quart(Pe_h), "C_all_heads": C_all, "C_known": c.C_KNOWN, "n_slope_not_positive": int((~s_ok).sum()),
                     "W": quart(W[w_ok]) | {"n_zero": int((~w_ok).sum())}, "constants_all_heads": {k: float(np.median(v)) for k, v in headq.items()}},
           "groups": {"sizes": sizes.tolist(), "method": "scipy.cluster.vq.kmeans2, minit ++, seed 45"}, "slope": slope, "splits": res, "added_check": added, "readings": readings, "typical": typical,
           "labels": LABEL, "wall_s": time.time() - t0}
    dump(json_ready(rec), out_path("partbc", "partbc.json"))
    L_ = max(len(d["s"]) for d in PD)

    def pad(key: str) -> np.ndarray:
        o = np.full((n, L_), np.nan)
        for i, d in enumerate(PD):
            o[i, :len(d[key])] = d[key]
        return o

    np.savez_compressed(out_path("partbc", "arrays.npz"), pick_id=np.array([p["pick_id"] for p in paths]), H=H, A_h=A_h, S_h=S_h, T_h=T_h, M_h=M_h, W=W, group=lab, xy=xy, s48=s48, names=np.array(names),
                        path_s=pad("s"), path_A=pad("A"), path_S=pad("S"), path_M=pad("M"), ih=np.array(ih), sg=sg_, A_med=A_med, A_q25=A_q25, A_q75=A_q75, A_cnt=cnt,
                        **{f"{sp}_{k}": v for sp, q in per_head.items() for k, v in q.items()})

    # ---- tables
    def rule_table(split: str, which: list[str]) -> list[str]:
        md = ["| Rule | heads | mean abs(ln error) | median error, as a factor | signed median, predicted ÷ mapped | median error (m) | median predicted distance (m) | never reached, share of tests |", "|---|---|---|---|---|---|---|---|"]
        for k in which:
            q = res[split]["rules"][k]
            md.append(f"| {LABEL[k]} | {q['n_heads']} | {q['mean_abs_ln']:.3f} | {q['median_as_factor']:.2f} | {q['signed_median_ratio']:.2f} | {q['median_error_m']:.0f} | {q['predicted_H_median_m']:.0f} | {q['never_reached_share']:.1%} |")
        return md

    md = ["**Slope: creep's prediction ÷ the measured slope (median, middle half).**\n", "| Creep law | at the mapped head | n | 48 m | n | 72 m | n | 96 m | n |", "|---|---|---|---|---|---|---|---|---|"]
    for k in creep:
        q = slope[k]
        md.append(f"| {LABEL[k]} | {q['at_head']['median']:.2f} ({q['at_head']['q25']:.2f} to {q['at_head']['q75']:.2f}) | {q['at_head']['n']} | "
                  + " | ".join(f"{q['fixed'][f'{dm:g}']['median']:.2f} ({q['fixed'][f'{dm:g}']['q25']:.2f} to {q['fixed'][f'{dm:g}']['q75']:.2f}) | {q['fixed'][f'{dm:g}']['n']}" for dm in c.FIXED_M) + " |")
    main_rules = ["R0", "R1", "R2", "R3", "CL", "CN"]
    sens = [k for k in names if k not in main_rules]
    for split, lab_ in (("main", "main split (2,000 random halves)"), ("spatial", "spatial split (8 groups, one left out)"), ("in_sample", "all 67 heads set the constant and are predicted (not a test)")):
        md += ["", f"**Rules, {lab_}.**\n"] + rule_table(split, main_rules) + ["", f"**Sensitivities, {lab_}.**\n"] + rule_table(split, sens)
        if res[split]["compare"]:
            md += ["", f"**Differences in error, {lab_}.** Mean of (error of a - error of b); positive = b is better.\n", "| a | b | mean difference | 95 % interval |", "|---|---|---|---|"]
            md += [f"| {LABEL[q['a']]} | {LABEL[q['b']]} | {q['mean_difference']:+.3f} | {q['interval95'][0]:+.3f} to {q['interval95'][1]:+.3f} |" for q in res[split]["compare"].values()]
    md += ["", "Readings: " + str(json_ready(readings)), "", "Added check: " + str(json_ready(added)), "", "Typical path: " + str(json_ready(typical))]
    with open(out_path("partbc", "tables.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    pm = per_head["main"]
    ph = ["| Hollow | group | H (m) | area at head (m2) | slope at head | area x slope^2 (m2) | upstream maximum (m2) | K A^m L / D | W (m) | slope of first 48 m | creep slope at H, nonlinear | linear | predicted H, held out (m): R0 | R1 | R2 | R3 | linear creep | nonlinear creep |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, p in enumerate(paths):
        pr = " | ".join(f"{H[i] * np.exp(pm['signed'][names.index(k), i]):.0f}" for k in main_rules)
        ph.append(f"| {p['pick_id']} | {lab[i] + 1} | {H[i]:.0f} | {A_h[i]:.0f} | {S_h[i]:.2f} | {T_h[i]:.0f} | {M_h[i]:.0f} | {Pe_h[i]:.2f} | {W[i]:.0f} | {s48[i]:.2f} | {float(c.s_nonlinear(H[i] / c.LAM, sc)):.2f} | {H[i] / c.LAM:.2f} | {pr} |")
    with open(out_path("partbc", "per_hollow.md"), "w") as fh:
        fh.write("\n".join(ph) + "\n")
    print("\n".join(md[:14]), flush=True)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)
    c.cost("partbc", t0)


if __name__ == "__main__":
    main()
