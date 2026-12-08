#!/usr/bin/env python3
"""Addendum 34, Part B (directive section 2): does a transient linear hillslope look like a nonlinear steady one?

  --stage profiles   the lidar's ridge-to-channel profiles: from Addendum 25's crest pixels inside the study area down the lidar's
                     1 m D8 to the first cell of the lidar's network; kept if 40 to 200 m long and no path cell is within 5 m of a
                     road line; the median kept length is L. 30 drawn with a fixed seed. Writes partb/profiles.npz, profiles.json.
  --stage sim        the 1D comparison at 0.5, 1 and 2 x L: nonlinear steady (D 0.0025, S_c 0.561321, U 65 m/Myr; and Part A's best
                     D and S_c,1% when --extra-D/--extra-Sc are given), linear steady at 35 and 65 m/Myr, and the transient linear
                     profile from the 35 m/Myr steady form under 65 m/Myr of channel lowering, saved every 5 kyr until it is
                     within 1 % of the new steady state. Reading T-1. Writes partb/sim.npz, sim.json.
  --stage fit        (only if T-1 holds) each of the 30 lidar profiles fitted with the nonlinear steady form (D/U and S_c free) and
                     the transient linear form (time since the rate change free; D and both rates fixed); added beside them, the
                     transient linear form with its relief free as well (shape only). Reading T-2. Writes partb/fit.json.
Minutes on 2 CPUs.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import dump, json_ready, load_domain, load_json, slurm_record  # noqa: E402
from a28_common import NSC_SC  # noqa: E402
from a34_common import (  # noqa: E402
    D_FIELD,
    DT_1D_YR,
    DX_1D,
    L_FACTORS,
    N_PROFILES,
    PROFILE_LEN_M,
    PROFILE_SEED,
    SAVE_EVERY_YR,
    STEADY_TOL,
    T1_MIN_RMS,
    U_CHANNEL,
    U_RIDGE,
    linear_steady_1d,
    nonlinear_steady_1d,
    out_path,
)

ROAD_CROSS_M = 5.0
MAX_STEPS = 2000


# ----------------------------------------------------------------------------- profiles

def stage_profiles(t0: float) -> None:
    from a21_common import receiver_flat
    from a25_common import crest_sets
    dom = load_domain()
    ny, nx = dom["shape"]
    cs = crest_sets(dom)
    recv = receiver_flat(dom["FD"])
    net = dom["net_C"].ravel()
    Z = dom["Z"].ravel()
    road = (dom["road_dist"] <= ROAD_CROSS_M).ravel()
    domain = dom["domain"].ravel()
    start = cs["rows"] * nx + cs["cols"]
    paths: list[np.ndarray] = []
    info: list[dict[str, Any]] = []
    counts = {"n_crest": int(start.size), "no_channel": 0, "too_short": 0, "too_long": 0, "road": 0, "left_domain": 0, "kept": 0}
    for s0 in start:
        cells = [int(s0)]
        k = int(s0)
        ok = True
        for _ in range(MAX_STEPS):
            k = int(recv[k])
            if k < 0 or not domain[k]:
                ok = False
                break
            cells.append(k)
            if net[k]:
                break
        else:
            ok = False
        if not ok:
            counts["no_channel" if k < 0 else "left_domain"] += 1
            continue
        c = np.asarray(cells)
        rr, cc = np.divmod(c, nx)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rr), np.diff(cc)))])
        Lp = float(s[-1])
        if Lp < PROFILE_LEN_M[0]:
            counts["too_short"] += 1
            continue
        if Lp > PROFILE_LEN_M[1]:
            counts["too_long"] += 1
            continue
        if bool(road[c].any()):
            counts["road"] += 1
            continue
        counts["kept"] += 1
        paths.append(c)
        info.append({"start": int(s0), "L": Lp, "relief": float(Z[c[0]] - Z[c[-1]]), "n": int(c.size)})
    Ls = np.array([q["L"] for q in info])
    L_med = float(np.median(Ls))
    rng = np.random.default_rng(PROFILE_SEED)
    pick = np.sort(rng.choice(len(paths), size=N_PROFILES, replace=False))
    rec = {"counts": counts, "L_median_m": L_med, "L_quartiles_m": [float(np.percentile(Ls, 25)), float(np.percentile(Ls, 75))], "relief_median_m": float(np.median([q["relief"] for q in info])),
           "mean_slope_median": float(np.median([q["relief"] / q["L"] for q in info])), "road_cross_m": ROAD_CROSS_M, "seed": PROFILE_SEED, "picked": [info[i] | {"index": int(i)} for i in pick],
           "n_distinct_channel_ends": int(np.unique([p[-1] for p in paths]).size)}
    dump(json_ready(rec), out_path("partb", "profiles.json"))
    np.savez_compressed(out_path("partb", "profiles.npz"), L_all=Ls, relief_all=np.array([q["relief"] for q in info]), start_all=np.array([q["start"] for q in info]),
                        **{f"cells_{j}": paths[i] for j, i in enumerate(pick)})
    print(f"profiles: {counts}; median length {L_med:.1f} m (middle half {rec['L_quartiles_m'][0]:.1f} to {rec['L_quartiles_m'][1]:.1f}); median relief {rec['relief_median_m']:.1f} m; median mean slope "
          f"{rec['mean_slope_median']:.3f}; {N_PROFILES} drawn [{time.time() - t0:.0f} s]", flush=True)


# ----------------------------------------------------------------------------- the 1D comparison

def transient_linear(L: float, D: float, U_old: float, U_new: float, save_every: float = SAVE_EVERY_YR, dt: float = DT_1D_YR) -> dict[str, Any]:
    """Backward Euler on the finite-volume hillslope (node spacing 1 m, no-flux face at the divide, the channel node held at 0 in
    the frame of the lowering channel, so that the source is U_new). Saved every `save_every` years until the largest difference
    from the new steady profile is at most 1 % of its relief."""
    n = int(round(L / DX_1D))
    x, z_new = linear_steady_1d(L, D, U_new)
    _x, z_old = linear_steady_1d(L, D, U_old)
    A = np.zeros((n, n))
    for i in range(n):
        if i > 0:
            A[i, i - 1] -= D / DX_1D ** 2
            A[i, i] += D / DX_1D ** 2
        if i < n - 1:
            A[i, i + 1] -= D / DX_1D ** 2
            A[i, i] += D / DX_1D ** 2
        else:
            A[i, i] += D / (DX_1D * 0.5 * DX_1D)           # the half-cell to the channel node (z = 0)
    Minv = np.linalg.inv(np.eye(n) + dt * A)
    z = z_old[:-1].copy()
    assert np.allclose(A @ z_new[:-1], U_new, rtol=1e-9), "the discrete steady profile does not satisfy the scheme"
    every = int(round(save_every / dt))
    tol = STEADY_TOL * z_new[0]
    times, profs = [0.0], [z_old.copy()]
    step = 0
    while True:
        z = Minv @ (z + dt * U_new)
        step += 1
        if step % every == 0:
            times.append(step * dt)
            profs.append(np.concatenate([z, [0.0]]))
            if np.abs(z - z_new[:-1]).max() <= tol:
                break
        if step * dt > 5e8:
            raise RuntimeError("the transient did not reach its steady state in 500 Myr")
    return {"x": x, "t": np.array(times), "z": np.array(profs), "z_new": z_new, "z_old": z_old}


def transient_series(x: np.ndarray, t: float, L: float, D: float, U_old: float, U_new: float, n_modes: int = 60) -> np.ndarray:
    """The exact transient linear profile (continuous in x): the new steady parabola less the decaying cosine modes of the change."""
    k = (np.arange(n_modes) + 0.5) * np.pi / L
    b = (U_new - U_old) / D * 2.0 * (-1.0) ** np.arange(n_modes) / (L * k ** 3)
    return U_new * (L * L - x * x) / (2 * D) - (b * np.exp(-D * k * k * t)) @ np.cos(np.outer(k, x))


def shape_measures(x: np.ndarray, z: np.ndarray, L: float, D: float) -> dict[str, float]:
    half = float(np.interp(L / 2, x, z))
    return {"relief_m": float(z[0]), "lower_half_slope": half / (L / 2), "lower_half_slope_normalised": half / z[0] * 2.0, "crest_curvature_times_D_m_per_Myr": float(D * (z[0] - z[1]) / DX_1D ** 2 * 1e6)}


def stage_sim(a: argparse.Namespace, t0: float) -> None:
    pr = load_json(out_path("partb", "profiles.json"))
    L_med = float(round(pr["L_median_m"]))
    forms = {"NL_field": {"D": D_FIELD, "S_c": NSC_SC, "plain": "Nonlinear steady state, D 0.0025 m²/yr, S_c 0.561"}}
    if a.extra_D is not None:
        forms["NL_best"] = {"D": float(a.extra_D), "S_c": float(a.extra_Sc), "plain": f"Nonlinear steady state, Part A's best D {a.extra_D:g} m²/yr, S_c {a.extra_Sc:g}"}
    rec: dict[str, Any] = {"L_median_m": L_med, "L_median_exact_m": pr["L_median_m"], "forms": forms, "per_L": {}, "dt_yr": DT_1D_YR, "save_every_yr": SAVE_EVERY_YR}
    arrays: dict[str, np.ndarray] = {}
    for fac in L_FACTORS:
        L = float(round(fac * L_med))
        tr = transient_linear(L, D_FIELD, U_RIDGE, U_CHANNEL)
        x = tr["x"]
        # the backward-Euler profiles against the exact series, at the middle saved time
        j = len(tr["t"]) // 2
        err = float(np.abs(tr["z"][j][:-1] - transient_series(x[:-1], tr["t"][j], L, D_FIELD, U_RIDGE, U_CHANNEL)).max() / tr["z_new"][0])
        zn = tr["z"] / tr["z"][:, :1]
        q: dict[str, Any] = {"L_m": L, "factor": fac, "t_steady_yr": float(tr["t"][-1]), "n_saved": int(tr["t"].size), "series_check_max_rel": err,
                             "linear_35": shape_measures(x, tr["z_old"], L, D_FIELD), "linear_65": shape_measures(x, tr["z_new"], L, D_FIELD), "forms": {}}
        crest_rate = np.gradient(tr["z"][:, 0], tr["t"])           # in the channel's frame; the crest lowers at U_new - d z_crest / dt
        q["transient"] = {"t_yr": tr["t"].tolist(), "relief_m": tr["z"][:, 0].tolist(), "lower_half_slope": [shape_measures(x, zz, L, D_FIELD)["lower_half_slope"] for zz in tr["z"]],
                          "crest_curvature_times_D_m_per_Myr": (D_FIELD * (tr["z"][:, 0] - tr["z"][:, 1]) / DX_1D ** 2 * 1e6).tolist(), "crest_lowering_m_per_Myr": ((U_CHANNEL - crest_rate) * 1e6).tolist()}
        arrays[f"x_{fac:g}"], arrays[f"t_{fac:g}"], arrays[f"z_{fac:g}"] = x, tr["t"], tr["z"].astype(np.float32)
        for key, fm in forms.items():
            xs, zs = nonlinear_steady_1d(L, fm["D"], fm["S_c"], U_CHANNEL)
            assert np.allclose(xs, x)
            zsn = zs / zs[0]
            rms = np.sqrt(np.mean((zn[:, :-1] - zsn[None, :-1]) ** 2, axis=1))
            jb = int(np.argmin(rms))
            q["forms"][key] = shape_measures(xs, zs, L, fm["D"]) | {"rms_by_time": rms.tolist(), "best_rms": float(rms[jb]), "best_t_yr": float(tr["t"][jb]), "rms_at_0": float(rms[0]), "rms_at_end": float(rms[-1]),
                                                                    "max_slope_over_S_c": float(np.max(-np.diff(zs) / np.diff(xs)) / fm["S_c"]),
                                                                    "rms_m_best_unnormalised": float(np.sqrt(np.mean((tr["z"][:, :-1] - zs[None, :-1]) ** 2, axis=1)).min())}
            arrays[f"{key}_{fac:g}"] = zs
            print(f"L {L:.0f} m ({fac:g} x), {fm['plain']}: relief {zs[0]:.1f} m; closest transient time {tr['t'][jb] / 1e3:.0f} kyr, RMS {rms[jb]:.4f} of relief (at t = 0 {rms[0]:.4f}, at the new steady state "
                  f"{rms[-1]:.4f}); transient relief {tr['z'][0, 0]:.1f} -> {tr['z'][-1, 0]:.1f} m, steady in {tr['t'][-1] / 1e6:.2f} Myr; series check {err:.1e} [{time.time() - t0:.0f} s]", flush=True)
        rec["per_L"][f"{fac:g}"] = q
    best = rec["per_L"]["1"]["forms"]["NL_field"]["best_rms"]
    rec["T_1"] = {"rule": f"no saved time of the transient linear profile within {T1_MIN_RMS:.0%} of relief (RMS) of the nonlinear steady profile at the median L", "best_rms": best, "holds": bool(best > T1_MIN_RMS),
                  "by_form_and_L": {k: {f: v["forms"][k]["best_rms"] for f, v in rec["per_L"].items()} for k in forms}}
    dump(json_ready(rec), out_path("partb", "sim.json"))
    np.savez_compressed(out_path("partb", "sim.npz"), **arrays)
    print(f"T-1: closest approach {best:.4f} of relief at L = {L_med:.0f} m -> {'holds' if rec['T_1']['holds'] else 'fails'} [{time.time() - t0:.0f} s]", flush=True)


# ----------------------------------------------------------------------------- the lidar profiles

def nonlinear_at(s: np.ndarray, L: float, D_over_U: float, S_c: float) -> np.ndarray:
    """The nonlinear steady profile of length L (continuous in x, elevation above the channel end) at the path distances s."""
    xf = np.linspace(0.0, L, 801)
    xm = 0.5 * (xf[1:] + xf[:-1])
    a = xm / S_c ** 2
    S = (-D_over_U + np.sqrt(D_over_U ** 2 + 4 * a * xm)) / (2 * a)
    z = np.concatenate([np.cumsum((S * np.diff(xf))[::-1])[::-1], [0.0]])
    return np.interp(s, xf, z)


def stage_fit(t0: float) -> None:
    from scipy.optimize import least_squares, minimize_scalar
    sim = load_json(out_path("partb", "sim.json"))
    if not sim["T_1"]["holds"]:
        print("T-1 fails: the lidar profiles are not fitted (directive section 2)", flush=True)
        return
    dom = load_domain()
    nx = dom["shape"][1]
    P = np.load(out_path("partb", "profiles.npz"))
    rows: list[dict[str, Any]] = []
    Zf = dom["Z"].ravel()
    for j in range(N_PROFILES):
        c = P[f"cells_{j}"]
        rr, cc = np.divmod(c, nx)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(rr), np.diff(cc)))])
        L = float(s[-1])
        z = Zf[c] - Zf[c[-1]]
        relief = float(z[0])

        def res_nl(p: np.ndarray) -> np.ndarray:
            return nonlinear_at(s, L, np.exp(p[0]), np.exp(p[1])) - z
        best_nl = None
        for sc0 in (0.4, 0.7, 1.2):
            for du0 in (10.0, 40.0, 150.0):
                r = least_squares(res_nl, [np.log(du0), np.log(sc0)], bounds=([np.log(0.1), np.log(0.05)], [np.log(1e4), np.log(20.0)]))
                if best_nl is None or r.cost < best_nl.cost:
                    best_nl = r
        assert best_nl is not None
        rms_nl = float(np.sqrt(np.mean(best_nl.fun ** 2)))

        def rms_tl(logt: float) -> float:
            return float(np.sqrt(np.mean((transient_series(s, np.exp(logt), L, D_FIELD, U_RIDGE, U_CHANNEL) - z) ** 2)))
        tau = L * L / D_FIELD * 4 / np.pi ** 2
        cand = [(rms_tl(lt), lt) for lt in np.linspace(np.log(1.0), np.log(20 * tau), 80)]
        lt0 = min(cand)[1]
        r1 = minimize_scalar(rms_tl, bounds=(max(lt0 - 0.5, 0.0), lt0 + 0.5), method="bounded")
        rms_t0, rms_inf = rms_tl(np.log(1e-3)), rms_tl(np.log(200 * tau))
        t_fit, rms_t = float(np.exp(r1.x)), float(r1.fun)
        if rms_t0 <= rms_t:
            t_fit, rms_t = 0.0, rms_t0
        if rms_inf < rms_t:
            t_fit, rms_t = float("inf"), rms_inf

        # added: the transient linear shape with its relief free (amplitude a by least squares at each time)
        def rms_shape(logt: float) -> tuple[float, float]:
            m = transient_series(s, np.exp(logt), L, D_FIELD, U_RIDGE, U_CHANNEL)
            amp = float(m @ z / (m @ m))
            return float(np.sqrt(np.mean((amp * m - z) ** 2))), amp
        cs_ = [(rms_shape(lt)[0], lt) for lt in np.linspace(np.log(1e-3), np.log(200 * tau), 160)]
        rs, lts = min(cs_)
        amp = rms_shape(lts)[1]
        par = relief * (1 - (s / L) ** 2)
        rows.append({"profile": j, "L_m": L, "relief_m": relief, "mean_slope": relief / L, "n": int(c.size), "row0": int(rr[0]), "col0": int(cc[0]), "row1": int(rr[-1]), "col1": int(cc[-1]),
                     "nl_D_over_U_m2": float(np.exp(best_nl.x[0])), "nl_D_at_65": float(np.exp(best_nl.x[0]) * U_CHANNEL), "nl_S_c": float(np.exp(best_nl.x[1])), "nl_rms_m": rms_nl, "nl_rms_share": rms_nl / relief,
                     "tl_t_yr": t_fit, "tl_rms_m": rms_t, "tl_rms_share": rms_t / relief, "tl_relief_at_fit_m": float(transient_series(np.array([0.0]), min(t_fit, 200 * tau), L, D_FIELD, U_RIDGE, U_CHANNEL)[0]),
                     "tl_relief_range_m": [U_RIDGE * L * L / (2 * D_FIELD), U_CHANNEL * L * L / (2 * D_FIELD)],
                     "shape_rms_m": rs, "shape_rms_share": rs / relief, "shape_t_yr": float(np.exp(lts)), "shape_amplitude": amp, "parabola_rms_share": float(np.sqrt(np.mean((par - z) ** 2)) / relief),
                     "better": "nonlinear" if rms_nl < rms_t else "transient", "better_shape": "nonlinear" if rms_nl < rs else "transient"})
        q = rows[-1]
        print(f"profile {j}: L {L:.0f} m, relief {relief:.1f} m; nonlinear RMS {rms_nl:.2f} m ({q['nl_rms_share']:.1%}; D/U {q['nl_D_over_U_m2']:.1f} m, S_c {q['nl_S_c']:.3f}); transient linear RMS {rms_t:.2f} m "
              f"({q['tl_rms_share']:.1%}; t {t_fit:.3g} yr); relief-free transient shape {rs:.2f} m ({q['shape_rms_share']:.1%}) [{time.time() - t0:.0f} s]", flush=True)
    n_nl = sum(q["better"] == "nonlinear" for q in rows)
    n_nl_shape = sum(q["better_shape"] == "nonlinear" for q in rows)
    med = {k: float(np.median([q[k] for q in rows])) for k in ("nl_rms_m", "nl_rms_share", "tl_rms_m", "tl_rms_share", "shape_rms_m", "shape_rms_share", "nl_S_c", "nl_D_at_65", "nl_D_over_U_m2", "L_m", "relief_m", "mean_slope", "parabola_rms_share")}
    rec = {"rows": rows, "T_2": {"n_nonlinear_better": n_nl, "n_transient_better": N_PROFILES - n_nl, "added_relief_free": {"n_nonlinear_better": n_nl_shape, "n_transient_better": N_PROFILES - n_nl_shape}}, "medians": med,
           "n_S_c_at_upper_bound": int(sum(q["nl_S_c"] > 19.9 for q in rows)), "n_t_zero": int(sum(q["tl_t_yr"] == 0.0 for q in rows)), "n_t_inf": int(sum(not np.isfinite(q["tl_t_yr"]) for q in rows))}
    dump(json_ready(rec), out_path("partb", "fit.json"))
    print(f"T-2: nonlinear steady form better on {n_nl} of {N_PROFILES}, transient linear on {N_PROFILES - n_nl}; with the transient's relief free: {n_nl_shape} and {N_PROFILES - n_nl_shape}; medians {med} "
          f"[{time.time() - t0:.0f} s]", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["profiles", "sim", "fit"])
    p.add_argument("--extra-D", type=float, default=None)
    p.add_argument("--extra-Sc", type=float, default=None)
    a = p.parse_args()
    assert (a.extra_D is None) == (a.extra_Sc is None)
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("partb", "x")))
    if a.stage == "profiles":
        stage_profiles(t0)
    elif a.stage == "sim":
        stage_sim(a, t0)
    else:
        stage_fit(t0)
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
