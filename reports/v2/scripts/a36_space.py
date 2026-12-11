#!/usr/bin/env python3
"""Addendum 36, Part B: SPACE (Shobe et al. 2017; Landlab SpaceLargeScaleEroder) with linear diffusion (Landlab LinearDiffuser) on the
Tennessee Valley domain at one grid spacing, run forward from the plain AD steady surface of that grid (a36_fit.py).

Runs in the Landlab environment ($GROUP_HOME/scdobbs-envs/landlab), which does not hold lemcvt: this script reads the Addendum 26
grid file and the a36_fit.py surface with numpy only. The official channel steepness measure is made afterwards by
a36_space_measure.py (lemcvt environment, a36_common.steepness); the in-run value printed here is the same formula, for monitoring.

Set-up (every choice is in the report's appendix):
  - Grid: RasterModelGrid of the domain box; cells outside the domain are closed nodes (no flux), the held outlet cells are
    fixed-value nodes at the lidar's elevation. Landlab's rows run south to north, so arrays are flipped on the way in and out.
  - Each step of dt years: FlowAccumulator (D8 on the current surface, runoff 1 m/yr so that discharge = area x 1 m/yr; no
    depression finder), SpaceLargeScaleEroder, LinearDiffuser (on the surface), then the sediment bookkeeping (soil = surface - bedrock;
    where diffusion has taken the surface below the bedrock, the bedrock is lowered to the surface and the soil is zero), then uplift
    U dt of bedrock and surface at the core nodes.
  - Bedrock: K_br = K0, m = 0.33, n = 1 (directive section 0.2). Sediment: the four cases of Litwin et al. (2025), section 4.2 and
    Figure 7, as ratios: K_sed / K_br = 1, 20, 1, 5 and V = 0, 0, 5, 5 m/yr; F_f = 0, H* = 1 m, runoff 1 m/yr. Not stated there, set
    here: porosity 0 (so that a steady surface has the same mass balance as Part A), no erosion thresholds, no sediment at the start.
  - Steady: mean |dz/dt| over the core nodes, from the surface change over each check interval, below 0.01 U.

--pilot N runs N steps, times the components and prints the cost estimate for the full runs (directive section 3).
usage: a36_space.py --dx 2|4|8 --case 1|2|3|4 [--dt 100] [--pilot N] [--max-myr 200] [--check 500]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

RESULTS = os.environ.get("LEMCVT_RESULTS", "/home/groups/hilley/lemcvt_results")
A26 = os.path.join(RESULTS, os.environ.get("A26_RUN", "20261201T202633Z_a26_ttv_nonlinear_and_AD_spacing"))
A36 = os.path.join(RESULTS, os.environ["A36_RUN"])
U = 6.5e-5
M = 0.33
D = 0.0025 * 65.0 / 35.0
KS = 4.859088009578339                     # the 1 m domain's k_s (asserted against the fit record below)
CASES = {1: {"Ksed_over_Kbr": 1.0, "V": 0.0}, 2: {"Ksed_over_Kbr": 20.0, "V": 0.0}, 3: {"Ksed_over_Kbr": 1.0, "V": 5.0}, 4: {"Ksed_over_Kbr": 5.0, "V": 5.0}}
F_F, H_STAR, PHI, RUNOFF = 0.0, 1.0, 0.0, 1.0
D8 = {1: (1, 0), 2: (1, 1), 4: (0, 1), 8: (-1, 1), 16: (-1, 0), 32: (-1, -1), 64: (0, -1), 128: (1, -1)}   # code -> (dcol, drow), lemcvt


def load(dx: int) -> dict:
    z = np.load(os.path.join(A26, "grids", f"dx{dx}", "grid.npz"))
    shape = z["Z"].shape

    def bits(k):
        return np.unpackbits(z[k])[: shape[0] * shape[1]].reshape(shape).astype(bool)

    G = {"dx": float(dx), "Z": z["Z"].astype(float), "A": z["A"].astype(float), "FD": z["FD"].astype(int), "domain": bits("domain_bits"), "poly": bits("poly_bits"), "fixed": bits("fixed_bits")}
    G["start"] = np.load(os.path.join(A36, "fit", f"dx{dx}_plain.npy"))
    fit = json.load(open(os.path.join(A36, "fit", f"dx{dx}.json")))
    assert abs(fit["fixed"]["ks"] - KS) < 1e-12 and abs(fit["fixed"]["D"] - D) < 1e-18
    G["plain_ratio"] = fit["runs"]["plain"]["steepness"]["ratio"]
    return G


def steepness_lidar_d8(Z: np.ndarray, G: dict) -> dict:
    """The Part A measure (a36_common.steepness): study-area cells with A >= 1e4 m2 along the grid's lidar D8."""
    ny, nx = Z.shape
    rr, cc = np.indices(Z.shape)
    dc = np.zeros(Z.shape, int)
    dr = np.zeros(Z.shape, int)
    for code, (a, b) in D8.items():
        s = G["FD"] == code
        dc[s], dr[s] = a, b
    nr, nc = np.clip(rr + dr, 0, ny - 1), np.clip(cc + dc, 0, nx - 1)
    ok = (G["FD"] != 0) & G["domain"] & G["domain"][nr, nc]
    dL = G["dx"] * np.where((dr != 0) & (dc != 0), np.sqrt(2.0), 1.0)
    with np.errstate(invalid="ignore"):
        S = np.where(ok, (Z - Z[nr, nc]) / dL, np.nan)
    sel = ok & G["poly"] & (G["A"] >= 1e4) & ~G["fixed"]
    s, a = S[sel], G["A"][sel]
    pos = s > 0
    return {"n": int(sel.sum()), "n_nonpositive": int((~pos).sum()), "ratio": float(np.exp(np.mean(np.log(s[pos]) + M * np.log(a[pos]))) / KS) if pos.sum() > 2 else None}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dx", type=int, required=True)
    p.add_argument("--case", type=int, default=1)
    p.add_argument("--dt", type=float, default=100.0)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--max-myr", type=float, default=200.0)
    p.add_argument("--check", type=int, default=500)
    p.add_argument("--wall-h", type=float, default=1e9)
    a = p.parse_args()
    import landlab
    from landlab import RasterModelGrid
    from landlab.components import FlowAccumulator, LinearDiffuser, SpaceLargeScaleEroder
    t0 = time.time()
    G = load(a.dx)
    ny, nx = G["Z"].shape
    K0 = U / KS
    case = CASES[a.case]
    tag = f"dx{a.dx}_case{a.case}" + ("_pilot" if a.pilot else "")
    out_dir = os.path.join(A36, "space")
    os.makedirs(out_dir, exist_ok=True)

    def to_nodes(arr):
        return np.flipud(arr).ravel().copy()

    def to_grid(v):
        return np.flipud(np.asarray(v).reshape(ny, nx)).copy()

    mg = RasterModelGrid((ny, nx), xy_spacing=G["dx"])
    dom, fixed = to_nodes(G["domain"]), to_nodes(G["fixed"])
    z0 = to_nodes(np.where(G["domain"], G["start"], 0.0))
    z0[fixed] = to_nodes(np.where(G["domain"], G["Z"], 0.0))[fixed]
    z = mg.add_field("topographic__elevation", z0.copy(), at="node")
    br = mg.add_field("bedrock__elevation", z0.copy(), at="node")
    soil = mg.add_zeros("soil__depth", at="node")
    mg.status_at_node[:] = mg.BC_NODE_IS_CLOSED
    mg.status_at_node[dom] = mg.BC_NODE_IS_CORE
    mg.status_at_node[fixed] = mg.BC_NODE_IS_FIXED_VALUE
    core = mg.core_nodes
    assert core.size == int(dom.sum() - fixed.sum()), (core.size, int(dom.sum()), int(fixed.sum()))
    fa = FlowAccumulator(mg, flow_director="FlowDirectorD8", runoff_rate=RUNOFF)
    sp = SpaceLargeScaleEroder(mg, K_sed=K0 * case["Ksed_over_Kbr"], K_br=K0, F_f=F_F, phi=PHI, H_star=H_STAR, v_s=case["V"], m_sp=M, n_sp=1.0, sp_crit_sed=0.0, sp_crit_br=0.0)
    ld = LinearDiffuser(mg, linear_diffusivity=D)
    print(f"landlab {landlab.__version__}; {tag}: {core.size:,} core nodes, {int(fixed.sum())} fixed, box {ny} x {nx}; K_br {K0:.4e} K_sed {K0 * case['Ksed_over_Kbr']:.4e} V {case['V']} "
          f"dt {a.dt} yr; start relief {z[core].max() - z[core].min():.0f} m; plain AD ratio {G['plain_ratio']:.3f} [{time.time() - t0:.0f} s]", flush=True)
    n_max = a.pilot if a.pilot else int(a.max_myr * 1e6 / a.dt)
    check = min(a.check, max(n_max // 10, 1)) if a.pilot else a.check
    tc = {"flow": 0.0, "space": 0.0, "diffuse": 0.0}
    z_prev = z.copy()
    traj = []
    steady = False
    step = 0
    while step < n_max:
        t1 = time.perf_counter()
        fa.run_one_step()
        t2 = time.perf_counter()
        sp.run_one_step(dt=a.dt)
        t3 = time.perf_counter()
        ld.run_one_step(a.dt)
        np.maximum(z - br, 0.0, out=soil)
        br[:] = z - soil
        br[core] += U * a.dt
        z[core] += U * a.dt
        t4 = time.perf_counter()
        tc["flow"] += t2 - t1
        tc["space"] += t3 - t2
        tc["diffuse"] += t4 - t3
        step += 1
        if step % check == 0 or step == n_max:
            n_int = check if step % check == 0 else step % check
            rate = float(np.mean(np.abs(z[core] - z_prev[core])) / (n_int * a.dt))
            dmean = float(np.mean(z[core] - z_prev[core]) / (n_int * a.dt))
            z_prev = z.copy()
            st = steepness_lidar_d8(to_grid(z), G)
            rcv = mg.at_node["flow__receiver_node"]
            row = {"step": step, "t_yr": step * a.dt, "mean_abs_dzdt_over_U": rate / U, "mean_dzdt_over_U": dmean / U, "mean_z": float(z[core].mean()), "max_z": float(z[core].max()),
                   "ratio_lidar_d8": st["ratio"], "n_nonpositive": st["n_nonpositive"], "soil_mean": float(soil[core].mean()), "soil_max": float(soil[core].max()),
                   "n_pits": int((rcv[core] == core).sum()), "wall_s": time.time() - t0}
            traj.append(row)
            print(f"{tag} step {step:,} t {step * a.dt / 1e6:.3f} Myr: mean|dz/dt|/U {row['mean_abs_dzdt_over_U']:.4f} (net {row['mean_dzdt_over_U']:+.4f}) mean z {row['mean_z']:.1f} "
                  f"ratio {st['ratio']} soil mean {row['soil_mean']:.3f} pits {row['n_pits']} [{time.time() - t0:.0f} s]", flush=True)
            if not np.isfinite(row["mean_z"]):
                raise SystemExit("non-finite surface")
            if not a.pilot and rate < 0.01 * U:
                steady = True
                break
            if (time.time() - t0) / 3600.0 > a.wall_h:
                print("wall limit reached; saving the state", flush=True)
                break
    s_step = (time.time() - t0) / max(step, 1)
    rec = {"tag": tag, "dx": a.dx, "case": a.case, "case_parameters": case, "K_br": K0, "K_sed": K0 * case["Ksed_over_Kbr"], "m": M, "n": 1.0, "U": U, "D": D, "F_f": F_F, "H_star": H_STAR,
           "phi": PHI, "runoff_m_per_yr": RUNOFF, "dt_yr": a.dt, "steps": step, "t_yr": step * a.dt, "steady": steady, "n_core": int(core.size), "landlab": landlab.__version__,
           "s_per_step": s_step, "s_per_step_parts": {k: v / max(step, 1) for k, v in tc.items()}, "plain_ratio": G["plain_ratio"], "trajectory": traj, "wall_s": time.time() - t0,
           "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    if a.pilot and len(traj) >= 3:
        # the time to steady from the decay of the mean rate of change over the pilot (an e-folding time from the last half)
        t = np.array([q["t_yr"] for q in traj])
        r = np.array([q["mean_abs_dzdt_over_U"] for q in traj])
        h = len(t) // 2
        sl = np.polyfit(t[h:], np.log(r[h:]), 1)[0]
        tau = -1.0 / sl if sl < 0 else float("inf")
        t_steady = float(t[-1] + tau * np.log(r[-1] / 0.01)) if np.isfinite(tau) and r[-1] > 0.01 else float(t[-1])
        est = {"tau_yr": float(tau), "rate_last_over_U": float(r[-1]), "t_steady_yr": t_steady}
        cells = {2: 768175, 4: 192315, 8: 48203}
        per_cell_step = s_step / core.size
        rows = {}
        for dxx, ncell in cells.items():
            dt_x = min(a.dt, 0.2 * dxx * dxx / D)          # the explicit diffusion step is no longer than 0.2 dx^2 / D
            n_steps = t_steady / dt_x if np.isfinite(t_steady) else float("inf")
            rows[dxx] = {"dt_yr": dt_x, "steps": n_steps, "core_h_one_case": n_steps * per_cell_step * ncell / 3600.0}
        est["by_grid"] = rows
        est["core_h_one_case_2_4_8"] = float(sum(v["core_h_one_case"] for v in rows.values()))
        est["core_h_four_cases_2_4_8"] = 4.0 * est["core_h_one_case_2_4_8"]
        rec["estimate"] = est
        print(f"pilot estimate: {s_step:.3f} s per step ({tc}); e-folding time of the rate of change {tau / 1e6:.2f} Myr, last rate {r[-1]:.3f} U -> steady near {t_steady / 1e6:.1f} Myr; "
              f"one case on the 2, 4, 8 m grids {est['core_h_one_case_2_4_8']:.1f} core-hours, four cases {est['core_h_four_cases_2_4_8']:.1f} (stop rule: 40)", flush=True)
    with open(os.path.join(out_dir, f"{tag}.json"), "w") as f:
        json.dump(rec, f, indent=1, default=float)
    np.savez_compressed(os.path.join(out_dir, f"{tag}_state.npz"), Z=to_grid(z), bedrock=to_grid(br), soil=to_grid(soil), area=to_grid(mg.at_node["drainage_area"]),
                        receiver=to_grid(mg.at_node["flow__receiver_node"]), slope=to_grid(mg.at_node["topographic__steepest_slope"]))
    print(f"{tag} done: steady {steady} after {step:,} steps [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
