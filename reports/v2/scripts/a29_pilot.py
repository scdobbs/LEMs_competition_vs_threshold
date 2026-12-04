#!/usr/bin/env python3
"""Addendum 29, the nonlinear solver pilot (directive section 5): on three fixed networks, is there a steady solution of the split
model with nonlinear hillslopes near the fitted S_c that Addendum 28's protocol missed?

  --network N0|N1|N2            the downward continuation S_c = 1.00 ... 0.561321, Newton cap an argument (default 60)
  --network N1 --cap-check      S_c = 0.561321 and 0.5725 from the Addendum 28 carried start with the same cap
Held: U = 65 m/Myr, D = 0.0025 m2/yr, K = K0, flux form, tangent clip, the domain options. Resumable (one row per solve; the surface
of every Newton-converged solve and the clipped cells of every solve are kept). Prints an estimate first; stops before a solve
when the pilot's summed core-hours (every network) pass the guard.
Outputs <A29 run>/pilot/<tag>_rows.parquet, <tag>_sc<S_c>.npy (float32 surfaces), <tag>_clip.npz (packed bits per solve).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a23_common import M, slurm_record  # noqa: E402
from a24_common import load_box  # noqa: E402
from a26_common import (  # noqa: E402
    CLIP,
    FORM,
    INTERIOR_CLIP_FRAC,
    adjacency_to_fixed_valid,
    domain_nonlinear_model,
    keep_masks,
    run_parameters,
    to_grid_filled,
)
from a27_common import a26_surface  # noqa: E402
from a28_common import NSC_SC  # noqa: E402
from a29_common import (  # noqa: E402
    CAP_CHECK_SC,
    CLIP_RULE,
    N1_MAX_SC,
    NETWORKS,
    NEWTON_CAP,
    PILOT_GUARD_CORE_H,
    S_PER_NEWTON_ITER,
    SC_LADDER,
    network_mask,
    out_path,
    stamp,
)

assert INTERIOR_CLIP_FRAC == CLIP_RULE


def evaluate(f, dom: dict[str, Any], D: float, S_c: float, net_mask: np.ndarray, keep: dict[str, np.ndarray], z_init: np.ndarray, U: float,
             newton_max_iter: int) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """`a26_common.evaluate_nonlinear` with the Newton cap as an argument; also returns the clipped and the interior hillslope cells
    (boolean grids). The row's keys and definitions are Addendum 26's."""
    from lemcvt.models.nonlinear_newton import d_eff, flux_to_fixed
    t0 = time.perf_counter()
    Z, cm2 = f(0.0, D, S_c, solver="newton", form=FORM, z_init=z_init, channel_mask=net_mask, clip=CLIP, newton_max_iter=newton_max_iter)
    wall = time.perf_counter() - t0
    gd = f.grid_data
    hs = f.last_hillslope_indices
    z = f.last_z_flat
    out = f.last_outcome
    nw = f.last_newton or {}
    hmask = np.zeros(gd["n"], dtype=bool)
    hmask[hs] = True
    cm = cm2[gd["rev_j"], gd["rev_i"]]
    slopes = f.compute_slopes(z, hs)
    De, _dD, clipped = d_eff(slopes, D, S_c, CLIP)
    adj = adjacency_to_fixed_valid(gd, hs, hmask)
    interior = ~adj
    frac_int = float(np.mean(clipped[interior])) if interior.any() else 0.0
    outcome = "no_steady_solution" if frac_int >= INTERIOR_CLIP_FRAC else ("converged" if out["converged"] else "not_converged")
    fx = flux_to_fixed(gd, hs, hmask, De, z, z, cm, z)
    obs = dom["Z"][gd["rev_j"], gd["rev_i"]].astype(float)
    row: dict[str, Any] = {"S_c": float(S_c), "D": float(D), "U": float(U), "outcome": outcome, "converged": bool(out["converged"]), "n_iter": int(out["n_iter"]), "stop_reason": out["stop_reason"],
                           "newton_max_iter": int(newton_max_iter), "rel_residual": nw.get("rel_residual"), "frac_clipped_all": float(np.mean(clipped)) if clipped.size else 0.0,
                           "frac_clipped_interior": frac_int, "n_clipped": int(clipped.sum()), "n_clipped_interior": int((clipped & interior).sum()), "n_hillslope": int(hs.size),
                           "n_hillslope_interior": int(interior.sum()), "max_slope_ratio": float((slopes / S_c).max()), "flux_rel_error": float(fx["total"] / (U * fx["hillslope_area"]) - 1.0),
                           "n_channel": int(cm.sum()), "wall_s": wall, "line_search_steps": [h.get("step") for h in nw.get("iterations", [])[1:]],
                           "rel_residual_history": [h.get("rel_residual") for h in nw.get("iterations", [])]}
    for lab, mk in keep.items():
        d = z[mk] - obs[mk]
        ok = np.isfinite(d)
        row[f"mse_{lab}"] = float(d[ok] @ d[ok] / ok.sum())
    g_clip = np.zeros(dom["shape"], dtype=bool)
    g_int = np.zeros(dom["shape"], dtype=bool)
    g_clip[gd["rev_j"][hs[clipped]], gd["rev_i"][hs[clipped]]] = True
    g_int[gd["rev_j"][hs[interior]], gd["rev_i"][hs[interior]]] = True
    return row, Z, g_clip, g_int


def pilot_core_h() -> float:
    tot = 0.0
    for p in glob.glob(out_path("pilot", "*_rows.parquet")):
        try:
            tot += float(pd.read_parquet(p, columns=["wall_s"]).wall_s.sum())
        except Exception:  # noqa: BLE001  (another job is writing the file)
            pass
    return tot / 3600.0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--network", required=True, choices=list(NETWORKS))
    p.add_argument("--cap-check", action="store_true")
    p.add_argument("--newton-max-iter", type=int, default=NEWTON_CAP)
    a = p.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("pilot", "x")))
    from lemcvt.models.common import precompute_channel_network, solve_hillslope_diffusion
    dom = load_box()
    prm = run_parameters(dom, "A1")
    mask = network_mask(a.network, dom)
    f = domain_nonlinear_model(dom, prm["U"], prm["K0"])
    gd = f.grid_data
    n = gd["n"]
    keep = keep_masks(gd, dom)
    tag = a.network + ("_cap" if a.cap_check else "")
    ladder = list(CAP_CHECK_SC) if a.cap_check else list(SC_LADDER)
    cap = a.newton_max_iter
    worst = len(ladder) * cap * S_PER_NEWTON_ITER / 3600.0
    exp = (2 * cap * S_PER_NEWTON_ITER if a.cap_check else (15 + 7 * 6 + 2 * cap) * S_PER_NEWTON_ITER) / 3600.0
    print(f"ESTIMATE {tag} ({NETWORKS[a.network]}, {int(mask.sum()):,} cells): {len(ladder)} solves, Newton cap {cap}, ~{S_PER_NEWTON_ITER:.0f} s per Newton iteration on 1 CPU (Addendum 28). Expected "
          f"{exp:.1f} h wall = core-h ({'both solves to the cap' if a.cap_check else 'a first solve of ~15 iterations, seven warm-started solves of ~6, two that run to the cap'}); worst case, every solve to "
          f"the cap, {worst:.1f} h. Guard: {PILOT_GUARD_CORE_H:.0f} core-h over the whole pilot; resumable.", flush=True)

    def flat(Zg: np.ndarray) -> np.ndarray:
        return np.asarray(Zg, dtype=float)[gd["rev_j"], gd["rev_i"]]

    # the carried start of Addendum 28 (a28_selfcons.run_nsc.carried), from the Addendum 26 A1 surface
    zc_all, _ds, k_out, bc_inds, _bc_vals = precompute_channel_network(gd, M, prm["U"], prm["K0"])
    z_prev = flat(np.load(a26_surface("A1", NSC_SC)).astype(float))
    cm = mask[gd["rev_j"], gd["rev_i"]].copy()
    cm[k_out] = True
    fixed = cm.copy()
    fixed[bc_inds] = True
    hmask = ~fixed
    hs = np.nonzero(hmask)[0]
    h2r = np.full(n, -1, dtype=int)
    h2r[hs] = np.arange(hs.size)
    g = np.zeros(n)
    g[cm] = zc_all[cm] - z_prev[cm]
    h = solve_hillslope_diffusion(gd, hs, h2r, hmask, 1.0, g, cm, bc_inds, np.zeros(n), 0.0)
    z_start = z_prev.copy()
    z_start[hs] += h[hs]
    print(f"carried start ready: {int((np.abs(g) > 1e-3).sum()):,} channel cells moved, largest change at a channel cell {np.abs(g).max():.2f} m, largest carried change {np.abs(h[hs]).max():.2f} m "
          f"[{time.time() - t0:.0f} s]", flush=True)

    rows_path = out_path("pilot", f"{tag}_rows.parquet")
    clip_path = out_path("pilot", f"{tag}_clip.npz")
    rows: list[dict[str, Any]] = pd.read_parquet(rows_path).to_dict("records") if os.path.exists(rows_path) else []
    clips: dict[str, np.ndarray] = dict(np.load(clip_path)) if os.path.exists(clip_path) else {}
    z_from, from_label = z_start, "carried start"
    for i, S_c in enumerate(ladder):
        key = f"{S_c:.6g}"
        done = [r for r in rows if r["key"] == key]
        if done:
            row = done[0]
        else:
            used = pilot_core_h()
            if used > PILOT_GUARD_CORE_H:
                print(f"GUARD: {used:.1f} core-h used by the pilot; stopping before S_c {key}", flush=True)
                break
            r0, Z, g_clip, g_int = evaluate(f, dom, prm["D"], S_c, mask, keep, z_from, prm["U"], cap)
            Zg, holes = to_grid_filled(dom, Z)
            row = r0 | {"network": a.network, "tag": tag, "key": key, "order": i, "start": from_label, "surface_holes": holes, "time": stamp(), "job": os.environ.get("SLURM_JOB_ID")}
            rows.append(row)
            if row["converged"]:
                np.save(out_path("pilot", f"{tag}_sc{key}.npy"), Zg.astype(np.float32))
            clips[f"clip_{key}"] = np.packbits(g_clip)
            clips["interior"] = np.packbits(g_int)
            np.savez_compressed(clip_path, **clips)
            pd.DataFrame(rows).to_parquet(rows_path, index=False)
            print(f"{tag} S_c {key} (from {from_label}): Newton {'converged' if row['converged'] else 'NOT converged'} ({row['stop_reason']}) in {row['n_iter']} it, {row['wall_s']:.0f} s; interior clipped "
                  f"{row['frac_clipped_interior']:.4%}; mse_poly {row['mse_poly']:.2f}; mass {row['flux_rel_error']:+.1e}; pilot {pilot_core_h():.1f} core-h [{time.time() - t0:.0f} s]", flush=True)
        if row["converged"] and not a.cap_check:
            z_from, from_label = flat(np.load(out_path("pilot", f"{tag}_sc{key}.npy")).astype(float)), f"S_c {key}"
    ok = [r for r in rows if r["converged"] and r["frac_clipped_interior"] <= CLIP_RULE]
    low = min((r["S_c"] for r in ok), default=None)
    print(f"{tag}: {sum(r['converged'] for r in rows)} of {len(rows)} solves converged; lowest S_c converged with at most 1 % at the clip: {low}"
          + ("" if a.cap_check or a.network != "N1" else f" (N-1 needs <= {N1_MAX_SC})") + f" [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
