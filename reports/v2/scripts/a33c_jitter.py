#!/usr/bin/env python3
"""Follow-up to Addendum 33 and the hit-rate follow-up (7 Dec): how much do the head numbers move if the mapped heads are
misplaced by the registration of M&D's Fig. 3? Stored networks only (no model solve, no new network).

Rules, fixed here before any result was looked at:

  1. Two kinds of error, each at 10 m (primary) and 20 m (sensitivity), 200 draws each, one fixed random seed (SEED):
     - independent: each pick gets its own offset, isotropic Gaussian with an RMS radial distance of 10 (20) m, that is a
       standard deviation of 10 / sqrt(2) (20 / sqrt(2)) m in each of x and y;
     - common shift: all 67 picks get the same offset, a uniformly random direction and a distance of exactly 10 (20) m.
  2. After the move each pick is snapped to its head cell by the Addendum 28 rule: the largest lidar 1 m D8 area among the
     domain cells whose centre is within 5 m of the pick. A pick that moves outside its traced hollow or outside the study
     area is kept; both are counted. A pick with no domain cell within 5 m has no head cell: it stays among the 67 (it cannot
     be hit, and it has no partner in the misfit) and is counted.
  3. Per draw, against the moved heads: hit rate and accuracy at 25, 50 and 100 m and the all-heads misfit (root of H, median
     pair distance), by the rules of a33b_hitrate.py and a33_common.pair_misfit, for every surface of the hit-rate table. Each
     surface's heads are the stored ones (head_sets.npz: the heads inside the study area), unchanged.
  4. Per draw, the field threshold: the median area x slope2 at the moved picks as Addendum 27 measured 876.3 m2: the 12 m
     full-site lidar products (the stored crop of a27_scale.py), the pick's block, the largest-area block of the 3 x 3 around
     it, T = A max(S, 0)^2, the median over the picks with a finite T. Reported only. A pick that leaves the stored crop has
     no T and is counted.
  5. Orders: "every split-model row above every AD row" compares the accuracy at 50 m of the three split rows with the three
     AD rows at 1 m, strictly. "The order of the root of H unchanged" means real landscape < both nonlinear rows < linear split
     < every AD row at 1 m, strictly (the unmoved order).

The distances are Addendum 33's flow-path distances on the lidar's 1 m D8 (down from each of two heads to where their paths
first meet, both legs added), but only the two minima the rules need are computed, each in one pass over the flow tree:
  near_model(c) = min over mapped heads of the distance from cell c: G(c) = min(P(c), step + G(receiver(c))), where P(c) is
      the smallest along-path distance of a mapped head whose path passes through c;
  near_mapped(t) = min over cells c on mapped head t's path of d_t(c) + U(c), where U(c) is the shortest upstream distance
      from c to one of the surface's heads (computed once per surface).
Both are checked against the stored distance matrices for the unmoved heads before any draw.
Writes <A33 run>/jitter/{draws.npz, summary.json, tables.md, caption.json} and reports/v2/figures/a33c/fig1_jitter.png.
"""
from __future__ import annotations

import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.path import Path  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a21_common import pick_area_cell, receiver_flat  # noqa: E402
from a23_common import FULL_ORIGIN, dump, json_ready, load_json  # noqa: E402
from a24_common import load_box  # noqa: E402
from a28_common import LATERAL_M, a27_path, c_star, heads_v2, hollows  # noqa: E402
from a33_common import PLAIN, out_path  # noqa: E402
from a33b_hitrate import COL, MAIN, MARK, N_MAPPED, SENS, SHORT, XS  # noqa: E402

SEED = 3307
N_DRAWS = 200
SIZES_M = (10.0, 20.0)
KINDS = ("independent", "common")
SPLIT, AD_ROWS, NONLINEAR = ("SCF", "NL1", "NLS"), ("AD1", "ADR", "ADAS"), ("NL1", "NLS")
B = 12
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "a33c")
SQ2 = float(np.sqrt(2.0))


@numba.njit(cache=True)
def topo_order(recv: np.ndarray) -> np.ndarray:
    """Cells in upstream-first order (every cell before its receiver)."""
    n = recv.size
    indeg = np.zeros(n, dtype=np.int32)
    for c in range(n):
        if recv[c] >= 0:
            indeg[recv[c]] += 1
    order = np.empty(n, dtype=np.int64)
    k = 0
    for c in range(n):
        if indeg[c] == 0:
            order[k] = c
            k += 1
    i = 0
    while i < k:
        r = recv[order[i]]
        i += 1
        if r >= 0:
            indeg[r] -= 1
            if indeg[r] == 0:
                order[k] = r
                k += 1
    return order[:k]


@numba.njit(cache=True)
def upstream_to_heads(recv: np.ndarray, order: np.ndarray, nx: int, heads: np.ndarray) -> np.ndarray:
    U = np.full(recv.size, np.inf)
    for h in heads:
        U[h] = 0.0
    for c in order:
        r = recv[c]
        if r >= 0 and np.isfinite(U[c]):
            s = 1.0 if (c // nx == r // nx or c % nx == r % nx) else SQ2
            if U[c] + s < U[r]:
                U[r] = U[c] + s
    return U


@numba.njit(cache=True)
def nearest_mapped_field(recv: np.ndarray, order: np.ndarray, nx: int, targets: np.ndarray) -> np.ndarray:
    """G(c): the flow-path distance from every cell to its nearest mapped head (inf where no path is shared). targets < 0 are skipped."""
    G = np.full(recv.size, np.inf)
    for t in targets:
        if t < 0:
            continue
        c, d = t, 0.0
        while c >= 0:
            if d < G[c]:
                G[c] = d
            r = recv[c]
            if r >= 0:
                d += 1.0 if (c // nx == r // nx or c % nx == r % nx) else SQ2
            c = r
    for i in range(order.size - 1, -1, -1):          # downstream first
        c = order[i]
        r = recv[c]
        if r >= 0 and np.isfinite(G[r]):
            s = 1.0 if (c // nx == r // nx or c % nx == r % nx) else SQ2
            if G[r] + s < G[c]:
                G[c] = G[r] + s
    return G


@numba.njit(cache=True)
def nearest_model(recv: np.ndarray, nx: int, targets: np.ndarray, U: np.ndarray) -> np.ndarray:
    out = np.full(targets.size, np.inf)
    for j in range(targets.size):
        c, d = targets[j], 0.0
        while c >= 0:
            if d + U[c] < out[j]:
                out[j] = d + U[c]
            r = recv[c]
            if r >= 0:
                d += 1.0 if (c // nx == r // nx or c % nx == r % nx) else SQ2
            c = r
    return out


def metrics(near_model: np.ndarray, near_mapped: np.ndarray) -> list[float]:
    """[hit 25, 50, 100, accuracy 25, 50, 100, root of H, median pair distance]; rules of a33b_hitrate.rates and a33_common.pair_misfit."""
    d = near_model if near_model.size >= N_MAPPED else near_mapped
    d = d[np.isfinite(d)]
    return ([float(np.sum(near_mapped <= x)) / N_MAPPED for x in XS] + [float(np.mean(near_model <= x)) for x in XS]
            + [float(np.sqrt(np.mean(d ** 2))) if d.size else np.nan, float(np.median(d)) if d.size else np.nan])


NAMES = ["hit25", "hit50", "hit100", "acc25", "acc50", "acc100", "rms", "median"]


def main() -> None:
    t0 = time.time()
    dom = load_box()
    ny, nx = dom["shape"]
    x0, y1 = dom["x0"], dom["y1"]
    domain = dom["domain"]
    poly = dom["poly"] & domain
    A1 = np.where(domain, dom["A"], np.nan)
    recv = receiver_flat(dom["FD"]).astype(np.int64)
    recv[(recv >= 0) & ~domain.ravel()[np.clip(recv, 0, None)]] = -1
    recv[~domain.ravel()] = -1
    order = topo_order(recv)
    assert order.size == recv.size, "the flow routing has a loop"
    hv, hol = heads_v2(), hollows()                    # both stop on a checksum mismatch
    px, py = np.array([h["x"] for h in hv]), np.array([h["y"] for h in hv])
    rings = [Path(g["ring"]) for g in hol]
    from a28_bracket import disk_offsets
    yy, xx = disk_offsets(LATERAL_M)                   # Addendum 28's candidates: whole-cell offsets within 5 cells of the pick's cell, then centres within 5 m of the pick

    def snap(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The Addendum 28 head cell of each pick (flat index; -1 where no domain cell's centre is within 5 m)."""
        out = np.full(x.size, -1, dtype=np.int64)
        for i in range(x.size):
            r, c = int(np.floor(y1 - y[i])), int(np.floor(x[i] - x0))
            rr, cc = r + yy, c + xx
            ok = (rr >= 0) & (rr < ny) & (cc >= 0) & (cc < nx)
            rr, cc = rr[ok], cc[ok]
            ok = np.hypot(rr + 0.5 - (y1 - y[i]), cc + 0.5 - (x[i] - x0)) <= LATERAL_M
            rr, cc = rr[ok], cc[ok]
            a = A1[rr, cc]
            if a.size and np.isfinite(a).any():
                k = int(np.nanargmax(a))
                out[i] = rr[k] * nx + cc[k]
        return out

    # ---- the field threshold as Addendum 27 measured it
    Lb = np.load(a27_path("scale", f"lidar_b{B}.npz"))
    A12, S12, R0, C0 = Lb["A"].astype(float), Lb["S"].astype(float), int(Lb["R0"]), int(Lb["C0"])
    fx0, fy1 = FULL_ORIGIN

    def threshold_blocks(Rb: np.ndarray, Cb: np.ndarray) -> tuple[float, int]:
        T = np.full(Rb.size, np.nan)
        for i in range(Rb.size):
            r, c = int(Rb[i]) - R0, int(Cb[i]) - C0
            if 1 <= r < A12.shape[0] - 1 and 1 <= c < A12.shape[1] - 1:
                hr, hc, _a = pick_area_cell(A12, r, c)
                s = S12[hr, hc]
                T[i] = A12[hr, hc] * max(s, 0.0) ** 2 if np.isfinite(s) else np.nan
        ok = np.isfinite(T)
        return (float(np.median(T[ok])) if ok.any() else np.nan), int((~ok).sum())

    def threshold(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
        return threshold_blocks(np.floor(fy1 - y).astype(int) // B, np.floor(x - fx0).astype(int) // B)

    C = c_star()
    pk27 = pd.read_parquet(a27_path("scale", "picks.parquet"))
    pk27 = pk27[pk27.b == B]
    c27, _n = threshold_blocks(pk27.pick_R.to_numpy(), pk27.pick_C.to_numpy())
    assert abs(c27 - C) < 0.01, f"Addendum 27's threshold is not reproduced from its stored picks: {c27} against {C}"
    thr0, thr0_lost = threshold(px, py)
    print(f"Addendum 27's {C:.1f} m2 reproduced from its {len(pk27)} picks; the 67 current picks, unmoved: {thr0:.1f} m2 ({thr0_lost} without a value) [{time.time() - t0:.0f} s]", flush=True)

    # ---- the surfaces' heads, and the check against the stored distances
    zh = np.load(out_path("heads", "head_sets.npz"))
    codes = MAIN + SENS
    heads = {k: zh[k].astype(np.int64) for k in codes}
    U = {k: upstream_to_heads(recv, order, nx, heads[k]) for k in codes}
    t_base = snap(px, py)
    assert np.array_equal(t_base, zh["mapped"]), "the Addendum 28 head cells are not reproduced"
    G = nearest_mapped_field(recv, order, nx, t_base)
    base: dict[str, list[float]] = {}
    tb = load_json(out_path("hitrate", "table.json"))["rows"]
    for k in codes:
        Dm = np.load(out_path("heads", f"dist_{k}.npy"))
        nm, nt = G[heads[k]], nearest_model(recv, nx, t_base, U[k])
        a, b = Dm.min(axis=1).astype(float), Dm.min(axis=0).astype(float)
        assert np.array_equal(np.isfinite(nm), np.isfinite(a)) and np.array_equal(np.isfinite(nt), np.isfinite(b)), k
        assert np.allclose(nm[np.isfinite(nm)], a[np.isfinite(a)], atol=0.01, rtol=1e-5) and np.allclose(nt[np.isfinite(nt)], b[np.isfinite(b)], atol=0.01, rtol=1e-5), f"{k}: the stored distances are not reproduced"
        base[k] = metrics(nm, nt)
        q = tb[k]
        assert abs(base[k][1] - q["rates"]["50"]["hit_rate"]) < 1e-9 and abs(base[k][4] - q["rates"]["50"]["accuracy"]) < 1e-9 and abs(base[k][6] - q["rms_m"]) < 0.01, f"{k}: the hit-rate table is not reproduced"
        del Dm
    print(f"the stored distances and the hit-rate table are reproduced for the unmoved heads, {len(codes)} surfaces [{time.time() - t0:.0f} s]", flush=True)
    in_ring0 = np.array([rings[i].contains_point((px[i], py[i])) for i in range(N_MAPPED)])

    # ---- the draws
    rng = np.random.default_rng(SEED)
    res: dict[str, np.ndarray] = {}
    summ: dict[str, dict] = {}
    for kind in KINDS:
        for size in SIZES_M:
            key = f"{kind}_{size:.0f}"
            M = np.full((N_DRAWS, len(codes), len(NAMES)), np.nan)
            thr = np.full(N_DRAWS, np.nan)
            cnt = np.zeros((N_DRAWS, 5), dtype=int)       # outside own hollow, head cell outside the study area, no head cell, no threshold value, head cell changed
            for d in range(N_DRAWS):
                if kind == "independent":
                    ox, oy = rng.normal(0.0, size / SQ2, N_MAPPED), rng.normal(0.0, size / SQ2, N_MAPPED)
                else:
                    th = rng.uniform(0.0, 2.0 * np.pi)
                    ox, oy = np.full(N_MAPPED, size * np.cos(th)), np.full(N_MAPPED, size * np.sin(th))
                x, y = px + ox, py + oy
                t = snap(x, y)
                ok = t >= 0
                cnt[d] = (int(sum(not rings[i].contains_point((x[i], y[i])) for i in range(N_MAPPED))), int(np.sum(ok & ~poly.ravel()[np.clip(t, 0, None)])), int((~ok).sum()), 0, int(np.sum(t != t_base)))
                thr[d], cnt[d, 3] = threshold(x, y)
                Gd = nearest_mapped_field(recv, order, nx, t)
                for j, k in enumerate(codes):
                    nt = np.full(N_MAPPED, np.inf)
                    nt[ok] = nearest_model(recv, nx, t[ok], U[k])
                    M[d, j] = metrics(Gd[heads[k]], nt)
            res[key], res[key + "_thr"], res[key + "_cnt"] = M, thr, cnt
            ix = {k: j for j, k in enumerate(codes)}
            acc, rms = M[:, :, 4], M[:, :, 6]
            split_above = np.min(acc[:, [ix[k] for k in SPLIT]], axis=1) > np.max(acc[:, [ix[k] for k in AD_ROWS]], axis=1)
            nl = rms[:, [ix[k] for k in NONLINEAR]]
            order_ok = (rms[:, ix["OBS"]] < nl.min(axis=1)) & (nl.max(axis=1) < rms[:, ix["SCF"]]) & (rms[:, ix["SCF"]] < np.min(rms[:, [ix[k] for k in AD_ROWS]], axis=1))
            summ[key] = {"rows": {k: {n: {"median": float(np.median(M[:, ix[k], i])), "p5": float(np.percentile(M[:, ix[k], i], 5)), "p95": float(np.percentile(M[:, ix[k], i], 95))} for i, n in enumerate(NAMES)} for k in codes},
                         "share_split_above_AD_accuracy50": float(split_above.mean()), "share_rms_order_unchanged": float(order_ok.mean()),
                         "threshold": {"median": float(np.median(thr)), "p5": float(np.percentile(thr, 5)), "p95": float(np.percentile(thr, 95))},
                         "per_draw_mean": {"picks_outside_own_hollow": float(cnt[:, 0].mean()), "head_cells_outside_study_area": float(cnt[:, 1].mean()), "picks_without_head_cell": float(cnt[:, 2].mean()),
                                           "picks_without_threshold_value": float(cnt[:, 3].mean()), "head_cells_changed": float(cnt[:, 4].mean())},
                         "draws_with_a_pick_without_head_cell": int(np.sum(cnt[:, 2] > 0))}
            print(f"{key}: split above AD in accuracy at 50 m {split_above.mean():.3f}; root-of-H order unchanged {order_ok.mean():.3f}; threshold median {np.median(thr):.0f} "
                  f"({np.percentile(thr, 5):.0f} to {np.percentile(thr, 95):.0f}); per draw {summ[key]['per_draw_mean']} [{time.time() - t0:.0f} s]", flush=True)
    base_order = (base["OBS"][6] < min(base[k][6] for k in NONLINEAR)) and (max(base[k][6] for k in NONLINEAR) < base["SCF"][6]) and (base["SCF"][6] < min(base[k][6] for k in AD_ROWS))
    out = {"seed": SEED, "n_draws": N_DRAWS, "sizes_m": list(SIZES_M), "kinds": list(KINDS), "codes": codes, "names": NAMES, "unmoved": {k: dict(zip(NAMES, base[k], strict=True)) for k in codes},
           "unmoved_rms_order_holds": bool(base_order), "unmoved_split_above_AD": bool(min(base[k][4] for k in SPLIT) > max(base[k][4] for k in AD_ROWS)),
           "threshold_a27": C, "threshold_unmoved_67_picks": thr0, "unmoved_picks_outside_own_hollow": int((~in_ring0).sum()),
           "unmoved_head_cells_outside_study_area": int(np.sum(~poly.ravel()[t_base])), "draws": summ}
    dump(json_ready(out), out_path("jitter", "summary.json"))
    np.savez_compressed(out_path("jitter", "draws.npz"), **res)

    # ---- tables
    lab = {"independent_10": "independent, 10 m", "common_10": "common shift, 10 m", "independent_20": "independent, 20 m", "common_20": "common shift, 20 m"}
    keys = ["independent_10", "common_10", "independent_20", "common_20"]

    def cell(key: str, k: str, n: str, fmt: str) -> str:
        q = summ[key]["rows"][k][n]
        return f"{q['median']:{fmt}} ({q['p5']:{fmt}} to {q['p95']:{fmt}})"

    def table(names: list[tuple[str, str, str]], rows: list[str]) -> list[str]:
        L = ["| surface and rule | error | " + " | ".join(t for _n, t, _f in names) + " |", "|---|---|" + "---|" * len(names)]
        for k in rows:
            L.append(f"| {PLAIN[k]} | none (unmoved) | " + " | ".join(f"**{out['unmoved'][k][n]:{f}}**" for n, _t, f in names) + " |")
            L += [f"| | {lab[key]} | " + " | ".join(cell(key, k, n, f) for n, _t, f in names) + " |" for key in keys]
        return L
    main_cols = [("hit50", "hit rate at 50 m", ".2f"), ("acc50", "accuracy at 50 m", ".2f"), ("rms", "root of H (m)", ".0f")]
    app_cols = [("hit25", "hit rate at 25 m", ".2f"), ("acc25", "accuracy at 25 m", ".2f"), ("hit100", "hit rate at 100 m", ".2f"), ("acc100", "accuracy at 100 m", ".2f"), ("median", "median pair distance (m)", ".0f")]
    md = ["TABLE main", ""] + table(main_cols, MAIN) + ["", "TABLE main sensitivity rows", ""] + table(main_cols, SENS) + ["", "TABLE appendix", ""] + table(app_cols, MAIN + SENS)
    md += ["", "TABLE orders and threshold", "", "| error | draws in which every split-model row has a higher accuracy at 50 m than every AD row | draws in which the order of the root of H is unchanged | "
           "field threshold, median (5th to 95th) (m²) | picks outside their own hollow, mean per draw | head cells outside the study area, mean per draw | picks with no head cell, mean per draw | "
           "head cells that changed, mean per draw |", "|---|---|---|---|---|---|---|---|"]
    for key in keys:
        s = summ[key]
        m = s["per_draw_mean"]
        md.append(f"| {lab[key]} | {s['share_split_above_AD_accuracy50']:.3f} | {s['share_rms_order_unchanged']:.3f} | {s['threshold']['median']:.0f} ({s['threshold']['p5']:.0f} to {s['threshold']['p95']:.0f}) | "
                  f"{m['picks_outside_own_hollow']:.1f} | {m['head_cells_outside_study_area']:.2f} | {m['picks_without_head_cell']:.2f} | {m['head_cells_changed']:.1f} |")
    md += ["", f"unmoved: threshold Addendum 27 {C:.1f}; the 67 current picks {thr0:.1f}; picks outside their own hollow {out['unmoved_picks_outside_own_hollow']}; head cells outside the study area "
           f"{out['unmoved_head_cells_outside_study_area']}; root-of-H order holds {base_order}; split above AD {out['unmoved_split_above_AD']}"]
    open(out_path("jitter", "tables.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)

    # ---- the figure
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 7.2), sharex=True, sharey=True)
    for ax, key, ttl in zip(axes, ("independent_10", "common_10"), ("each mapped head moved on its own, 10 m", "all mapped heads shifted together, 10 m"), strict=True):
        for k in MAIN:
            q = summ[key]["rows"][k]
            ax.plot([q["hit50"]["p5"], q["hit50"]["p95"]], [q["acc50"]["median"]] * 2, color=COL[k], lw=2.6, zorder=3, solid_capstyle="butt")
            ax.plot([q["hit50"]["median"]] * 2, [q["acc50"]["p5"], q["acc50"]["p95"]], color=COL[k], lw=2.6, zorder=3, solid_capstyle="butt")
            ax.scatter(out["unmoved"][k]["hit50"], out["unmoved"][k]["acc50"], marker=MARK[k], s=230 if MARK[k] == "*" else 90, color=COL[k], edgecolors="k", linewidths=0.8, zorder=4, clip_on=False)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.grid(color="0.92", zorder=0)
        ax.set_title(ttl)
        ax.set_xlabel("hit rate: share of the 67 mapped heads with one of the surface's heads within 50 m\n(further right is better)")
    axes[0].set_ylabel("accuracy: share of the surface's heads within 50 m of a mapped head\n(higher is better)")
    fig.legend(handles=[Line2D([], [], marker=MARK[k], color=COL[k], markeredgecolor="k", ls="none", ms=13 if MARK[k] == "*" else 9, label=SHORT[k].replace("\n", " ")) for k in MAIN]
               + [Line2D([], [], color="0.3", lw=2.6, label="crossing bars: 5th to 95th percentile over the 200 draws, crossing at the medians")], loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Do the head results survive an error in where the mapped heads are?", y=0.98, fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    how = ("The plot of the hit-rate follow-up, with the mapped heads moved. Across, the hit rate: the share of the 67 mapped heads that have one of the surface's heads within 50 m along the lidar's flow paths. Up, "
           "the accuracy: the share of the surface's own heads that are within 50 m of a mapped head. The top-right corner is best. Each marker is a surface at the mapped heads as picked (blue circles the AD model "
           "under three rules, red squares and the diamond the split models, the grey star the real lidar through the split models' rule). The mapped heads were then moved 200 times and each head snapped again to "
           "the largest-area cell within 5 m; the surfaces' own heads stayed fixed. The coloured bars span the 5th to 95th percentile of the 200 results, the horizontal bar for the hit rate and the vertical bar for the "
           "accuracy, and they cross at the two medians. Left: every mapped head moved by its own random offset with an RMS distance of 10 m. Right: all mapped heads moved together by 10 m in one random direction. "
           "Where two surfaces' bars do not overlap, an error of this size does not change their order.")
    what = " ".join(f"{t}: " + "; ".join(f"{SHORT[k].replace(chr(10), ' ')}: hit rate {out['unmoved'][k]['hit50']:.2f} unmoved, {summ[key]['rows'][k]['hit50']['median']:.2f} ({summ[key]['rows'][k]['hit50']['p5']:.2f} to "
                                           f"{summ[key]['rows'][k]['hit50']['p95']:.2f}) moved, accuracy {out['unmoved'][k]['acc50']:.2f} unmoved, {summ[key]['rows'][k]['acc50']['median']:.2f} "
                                           f"({summ[key]['rows'][k]['acc50']['p5']:.2f} to {summ[key]['rows'][k]['acc50']['p95']:.2f}) moved" for k in MAIN) + "."
                    for key, t in (("independent_10", "Independent 10 m error"), ("common_10", "Common 10 m shift")))
    fig.text(0.01, -0.04, f"How to read: {how}\nWhat it shows: {what}", ha="left", va="top", fontsize=9, wrap=True, transform=fig.transFigure)
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "fig1_jitter.png"), dpi=160, bbox_inches="tight", facecolor="white")
    dump({"how": how, "what": what}, out_path("jitter", "caption.json"))
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
