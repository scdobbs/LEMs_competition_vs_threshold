#!/usr/bin/env python3
"""Addendum 43, Part B item 1: the 8, 4 and 2 m grids of the Allegheny Plateau and Gabilan Mesa, and the slope-limit prediction
(measure 5) for every site and grid, printed before any surface is solved or read.

For one site and spacing b (the Addendum 26 way, directive 3.1: area and routing from the lidar on each grid, held cells carried
over):
  - Window: the 1 m domain's box plus 400 m, snapped outward to multiples of 8 m on the full-site lattice (so every spacing shares
    the full-site origin) and cut at the grid's edge. The full-site filled 1 m lidar in the window is block-meaned to b m
    (NaN-aware), pit-filled (Addendum 14 priority flood) and D8-routed (lemcvt conventions, data-edge cells as outlets), areas in m2.
  - Held cells, by the 1 m rules carried over to this grid's own routing (as Addendum 26 rebuilt Tennessee Valley's outlets on each
    grid): the outlets are the study-area cells with A >= 1e4 m2 whose D8 receiver is outside the tile; the domain is every cell
    draining to them; an outlet whose receiver is a domain cell is nested and not held. At Gabilan Mesa (paste a38-4): the trunk
    is the path up the largest-area donors from the largest outlet, cells with A >= 1e4 m2 inside the tile; its cells are held;
    the basin above its first cell outside the tile is left out. Held cells keep the block-mean filled lidar elevation.
    (Holding the b m cells that contain a held 1 m cell was tried first and dropped: those cells are often not on this grid's
    channels. At 4 m the cell containing the Allegheny Plateau's main outlet drains 16 m2.) How the 1 m held cells sit against
    this grid's held cells is recorded.
  - The Addendum 26 rule: cells of a 4-connected part of the domain that has no held cell are held.
  - Check, recorded: no free cell's D8 area differs from the count of free domain cells upstream of it.
  - Study area: cells whose centre is inside the tile square, in the domain.
Outputs <run>/grids/<site>/dx<b>/{grid.npz, grid.json}, <run>/grids/prediction.json and reports/v2/figures/a43/held_cells_<site>.png
(the held cells on the 4 m grid, to be checked by eye).
usage: a43_grids.py [--predict-only]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a43_common import (  # noqa: E402
    FIG_DIR,
    SITE_NAME,
    SPACINGS,
    Ledger,
    accumulate,
    dom_1m,
    dump,
    grid_dir,
    json_ready,
    load_grid,
    out_path,
    site_values,
    slope_limit_prediction,
    slurm_record,
)

MARGIN_M = 400
OUTLET_A_MIN_M2 = 1.0e4
SNAP = 8
CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def build(site: str, t0: float) -> dict[int, dict[str, Any]]:
    from a14_bigroute import priority_flood
    from a21_common import block_mean, max_area_donor
    from a23_common import label_upstream, read_window, receiver_rc
    from a38_common import full_meta, full_paths
    from scipy.ndimage import binary_dilation
    from scipy.ndimage import label as nd_label

    from lemcvt.hydro.d8 import d8_area, d8_flow_direction
    dom = dom_1m(site)
    meta = full_meta(site)
    nyf, nxf = meta["shape"]
    fr, fc = dom["rec"]["box"]["full_rows"], dom["rec"]["box"]["full_cols"]
    r0, r1 = max((fr[0] - MARGIN_M) // SNAP * SNAP, 0), min(-((-(fr[1] + MARGIN_M)) // SNAP) * SNAP, nyf // SNAP * SNAP)
    c0, c1 = max((fc[0] - MARGIN_M) // SNAP * SNAP, 0), min(-((-(fc[1] + MARGIN_M)) // SNAP) * SNAP, nxf // SNAP * SNAP)
    paths = full_paths(site)
    Z1 = read_window(paths["filled"], r0, r1, c0, c1).astype(np.float64)
    if meta["nodata"] is not None:
        Z1[Z1 == meta["nodata"]] = np.nan
    ny1, nx1 = Z1.shape
    orow, ocol = fr[0] - r0, fc[0] - c0                              # the 1 m box inside the window
    sh = dom["shape"]
    dom1 = np.zeros(Z1.shape, dtype=bool)
    dom1[orow:orow + sh[0], ocol:ocol + sh[1]] = dom["domain"]
    held1 = np.zeros(Z1.shape, dtype=bool)
    held1[orow:orow + sh[0], ocol:ocol + sh[1]] = dom["outlets"]
    tb = dom["rec"]["tile_box"]
    tile_r, tile_c = (orow + tb["r0"], orow + tb["r1"]), (ocol + tb["c0"], ocol + tb["c1"])
    assert np.allclose(Z1[orow:orow + sh[0], ocol:ocol + sh[1]][dom["domain"]], dom["Z"][dom["domain"]], atol=1e-3), "the window is not on the 1 m domain's lattice"
    print(f"{site}: window rows {r0}-{r1} cols {c0}-{c1} ({ny1} x {nx1}); 1 m domain {int(dom1.sum()):,} cells, {int(held1.sum())} held [{time.time() - t0:.0f} s]", flush=True)
    hold_trunk = dom["rec"].get("held_trunk") is not None
    out: dict[int, dict[str, Any]] = {}
    for b in [d for d in SPACINGS[site] if d > 1]:
        Zb = block_mean(Z1, b)
        valid = np.isfinite(Zb)
        nyb, nxb = Zb.shape
        Zf = priority_flood(np.where(valid, Zb, np.nan), valid, float(b))
        FD = d8_flow_direction(Zf, border="outlets")
        A = d8_area(FD, Zf, float(b))
        A[~valid] = np.nan
        rr = (np.arange(nyb) + 0.5) * b
        cc = (np.arange(nxb) + 0.5) * b
        poly = ((rr >= tile_r[0]) & (rr < tile_r[1]))[:, None] & ((cc >= tile_c[0]) & (cc < tile_c[1]))[None, :]
        nr, nc, good = receiver_rc(FD)
        nr_c, nc_c = np.clip(nr, 0, nyb - 1), np.clip(nc, 0, nxb - 1)
        exits = poly & valid & (A >= OUTLET_A_MIN_M2) & ~(good & poly[nr_c, nc_c])
        lab = label_upstream(FD, np.flatnonzero(exits.ravel()))
        domain = lab >= 0
        nested = exits & good & domain[nr_c, nc_c]
        fixed = exits & ~nested
        trunk_rec = None
        n_left_out = 0
        if hold_trunk:                                               # a38_common.build_domain's held-trunk lines on this grid
            best = max_area_donor(A, FD)
            af = A.ravel()
            fx = np.flatnonzero(fixed.ravel())
            k = int(fx[np.argmax(af[fx])])
            trunk, top_out = [], -1
            while k >= 0 and af[k] >= OUTLET_A_MIN_M2:
                if not poly.ravel()[k]:
                    top_out = k
                    break
                trunk.append(k)
                k = int(best[k])
            trunk_a = np.array(trunk, dtype=np.int64)
            other = np.flatnonzero((exits & ~nested).ravel())
            other = other[~np.isin(other, trunk_a)]
            seeds = np.concatenate([trunk_a, other] + ([np.array([top_out])] if top_out >= 0 else []))
            labels = np.concatenate([np.zeros(trunk_a.size, dtype=np.int64), np.ones(other.size, dtype=np.int64)] + ([np.array([9])] if top_out >= 0 else []))
            lab = label_upstream(FD, seeds, labels)
            domain = (lab == 0) | (lab == 1)
            n_left_out = int((lab == 9).sum())
            fixed = np.zeros_like(fixed)
            fixed.ravel()[trunk_a] = True
            nested_other = np.array([bool(good.ravel()[o] and domain[nr_c.ravel()[o], nc_c.ravel()[o]]) for o in other.tolist()], dtype=bool)
            fixed.ravel()[other[~nested_other]] = True
            nested = np.zeros_like(fixed)
            nested.ravel()[other[nested_other]] = True
            trunk_rec = {"n_held_trunk_cells": int(trunk_a.size), "trunk_area_at_outlet_m2_in_window": float(af[trunk_a[0]]), "trunk_leaves_tile_upstream": bool(top_out >= 0),
                         "n_other_outlets_held": int((~nested_other).sum()), "n_other_outlets_nested": int(nested_other.sum()), "n_cells_left_out_above_the_tile_in_window": n_left_out}
        assert not (domain[0, :].any() or domain[-1, :].any() or domain[:, 0].any() or domain[:, -1].any()), "the domain reaches the window edge"
        leak = domain & good & ~domain[nr_c, nc_c] & ~fixed
        assert not leak.any(), int(leak.sum())
        n_rule = int(fixed.sum())
        # the Addendum 26 rule: a 4-connected part of the domain with no held cell is held
        lab4, _n4 = nd_label(domain, structure=CROSS)
        with_held = np.unique(lab4[fixed & domain])
        unanchored = domain & ~np.isin(lab4, with_held[with_held > 0])
        fixed |= unanchored
        FDm = np.where(domain, FD, 0).astype(np.uint8)
        FDm[fixed] = 0
        # check: the D8 area of every free cell is the count of free domain cells upstream of it (no free cell lies below a held one)
        n_up = accumulate({"FD": FDm, "valid": domain, "A": np.where(domain, A, np.nan), "fixed": fixed}, (domain & ~fixed).astype(float)) * b * b
        below = domain & ~fixed & (np.abs(n_up - A) > 0.5 * b * b)
        # how the 1 m held cells sit against this grid's held cells
        carried = held1.reshape(nyb, b, nxb, b).any(axis=(1, 3)) & valid
        near = binary_dilation(fixed, structure=np.ones((3, 3), dtype=bool))
        hr, hc = np.nonzero(held1)
        in_held, by_held = fixed[hr // b, hc // b], near[hr // b, hc // b]
        rows, cols = np.nonzero(domain)
        br0, br1, bc0, bc1 = int(rows.min()) - 1, int(rows.max()) + 2, int(cols.min()) - 1, int(cols.max()) + 2
        box = (slice(br0, br1), slice(bc0, bc1))
        frac1 = dom1.reshape(nyb, b, nxb, b).mean(axis=(1, 3))
        inter, union = int((domain & (frac1 >= 0.5)).sum()), int((domain | (frac1 >= 0.5)).sum())
        Z = np.where(domain, Zf, np.nan)[box]
        Ab = np.where(domain, A, np.nan)[box]
        x0, y1 = meta["x0"] + c0 + bc0 * b, meta["y1"] - r0 - br0 * b
        rec = {"site": site, "dx": b, "window": {"full_rows": [r0, r1], "full_cols": [c0, c1], "margin_m": MARGIN_M},
               "box": {"full_rows_b": [r0 // b + br0, r0 // b + br1], "full_cols_b": [c0 // b + bc0, c0 // b + bc1], "x0": x0, "y1": y1, "shape": list(Z.shape)},
               "held": {"n_by_the_rule": n_rule, "n_added_unanchored": int(unanchored.sum()), "n_held": int((fixed & domain).sum()), "n_nested_not_held": int(nested.sum()), "trunk": trunk_rec,
                        "n_held_1m": int(held1.sum()), "share_of_1m_held_cells_inside_a_held_cell": float(in_held.mean()), "share_of_1m_held_cells_inside_or_next_to_a_held_cell": float(by_held.mean()),
                        "n_cells_holding_a_1m_held_cell": int(carried.sum()), "n_free_cells_whose_area_is_not_their_upstream_count": int(below.sum()),
                        "held_areas_m2": sorted([float(x) for x in A[fixed & domain]], reverse=True)[:8]},
               "domain": {"n_cells": int(domain.sum()), "area_km2": float(domain.sum() * b * b / 1e6), "area_km2_1m": float(dom1.sum() / 1e6), "n_free": int((domain & ~fixed).sum()),
                          "n_study_area": int((domain & poly).sum()), "study_area_km2": float((domain & poly).sum() * b * b / 1e6), "study_area_km2_1m": float((dom["domain"] & dom["poly"]).sum() / 1e6),
                          "share_inside_1m_domain": float(inter / domain.sum()), "share_of_1m_domain_covered": float((frac1 * domain).sum() / (dom1.sum() / (b * b))), "jaccard": float(inter / union),
                          "n_channel_cells_free": int((domain & ~fixed & (A >= 1e4)).sum()), "largest_free_area_m2": float(np.nanmax(np.where(domain & ~fixed, A, np.nan)))}}
        os.makedirs(grid_dir(site, b), exist_ok=True)
        np.savez_compressed(os.path.join(grid_dir(site, b), "grid.npz"), Z=Z, A=Ab, FD=FDm[box], domain_bits=np.packbits(domain[box]), poly_bits=np.packbits(poly[box]), fixed_bits=np.packbits((fixed & domain)[box]),
                            Z_all=Zf[box].astype(np.float32))
        dump(json_ready(rec), os.path.join(grid_dir(site, b), "grid.json"))
        out[b] = rec
        print(f"{site} {b} m: domain {rec['domain']['n_cells']:,} cells ({rec['domain']['area_km2']:.3f} km2; 1 m {rec['domain']['area_km2_1m']:.3f}), overlap with the 1 m domain {rec['domain']['jaccard']:.3f}; study area "
              f"{rec['domain']['study_area_km2']:.3f} km2 (1 m {rec['domain']['study_area_km2_1m']:.3f}); held {rec['held']['n_held']} = {n_rule} by the rule + {int(unanchored.sum())} unanchored ({int(nested.sum())} nested, not held); trunk {trunk_rec}; "
              f"1 m held cells inside a held cell {in_held.mean():.2f}, inside or next to one {by_held.mean():.2f}; free cells below a held cell {int(below.sum())}; held areas {rec['held']['held_areas_m2'][:6]}; largest free area "
              f"{rec['domain']['largest_free_area_m2']:.4g} m2 [{time.time() - t0:.0f} s]", flush=True)
    return out


def held_map(site: str) -> str:
    """The held cells on the 4 m grid: shaded relief, the domain's edge, the tile, the held cells."""
    import matplotlib
    matplotlib.use("Agg")
    import a35_pubstyle as ps
    import matplotlib.pyplot as plt
    from a17_common import hillshade
    ps.apply()
    G = load_grid(site, 4)
    z = np.load(os.path.join(grid_dir(site, 4), "grid.npz"))
    Zall = z["Z_all"].astype(float)
    ny, nx = Zall.shape
    ext = (G["x0"], G["x0"] + 4 * nx, G["y1"] - 4 * ny, G["y1"])
    fig, ax = plt.subplots(figsize=(ps.W2, ps.W2 * ny / nx * 0.94 + 0.35))
    ax.imshow(hillshade(Zall, 4.0), cmap="gray", vmin=0.1, vmax=1.0, extent=ext, interpolation="nearest")
    ax.imshow(np.where(G["valid"], np.nan, 1.0), cmap="gray", vmin=0, vmax=1, alpha=0.55, extent=ext, interpolation="nearest")
    xs, ys = G["x0"] + 4 * (np.arange(nx) + 0.5), G["y1"] - 4 * (np.arange(ny) + 0.5)
    ax.contour(xs, ys, G["valid"].astype(float), levels=[0.5], colors=["#0072B2"], linewidths=0.6)
    dom = dom_1m(site)
    tb = dom["rec"]["tile_box"]
    tx0, tx1 = dom["x0"] + tb["c0"], dom["x0"] + tb["c1"]
    ty1, ty0 = dom["y1"] - tb["r0"], dom["y1"] - tb["r1"]
    ax.plot([tx0, tx1, tx1, tx0, tx0], [ty0, ty0, ty1, ty1, ty0], color="k", lw=0.6, ls=(0, (4, 2.5)))
    hr, hc = np.nonzero(G["fixed"])
    ax.plot(xs[hc], ys[hr], ls="none", marker="s", ms=1.6, mfc="#F0E442", mec="k", mew=0.15)
    h1r, h1c = np.nonzero(dom["outlets"])
    ax.plot(dom["x0"] + h1c + 0.5, dom["y1"] - h1r - 0.5, ls="none", marker=".", ms=0.5, color="#D55E00")
    ax.set_aspect("equal")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.ticklabel_format(style="plain", useOffset=False)
    ax.set_title(f"{SITE_NAME[site]}: which cells are held on the 4 m grid?", fontsize=ps.PT_PANEL, loc="left")
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    p = os.path.join(FIG_DIR, f"held_cells_{site}.png")
    fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict-only", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    slurm_record(os.path.dirname(out_path("grids", "x")))
    led = Ledger("grids")
    print("ESTIMATE a43_grids: two windows of about 2,500 x 2,700 cells read, block means, fill and D8 at 8, 4 and 2 m, two maps: about 3 min on 2 CPUs = 0.1 core-h.", flush=True)
    if not a.predict_only:
        for site in ("AP", "GM"):
            build(site, t0)
            print("map:", held_map(site), flush=True)
    # measure 5, before any surface: every site and grid
    pred: dict[str, Any] = {"written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "note": "computed from the grids alone (area, held cells, S_c, k_s, m); no model surface read", "sites": {}}
    for site in ("TTV", "AP", "GM"):
        v = site_values(site)
        pred["sites"][site] = {"values": v, "grids": {}}
        for d in SPACINGS[site]:
            p = slope_limit_prediction(load_grid(site, d), v)
            pred["sites"][site]["grids"][str(d)] = p
            print(f"SLOPE-LIMIT PREDICTION {site} {d} m: median S_c / (k_s A^-m) over {p['study']['n_cells']:,} channel cells of the study area = {p['study']['median']:.3f} "
                  f"(middle half {p['study']['q25']:.3f} to {p['study']['q75']:.3f}; geometric mean {p['study']['geometric_mean']:.3f}; whole domain {p['domain']['median']:.3f}); S_c {v['S_c']:.4f}, k_s {v['ks']:.4f}, m {v['m']}", flush=True)
    dump(json_ready(pred), out_path("grids", "prediction.json"))
    led.tick()
    print(f"done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
