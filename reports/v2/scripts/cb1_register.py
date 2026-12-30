#!/usr/bin/env python3
"""Coos Bay step 1, item 2: register the Berkeley map (figure2b.gif, never committed) to the 1 m lidar grid.

Map pixel (px, py) -> ground: e = (px - cx) k s, n = -(py - cy) k s, E = Xc + e cos t - n sin t, N = Yc + e sin t + n cos t,
with k = 800 m / 689.5 px from the scale bar, (cx, cy) the centroid of the drawn channels, and (Xc, Yc, t, s) to be found.

1. Start: the locator's placement. Refine (Xc, Yc, t, s) by the mean capped distance from the map's channel pixels to the
   lidar drainage lines above A_LINE m2 (Nelder-Mead on a bilinear-interpolated distance grid). This only pairs features.
2. Control points: the map's channel junctions (a blue pixel whose ring of radius RING_PX is crossed by three or more blue
   runs; candidates clustered) paired with lidar confluences (both donors above A_CONF m2), mutual nearest within PAIR_M.
   Channel heads are not used. A similarity transform is fitted to the pairs by least squares; its RMS residual is the
   reported registration error, with the residual of every point.
3. Contours: the map's 5 m contour pixels against the 5 m contours of the lidar surface smoothed to the map's 2 m grid, with
   a free vertical offset (the map's datum is not stated): the mean distance at the control-point transform, the same after
   a local refinement on the contours alone, and how far that refinement moves the map's four corners.
4. The mapped-area boundary (the thick black line) is filled and carried to the lidar lattice.
usage: cb1_register.py --rgb NPY --grid DIR --start Xc Yc --out DIR
"""
import argparse
import json
import os
import sys

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import (binary_dilation, binary_closing, binary_fill_holes, binary_opening, distance_transform_edt, gaussian_filter, label,
                           map_coordinates)
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lemcvt.hydro import d8_receiver_arrays  # noqa: E402

BAR_PX, BAR_M = 689.5, 800.0
K = BAR_M / BAR_PX
MAP_ROWS = 700                  # the legend lies below this row
A_LINE = 4000.0
A_CONF = 2000.0
RING_PX = 5
PAIR_M = 30.0
CAP_M = 40.0
CONTOUR_M = 5.0
RMS_LIMIT_M = 15.0
HALF = 900.0                    # half-width of the lidar window around the start (m)


def to_ground(p, px, py, cx, cy):
    Xc, Yc, t, s = p
    e, n = (px - cx) * K * s, -(py - cy) * K * s
    return Xc + e * np.cos(t) - n * np.sin(t), Yc + e * np.sin(t) + n * np.cos(t)


def to_map(p, E, N, cx, cy):
    Xc, Yc, t, s = p
    dE, dN = E - Xc, N - Yc
    e, n = dE * np.cos(t) + dN * np.sin(t), -dE * np.sin(t) + dN * np.cos(t)
    return cx + e / (K * s), cy - n / (K * s)


def sample(grid, E, N, x0, y1):
    """Bilinear sample of a 1 m grid (cell centres at +0.5) at ground points; outside -> the cap."""
    return map_coordinates(grid, [y1 - N - 0.5, E - x0 - 0.5], order=1, mode="constant", cval=float(np.nanmax(grid)))


def ring_runs(mask, r, c, rad):
    """Number of separate runs of True along the square ring of radius rad around (r, c)."""
    rr = np.r_[np.full(2 * rad, r - rad), np.arange(r - rad, r + rad), np.full(2 * rad, r + rad), np.arange(r + rad, r - rad, -1)]
    cc = np.r_[np.arange(c - rad, c + rad), np.full(2 * rad, c + rad), np.arange(c + rad, c - rad, -1), np.full(2 * rad, c - rad)]
    ok = (rr >= 0) & (rr < mask.shape[0]) & (cc >= 0) & (cc < mask.shape[1])
    v = np.where(ok, mask[np.clip(rr, 0, mask.shape[0] - 1), np.clip(cc, 0, mask.shape[1] - 1)], False)
    return int(np.sum(v & ~np.roll(v, 1)))


def map_junctions(blue):
    cand = np.zeros_like(blue)
    for r, c in zip(*np.nonzero(blue)):
        if ring_runs(blue, r, c, RING_PX) >= 3 and ring_runs(blue, r, c, RING_PX + 2) >= 3:
            cand[r, c] = True
    lab, n = label(binary_dilation(cand, iterations=2), structure=np.ones((3, 3)))
    pts = []
    for k in range(1, n + 1):
        rr, cc = np.nonzero((lab == k) & cand)
        pts.append((float(cc.mean()), float(rr.mean())))
    return np.array(pts)


def lidar_confluences(A, FD, a_conf):
    r_to, c_to, good = d8_receiver_arrays(FD)
    ny, nx = A.shape
    big = np.isfinite(A) & (A >= a_conf) & good
    n_big = np.zeros(A.shape, np.int32)
    np.add.at(n_big, (r_to[big], c_to[big]), 1)
    rr, cc = np.nonzero(n_big >= 2)
    return rr, cc


def similarity_fit(mx, my, E, N):
    """Least-squares similarity (rotation, scale, translation) from map metres (e, n) to ground."""
    a = np.c_[mx, my]
    b = np.c_[E, N]
    am, bm = a.mean(0), b.mean(0)
    a0, b0 = a - am, b - bm
    t = np.arctan2((a0[:, 0] * b0[:, 1] - a0[:, 1] * b0[:, 0]).sum(), (a0 * b0).sum())
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    s = ((a0 @ R.T) * b0).sum() / (a0**2).sum()
    tr = bm - s * (R @ am)
    return float(tr[0]), float(tr[1]), float(t), float(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--start", nargs=2, type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rgb = np.load(a.rgb)[:MAP_ROWS].astype(int)
    blue = (rgb[..., 2] == 255) & (rgb[..., 0] == 0) & (rgb[..., 1] == 0)
    black = rgb.sum(2) == 0
    py, px = np.nonzero(blue)
    cx, cy = float(px.mean()), float(py.mean())
    # the mapped-area boundary: the thick line
    # (the drawn channels overprint the line where they cross it, so blue pixels count as line for this step only)
    ink = black | blue
    thick = binary_dilation(binary_opening(ink, np.ones((2, 2), bool)), iterations=1) & ink
    lab, n = label(thick, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())
    line = np.isin(lab, np.nonzero(sizes >= 300)[0][1:]) if sizes[0] >= 300 else np.isin(lab, np.nonzero(sizes >= 300)[0])
    pad = 12
    ring = binary_closing(np.pad(line, pad), np.ones((3, 3), bool), iterations=4)
    area = binary_fill_holes(ring)[pad:-pad, pad:-pad]
    closed = bool(area.sum() > 20 * line.sum())
    contour_px = black & ~binary_dilation(line, iterations=2)
    rec = {"k_m_per_px": K, "centroid_px": [cx, cy], "n_channel_px": int(blue.sum()), "boundary": {"n_line_px": int(line.sum()), "n_filled_px": int(area.sum()), "closed": closed,
                                                                                                  "area_m2_at_scale_1": float(area.sum() * K * K)}}
    print("boundary", rec["boundary"], flush=True)
    assert closed, "the mapped-area boundary did not close"
    # lidar window
    X0, Y0 = a.start
    def read(name):
        with rasterio.open(os.path.join(a.grid, name)) as ds:
            w = from_bounds(X0 - HALF, Y0 - HALF, X0 + HALF, Y0 + HALF, ds.transform).round_offsets().round_lengths()
            return ds.read(1, window=w), ds.window_transform(w), ds.nodata
    Zm, tr, nod = read("CB_1m_tin_mean.tif")
    Zf, _, _ = read("CB_1m_tin_filled.tif")
    FD, _, _ = read("CB_1m_tin_fd.tif")
    Ac, _, _ = read("CB_1m_tin_area_cells.tif")
    x0, y1 = tr.c, tr.f
    valid = Zm != nod
    A = np.where(valid, Ac.astype(float), np.nan)
    rec["lidar_window"] = {"x0": x0, "y1": y1, "shape": list(Zm.shape), "share_valid": float(valid.mean())}
    # 1. channel-line refinement
    dist = np.minimum(distance_transform_edt(~(A >= A_LINE)), CAP_M)
    pxf, pyf = px.astype(float), py.astype(float)
    def cost_lines(q):
        E, N = to_ground((X0 + q[0], Y0 + q[1], q[2], q[3]), pxf, pyf, cx, cy)
        return float(sample(dist, E, N, x0, y1).mean())
    best = None
    for t0 in np.radians([-3, -1.5, 0, 1.5, 3]):
        for s0 in (0.97, 0.985, 1.0, 1.015, 1.03):
            r = minimize(cost_lines, [0, 0, t0, s0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 4000,
                                                                                    "initial_simplex": np.array([[0, 0, t0, s0], [6, 0, t0, s0], [0, 6, t0, s0], [0, 0, t0 + 0.01, s0], [0, 0, t0, s0 + 0.01]])})
            if best is None or r.fun < best.fun:
                best = r
    p1 = (X0 + best.x[0], Y0 + best.x[1], float(best.x[2]), float(best.x[3]))
    rec["step1_channel_lines"] = {"A_line_m2": A_LINE, "cap_m": CAP_M, "start": [X0, Y0, 0.0, 1.0], "start_mean_distance_m": cost_lines([0, 0, 0, 1]),
                                  "Xc": p1[0], "Yc": p1[1], "rotation_deg": float(np.degrees(p1[2])), "scale": p1[3], "mean_distance_m": float(best.fun)}
    print("step 1", rec["step1_channel_lines"], flush=True)
    # 2. control points
    J = map_junctions(blue)
    jE, jN = to_ground(p1, J[:, 0], J[:, 1], cx, cy)
    cr, cc = lidar_confluences(A, FD, A_CONF)
    cE, cN = x0 + cc + 0.5, y1 - cr - 0.5
    d = np.hypot(jE[:, None] - cE[None, :], jN[:, None] - cN[None, :])
    jbest, cbest = d.argmin(1), d.argmin(0)
    pairs = [(j, int(jbest[j])) for j in range(J.shape[0]) if cbest[jbest[j]] == j and d[j, jbest[j]] <= PAIR_M]
    ji = np.array([p[0] for p in pairs])
    ci = np.array([p[1] for p in pairs])
    me, mn = (J[ji, 0] - cx) * K, -(J[ji, 1] - cy) * K
    tx, ty, t2, s2 = similarity_fit(me, mn, cE[ci], cN[ci])
    p2 = (tx, ty, t2, s2)
    fE, fN = to_ground(p2, J[ji, 0], J[ji, 1], cx, cy)
    res = np.hypot(fE - cE[ci], fN - cN[ci])
    res1 = d[ji, ci]
    rms = float(np.sqrt((res**2).mean()))
    # leave-one-out: each point predicted by the fit to the others
    loo = []
    for k in range(ji.size):
        m = np.arange(ji.size) != k
        q = similarity_fit(me[m], mn[m], cE[ci][m], cN[ci][m])
        e_, n_ = to_ground(q, J[ji[k], 0], J[ji[k], 1], cx, cy)
        loo.append(float(np.hypot(e_ - cE[ci[k]], n_ - cN[ci[k]])))
    rec["step2_control_points"] = {
        "A_conf_m2": A_CONF, "pair_limit_m": PAIR_M, "n_map_junctions": int(J.shape[0]), "n_lidar_confluences_in_window": int(cr.size), "n_paired": int(ji.size),
        "Xc": tx, "Yc": ty, "rotation_deg": float(np.degrees(t2)), "scale": s2, "rms_m": rms, "max_residual_m": float(res.max()),
        "rms_leave_one_out_m": float(np.sqrt(np.mean(np.square(loo)))), "rms_under_step1_transform_m": float(np.sqrt((res1**2).mean())),
        "rms_limit_m": RMS_LIMIT_M, "pass": bool(rms <= RMS_LIMIT_M),
        "unpaired_map_junctions_px": [[float(J[j, 0]), float(J[j, 1])] for j in range(J.shape[0]) if j not in set(ji.tolist())],
        "points": [{"id": k + 1, "map_px": [float(J[ji[k], 0]), float(J[ji[k], 1])], "lidar_E": float(cE[ci[k]]), "lidar_N": float(cN[ci[k]]),
                    "lidar_area_m2": float(A[cr[ci[k]], cc[ci[k]]]), "residual_m": float(res[k]), "leave_one_out_m": loo[k]} for k in range(ji.size)]}
    print("step 2", {k: v for k, v in rec["step2_control_points"].items() if k not in ("points", "unpaired_map_junctions_px")}, flush=True)
    # 3. contours
    Zs = gaussian_filter(np.where(valid, Zm, np.nan).astype(float), 2.0)
    qy, qx = np.nonzero(contour_px)
    inside = area[qy, qx]
    qx, qy = qx[inside].astype(float), qy[inside].astype(float)
    def contour_dist(dz):
        lev = np.floor((Zs + dz) / CONTOUR_M)
        c = np.zeros(Zs.shape, bool)
        c[:, :-1] |= lev[:, :-1] != lev[:, 1:]
        c[:-1, :] |= lev[:-1, :] != lev[1:, :]
        return np.minimum(distance_transform_edt(~c), 15.0)
    out3 = {"n_map_contour_px": int(qx.size), "dz_scan": []}
    bestc = None
    for dz in np.arange(0, CONTOUR_M, 0.5):
        dg = contour_dist(dz)
        E, N = to_ground(p2, qx, qy, cx, cy)
        v = float(sample(dg, E, N, x0, y1).mean())
        out3["dz_scan"].append([float(dz), v])
        if bestc is None or v < bestc[1]:
            bestc = (float(dz), v, dg)
    dz, v0, dg = bestc
    # the lidar's own spacing: mean distance of every window cell to a contour (what an unrelated placement would give)
    m_in = to_map(p2, x0 + np.arange(Zs.shape[1])[None, :] + 0.5, y1 - np.arange(Zs.shape[0])[:, None] - 0.5, cx, cy)
    in_map = map_coordinates(area.astype(float), [m_in[1], m_in[0]], order=0, mode="constant", cval=0) > 0.5
    out3.update({"best_dz_m": dz, "mean_distance_m_at_control_point_transform": v0, "mean_distance_of_all_cells_in_mapped_area_m": float(dg[in_map].mean())})
    def cost_c(q):
        E, N = to_ground((p2[0] + q[0], p2[1] + q[1], p2[2] + q[2], p2[3] * (1 + q[3])), qx, qy, cx, cy)
        return float(sample(dg, E, N, x0, y1).mean())
    r = minimize(cost_c, [0, 0, 0, 0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 4000,
                                                                      "initial_simplex": np.array([[0, 0, 0, 0], [3, 0, 0, 0], [0, 3, 0, 0], [0, 0, 0.005, 0], [0, 0, 0, 0.005]])})
    p3 = (p2[0] + r.x[0], p2[1] + r.x[1], p2[2] + r.x[2], p2[3] * (1 + r.x[3]))
    H, W = area.shape
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    c2 = np.c_[to_ground(p2, corners[:, 0], corners[:, 1], cx, cy)]
    c3 = np.c_[to_ground(p3, corners[:, 0], corners[:, 1], cx, cy)]
    c1 = np.c_[to_ground(p1, corners[:, 0], corners[:, 1], cx, cy)]
    out3.update({"refined_on_contours": {"Xc": p3[0], "Yc": p3[1], "rotation_deg": float(np.degrees(p3[2])), "scale": p3[3], "mean_distance_m": float(r.fun)},
                 "corner_shift_contours_vs_control_points_m": [float(v) for v in np.hypot(*(c3 - c2).T)],
                 "corner_shift_channel_lines_vs_control_points_m": [float(v) for v in np.hypot(*(c1 - c2).T)]})
    rec["step3_contours"] = out3
    print("step 3", {k: v for k, v in out3.items() if k != "dz_scan"}, flush=True)
    rec["transform"] = {"Xc": p2[0], "Yc": p2[1], "rotation_deg": float(np.degrees(p2[2])), "scale": p2[3], "source": "step 2 (control points)",
                        "mapped_area_m2": float(in_map.sum()), "corners_ground": c2.tolist()}
    np.savez_compressed(os.path.join(a.out, "register.npz"), in_map=np.packbits(in_map), shape=np.array(in_map.shape), x0=x0, y1=y1,
                        junction_px=J, pair_j=ji, conf_E=cE[ci], conf_N=cN[ci], p1=np.array(p1), p2=np.array(p2), p3=np.array(p3), cxcy=np.array([cx, cy]), best_dz=dz)
    json.dump(rec, open(os.path.join(a.out, "register.json"), "w"), indent=1)
    if rms > RMS_LIMIT_M:
        print(f"STOP: control-point RMS {rms:.1f} m is over {RMS_LIMIT_M} m")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
