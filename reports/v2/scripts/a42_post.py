#!/usr/bin/env python3
"""Addendum 42: the three figures, from a42_measure.py's record (<run>/measure/measure.json, arrays.npz).

  fig1_where_does_each_surface_turn.png   distance from the divide, one row per surface: median (heavy line) and middle half (box) of
                                          the valley start V; the mapped heads' middle half and l_c (23 to 39 m) as bands
  fig2_does_creep_balance_incision.png    medians and middle halves of I/U and (U + C)/U along the paths on the real landscape, against
                                          distance from the mapped head (12 m bins)
  fig3_what_do_the_paths_look_like.png    one 400 m window of the lidar hillshade (the window, on a 50 m lattice of corners, with the most
                                          hollows that have both the mapped head and the real landscape's V inside): paths, V on the real landscape, V on the mixed model (4 m), heads
PDF and grayscale previews go to <run>/pub/.
usage: a42_post.py
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from a42_common import D_OTHER, FIG_DIR, LC_BAND, MAIN, dump, json_ready, load_json, out_path

WIN_M = 400


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import a35_pubstyle as ps
    import matplotlib.pyplot as plt
    font = ps.apply()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    Mx = load_json(out_path("measure", "measure.json"))
    Z = np.load(out_path("measure", "arrays.npz"))
    rec: dict[str, Any] = {"font": font}
    Hq = Mx["paths"]["H"]
    C_AD, C_NL, C_NLAD, C_LS = ps.COLOR["AD"], ps.COLOR["NL71"], ps.COLOR["HN"], ps.COLOR["LS71"]

    # ---- figure 1
    rows: list[tuple[str, str, str]] = [("LID", "Real landscape", "0.0"), ("AD_1", "Mixed model, 1 m", C_AD), ("AD_2", "Mixed model, 2 m", C_AD), ("AD_4", "Mixed model, 4 m", C_AD), ("AD_8", "Mixed model, 8 m", C_AD),
                                        (f"ADD_{D_OTHER[0]}", f"Mixed model, 4 m, D = {D_OTHER[0]}", C_AD), (f"ADD_{D_OTHER[1]}", f"Mixed model, 4 m, D = {D_OTHER[1]}", C_AD)]
    for d_ in (8, 4, 2, 1):
        q = Mx["partb"].get(str(d_))
        if q and f"NLAD_{d_}" in Mx["V"]:
            rows.append((f"NLAD_{d_}", f"Mixed model, nonlinear creep, {d_} m" + ("" if q["reached_target"] else f"\n(stopped at S$_c$ {q['last_accepted_S_c']:.2g})"), C_NLAD))
    rows += [("NL71", "Nonlinear split model", C_NL), ("LS71", "Linear split model", C_LS)]
    n = len(rows)
    xmax = 400.0
    fig = plt.figure(figsize=(ps.W2, (2.2 + 0.62 * n) * ps.CM))
    ax = fig.add_axes([0.30, 1.3 / (2.2 + 0.62 * n), 0.67, 1.0 - 2.1 / (2.2 + 0.62 * n)])
    ax.axvspan(Hq["q25"], Hq["q75"], color="0.86", lw=0, zorder=0)
    ax.axvspan(*LC_BAND, color="#F2D9C4", lw=0, zorder=0)
    ax.axvline(Hq["median"], color="0.55", lw=0.6, zorder=1)
    for i, (k, _lab, c) in enumerate(rows):
        y = n - 1 - i
        if k == "LS71":
            ax.text(6, y, "none (no concave hillslope by construction)", fontsize=ps.PT_TICK, va="center", ha="left", color=c)
            continue
        q = Mx["V"][k][MAIN]
        if q["median"] is None:
            ax.text(6, y, f"none on {q['n_none']} of {q['n']} paths", fontsize=ps.PT_TICK, va="center", ha="left", color=c)
            continue
        q3 = q["q75"] if q["q75"] is not None else xmax
        ax.add_patch(plt.Rectangle((q["q25"], y - 0.27), q3 - q["q25"], 0.54, fc="w", ec=c, lw=0.9, zorder=4))
        ax.plot([q["median"]] * 2, [y - 0.27, y + 0.27], color=c, lw=1.8, zorder=5, solid_capstyle="butt")
        ax.text(min(q3, xmax - 62) + 5, y, f"{q['median']:.0f} m" + (f" (none on {q['n_none']})" if q["n_none"] else ""), fontsize=ps.PT_TICK, va="center", ha="left", color="0.0")
        rec[f"fig1_{k}"] = [q["q25"], q["median"], q["q75"], q["n_none"]]
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab for _k, lab, _c in rows][::-1])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, n - 0.2)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Distance from the divide (m)")
    ax.text(0.5 * (Hq["q25"] + Hq["q75"]), n - 0.25, "mapped channel heads", fontsize=ps.PT_TICK, ha="center", va="top", color="0.30")
    ax.text(LC_BAND[1] + 2, n - 0.25, "l$_c$", fontsize=ps.PT_TICK, ha="left", va="top", color="#A0522D")
    fig.text(0.012, 0.985, "Where does each surface turn from convex to concave?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig1"] = ps.save(fig, FIG_DIR, pdf_dir, "fig1_where_does_each_surface_turn")
    plt.close(fig)

    # ---- figure 2
    offs = Z["OFFS"]
    fig = plt.figure(figsize=(ps.W1 * 1.25, 7.4 * ps.CM))
    ax = fig.add_axes([0.14, 0.16, 0.83, 0.72])
    keep = np.abs(offs) <= 150
    for key, lab, c, mk in (("bin_IU", "Predicted incision, I/U", C_AD, "^"), ("bin_SU", "Uplift plus creep supply, (U + C)/U", "0.0", "D")):
        v = Z[key][:, keep]
        nn = np.isfinite(v).sum(axis=0)
        ok = nn >= 10
        with np.errstate(invalid="ignore"):
            q1, med, q3 = np.nanpercentile(v, [25, 50, 75], axis=0)
        x = offs[keep]
        ax.fill_between(x[ok], q1[ok], q3[ok], color=c, alpha=0.16, lw=0, zorder=2)
        ax.plot(x[ok], med[ok], color=c, lw=1.0, marker=mk, ms=3.2, mfc=c, mec=c, zorder=5, label=lab)
        rec[f"fig2_{key}"] = {"x": x[ok].tolist(), "median": med[ok].tolist(), "q25": q1[ok].tolist(), "q75": q3[ok].tolist(), "n": nn[ok].tolist()}
    ax.axvline(0, color="0.55", lw=0.6, zorder=1)
    ax.axhline(1, color="0.75", lw=0.5, zorder=1)
    ax.set_xlim(-156, 156)
    yl = ax.get_ylim()
    ax.set_ylim(min(yl[0], 0), yl[1])
    ax.text(2, ax.get_ylim()[1], "mapped head", fontsize=ps.PT_TICK, ha="left", va="top", color="0.35")
    ax.set_xlabel("Distance along the path from the mapped head (m; negative is upslope)")
    ax.set_ylabel("Rate ÷ uplift rate")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.4, labelspacing=0.3, bbox_to_anchor=(0.0, 0.94))
    fig.text(0.012, 0.985, "Does creep balance incision in the hollows?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig2"] = ps.save(fig, FIG_DIR, pdf_dir, "fig2_does_creep_balance_incision")
    plt.close(fig)

    # ---- figure 3
    from a17_common import hillshade
    from a24_common import load_box
    dom = load_box()
    x0, y1 = dom["x0"], dom["y1"]
    ny, nx = dom["shape"]
    hx, hy = Z["mapped_xy"][:, 0], Z["mapped_xy"][:, 1]
    vx, vy = Z["Vxy_LID"][:, 0], Z["Vxy_LID"][:, 1]
    best, bxy = -1, (x0, y1)
    for wy in np.arange(y1 - ny, y1 - WIN_M + 1, 50.0):
        for wx in np.arange(x0, x0 + nx - WIN_M + 1, 50.0):
            inside = lambda x_, y_: (x_ >= wx + 15) & (x_ <= wx + WIN_M - 15) & (y_ >= wy + 15) & (y_ <= wy + WIN_M - 15)  # noqa: E731
            c_ = int((inside(hx, hy) & inside(vx, vy)).sum())          # hollows with both the mapped head and the real landscape's V inside
            if c_ > best:
                best, bxy = c_, (wx, wy)
    wx, wy = bxy
    r0, r1 = int(round(y1 - (wy + WIN_M))), int(round(y1 - wy))
    c0, c1 = int(round(wx - x0)), int(round(wx - x0)) + WIN_M
    hsd = hillshade(dom["Z"][max(r0 - 1, 0):r1 + 1, max(c0 - 1, 0):c1 + 1], 1.0)[1:-1, 1:-1]
    fig = plt.figure(figsize=(ps.W2 * 0.62, ps.W2 * 0.62 + 1.6 * ps.CM))
    ax = fig.add_axes([0.02, 0.10, 0.96, 0.84])
    ax.imshow(hsd, cmap="gray", vmin=0.15, vmax=1.0, extent=(wx, wx + WIN_M, wy, wy + WIN_M), interpolation="nearest", zorder=0)
    ax.plot(Z["path_x"], Z["path_y"], color="#F0E442", lw=0.9, zorder=3, label="Divide-to-head paths (150 m past the head)")
    ax.plot(Z["Vxy_LID"][:, 0], Z["Vxy_LID"][:, 1], ls="none", marker="o", ms=4.6, mfc="w", mec="0.0", mew=0.8, zorder=6, label="Valley start, real landscape")
    ax.plot(Z["Vxy_AD_4"][:, 0], Z["Vxy_AD_4"][:, 1], ls="none", marker="^", ms=4.6, mfc=C_AD, mec="w", mew=0.4, zorder=5, label="Valley start, mixed model (4 m)")
    ax.plot(hx, hy, ls="none", marker="*", ms=7.0, mfc="#56B4E9", mec="0.0", mew=0.4, zorder=7, label="Mapped channel heads")
    ax.set_xlim(wx, wx + WIN_M)
    ax.set_ylim(wy, wy + WIN_M)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(ps.LW_AXIS)
    ax.plot([wx + 20, wx + 120], [wy + 16, wy + 16], color="w", lw=2.2, zorder=8, solid_capstyle="butt")
    ax.text(wx + 70, wy + 22, "100 m", color="w", fontsize=ps.PT_TICK, ha="center", va="bottom", zorder=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.005), ncol=2, frameon=False, handletextpad=0.4, columnspacing=1.2, labelspacing=0.3)
    fig.text(0.02, 0.985, "What do the paths look like?", fontsize=ps.PT_AXIS, ha="left", va="top")
    rec["fig3"] = ps.save(fig, FIG_DIR, pdf_dir, "fig3_what_do_the_paths_look_like")
    rec["fig3_window"] = {"x0": float(wx), "y0": float(wy), "size_m": WIN_M, "n_heads": int(best)}
    plt.close(fig)
    dump(json_ready(rec), out_path("measure", "figs.json"))
    print(json_ready(rec), flush=True)


if __name__ == "__main__":
    main()
