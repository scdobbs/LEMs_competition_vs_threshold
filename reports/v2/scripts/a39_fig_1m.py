#!/usr/bin/env python3
"""Addendum 39, paste a39-3: Figure A in the stored 1 m version (slope and area both from the unsmoothed 1 m surface) at the
three sites, and a 2 m beside 1 m comparison per site. Stored tables only; no new measure; nothing recomputed but the lidar's
bin-to-bin scatter, which is arithmetic on the stored bin medians.

The earlier figure code is called unchanged: a35g_pub.panel_a (Tennessee Valley, the Addendum 35 paper Figure A, without
Hergarten's fix) and a38_figs.figure_a (Allegheny Plateau, Gabilan Mesa). Both read the version named by the stored record's
"used" field; here the record is handed to them with "used" set to "1m" (in memory; the stored file is not written).

Axes: each version is first drawn without saving to learn the limits the code chooses for it. The axes used are the 2 m
original's limits widened, only where needed, to hold the 1 m curves (the union of the two); the report says where they differ
from the original. The bracket over the channel range is moved with the axes.

  per site   reports/v2/figures/a39/fig_pub_A_slope_area_<site>_1m.png           the 1 m version
             reports/v2/figures/a39/fig_pub_A_slope_area_<site>_2m_vs_1m.png     2 m (left) and 1 m (right), same axes;
                                                                                  comparison only, not for the paper
             <A39 run>/pub/fig_pub_A_slope_area_<site>_2m_same_axes.png          the 2 m version on those axes (the left half)
  --table    print the report's table from the stored JSON (light)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a35_pubstyle as ps  # noqa: E402
from a38_common import dump, json_ready, load_json, slurm_record  # noqa: E402
from a38_common import out_path as a38_out  # noqa: E402
from a39_common import FIG_DIR, out_path  # noqa: E402

SITES3 = ("TTV", "AP", "GM")
SPLIT_BIN = 40
KEYS = {"TTV": ("AD", "LS71", "NL71"), "AP": ("AD", "LS", "NL", "NLD"), "GM": ("AD", "LS", "NL")}
LABEL = {"AD": "AD model", "LS71": "linear split", "NL71": "nonlinear split", "LS": "linear split", "NL": "nonlinear split", "NLD": "nonlinear split, D 0.0033"}


def stored(site: str) -> dict[str, Any]:
    if site == "TTV":
        from a35_common import out_path as a35_out
        return load_json(a35_out("sa", "sa.json"))
    return load_json(a38_out("partb", site, "sa.json"))


def with_version(orig: Any, ver: str) -> Any:
    def load(path: str) -> Any:
        d = orig(path)
        if os.path.basename(path) == "sa.json":
            assert ver in d["versions"], (path, ver)
            d = dict(d) | {"used": ver}
        return d
    return load


def fit_axes(ax: Any, lim: dict[str, list[float]], site: str) -> None:
    """Set the limits and move the channel-range bracket and its label to them (they are drawn from the code's own limits)."""
    (x0, x1), (y0, y1) = lim["x"], lim["y"]
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    br = [ln for ln in ax.lines if len(ln.get_xdata()) == 4 and ln.get_color() == "0.25"]
    tx = [t for t in ax.texts if t.get_text().startswith("channels")]
    assert len(br) == 1 and len(tx) == 1, (len(br), len(tx))
    xd, yd = np.array(br[0].get_xdata(), dtype=float), np.array(br[0].get_ydata(), dtype=float)
    xd[2:] = x1
    if site == "TTV":                               # a35g_pub: the bracket is at a fixed height, its label centered over it
        tx[0].set_position((float(np.sqrt(xd[0] * x1)), tx[0].get_position()[1]))
    else:                                           # a38_figs: the bracket is at the top of the axis, its label at the right end
        yd[:] = [y1 / 1.10, y1, y1, y1 / 1.10]
        tx[0].set_position((x1, y1 * 1.06))
    br[0].set_data(xd, yd)


def draw(site: str, ver: str, lim: dict[str, list[float]] | None, png_dir: str | None, stem: str | None, pdf_dir: str) -> dict[str, Any]:
    """One Figure A by the site's original code in the version `ver`. Without `stem` nothing is saved (limits only)."""
    if site == "TTV":
        import a35g_pub
        assert not a35g_pub.WITH
        o = a35g_pub.load_json
        a35g_pub.load_json = with_version(o, ver)
        info: dict[str, Any] = {}
        try:
            fig, ax = plt.subplots(figsize=(ps.W1, 7.4 * ps.CM))             # as a35g_pub.main
            a35g_pub.panel_a(ax, info)
            fig.subplots_adjust(left=0.155, right=0.975, bottom=0.14, top=0.97)
            if lim is not None:
                fit_axes(ax, lim, site)
            files = ps.save(fig, png_dir, pdf_dir, stem) if stem else {}
            plt.close(fig)
        finally:
            a35g_pub.load_json = o
        return {"limits": info["a_limits"], "files": files, "n_bins_drawn": {k: v["n_drawn"] for k, v in info["bins"].items()}}
    import a38_figs
    o_load, o_save = a38_figs.load_json, ps.save

    def save(fig: Any, _png_dir: str, pdf_dir_: str, _stem: str) -> dict[str, str]:
        if lim is not None:
            fit_axes(fig.axes[0], lim, site)
        return o_save(fig, png_dir, pdf_dir_, stem) if stem else {}

    a38_figs.load_json = with_version(o_load, ver)
    ps.save = save
    try:
        rec = a38_figs.figure_a(site, pdf_dir)
    finally:
        a38_figs.load_json, ps.save = o_load, o_save
    assert rec["version"] == ver
    return {"limits": rec["limits"], "files": rec["files"], "n_bins_drawn": rec["n_bins_drawn"], "drawn": rec["drawn"]}


def side_by_side(left: str, right: str, stem: str) -> str:
    import matplotlib.image as mpimg
    a, b = mpimg.imread(left), mpimg.imread(right)
    assert a.shape == b.shape, (a.shape, b.shape)
    h, w = a.shape[:2]
    fw = 2 * ps.W1
    fig = plt.figure(figsize=(fw, fw / 2 * h / w * 1.07))
    for i, (im, t) in enumerate(((a, "2 m version (stored)"), (b, "1 m version (stored)"))):
        ax = fig.add_axes((0.5 * i, 0.0, 0.5, 1 / 1.07))
        ax.imshow(im, interpolation="none")
        ax.set_axis_off()
        fig.text(0.5 * i + 0.25, 0.985, t, ha="center", va="top", fontsize=ps.PT_LABEL)
    path = os.path.join(FIG_DIR, stem + ".png")
    fig.savefig(path, dpi=ps.DPI, facecolor="white")
    plt.close(fig)
    return path


def figures(site: str) -> None:
    t0 = time.time()
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    stem = f"fig_pub_A_slope_area_{site}"
    for s in ("_1m", "_2m_vs_1m"):
        assert not os.path.exists(os.path.join(FIG_DIR, stem + s + ".png")) or os.environ.get("A39_REDRAW") == "1", stem + s
    own = {v: draw(site, v, None, None, None, pdf_dir)["limits"] for v in ("2m", "1m")}
    lim = {"x": [min(own["2m"]["x"][0], own["1m"]["x"][0]), max(own["2m"]["x"][1], own["1m"]["x"][1])], "y": [min(own["2m"]["y"][0], own["1m"]["y"][0]), max(own["2m"]["y"][1], own["1m"]["y"][1])]}
    r1 = draw(site, "1m", lim, FIG_DIR, stem + "_1m", pdf_dir)
    r2 = draw(site, "2m", lim, pdf_dir, stem + "_2m_same_axes", pdf_dir)
    both = side_by_side(r2["files"]["png"], r1["files"]["png"], stem + "_2m_vs_1m")
    rec = {"site": site, "limits_2m_original": own["2m"], "limits_1m_own": own["1m"], "limits_used": lim, "same_axes_as_the_2m_original": bool(lim == own["2m"]), "1m": r1, "2m_same_axes": r2, "side_by_side": both}
    dump(json_ready(rec), out_path("pub", f"figs_A_1m_{site}.json"))
    print(site, json_ready(rec), f"[{time.time() - t0:.0f} s]", flush=True)


def scatter(bins: list[dict[str, Any]], lo: int, hi: int) -> tuple[float | None, int]:
    m = {b["bin"]: b["median"] for b in bins}
    d = [abs(np.log10(m[k + 1]) - np.log10(m[k])) for k in range(lo, hi - 1) if k in m and k + 1 in m]
    return (float(np.median(d)) if d else None), len(d)


def table() -> None:
    out: dict[str, Any] = {}
    fac = lambda t: float(t["factor"]) if "factor" in t else float(10 ** t["median_abs_dlog10"])  # noqa: E731
    for site in SITES3:
        sa = stored(site)
        print(f"\n**{site}: slope–area factors (stored).** used in the paper figure so far: {sa['used']}\n\n| surface | A < 10⁴ m²: 2 m | 1 m | A ≥ 10⁴ m²: 2 m | 1 m |\n|---|---|---|---|---|")
        for k in KEYS[site]:
            t2, t1 = sa["versions"]["2m"]["table"][k], sa["versions"]["1m"]["table"][k]
            print(f"| {LABEL[k]} | {fac(t2['below']):.2f} | {fac(t1['below']):.2f} | {fac(t2['above']):.2f} | {fac(t1['above']):.2f} |")
        res: dict[str, Any] = {}
        for ver in ("2m", "1m"):
            per = sa["versions"][ver]["per_surface"]
            res[ver] = {name: {k: scatter(per[k]["bins"], lo, hi) for k in ("LID",) + KEYS[site]} for name, (lo, hi) in
                        {"below_1e4": (0, SPLIT_BIN), "1_to_100": (0, 20), "100_to_1e4": (20, SPLIT_BIN), "1e4_and_above": (SPLIT_BIN, 80)}.items()}
            res[ver]["lidar_check"] = {q: sa["versions"][ver]["lidar_check"][q] for q in ("pass", "peak_area_mid_m2", "peak_over_lowest", "highest_over_peak")}
            res[ver]["lidar_n_bins"] = len(per["LID"]["bins"])
        out[site] = res
        print("\n| lidar bin-to-bin scatter (median abs. change in log10 slope between neighboring bins) | 2 m | 1 m |\n|---|---|---|")
        for name, lab in (("below_1e4", "below 10⁴ m² (all bins)"), ("1_to_100", "1 to 100 m²"), ("100_to_1e4", "100 to 10⁴ m²"), ("1e4_and_above", "10⁴ m² and above")):
            a, b = res["2m"][name]["LID"], res["1m"][name]["LID"]
            print(f"| {lab} | {a[0]:.4f} ({a[1]} pairs) | {b[0]:.4f} ({b[1]} pairs) |")
        for ver in ("2m", "1m"):
            print(site, ver, "models, 100 to 1e4:", {k: (round(v[0], 4), v[1]) for k, v in res[ver]["100_to_1e4"].items()}, "| 1e4+:", {k: (round(v[0], 4), v[1]) for k, v in res[ver]["1e4_and_above"].items() if v[0] is not None},
                  "| lidar check", res[ver]["lidar_check"])
    dump(json_ready(out), out_path("pub", "figure_A_1m_table.json"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--site", choices=list(SITES3))
    p.add_argument("--table", action="store_true")
    a = p.parse_args()
    if a.table:
        table()
        return
    os.makedirs(FIG_DIR, exist_ok=True)
    slurm_record(os.path.dirname(out_path("pub", "x")))
    ps.apply()
    figures(a.site)


if __name__ == "__main__":
    main()
