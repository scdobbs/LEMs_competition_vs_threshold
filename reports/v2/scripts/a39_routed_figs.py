#!/usr/bin/env python3
"""Addendum 39, paste a39-2: figures. Stored results only (a39_routed.py outputs and the Addendum 38 surfaces).

  --fig A --site TTV    the Addendum 35 paper Figure A (a35g_pub.panel_a, unchanged, without Hergarten's fix) drawn from the
                        routed-area table <A39 run>/routed/TTV/.
  --fig A --site AP|GM  the Addendum 38 Figure A (a38_figs.figure_a, unchanged) drawn from <A39 run>/routed/<site>/. The lidar,
                        AD, linear split and nonlinear split (scored passes); the D 0.0033 run and the S_c test are table rows
                        only (paste a39-2 item 2), so they are not drawn.
  --fig D               the Addendum 38 Figure D for AP (a38_figs.figure_d, unchanged) with the gray band of the left profile
                        panel removed and the right panel retitled (paste a39-2 item 5).
The earlier figure code is reused by import with its input path, output folder and file name redirected in memory. New files in
reports/v2/figures/a39/: fig_pub_A_slope_area_<site>_routed_area.png, fig_pub_D_landscapes_AP_no_band.png. No earlier file is
overwritten.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a35_pubstyle as ps  # noqa: E402
import a38_figs  # noqa: E402
from a38_common import dump, json_ready, load_json, slurm_record  # noqa: E402
from a38_common import out_path as a38_out  # noqa: E402
from a39_common import FIG_DIR, out_path  # noqa: E402

SUFFIX_A = "_routed_area"
RIGHT_TITLE = "Lidar elevation range, true scale (no vertical exaggeration)"


def renamed_save(suffix: str, before: Any = None) -> Any:
    orig = ps.save

    def save(fig: Any, png_dir: str, pdf_dir: str, stem: str) -> dict[str, str]:
        if before is not None:
            before(fig)
        path = os.path.join(FIG_DIR, stem + suffix + ".png")
        assert not os.path.exists(path) or os.environ.get("A39_REDRAW") == "1", f"{path} exists"
        return orig(fig, FIG_DIR, pdf_dir, stem + suffix)
    return save


def figure_a_ttv(pdf_dir: str) -> dict[str, Any]:
    import a35g_pub
    assert not a35g_pub.WITH
    orig = a35g_pub.out_path
    a35g_pub.out_path = lambda *parts: out_path("routed", "TTV", parts[1]) if parts and parts[0] == "sa" else orig(*parts)
    info: dict[str, Any] = {}
    try:
        fig, ax = plt.subplots(figsize=(ps.W1, 7.4 * ps.CM))                    # as a35g_pub.main
        a35g_pub.panel_a(ax, info)
        fig.subplots_adjust(left=0.155, right=0.975, bottom=0.14, top=0.97)
        info["files"] = renamed_save(SUFFIX_A)(fig, FIG_DIR, pdf_dir, "fig_pub_A_slope_area_TTV")
        plt.close(fig)
    finally:
        a35g_pub.out_path = orig
    return info


def figure_a_site(site: str, pdf_dir: str) -> dict[str, Any]:
    o_out, o_pick, o_save = a38_figs.out_path, a38_figs.pick, a38_figs.ps.save
    a38_figs.out_path = lambda *parts: out_path("routed", site, parts[2]) if parts and parts[0] == "partb" else o_out(*parts)
    a38_figs.pick = lambda keys, k: None if k == "NLD" else (k if k in keys else None)      # scored passes only; no D 0.0033 line
    a38_figs.ps.save = renamed_save(SUFFIX_A)
    try:
        return a38_figs.figure_a(site, pdf_dir)
    finally:
        a38_figs.out_path, a38_figs.pick, a38_figs.ps.save = o_out, o_pick, o_save


def figure_d(pdf_dir: str, t0: float) -> dict[str, Any]:
    from matplotlib.axes import Axes
    spans: list[Any] = []
    orig_span, o_save = Axes.axhspan, a38_figs.ps.save
    info: dict[str, Any] = {}

    def axhspan(self: Any, *args: Any, **kw: Any) -> Any:
        art = orig_span(self, *args, **kw)
        spans.append(art)
        return art

    def before(fig: Any) -> None:
        assert len(spans) == 1, len(spans)
        spans[0].remove()
        hit = [ax for ax in fig.axes if ax.get_title().startswith("Grey band")]
        assert len(hit) == 1, [ax.get_title() for ax in fig.axes]
        info["old_right_title"] = hit[0].get_title()
        hit[0].set_title(RIGHT_TITLE, fontsize=ps.PT_LABEL, color="0.2", pad=3.0)
        info.update({"band_removed": True, "new_right_title": RIGHT_TITLE})

    Axes.axhspan = axhspan
    a38_figs.ps.save = renamed_save("_no_band", before)
    try:
        rec = a38_figs.figure_d("AP", pdf_dir, t0)
    finally:
        Axes.axhspan, a38_figs.ps.save = orig_span, o_save
    stored = load_json(a38_out("pub", "figs_D_AP.json"))
    rec = json_ready(rec)
    same = {k: bool(rec[k] == stored[k]) for k in ("choice", "surfaces_drawn", "window", "height_compression", "relief_m", "true_scale_band_m", "line", "view") if k in stored}
    return rec | {"change": info, "same_as_a38_record": same}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fig", required=True, choices=["A", "D"])
    p.add_argument("--site", choices=["TTV", "AP", "GM"])
    a = p.parse_args()
    t0 = time.time()
    os.makedirs(FIG_DIR, exist_ok=True)
    pdf_dir = os.path.dirname(out_path("pub", "x"))
    slurm_record(pdf_dir)
    font = ps.apply()
    if a.fig == "A":
        rec = figure_a_ttv(pdf_dir) if a.site == "TTV" else figure_a_site(a.site, pdf_dir)
        name = f"figs_A_routed_{a.site}.json"
    else:
        rec, name = figure_d(pdf_dir, t0), "figs_D_AP_no_band.json"
    dump(json_ready({"font": font} | rec), out_path("pub", name))
    print(name, json_ready(rec), f"[{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
