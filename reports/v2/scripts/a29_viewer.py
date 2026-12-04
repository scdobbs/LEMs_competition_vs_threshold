#!/usr/bin/env python3
"""Addendum 29, directive section 8: the Addendum 28 viewer rebuilt as reports/v2/viewer/a29_ttv_hollows.html with the head lines, the new
upper hollow (flow version filled, on at the start; geometric version as an outline, off), the Addendum 28 strip (off), each model's
channel position with the new classes and a switch between the field threshold and the self-calibrated one (real landscape, linear
self-consistent K-and-D-held, nonlinear one-pass), the cells at the slope limit on the nonlinear model's first-pass network at its
lowest converged S_c, and the channel cells that network gained and lost (off). AD rule 2 is gone. Self-contained, at most 14 MB; no
M&D scan image and no barred layer (the build asserts that `md1989` is absent and that the md_channels and md_heads arrays are empty);
the built-in check (the Addendum 23 row 86 / 18 / 68 on the 64 version-1 picks) unchanged. Page logic: reports/v2/viewer/a29_page.js
and a24_core.js (unchanged).
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a29_common  # noqa: E402,F401  (sets the run-id defaults)
from a24_common import BASE_KEY, THRESHOLD_FIELD, VIEWER_DIR, dump, load_box, load_json, variant_list, xy_to_index  # noqa: E402
from a24_common import out_path as a24_out  # noqa: E402
from a24_viewer import (  # noqa: E402
    EXPECTED,
    HTML,
    T_PRIMARY_M,
    b64,
    check_float32,
    hillshade_data_uri,
    outline_polylines,
    variant_payload,
)
from a28_common import CLASS_PLAIN, LATERAL_M, a27_path, heads_v2  # noqa: E402
from a29_common import CSELF_MODELS, MODELS, PLAIN, TOL_M, VIEWER_HTML, a28_path, network_mask, out_path  # noqa: E402

SIZE_CAP29 = 14_000_000
SIZE_TARGET29 = 13_300_000
SHAPES = {"OBS": "plus", "AD1": "square", "SC": "circle", "SCF": "hex", "NL1": "down", "PF_C": "star", "AD1_dx2": "square", "AD1_dx4": "square", "AD1_dx8": "square"}
SHAPE_WORD = {"square": "square", "circle": "circle", "hex": "hexagon", "down": "down-pointing triangle", "plus": "plus sign", "star": "star"}
CLASS_COLOURS = {1: "#d95f02", 2: "#1b9e77", 3: "#7570b3", 4: "#4d4d4d"}
DEFAULT_ON = {"OBS"}


def runs_of(mask: np.ndarray) -> np.ndarray:
    out: list[int] = []
    for r in np.nonzero(mask.any(axis=1))[0].tolist():
        d = np.diff(np.concatenate([[0], mask[r].astype(np.int8), [0]]))
        for c0, c1 in zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist(), strict=True):
            out += [r, c0, c1]
    return np.array(out, dtype=np.uint16)


def main() -> None:
    from scipy.ndimage import binary_erosion
    t0 = time.time()
    dom = load_box()
    pa = load_json(a24_out("parta", "parta.json"))
    ge = load_json(a24_out("georef", "georef.json"))
    va = load_json(a24_out("variants", "variants.json"))
    gz = np.load(a24_out("georef", "georef.npz"))
    az = np.load(a27_path("heads", "axes.npz"))
    fld = load_json(a28_path("bracket", "field.json"))
    fz = np.load(a28_path("bracket", "field.npz"))
    geo = load_json(out_path("hollow", "geom.json"))
    hz = np.load(out_path("hollow", "geom.npz"))
    sc = load_json(out_path("score", "score.json"))
    pj = load_json(out_path("pilot", "pilot.json"))
    df = pd.read_parquet(out_path("score", "per_hollow.parquet"))
    pk = dom["picks"]
    ids = pk["id"]
    Z, x0, y1 = dom["Z"], dom["x0"], dom["y1"]
    ny, nx = Z.shape
    chk = check_float32(BASE_KEY, dom, float(THRESHOLD_FIELD), EXPECTED)
    assert chk["pass"], chk
    per = {q["pick_id"]: q for q in pa["per_pick"]}
    sh = {int(pid): (float(gz["shifted_row"][i]), float(gz["shifted_col"][i])) for i, pid in enumerate(ids.tolist())}
    changed = {q["pick_id"]: q for q in fld["v1_to_v2"]}
    a24_fields = ("T12_cross", "A12_at_T", "T12_cell", "M12_cell", "A12_cell", "T1m_mfd", "T1m_d8s3", "T1m_d8s6", "lateral_2000_m", "lateral_1000_m", "wrong_hollow", "median_sep_100m_m", "end_sep_m",
                  "snapped", "snap_move_m", "snapped_row", "snapped_col", "signed_field_m", "signed_self_m", "predicted_field_m", "predicted_self_m", "L_divide_m")
    names = ("T12", "A12", "T12_cell", "M12_cell", "A12_cell", "T1m_mfd", "T1m_d8s3", "T1m_d8s6", "lateral2000", "lateral1000", "wrong", "median_sep", "end_sep", "snapped", "snap_move", "snapped_row",
             "snapped_col", "signed_field", "signed_self", "predicted_field", "predicted_self", "L_divide")
    picks = []
    for h in heads_v2():
        pid = h["pick_id"]
        r, c = int(np.floor(y1 - h["y"])), int(np.floor(h["x"] - x0))
        q = per.get(pid) if pid not in changed else None
        row: dict[str, Any] = {"id": pid, "x": h["x"], "y": h["y"], "row": r, "col": c, "tile": per[pid]["tile"] if pid in per else None}
        for nm, f in zip(names, a24_fields, strict=True):
            row[nm] = None if q is None else q[f]
        row["shifted_row"], row["shifted_col"] = sh.get(pid, (r, c)) if q is not None else (r, c)
        if pid in changed:
            ch = changed[pid]
            row["v2_note"] = ("added in version 2 (not in Addenda 19-27)" if ch["change"] == "new" else f"moved {ch['moved_m']:.1f} m from its version-1 position") + "; the Addendum 24 rows below are empty for it"
        picks.append(row)
    check_picks = [[int(a), int(b)] for a, b in zip(pk["row"].tolist(), pk["col"].tolist(), strict=True)]
    poly_xy = np.array(ge["polygon_vertices_xy"])
    pr_, pc_ = xy_to_index(poly_xy[:, 0], poly_xy[:, 1], x0, y1)
    roads = np.stack(np.nonzero(dom["road_dist"] <= 0.5), axis=1).astype(np.uint16).ravel()
    axes = np.stack([gz["axis_rows"], gz["axis_cols"]], axis=1).astype(np.uint16).ravel()
    md_channels, md_heads = np.zeros(0, dtype=np.float32), []
    assert md_channels.size == 0 and md_heads == []
    layers = {"md_channels": b64(md_channels), "md_polygon": [[round(float(a), 1), round(float(b), 1)] for a, b in zip(pr_, pc_, strict=True)],
              "domain_outline": outline_polylines(dom["domain"], 4), "roads": b64(roads), "axes": b64(axes), "md_heads": md_heads}
    a27: dict[str, Any] = {"models": [], "axes": {}, "starts": {}}
    for pid in ids.tolist():
        cells = az[f"cells_{pid}"]
        sel = np.unique(np.concatenate([np.arange(0, cells.shape[0], 3), [cells.shape[0] - 1]]))
        a27["axes"][str(pid)] = cells[sel].astype(int).ravel().tolist()
    present = [k for k in MODELS if k in sc["models"]]
    B: dict[str, Any] = {"models": [{"key": k, "label": PLAIN[k], "shape": SHAPES[k]} for k in present], "class_colours": {str(k): v for k, v in CLASS_COLOURS.items()},
                         "class_names": {str(k): v for k, v in CLASS_PLAIN.items()}, "hollows": {}, "toes": {}, "paths": {}, "lines": {}, "pos": {}, "pos_cself": {}, "field": {},
                         "C_star": sc["C_star"], "C_self": sc["C_self"]}
    g = {q["pick_id"]: q for q in geo["per_hollow"]}
    UL = np.zeros((ny, nx), dtype=bool)
    UG = np.zeros((ny, nx), dtype=bool)
    strip = np.zeros((ny, nx), dtype=bool)
    for q in fld["per_hollow"]:
        pid = q["pick_id"]
        ring = fz[f"ring_{pid}"]
        rr, cc = xy_to_index(ring[:, 0], ring[:, 1], x0, y1)
        B["hollows"][str(pid)] = np.round(np.column_stack([rr, cc]), 1).ravel().tolist()
        B["toes"][str(pid)] = [q["toe_row"], q["toe_col"], round(q["T_m"], 1)]
        cells = fz[f"path_{pid}"]
        sel = np.unique(np.concatenate([np.arange(0, cells.shape[0], 3), [cells.shape[0] - 1]]))
        B["paths"][str(pid)] = cells[sel].astype(int).ravel().tolist()
        X0, Y0, X1, Y1 = hz[f"lineseg_{pid}"]
        B["lines"][str(pid)] = [round(float(y1 - Y0), 1), round(float(X0 - x0), 1), round(float(y1 - Y1), 1), round(float(X1 - x0), 1)]
        B["field"][str(pid)] = {"T": q["T_m"], "extent": g[pid]["extent_UL_m"], "width": q["fill_width_m"], "area": q["polygon_area_m2"], "cells": g[pid]["polygon_cells"], "UL": g[pid]["UL_cells"],
                                "UG": g[pid]["UG_cells"], "strip": g[pid]["strip_cells"]}
        UL.ravel()[hz[f"UL_{pid}"].astype(np.int64)] = True
        UG.ravel()[hz[f"UG_{pid}"].astype(np.int64)] = True
        strip.ravel()[fz[f"upper_{pid}"].astype(np.int64)] = True
    clip = np.zeros((ny, nx), dtype=bool)
    clip.ravel()[np.load(out_path("pilot", "N1_clipped_interior_lowest.npy")).astype(np.int64)] = True
    m0, m1 = network_mask("N0", dom), network_mask("N1", dom)
    B["UL_runs"], B["strip_runs"] = b64(runs_of(UL)), b64(runs_of(strip))
    B["UG_runs"] = b64(runs_of(UG & ~binary_erosion(UG, structure=np.ones((3, 3), dtype=bool))))
    B["clip_runs"], B["gain_runs"], B["lost_runs"] = b64(runs_of(clip)), b64(runs_of(m1 & ~m0)), b64(runs_of(m0 & ~m1))

    def num(v, nd=1):
        return None if v is None or not np.isfinite(v) else round(float(v), nd)

    def pos(k: str, thr: str) -> list[list[Any]]:
        d = df[(df.model == k) & (df.threshold == thr)].set_index("pick_id")
        ref = df[(df.model == "OBS") & (df.threshold == thr)].set_index("pick_id").p_m
        return [[int(pid), int(r.row), int(r.col), num(r.p_m), num(r.d_m), num(r.u_m), int(r["class"]), num(r.uG_m), int(r.class_UG), num(r.p_m - ref[pid])] for pid, r in d.iterrows()]

    for k in present:
        B["pos"][k] = pos(k, "C_star")
    for k in CSELF_MODELS:
        B["pos_cself"][k] = pos(k, "C_self")
    best_key = va["best_by_pooled_found"]["key"]
    vl = {v["key"]: v for v in variant_list()}
    order = [BASE_KEY] + ([best_key] if best_key != BASE_KEY else [])
    for b in (12, 18, 9, 6):
        for v in variant_list():
            if v["b"] == b and v["key"] not in order:
                order.append(v["key"])
    core = open(os.path.join(VIEWER_DIR, "a24_core.js")).read()
    page = open(os.path.join(VIEWER_DIR, "a29_page.js")).read()
    hs_uri, hs_bytes = hillshade_data_uri(Z, 1)
    fixed = len(core) + len(page) + len(json.dumps(picks)) + len(json.dumps(layers)) + len(json.dumps(a27)) + len(json.dumps(B)) + 30000
    variants: dict[str, Any] = {}
    included: list[str] = []
    total = fixed + len(hs_uri)
    for key in order:
        payload, size = variant_payload(key, ids, vl[key]["plain"])
        if total + size > SIZE_TARGET29 and key not in (BASE_KEY, best_key):
            continue
        variants[key] = payload
        included.append(key)
        total += size
    n1 = pj["networks"]["N1"]["where"]["lowest_converged"]
    scf_it = load_json(a28_path("bracket", "test.json"))["info"]["SCF"]["scored_iteration"]
    meta = {"x0": x0, "y1": y1, "ny": ny, "nx": nx, "hs_step": 1, "C_field": float(THRESHOLD_FIELD), "C_self": pa["thresholds"]["self"], "tol_default": int(T_PRIMARY_M), "a23_expected": EXPECTED,
            "base_key": BASE_KEY, "best_key": best_key, "variant_keys": included, "built": time.strftime("%Y-%m-%d %H:%M PST", time.localtime()), "n_variants_total": 32, "epsg": 6339, "block_m": 12,
            "notes": ["Hillshade: the 1 m lidar of the domain box, lit from the north-west (azimuth 315°, altitude 45°).",
                      "Addendum 29 layers: Steve's 67 traced colluvial hollows (brown outline); the head line of each (magenta: through the mapped head, across the valley, inside the polygon); the new upper "
                      "hollow, flow version (yellow tint: polygon cells whose 1 m flow path crosses the head line before leaving the polygon) and geometric version (blue outline: polygon cells on the upslope side "
                      f"of the head line); the Addendum 28 strip (red tint: cells whose flow path passes within {LATERAL_M:g} m of the single head cell); the downslope path (light blue, 300 m) and the toe (black "
                      "cross); and each model's channel start (marker shape = model, colour = class).",
                      f"Classes, with a {TOL_M:g} m tolerance: orange = too high (a connected channel reaches more than {TOL_M:g} m above the head line inside the upper hollow), green = at the mapped head, purple = "
                      "within the fill (between the head and the toe), dark grey = retreated (below the toe; a hollow with no channel within 300 m has no marker). Only 'too high' is a reading in Addendum 29; the "
                      "other three classes are descriptive.",
                      f"The threshold switch moves the real landscape, the linear self-consistent split model (K and D held) and the nonlinear one-pass model between the field threshold ({sc['C_star']:.0f} m²) "
                      f"and the self-calibrated one ({sc['C_self']:.0f} m²); the other models were not run at the self-calibrated threshold and stay at the field one. The AD model's channel cells are those "
                      f"where K A^m S ≥ 0.5 U. The linear self-consistent K-and-D-held network at the field threshold is iteration {scf_it} of Addendum 28.",
                      f"Nonlinear pilot layers (off at the start): red = the {n1['n_clipped_interior']:,} interior hillslope cells at the slope limit when the nonlinear split model is solved on its own first-pass "
                      f"network at S_c = {n1['S_c']:.3g}, the lowest critical slope that converged; cyan = channel cells that network gained over the lidar's network, white = cells it lost.",
                      "The mapped heads are version 2 (67 heads; heads 18 and 30 moved, 65 to 67 added). The Addendum 24 controls (threshold slider, tolerance, variants) still work; their per-head rows are empty "
                      "for the five changed heads, and the built-in check uses the 64 version-1 picks of Addendum 23.",
                      "No image of the M&D map and no layer traced automatically from it is embedded. The study-area outline is M&D's; the hollows are Steve's hand tracing of the stippled deposits of M&D Fig. 3.",
                      f"{len(included)} of the 32 coarse-method variants of Addendum 24 are embedded; positions are 1 m cells of the box (origin 539160 E, 4191578 N, EPSG:6339)."]}
    data = {"meta": meta, "hillshade": hs_uri, "picks": picks, "check_picks": check_picks, "variants": variants, "layers": layers, "a27": a27, "a28": B}

    def no_nan(o):
        if isinstance(o, float):
            return o if np.isfinite(o) else None
        if isinstance(o, dict):
            return {k: no_nan(v) for k, v in o.items()}
        if isinstance(o, list):
            return [no_nan(v) for v in o]
        return o

    html = HTML
    md_line = [ln for ln in html.splitlines() if 'data-layer="md"' in ln]
    assert len(md_line) == 1

    def lab(layer: str, colour: str, text: str, on: bool) -> str:
        return f'  <label><input type="checkbox" class="layer" data-layer="{layer}"{" checked" if on else ""}><span class="sw" style="background:{colour}"></span>{text}</label>'

    new_lines = [lab("a28_hollows", "#7a4a00", "Colluvial hollows (Steve's tracing of M&amp;D Fig. 3); brown outline", True),
                 lab("a29_lines", "#e7298a", "Head line of each hollow (through the mapped head, across the valley)", True),
                 lab("a29_UL", "#ffe14d", "Upper hollow, flow version: polygon cells whose flow crosses the head line (yellow tint)", True),
                 lab("a29_UG", "#1f78b4", "Upper hollow, geometric version: polygon cells upslope of the head line (blue outline)", False),
                 lab("a29_strip", "#d7191c", "The Addendum 28 strip (red tint; for comparison)", False),
                 lab("a28_paths", "#00c8ff", "Downslope path from each head (300 m)", True),
                 lab("a28_toes", "#000", "Toe of each hollow: where the downslope path leaves the deposit (black cross)", True)]
    for k in present:
        new_lines.append(f'  <label><input type="checkbox" class="layer" data-layer="a28_{k}"{" checked" if k in DEFAULT_ON else ""}><span class="sw" style="background:#fff;border:1px solid #000"></span>Channel start: {PLAIN[k]} ({SHAPE_WORD[SHAPES[k]]})</label>')
    new_lines += [lab("a29_clip", "#d7191c", "Nonlinear pilot: hillslope cells at the slope limit on the model's own first-pass network (red)", False),
                  lab("a29_gain", "#00e5ff", "Channel cells the first-pass network gained over the lidar's network (cyan)", False),
                  lab("a29_lost", "#ffffff;border:1px solid #000", "Channel cells the first-pass network lost (white)", False),
                  lab("a27_axes", "#ffe14d", "Hollow axes of Addendum 27 (not used here; heads 1 to 64 at their version-1 positions)", False)]
    html = html.replace(md_line[0], "\n".join(new_lines))
    for cb in ("heads", "cross", "flow"):
        html = html.replace(f'data-layer="{cb}" checked', f'data-layer="{cb}"')
    html = html.replace("Mapped heads (Steve's picks); orange triangles, numbered on hover; red ring = wrong-hollow pick", "Mapped heads (Steve's picks, version 2: 67 heads); orange triangles, numbered on hover; red ring = wrong-hollow pick (Addendum 24)")
    ctrl_end = '    <label for="flow-area">Flow lines carry at least</label>'
    assert html.count(ctrl_end) == 1
    html = html.replace(ctrl_end, f'    <label for="a29-thr">Threshold for the model channel starts</label><select id="a29-thr"><option value="C_star" selected>field threshold C* = {sc["C_star"]:.0f} m² (all models)</option>'
                        f'<option value="C_self">self-calibrated threshold C_self = {sc["C_self"]:.0f} m² (real landscape, linear self-consistent, nonlinear one-pass)</option></select>\n' + ctrl_end)
    sub_old = html[html.index('<div class="sub">'):html.index('<div id="check">')]
    sw = "".join(f'<span style="display:inline-block;width:11px;height:11px;background:{CLASS_COLOURS[k]};border:1px solid #000;margin:0 3px 0 8px;vertical-align:middle"></span>{CLASS_PLAIN[k]}' for k in (1, 2, 3, 4))
    sub_new = ('<div class="sub">How often does each model start its channels too high? Steve\'s mapped heads (orange triangles) and traced colluvial hollows (brown outlines) on the 1 m lidar. '
               'The magenta bar is the head line; the yellow tint above it is the upper hollow, which the field map shows as unchanneled. Each model\'s channel start is one marker (shape = model, tick the '
               f'layers below), coloured by its class:{sw}. Pan by dragging, zoom with the wheel or the buttons, click a head for its details (areas of the upper hollow, and p, the class and Δ against the '
               'real landscape for every model), click a table row to centre on it. The Addendum 24 layers (the 12 m method\'s heads, crossings and flow lines) are still here, switched off at the start.</div>\n')
    html = html.replace(sub_old, sub_new)
    data_json = json.dumps(no_nan(data), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = html.replace("__CORE__", core).replace("__PAGE__", page).replace("__DATA__", data_json).replace("__TITLE__", "Tennessee Valley: how often each model starts its channels too high, against the mapped heads and colluvial hollows (Addendum 29)")
    html = html.replace("from the Addendum 24 run", "from the Addendum 24, 27, 28 and 29 runs")
    with open(VIEWER_HTML, "w") as f:
        f.write(html)
    size = os.path.getsize(VIEWER_HTML)
    print(f"wrote {VIEWER_HTML}: {size:,} bytes ({size / 1e6:.2f} MB; cap {SIZE_CAP29 / 1e6:.0f} MB); variants {len(included)}; models {present} [{time.time() - t0:.0f} s]", flush=True)
    assert size <= SIZE_CAP29, size
    assert "md1989" not in html and '"md_heads":[]' in html and '"md_channels":""' in html and "data:image/png" not in html.replace(hs_uri, "") and "AD2" not in json.dumps(B["models"])
    dump({"size_bytes": size, "hillshade_jpeg_bytes": hs_bytes, "variants_included": included, "float32_check": chk, "models": present, "n_heads": len(picks), "n_hollows": len(B["hollows"]),
          "md1989_absent": True, "md_channels_empty": True, "md_heads_empty": True, "class_counts": {k: [int(sum(1 for q in B["pos"][k] if q[6] == c)) for c in (1, 2, 3, 4)] for k in present},
          "class_counts_cself": {k: [int(sum(1 for q in B["pos_cself"][k] if q[6] == c)) for c in (1, 2, 3, 4)] for k in CSELF_MODELS}}, out_path("viewer", "build.json"))


if __name__ == "__main__":
    main()
