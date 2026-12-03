#!/usr/bin/env python3
"""Addendum 28, directive section 6: the Addendum 27 viewer rebuilt as reports/v2/viewer/a28_ttv_hollows.html with the 67 mapped heads
(version 2), Steve's traced colluvial hollows (outline), the upper hollow shaded, each toe, the downslope reference paths, and per model
the position p as a marker coloured by its class. The Addendum 27 hollow axes stay as a layer that is off at the start. Self-contained,
<= 12 MB; no M&D scan image and no barred layer (the build asserts that the string `md1989` is absent); the built-in check (the Addendum
23 row 86 / 18 / 68, on the 64 version-1 picks) unchanged. Page logic: reports/v2/viewer/a28_page.js and a24_core.js (unchanged).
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
import a28_common  # noqa: E402,F401  (sets the run-id defaults)
from a24_common import BASE_KEY, THRESHOLD_FIELD, VIEWER_DIR, dump, load_box, load_json, variant_list, xy_to_index  # noqa: E402
from a24_common import out_path as a24_out  # noqa: E402
from a24_viewer import (  # noqa: E402
    EXPECTED,
    HTML,
    SIZE_CAP,
    T_PRIMARY_M,
    b64,
    check_float32,
    hillshade_data_uri,
    outline_polylines,
    variant_payload,
)
from a28_common import CLASS_PLAIN, LATERAL_M, PLAIN, TOL_M, VIEWER_HTML, a27_path, heads_v2, out_path  # noqa: E402

SIZE_TARGET28 = int(11.3 * 1024 * 1024)
SHAPES = {"OBS": "plus", "AD1": "square", "AD2": "up", "SC": "circle", "SCF": "hex", "NSC": "diamond", "NSCL": "diamond", "NL1": "down", "PF_C": "star", "AD1_dx2": "square", "AD1_dx4": "square", "AD1_dx8": "square"}
SHAPE_WORD = {"square": "square", "circle": "circle", "hex": "hexagon", "diamond": "diamond", "down": "down-pointing triangle", "up": "up-pointing triangle", "plus": "plus sign", "star": "star"}
CLASS_COLOURS = {1: "#d95f02", 2: "#1b9e77", 3: "#7570b3", 4: "#4d4d4d"}
DEFAULT_ON = {"OBS", "NSC", "NSCL"}


def main() -> None:
    t0 = time.time()
    dom = load_box()
    pa = load_json(a24_out("parta", "parta.json"))
    ge = load_json(a24_out("georef", "georef.json"))
    va = load_json(a24_out("variants", "variants.json"))
    gz = np.load(a24_out("georef", "georef.npz"))
    az = np.load(a27_path("heads", "axes.npz"))
    fld = load_json(out_path("bracket", "field.json"))
    fz = np.load(out_path("bracket", "field.npz"))
    tst = load_json(out_path("bracket", "test.json"))
    df = pd.read_parquet(out_path("bracket", "per_hollow.parquet"))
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
    layers = {"md_channels": b64(np.zeros(0, dtype=np.float32)), "md_polygon": [[round(float(a), 1), round(float(b), 1)] for a, b in zip(pr_, pc_, strict=True)],
              "domain_outline": outline_polylines(dom["domain"], 4), "roads": b64(roads), "axes": b64(axes), "md_heads": []}
    a27: dict[str, Any] = {"models": [], "axes": {}, "starts": {}}
    for pid in ids.tolist():
        cells = az[f"cells_{pid}"]
        sel = np.unique(np.concatenate([np.arange(0, cells.shape[0], 3), [cells.shape[0] - 1]]))
        a27["axes"][str(pid)] = cells[sel].astype(int).ravel().tolist()
    # Addendum 28 layers
    present = [k for k in a28_common.MODELS if k in tst["models"]]
    a28: dict[str, Any] = {"models": [{"key": k, "label": PLAIN[k], "shape": SHAPES[k]} for k in present], "class_colours": {str(k): v for k, v in CLASS_COLOURS.items()},
                           "class_names": {str(k): v for k, v in CLASS_PLAIN.items()}, "hollows": {}, "toes": {}, "paths": {}, "pos": {}, "field": {}}
    upper = np.zeros((ny, nx), dtype=bool)
    for q in fld["per_hollow"]:
        pid = q["pick_id"]
        ring = fz[f"ring_{pid}"]
        rr, cc = xy_to_index(ring[:, 0], ring[:, 1], x0, y1)
        a28["hollows"][str(pid)] = np.round(np.column_stack([rr, cc]), 1).ravel().tolist()
        a28["toes"][str(pid)] = [q["toe_row"], q["toe_col"], round(q["T_m"], 1)]
        cells = fz[f"path_{pid}"]
        sel = np.unique(np.concatenate([np.arange(0, cells.shape[0], 3), [cells.shape[0] - 1]]))
        a28["paths"][str(pid)] = cells[sel].astype(int).ravel().tolist()
        a28["field"][str(pid)] = {"T": q["T_m"], "extent": q["upslope_extent_m"], "width": q["fill_width_m"], "area": q["polygon_area_m2"], "upper": q["upper_cells"], "lower": q["lower_cells"]}
        up = fz[f"upper_{pid}"].astype(np.int64)
        upper.ravel()[up] = True
    runs = []
    for r in np.nonzero(upper.any(axis=1))[0].tolist():
        line = np.concatenate([[0], upper[r].astype(np.int8), [0]])
        d = np.diff(line)
        for c0, c1 in zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist(), strict=True):
            runs += [r, c0, c1]
    a28["upper_runs"] = b64(np.array(runs, dtype=np.uint16))

    def num(v, nd=1):
        return None if v is None or not np.isfinite(v) else round(float(v), nd)

    for k in present:
        g = df[df.model == k]
        a28["pos"][k] = [[int(r.pick_id), int(r.row), int(r.col), num(r.p_m), num(r.d_m), num(r.u_m), int(r["class"]), num(r.T_start, 0)] for _, r in g.iterrows()]
    best_key = va["best_by_pooled_found"]["key"]
    vl = {v["key"]: v for v in variant_list()}
    order = [BASE_KEY] + ([best_key] if best_key != BASE_KEY else [])
    for b in (12, 18, 9, 6):
        for v in variant_list():
            if v["b"] == b and v["key"] not in order:
                order.append(v["key"])
    core = open(os.path.join(VIEWER_DIR, "a24_core.js")).read()
    page = open(os.path.join(VIEWER_DIR, "a28_page.js")).read()
    hs_uri, hs_bytes = hillshade_data_uri(Z, 1)
    fixed = len(core) + len(page) + len(json.dumps(picks)) + len(json.dumps(layers)) + len(json.dumps(a27)) + len(json.dumps(a28)) + 30000
    variants: dict[str, Any] = {}
    included: list[str] = []
    total = fixed + len(hs_uri)
    for key in order:
        payload, size = variant_payload(key, ids, vl[key]["plain"])
        if total + size > SIZE_TARGET28 and key not in (BASE_KEY, best_key):
            continue
        variants[key] = payload
        included.append(key)
        total += size
    scored = {k: tst["info"][k].get("scored_iteration") for k in ("SCF", "NSC", "NSCL") if k in tst["info"] and tst["info"][k].get("scored_iteration")}
    meta = {"x0": x0, "y1": y1, "ny": ny, "nx": nx, "hs_step": 1, "C_field": float(THRESHOLD_FIELD), "C_self": pa["thresholds"]["self"], "tol_default": int(T_PRIMARY_M), "a23_expected": EXPECTED,
            "base_key": BASE_KEY, "best_key": best_key, "variant_keys": included, "built": time.strftime("%Y-%m-%d %H:%M PST", time.localtime()), "n_variants_total": 32, "epsg": 6339, "block_m": 12,
            "notes": ["Hillshade: the 1 m lidar of the domain box, lit from the north-west (azimuth 315°, altitude 45°).",
                      f"Addendum 28 layers: Steve's 67 traced colluvial hollows (brown outline), the upper hollow of each (yellow tint: the hollow cells whose 1 m flow path reaches within {LATERAL_M:g} m of the head "
                      f"cell), the downslope reference path from each head (light blue, 300 m), the toe (black cross: where that path leaves the hollow), and each model's channel position (marker shape = model, "
                      f"colour = class). Classes, with a {TOL_M:g} m tolerance: orange = too high (channel more than {TOL_M:g} m up into the unchanneled hollow), green = at the mapped head, purple = within the "
                      "fill (between the head and the toe), dark grey = retreated (below the toe; a hollow with no channel within 300 m has no marker).",
                      "The AD model's rule 1 is K A^m S ≥ 0.5 U; its rule 2 is K A^m S > |D ∇²z|. The split models' positions come from their channel networks"
                      + (f" (self-consistent runs scored at iteration {scored})." if scored else "."),
                      "The mapped heads are version 2 (67 heads; heads 18 and 30 moved, 65 to 67 added). The Addendum 24 controls (threshold, tolerance, variants) still work; their per-head rows are empty for the "
                      "five changed heads, and the built-in check uses the 64 version-1 picks of Addendum 23.",
                      "No image of the M&D map and no layer traced automatically from it is embedded. The study-area outline is M&D's; the hollows are Steve's hand tracing of the stippled deposits of M&D Fig. 3.",
                      f"{len(included)} of the 32 coarse-method variants of Addendum 24 are embedded; positions are 1 m cells of the box (origin 539160 E, 4191578 N, EPSG:6339)."]}
    data = {"meta": meta, "hillshade": hs_uri, "picks": picks, "check_picks": check_picks, "variants": variants, "layers": layers, "a27": a27, "a28": a28}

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
    new_lines = ['  <label><input type="checkbox" class="layer" data-layer="a28_hollows" checked><span class="sw" style="background:#7a4a00"></span>Colluvial hollows (Steve\'s tracing of M&amp;D Fig. 3); brown outline</label>',
                 '  <label><input type="checkbox" class="layer" data-layer="a28_upper" checked><span class="sw" style="background:#ffe14d"></span>Upper hollow: the part of each hollow that drains to its mapped head (yellow tint)</label>',
                 '  <label><input type="checkbox" class="layer" data-layer="a28_paths" checked><span class="sw" style="background:#00c8ff"></span>Downslope reference path from each head (300 m)</label>',
                 '  <label><input type="checkbox" class="layer" data-layer="a28_toes" checked><span class="sw" style="background:#000"></span>Toe of each hollow: where the downslope path leaves the deposit (black cross)</label>']
    for k in present:
        new_lines.append(f'  <label><input type="checkbox" class="layer" data-layer="a28_{k}"{" checked" if k in DEFAULT_ON else ""}><span class="sw" style="background:#fff;border:1px solid #000"></span>Channel position: {PLAIN[k]} ({SHAPE_WORD[SHAPES[k]]})</label>')
    new_lines.append('  <label><input type="checkbox" class="layer" data-layer="a27_axes"><span class="sw" style="background:#ffe14d"></span>Hollow axes of Addendum 27 (not used in this addendum; heads 1 to 64 at their version-1 positions)</label>')
    html = html.replace(md_line[0], "\n".join(new_lines))
    for cb in ("heads", "cross", "flow"):
        html = html.replace(f'data-layer="{cb}" checked', f'data-layer="{cb}"')
    html = html.replace("Mapped heads (Steve's picks); orange triangles, numbered on hover; red ring = wrong-hollow pick", "Mapped heads (Steve's picks, version 2: 67 heads); orange triangles, numbered on hover; red ring = wrong-hollow pick (Addendum 24)")
    sub_old = html[html.index('<div class="sub">'):html.index('<div id="check">')]
    sw = "".join(f'<span style="display:inline-block;width:11px;height:11px;background:{CLASS_COLOURS[k]};border:1px solid #000;margin:0 3px 0 8px;vertical-align:middle"></span>{CLASS_PLAIN[k]}' for k in (1, 2, 3, 4))
    sub_new = ('<div class="sub">Where does each model start its channels relative to the field bracket? Steve\'s mapped heads (orange triangles) and traced colluvial hollows (brown outlines) on the 1 m lidar. '
               'In each hollow the bracket runs from the mapped head down the light-blue path to the toe (black cross). Each model\'s channel position is one marker (shape = model, tick the layers below), '
               f'coloured by its class:{sw}. Pan by dragging, zoom with the wheel or the buttons, click a head for its details (T, u, d, p and the class for every model), click a table row to centre on it. '
               'The Addendum 24 layers (the 12 m method\'s heads, crossings and flow lines) are still here, switched off at the start.</div>\n')
    html = html.replace(sub_old, sub_new)
    data_json = json.dumps(no_nan(data), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = html.replace("__CORE__", core).replace("__PAGE__", page).replace("__DATA__", data_json).replace("__TITLE__", "Tennessee Valley: where each model starts its channels, against the mapped heads and colluvial hollows (Addendum 28)")
    html = html.replace("from the Addendum 24 run", "from the Addendum 24, 27 and 28 runs")
    with open(VIEWER_HTML, "w") as f:
        f.write(html)
    size = os.path.getsize(VIEWER_HTML)
    print(f"wrote {VIEWER_HTML}: {size:,} bytes ({size / 1e6:.2f} MB; cap {SIZE_CAP / 1e6:.2f} MB); variants {len(included)}; models {present} [{time.time() - t0:.0f} s]", flush=True)
    assert size <= SIZE_CAP, size
    assert "md1989" not in html and '"md_heads":[]' in html and "data:image/png" not in html.replace(hs_uri, "")
    dump({"size_bytes": size, "hillshade_jpeg_bytes": hs_bytes, "variants_included": included, "float32_check": chk, "models": present, "n_heads": len(picks), "n_hollows": len(a28["hollows"]),
          "upper_runs": len(runs) // 3, "md1989_absent": True, "class_counts": {k: [int(sum(1 for q in a28["pos"][k] if q[6] == c)) for c in (1, 2, 3, 4)] for k in present}}, out_path("viewer", "build.json"))


if __name__ == "__main__":
    main()
