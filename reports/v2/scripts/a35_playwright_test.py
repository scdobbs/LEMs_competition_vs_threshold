#!/usr/bin/env python3
"""Addendum 35: render the heads map (ttv_heads_map.html) in headless Chromium (Playwright, inside the Microsoft Playwright
container on a compute node) at 1400 x 900 and 400 x 800. Records the console (must be free of errors), the page's own check (the
heads and the 50 m matches of all four surfaces against the Python results), and compares the page's numbers with build.json a
second time from outside the page. Exercises the surface toggles, a click on a mapped head, the table sort, a row click, the
zoom buttons, a drag and the CSV button. Screenshots to the figure directory; results to a JSON file.
usage: a35_playwright_test.py <viewer.html> <build.json> <figure dir> <out.json>
"""
from __future__ import annotations

import json
import os
import sys
import time

KEYS = ("LID", "AD", "LS71", "NL71")


def main() -> None:
    html, build, figdir, outp = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    from playwright.sync_api import sync_playwright
    os.makedirs(figdir, exist_ok=True)
    with open(build) as f:
        expected = json.load(f)["expected"]
    out: dict = {"html": html, "size_bytes": os.path.getsize(html), "expected": expected, "views": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage"])
        out["browser"] = browser.version
        for w, h in ((1400, 900), (400, 800)):
            page = browser.new_page(viewport={"width": w, "height": h})
            errors: list[str] = []
            warnings: list[str] = []
            requests: list[str] = []
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else (warnings.append(m.text) if m.type == "warning" else None))
            page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            page.on("request", lambda r: requests.append(r.url))
            t0 = time.time()
            page.goto("file://" + os.path.abspath(html))
            try:
                page.wait_for_function("window.__a35_check !== undefined && window.__a35 !== undefined", timeout=180000)
            except Exception as exc:  # record what the page said, then stop
                out["views"][f"{w}x{h}"] = {"failed": str(exc)[:300], "console_errors": errors, "console_warnings": warnings, "check_text": page.inner_text("#check") if page.query_selector("#check") else None}
                page.screenshot(path=os.path.join(figdir, f"viewer_{w}x{h}_failed.png"))
                out["pass"] = False
                with open(outp, "w") as f:
                    json.dump(out, f, indent=1)
                print(json.dumps(out["views"][f"{w}x{h}"])[:3000])
                sys.exit(1)
            rec: dict = {"load_s": round(time.time() - t0, 1), "check": page.evaluate("window.__a35_check"), "check_text": page.inner_text("#check"), "counts": page.inner_text("#counts")}
            page.wait_for_timeout(1500)
            got = page.evaluate("Object.fromEntries(window.__a35.surf.map(g => [g.key, [g.nHeads, g.nHit, g.nWithin]]))")
            rec["page_numbers"] = got
            rec["page_equals_build_json"] = all(got[k] == expected[k] for k in KEYS)
            rec["layers_listed"] = page.evaluate("Array.from(document.querySelectorAll('input.layer')).map(c => c.dataset.layer)")
            page.screenshot(path=os.path.join(figdir, f"viewer_{w}x{h}_default.png"))
            # every surface on, then one at a time
            for k in KEYS:
                page.evaluate(f"(() => {{ const c = document.querySelector(\"input[data-layer='s_{k}']\"); if (!c.checked) c.click(); }})()")
            page.wait_for_timeout(400)
            page.screenshot(path=os.path.join(figdir, f"viewer_{w}x{h}_all_surfaces.png"))
            for k in KEYS:
                for q in KEYS:
                    page.evaluate(f"(() => {{ const c = document.querySelector(\"input[data-layer='s_{q}']\"); if (c.checked !== {'true' if q == k else 'false'}) c.click(); }})()")
                page.wait_for_timeout(300)
                if w == 1400:
                    page.screenshot(path=os.path.join(figdir, f"viewer_{w}x{h}_{k}.png"))
            # click a mapped head on the canvas: the first one the real landscape hits, found through its screen position
            page.evaluate("document.getElementById('map').scrollIntoView({block: 'start'})")
            page.click("#zoom-fit")
            page.wait_for_timeout(200)
            pos = page.evaluate("""(() => { const D = JSON.parse(document.getElementById('a35-data').textContent); const s = window.__a35.state.view; const g = window.__a35.surf[0];
                                  const r = document.getElementById('map').getBoundingClientRect();
                                  for (let i = 0; i < D.mapped.length; i++) { if (!g.hit[i]) continue; const p = D.mapped[i]; const x = (p.col + 0.5 - s.c0) * s.scale, y = (p.row + 0.5 - s.r0) * s.scale;
                                    if (x > 50 && x < r.width - 50 && y > 20 && y < r.height - 50 && r.top + y < window.innerHeight - 5) return [r.left + x, r.top + y, i]; }
                                  return null; })()""")
            assert pos is not None, "no mapped head hit by the real landscape is on the visible canvas"
            i = pos[2]
            rec["clicked_index"] = i
            page.mouse.click(pos[0], pos[1])
            page.wait_for_timeout(400)
            rec["panel_visible_after_click"] = page.evaluate("document.getElementById('panel').style.display === 'block'")
            rec["selected_after_click"] = page.evaluate("window.__a35.state.selected")
            rec["panel_text"] = page.inner_text("#panel-body")
            rec["panel_rows_for_four_surfaces"] = all(s in rec["panel_text"] for s in ("Real landscape", "AD model", "Linear split model", "Nonlinear split model"))
            rec["panel_says_hit"] = "; hit at 50 m" in rec["panel_text"]
            page.screenshot(path=os.path.join(figdir, f"viewer_{w}x{h}_pick.png"))
            # the table: 67 rows, sort by a distance column, click a row
            rec["table_rows"] = page.evaluate("document.querySelectorAll('#pick-table tbody tr').length")
            rec["table_columns"] = page.evaluate("Array.from(document.querySelectorAll('#pick-table th')).map(t => t.textContent)")
            page.click("#pick-table th[data-k='d_NL71']")
            page.wait_for_timeout(200)
            first = page.evaluate("Number(document.querySelector('#pick-table tbody tr').dataset.i)")
            rec["sorted_first_is_nearest"] = page.evaluate(f"(() => {{ const g = window.__a35.surf[3]; return g.nearMapped[{first}] === Math.min(...g.nearMapped); }})()")
            page.click("#pick-table tbody tr:nth-child(3)")
            page.wait_for_timeout(300)
            rec["selected_after_row_click"] = page.evaluate("window.__a35.state.selected")
            rec["row_click_selects_that_row"] = page.evaluate("(() => { const tr = document.querySelector('#pick-table tbody tr.sel'); return tr !== null && Number(tr.dataset.i) === window.__a35.state.selected; })()")
            # zoom and pan
            s0 = page.evaluate("window.__a35.state.view.scale")
            page.click("#zoom-in")
            s1 = page.evaluate("window.__a35.state.view.scale")
            page.click("#zoom-out")
            page.click("#zoom-fit")
            c_before = page.evaluate("window.__a35.state.view.c0")
            box = page.evaluate("(() => { const r = document.getElementById('map').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
            page.mouse.move(box[0] + box[2] / 2, box[1] + box[3] / 2)
            page.mouse.down()
            page.mouse.move(box[0] + box[2] / 2 - 60, box[1] + box[3] / 2 - 20, steps=4)
            page.mouse.up()
            c_after = page.evaluate("window.__a35.state.view.c0")
            page.mouse.move(box[0] + box[2] / 2, box[1] + box[3] / 2)
            s_before_wheel = page.evaluate("window.__a35.state.view.scale")
            page.mouse.wheel(0, -300)
            page.wait_for_timeout(200)
            s2 = page.evaluate("window.__a35.state.view.scale")
            rec["zoom_in_works"] = bool(s1 > s0)
            rec["drag_pans"] = bool(c_after > c_before)
            rec["wheel_zooms"] = bool(s2 > s_before_wheel)
            page.click("#copy-csv")
            page.wait_for_timeout(500)
            rec["copy_message"] = page.inner_text("#copy-msg")
            rec["old_controls_absent"] = page.evaluate("['thr', 'tol', 'variant', 'flow-area', 'profile'].every(id => document.getElementById(id) === null)")
            rec["console_errors"] = errors
            rec["console_warnings"] = warnings
            rec["network_requests_other_than_the_file"] = [u for u in requests if not u.startswith("file://") and not u.startswith("data:")]
            out["views"][f"{w}x{h}"] = rec
            page.close()
        browser.close()
    need = ("page_equals_build_json", "panel_visible_after_click", "panel_rows_for_four_surfaces", "panel_says_hit", "sorted_first_is_nearest", "row_click_selects_that_row", "zoom_in_works", "drag_pans", "wheel_zooms",
            "old_controls_absent")
    out["pass"] = all(not v["console_errors"] and v["check"]["ok"] and all(v["check"]["per"][k]["ok"] for k in KEYS) and v["table_rows"] == 67 and v["selected_after_click"] == v["clicked_index"]
                      and not v["network_requests_other_than_the_file"] and all(v[q] for q in need) for v in out["views"].values())
    with open(outp, "w") as f:
        json.dump(out, f, indent=1)
    summary = {k: {"check_ok": v["check"]["ok"], "numbers": v["page_numbers"], "errors": v["console_errors"], "load_s": v["load_s"], "copy": v["copy_message"], **{q: v[q] for q in need}} for k, v in out["views"].items()}
    summary.update({"pass": out["pass"], "browser": out["browser"], "size_bytes": out["size_bytes"]})   # no dict union: the container's Python is 3.8
    print(json.dumps(summary, indent=1))
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
