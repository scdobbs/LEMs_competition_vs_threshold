#!/usr/bin/env python3
"""Addendum 29, directive section 8: render the rebuilt viewer (a29_ttv_hollows.html) in headless Chromium (Playwright, inside the Microsoft Playwright
container on a compute node), at 1400 x 900 and 400 x 800, default view and with one matched pick selected; record the
console (must be free of errors), the built-in check and the live counts; exercise the threshold buttons, the tolerance,
the variant selector, the CSV button, the threshold switch of the model channel starts and the pilot layers. Screenshots to the figures directory; results to a JSON file.
usage: a29_playwright_test.py <viewer.html> <figure dir> <out.json>
"""
from __future__ import annotations

import json
import os
import sys
import time


def main() -> None:
    html, figdir, outp = sys.argv[1], sys.argv[2], sys.argv[3]
    from playwright.sync_api import sync_playwright
    os.makedirs(figdir, exist_ok=True)
    out: dict = {"html": html, "size_bytes": os.path.getsize(html), "views": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage"])
        out["browser"] = browser.version
        out["container"] = os.environ.get("APPTAINER_NAME") or os.environ.get("SINGULARITY_NAME") or "unknown"
        for w, h in ((1400, 900), (400, 800)):
            page = browser.new_page(viewport={"width": w, "height": h})
            errors: list[str] = []
            warnings: list[str] = []
            requests: list[str] = []
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else (warnings.append(m.text) if m.type == "warning" else None))
            page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            page.on("request", lambda r: requests.append(r.url))
            page.goto("file://" + os.path.abspath(html))
            try:
                page.wait_for_function("window.__a24_check !== undefined", timeout=120000)
            except Exception as exc:  # record what the page said, then stop
                out["views"][f"{w}x{h}"] = {"failed": str(exc)[:300], "console_errors": errors, "console_warnings": warnings, "check_text": page.inner_text("#check") if page.query_selector("#check") else None,
                                            "title": page.title(), "has_data": page.evaluate("!!document.getElementById('a24-data')"), "has_core": page.evaluate("typeof window.A24")}
                page.screenshot(path=os.path.join(figdir, f"a29_viewer_{w}x{h}_failed.png"))
                out["pass"] = False
                with open(outp, "w") as f:
                    json.dump(out, f, indent=1)
                print(json.dumps(out["views"][f"{w}x{h}"])[:2000])
                sys.exit(1)
            page.wait_for_timeout(1500)
            rec: dict = {"check": page.evaluate("window.__a24_check"), "check_text": page.inner_text("#check"), "counts_default": page.inner_text("#counts")}
            page.screenshot(path=os.path.join(figdir, f"a29_viewer_{w}x{h}_default.png"))
            # select the first matched pick (in table order) and screenshot
            i = page.evaluate("(() => { const r = window.__a24.getRes(); return r.pickMatch.findIndex(m => m); })()")
            rec["selected_index"] = i
            page.evaluate(f"window.__a24.centreOn({i})")
            page.wait_for_timeout(600)
            rec["selected_pick_id"] = page.evaluate(f"JSON.parse(document.getElementById('a24-data').textContent).picks[{i}].id")
            rec["panel_visible"] = page.evaluate("document.getElementById('panel').style.display === 'block'")
            page.screenshot(path=os.path.join(figdir, f"a29_viewer_{w}x{h}_pick.png"))
            # exercise the controls
            page.click("#thr-self")
            page.wait_for_timeout(300)
            rec["counts_self"] = page.inner_text("#counts")
            page.evaluate("(() => { const t = document.getElementById('tol'); t.value = 40; t.dispatchEvent(new Event('input')); })()")
            page.wait_for_timeout(300)
            rec["counts_tol40"] = page.inner_text("#counts")
            keys = page.evaluate("Array.from(document.getElementById('variant').options).map(o => o.value)")
            rec["variant_keys"] = keys
            if len(keys) > 1:
                page.select_option("#variant", keys[1])
                page.wait_for_timeout(600)
                rec["counts_variant_2"] = page.inner_text("#counts")
                page.select_option("#variant", keys[0])
                page.wait_for_timeout(300)
            page.click("#thr-field")
            page.evaluate("(() => { const t = document.getElementById('tol'); t.value = 25; t.dispatchEvent(new Event('input')); })()")
            page.wait_for_timeout(300)
            rec["counts_back_to_default"] = page.inner_text("#counts")
            page.click("#copy-csv")
            page.wait_for_timeout(500)
            rec["copy_message"] = page.inner_text("#copy-msg")
            # sort the table by a column and click a row
            page.click("#pick-table th[data-k='lateral2000']")
            page.wait_for_timeout(200)
            page.click("#pick-table tbody tr:nth-child(3)")
            page.wait_for_timeout(300)
            rec["panel_after_row_click"] = page.evaluate("document.getElementById('panel').style.display === 'block'")
            rec["a27"] = page.evaluate("window.__a27")
            rec["a28"] = page.evaluate("window.__a28")
            rec["a29"] = page.evaluate("(() => { const a = Object.assign({}, window.__a29); a.thr = a.thr(); return a; })()")
            rec["layers_default_on"] = page.evaluate("Array.from(document.querySelectorAll('input.layer')).filter(c => c.checked).map(c => c.dataset.layer)")
            rec["md1989_in_page"] = page.evaluate("document.documentElement.outerHTML.includes('md1989')")
            rec["n_images"] = page.evaluate("document.images.length")
            for lay in rec["a28"]["models"]:
                page.evaluate(f"(() => {{ const c = document.querySelector(\"input[data-layer='a28_{lay}']\"); if (!c.checked) c.click(); }})()")
            page.evaluate("window.__a24.selectPick(66)")
            page.wait_for_timeout(500)
            body = page.evaluate("document.getElementById('panel-body').innerText")
            rec["panel_has_bracket_rows"] = ("channel start" in body) and ("toe distance T" in body) and ("class" in body) and ("upper hollow" in body) and ("geometric version" in body) and ("Addendum 28 strip" in body) and ("Δ against the real landscape" in body)
            rec["panel_new_head_note"] = "added in version 2" in body
            page.evaluate("document.getElementById('map').scrollIntoView({block: 'start'})")
            page.wait_for_timeout(300)
            page.screenshot(path=os.path.join(figdir, f"a29_viewer_{w}x{h}_all_models.png"))
            # the threshold switch: the three models' classes change, the panel says which threshold each row uses
            page.select_option("#a29-thr", "C_self")
            page.wait_for_timeout(500)
            rec["thr_after_switch"] = page.evaluate("window.__a29.thr()")
            body2 = page.evaluate("document.getElementById('panel-body').innerText")
            rec["panel_says_cself"] = ("self-calibrated threshold" in body2) and ("not run at the self-calibrated one" in body2)
            page.screenshot(path=os.path.join(figdir, f"a29_viewer_{w}x{h}_cself.png"))
            page.select_option("#a29-thr", "C_star")
            # the pilot layers and the two comparison layers, on head 28
            for lay in ("a29_clip", "a29_gain", "a29_lost", "a29_UG", "a29_strip"):
                page.evaluate(f"(() => {{ const c = document.querySelector(\"input[data-layer='{lay}']\"); if (!c.checked) c.click(); }})()")
            for lay in rec["a28"]["models"]:
                page.evaluate(f"(() => {{ const c = document.querySelector(\"input[data-layer='a28_{lay}']\"); if (c.checked && '{lay}' !== 'OBS') c.click(); }})()")
            page.evaluate("window.__a24.selectPick(28)")
            page.wait_for_timeout(500)
            page.evaluate("document.getElementById('map').scrollIntoView({block: 'start'})")
            page.wait_for_timeout(300)
            page.screenshot(path=os.path.join(figdir, f"a29_viewer_{w}x{h}_head28_layers.png"))
            page.evaluate("window.__a24.selectPick(1)")
            page.wait_for_timeout(400)
            rec["console_errors"] = errors
            rec["console_warnings"] = warnings
            rec["network_requests_other_than_the_file"] = [u for u in requests if not u.startswith("file://")]
            out["views"][f"{w}x{h}"] = rec
            page.close()
        browser.close()
    out["pass"] = all(not v["console_errors"] and v["check"]["ok"] and v["a28"]["nHollows"] == 67 and v["a28"]["nPicks"] == 67 and v["a28"]["nToes"] == 67 and v["panel_has_bracket_rows"]
                      and v["panel_new_head_note"] and not v["md1989_in_page"] and "a27_axes" not in v["layers_default_on"] and v["a29"]["nLines"] == 67 and v["a29"]["mdChannels"] == 0 and v["a29"]["mdHeads"] == 0
                      and not v["a29"]["hasRule2"] and sorted(v["a29"]["cselfModels"]) == ["NL1", "OBS", "SCF"] and v["thr_after_switch"] == "C_self" and v["panel_says_cself"]
                      and "a29_UL" in v["layers_default_on"] and "a29_UG" not in v["layers_default_on"] and "a29_strip" not in v["layers_default_on"] and "a29_clip" not in v["layers_default_on"] and not v["network_requests_other_than_the_file"] for v in out["views"].values())
    with open(outp, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: (v["check"], len(v["console_errors"]), v["copy_message"]) for k, v in out["views"].items()} | {"pass": out["pass"], "browser": out["browser"]} if sys.version_info >= (3, 9) else {"pass": out["pass"], "browser": out["browser"]}))
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
