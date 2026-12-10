/* Addendum 35 viewer page logic (inlined into reports/v2/figures/a35/ttv_heads_map.html by a35_viewer.py). The map, pan, zoom,
   pick panel and pick table of the Addendum 27 page (a27_page.js), carrying only the four current surfaces. Everything shown is
   computed here from the embedded arrays, by the rules of a35_compute.py:
     heads     12 m blocks whose upstream maximum of area x slope2 reaches C while no donor's does, each placed at the block's
               largest-area 1 m cell on the lidar; counted inside the study area;
     network   those cells followed down the lidar's 1 m D8; for the nonlinear split model the cells under its minimum area are
               removed and the heads are the upper ends of what is left;
     distance  flow-path distance on the lidar's 1 m D8: both heads followed down to the first cell their paths share.
   The check compares the heads and the 50 m matches with the Python results embedded beside them. No network, no storage. */
(function () {
  "use strict";
  const A = window.A24;
  const D = JSON.parse(document.getElementById("a35-data").textContent);
  const meta = D.meta;
  const NY = meta.ny, NX = meta.nx, N = NY * NX;
  const picks = D.mapped;
  const X = meta.x_m;
  const $ = (id) => document.getElementById(id);

  // ------------------------------------------------------------------ the lidar's D8 and the shared arrays
  const code = A.decode(D.lidar.code, "u8");
  const inside = A.unpackBits(A.decode(D.lidar.inside_bits, "u8"), N);
  const seed = A.decode(D.lidar.seed, "i32");
  const OFF = new Int32Array(256);
  [[1, 0, 1], [2, 1, 1], [4, 1, 0], [8, 1, -1], [16, 0, -1], [32, -1, -1], [64, -1, 0], [128, -1, 1]].forEach((q) => { OFF[q[0]] = q[1] * NX + q[2]; });
  function recv(c) { const k = code[c]; return k ? c + OFF[k] : -1; }
  function step(c, r) { return (Math.floor(c / NX) === Math.floor(r / NX) || c % NX === r % NX) ? 1.0 : Math.SQRT2; }

  // every mapped head's path down the D8: cell -> [[head index, distance below the head], ...]
  const onPath = new Map();
  picks.forEach((p, j) => {
    let c = p.row * NX + p.col, d = 0.0;
    while (c >= 0) {
      let a = onPath.get(c);
      if (!a) { a = []; onPath.set(c, a); }
      a.push([j, d]);
      const r = recv(c);
      if (r < 0) break;
      d += step(c, r);
      c = r;
    }
  });

  // ------------------------------------------------------------------ one surface: heads, network, distances, matches
  function computeSurface(s) {
    const M = A.decode(s.M, "f64"), Mdon = A.decode(s.Mdon, "f64");
    const C = meta.C;
    const seeds = [];
    for (let k = 0; k < M.length; k++) {
      const m = M[k];
      if (Number.isFinite(m) && m >= C && !(Mdon[k] >= C)) { const sd = seed[k]; if (sd >= 0) seeds.push(sd); }
    }
    let tops = seeds;
    let problems = 0;
    if (s.min_area !== null) {
      // the raw network, then the minimum-area cut and the upper ends of what is left
      const raw = new Uint8Array(N);
      for (const s0 of seeds) { let c = s0; while (c >= 0 && !raw[c]) { raw[c] = 1; c = recv(c); } }
      const cells = A.decode(s.raw_cells, "i32"), area = A.decode(s.raw_area, "f64");
      const keep = new Uint8Array(N), hasDonor = new Uint8Array(N);
      let nRaw = 0;
      for (let i = 0; i < cells.length; i++) { if (!raw[cells[i]]) problems++; else nRaw++; if (area[i] >= s.min_area) keep[cells[i]] = 1; }
      for (let c = 0; c < N; c++) if (raw[c]) nRaw--;
      if (nRaw !== 0) problems++;
      for (let i = 0; i < cells.length; i++) { const c = cells[i]; if (keep[c]) { const r = recv(c); if (r >= 0) hasDonor[r] = 1; } }
      tops = [];
      for (let i = 0; i < cells.length; i++) { const c = cells[i]; if (keep[c] && !hasDonor[c]) tops.push(c); }
    }
    // the network as polylines: each upper end followed down to the first cell already drawn
    const seen = new Uint8Array(N);
    const lines = [];
    let nCells = 0;
    for (const t of tops) {
      if (seen[t]) continue;
      const line = [t];
      seen[t] = 1; nCells++;
      let c = recv(t);
      while (c >= 0) {
        line.push(c);
        if (seen[c]) break;
        seen[c] = 1; nCells++;
        c = recv(c);
      }
      lines.push(Int32Array.from(line));
    }
    const heads = tops.filter((c) => inside[c]);
    const nh = heads.length, nm = picks.length;
    const nearModel = new Float64Array(nh).fill(Infinity), nearMapped = new Float64Array(nm).fill(Infinity), nearIdx = new Int32Array(nm).fill(-1);
    const row = new Float64Array(nm);
    heads.forEach((h, i) => {
      row.fill(Infinity);
      let c = h, d = 0.0;
      while (c >= 0) {
        const a = onPath.get(c);
        if (a) for (const [j, dj] of a) if (row[j] === Infinity) row[j] = d + dj;
        const r = recv(c);
        if (r < 0) break;
        d += step(c, r);
        c = r;
      }
      for (let j = 0; j < nm; j++) {
        if (row[j] < nearModel[i]) nearModel[i] = row[j];
        if (row[j] < nearMapped[j]) { nearMapped[j] = row[j]; nearIdx[j] = i; }
      }
    });
    const within = new Uint8Array(nh), hit = new Uint8Array(nm);
    let nWithin = 0, nHit = 0;
    for (let i = 0; i < nh; i++) if (Math.fround(nearModel[i]) <= X) { within[i] = 1; nWithin++; }
    for (let j = 0; j < nm; j++) if (Math.fround(nearMapped[j]) <= X) { hit[j] = 1; nHit++; }
    return { key: s.key, label: s.label, short: s.short, colour: s.colour, heads, within, hit, nearMapped, nearIdx, lines, nCells, nHeads: nh, nWithin, nHit, problems };
  }
  const surf = D.surfaces.map(computeSurface);

  // ------------------------------------------------------------------ the check against the Python results
  function builtInCheck() {
    const per = {};
    let ok = true;
    D.surfaces.forEach((s, q) => {
      const g = surf[q], e = s.expected;
      const hs = Array.from(g.heads).sort((a, b) => a - b);
      let headsEqual = hs.length === e.heads.length;
      for (let i = 0; headsEqual && i < hs.length; i++) if (hs[i] !== e.heads[i]) headsEqual = false;
      let maxDiff = 0, distOk = true;
      for (let j = 0; j < picks.length; j++) {
        const a = g.nearMapped[j], b = e.near[j];
        if (b === null) { if (a !== Infinity) distOk = false; } else if (a === Infinity) distOk = false; else maxDiff = Math.max(maxDiff, Math.abs(a - b));
      }
      if (maxDiff > 0.01) distOk = false;
      const got = [g.nHeads, g.nHit, g.nWithin], exp = [e.n_heads, e.mapped_hit, e.heads_within];
      const one = headsEqual && distOk && g.problems === 0 && got[0] === exp[0] && got[1] === exp[1] && got[2] === exp[2] && g.nCells === e.n_network_cells;
      per[s.key] = { ok: one, got, expected: exp, headsEqual, maxDistDiff: maxDiff, networkCells: [g.nCells, e.n_network_cells] };
      if (!one) ok = false;
    });
    const el = $("check");
    const txt = D.surfaces.map((s) => `${s.short} ${per[s.key].got.join(" / ")}`).join("; ");
    el.textContent = ok ? `Check: the heads and the 50 m matches computed in this page equal the Python results for all four surfaces (heads / mapped heads hit / heads near a mapped head: ${txt})`
                        : `Check: the page does NOT reproduce the Python results (${D.surfaces.map((s) => `${s.short}: got ${per[s.key].got.join(" / ")}, expected ${per[s.key].expected.join(" / ")}${per[s.key].headsEqual ? "" : ", head cells differ"}`).join("; ")})`;
    el.className = ok ? "ok" : "bad";
    window.__a35_check = { ok, per };
  }

  // ------------------------------------------------------------------ state and layers
  const state = { selected: -1, hover: -1, view: { scale: 0.35, r0: 0, c0: 0 }, layers: {} };
  function rasterLayer(pairs, colour) {
    const cv = document.createElement("canvas");
    cv.width = NX; cv.height = NY;
    const c2 = cv.getContext("2d");
    const img = c2.createImageData(NX, NY);
    const data = img.data;
    for (let i = 0; i < pairs.length; i += 2) {
      const k = (pairs[i] * NX + pairs[i + 1]) * 4;
      data[k] = colour[0]; data[k + 1] = colour[1]; data[k + 2] = colour[2]; data[k + 3] = 255;
    }
    c2.putImageData(img, 0, 0);
    return cv;
  }
  const hsImg = new Image();
  let roadsCv = null;

  // ------------------------------------------------------------------ map drawing
  const canvas = $("map");
  const ctx = canvas.getContext("2d");
  function toScreen(r, c) { const s = state.view.scale; return [(c - state.view.c0) * s, (r - state.view.r0) * s]; }
  function toMap(x, y) { const s = state.view.scale; return [y / s + state.view.r0, x / s + state.view.c0]; }
  function resize() {
    const box = canvas.parentElement.getBoundingClientRect();
    canvas.width = Math.max(300, Math.floor(box.width));
    canvas.height = Math.max(300, Math.floor(window.innerHeight * 0.62));
    draw();
  }
  function fitView() {
    const b = meta.fit;   // the study area with a margin: [r0, r1, c0, c1]
    const s = Math.min(canvas.width / (b[3] - b[2]), canvas.height / (b[1] - b[0]));
    state.view.scale = s;
    state.view.c0 = (b[2] + b[3]) / 2 - canvas.width / s / 2;
    state.view.r0 = (b[0] + b[1]) / 2 - canvas.height / s / 2;
  }
  function tri(x, y, size) { ctx.beginPath(); ctx.moveTo(x, y - size); ctx.lineTo(x - size * 0.9, y + size * 0.7); ctx.lineTo(x + size * 0.9, y + size * 0.7); ctx.closePath(); }
  function draw() {
    const L = state.layers;
    const s = state.view.scale;
    ctx.save();
    ctx.fillStyle = "#e8e8e8";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    const [ox, oy] = toScreen(0, 0);
    ctx.imageSmoothingEnabled = s < 1;
    if (hsImg.complete && hsImg.naturalWidth) ctx.drawImage(hsImg, ox, oy, NX * s, NY * s);
    if (L.roads && roadsCv) ctx.drawImage(roadsCv, ox, oy, NX * s, NY * s);
    if (L.outlines) {
      ctx.lineWidth = 1.2;
      ctx.strokeStyle = "#555";
      for (const poly of D.layers.domain_outline) { ctx.beginPath(); poly.forEach((p, i) => { const [x, y] = toScreen(p[0], p[1]); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }); ctx.stroke(); }
      ctx.strokeStyle = "#000"; ctx.setLineDash([6, 4]); ctx.lineWidth = 1.4;
      ctx.beginPath(); D.layers.md_polygon.forEach((p, i) => { const [x, y] = toScreen(p[0], p[1]); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }); ctx.closePath(); ctx.stroke();
      ctx.setLineDash([]);
    }
    // networks, then heads, one surface at a time
    const every = s >= 1 ? 1 : (s >= 0.5 ? 2 : 4);
    for (const g of surf) {
      if (!L["s_" + g.key]) continue;
      ctx.strokeStyle = g.colour; ctx.lineWidth = Math.max(1.1, Math.min(2.6, s * 1.6));
      ctx.lineJoin = "round";
      ctx.beginPath();
      for (const line of g.lines) {
        const n = line.length;
        for (let i = 0; i < n; i += every) {
          const c = line[i];
          const [x, y] = toScreen(Math.floor(c / NX) + 0.5, c % NX + 0.5);
          if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
        }
        if ((n - 1) % every) { const c = line[n - 1]; const [x, y] = toScreen(Math.floor(c / NX) + 0.5, c % NX + 0.5); ctx.lineTo(x, y); }
      }
      ctx.stroke();
    }
    for (const g of surf) {
      if (!L["s_" + g.key]) continue;
      g.heads.forEach((h, i) => {
        const [x, y] = toScreen(Math.floor(h / NX) + 0.5, h % NX + 0.5);
        ctx.beginPath(); ctx.arc(x, y, s < 0.6 ? 3.5 : 5, 0, 2 * Math.PI);
        if (g.within[i]) { ctx.fillStyle = g.colour; ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 1; ctx.stroke(); }
        else { ctx.strokeStyle = "#fff"; ctx.lineWidth = 3.2; ctx.stroke(); ctx.strokeStyle = g.colour; ctx.lineWidth = 1.8; ctx.stroke(); }
      });
    }
    // the selected mapped head joined to its nearest head of each surface shown
    if (state.selected >= 0) {
      const p = picks[state.selected];
      const [x1, y1] = toScreen(p.row + 0.5, p.col + 0.5);
      for (const g of surf) {
        if (!L["s_" + g.key]) continue;
        const i = g.nearIdx[state.selected];
        if (i < 0) continue;
        const h = g.heads[i];
        const [x2, y2] = toScreen(Math.floor(h / NX) + 0.5, h % NX + 0.5);
        ctx.strokeStyle = g.colour; ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); ctx.setLineDash([]);
      }
    }
    if (L.picks) {
      picks.forEach((p, i) => {
        const [x, y] = toScreen(p.row + 0.5, p.col + 0.5);
        tri(x, y, i === state.selected ? 10 : 7);
        ctx.fillStyle = "#ff7f0e"; ctx.fill(); ctx.strokeStyle = i === state.selected ? "#fff" : "#000"; ctx.lineWidth = i === state.selected ? 2 : 0.8; ctx.stroke();
        if (s >= 1.2 || i === state.selected) { ctx.fillStyle = "#000"; ctx.font = "11px sans-serif"; ctx.fillText(String(p.id), x + 9, y - 6); }
      });
    }
    if (state.hover >= 0) {
      const p = picks[state.hover];
      const [x, y] = toScreen(p.row + 0.5, p.col + 0.5);
      ctx.font = "12px sans-serif";
      const txt = `mapped head ${p.id}`;
      const w = ctx.measureText(txt).width + 8;
      ctx.fillStyle = "rgba(255,255,255,0.9)"; ctx.fillRect(x + 10, y - 26, w, 18);
      ctx.strokeStyle = "#000"; ctx.lineWidth = 0.8; ctx.strokeRect(x + 10, y - 26, w, 18);
      ctx.fillStyle = "#000"; ctx.fillText(txt, x + 14, y - 13);
    }
    // scale bar and north arrow
    const candidates = [50, 100, 200, 250, 500, 1000, 2000];
    let barM = candidates[0];
    for (const c of candidates) if (c * s <= canvas.width * 0.25) barM = c;
    const bx = 16, by = canvas.height - 22;
    ctx.fillStyle = "rgba(255,255,255,0.85)"; ctx.fillRect(bx - 6, by - 20, barM * s + 12, 32);
    ctx.fillStyle = "#000"; ctx.fillRect(bx, by, barM * s, 4);
    ctx.font = "11px sans-serif"; ctx.fillText(`${barM} m`, bx, by - 6);
    const ax = canvas.width - 30, ay = 44;
    ctx.fillStyle = "rgba(255,255,255,0.85)"; ctx.fillRect(ax - 16, ay - 36, 32, 50);
    ctx.strokeStyle = "#000"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(ax, ay - 24); ctx.stroke();
    ctx.fillStyle = "#000"; ctx.beginPath(); ctx.moveTo(ax, ay - 30); ctx.lineTo(ax - 5, ay - 20); ctx.lineTo(ax + 5, ay - 20); ctx.closePath(); ctx.fill();
    ctx.font = "bold 11px sans-serif"; ctx.fillText("N", ax - 4, ay + 12);
    ctx.restore();
  }

  // ------------------------------------------------------------------ interaction (as the Addendum 27 page)
  let drag = null;
  canvas.addEventListener("mousedown", (e) => { drag = { x: e.clientX, y: e.clientY, r0: state.view.r0, c0: state.view.c0, moved: false }; });
  window.addEventListener("mousemove", (e) => {
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
      state.view.c0 = drag.c0 - dx / state.view.scale;
      state.view.r0 = drag.r0 - dy / state.view.scale;
      draw();
    }
  });
  window.addEventListener("mouseup", (e) => {
    if (!drag) return;
    const wasDrag = drag.moved;
    drag = null;
    if (!wasDrag && e.target === canvas) {
      const rect = canvas.getBoundingClientRect();
      const i = nearestPick(e.clientX - rect.left, e.clientY - rect.top, 12);
      if (i >= 0) { state.selected = i; showPanel(i); } else { state.selected = -1; hidePanel(); }
      fillTable();
      draw();
    }
  });
  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const i = nearestPick(e.clientX - rect.left, e.clientY - rect.top, 10);
    if (i !== state.hover) { state.hover = i; canvas.style.cursor = i >= 0 ? "pointer" : "grab"; draw(); }
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    zoomAt(e.clientX - rect.left, e.clientY - rect.top, e.deltaY < 0 ? 1.2 : 1 / 1.2);
  }, { passive: false });
  function zoomAt(x, y, f) {
    const [r, c] = toMap(x, y);
    state.view.scale = Math.max(0.05, Math.min(12, state.view.scale * f));
    state.view.r0 = r - y / state.view.scale;
    state.view.c0 = c - x / state.view.scale;
    draw();
  }
  function nearestPick(x, y, px) {
    if (!state.layers.picks) return -1;
    let best = -1, bd = px;
    picks.forEach((p, i) => { const [sx, sy] = toScreen(p.row + 0.5, p.col + 0.5); const d = Math.hypot(sx - x, sy - y); if (d < bd) { bd = d; best = i; } });
    return best;
  }
  function centreOn(i) {
    const p = picks[i];
    if (state.view.scale < 1.5) state.view.scale = 1.5;
    state.view.r0 = p.row - canvas.height / 2 / state.view.scale;
    state.view.c0 = p.col - canvas.width / 2 / state.view.scale;
    state.selected = i;
    showPanel(i);
    fillTable();
    draw();
  }
  $("zoom-in").addEventListener("click", () => zoomAt(canvas.width / 2, canvas.height / 2, 1.4));
  $("zoom-out").addEventListener("click", () => zoomAt(canvas.width / 2, canvas.height / 2, 1 / 1.4));
  $("zoom-fit").addEventListener("click", () => { fitView(); draw(); });

  // ------------------------------------------------------------------ panel
  function distText(d) { return d === Infinity ? "no shared flow path" : `${d.toFixed(1)} m`; }
  function showPanel(i) {
    const p = picks[i];
    const rows = [["mapped head", String(p.id)], ["coordinates of its cell (EPSG:6339)", `${(meta.x0 + p.col + 0.5).toFixed(1)} E, ${(meta.y1 - p.row - 0.5).toFixed(1)} N`]];
    for (const g of surf) rows.push([`${g.short}: flow-path distance to its nearest head`, `${distText(g.nearMapped[i])}; ${g.hit[i] ? "hit" : "not hit"} at ${X} m`]);
    $("panel-body").innerHTML = rows.map((r) => `<tr><th>${r[0]}</th><td>${r[1]}</td></tr>`).join("");
    $("panel").style.display = "block";
  }
  function hidePanel() { $("panel").style.display = "none"; }
  $("panel-close").addEventListener("click", () => { state.selected = -1; hidePanel(); fillTable(); draw(); });

  // ------------------------------------------------------------------ table
  let sortKey = "id", sortDir = 1;
  const cols = [["id", "mapped head"]].concat(surf.map((g) => ["d_" + g.key, `${g.short}: distance to its nearest head (m)`])).concat([["n_hit", `surfaces that hit it at ${X} m`]]);
  function rowData(i) {
    const r = { id: picks[i].id, i, n_hit: 0 };
    for (const g of surf) { r["d_" + g.key] = g.nearMapped[i]; r["h_" + g.key] = g.hit[i]; r.n_hit += g.hit[i]; }
    return r;
  }
  function fillTable() {
    const rows = picks.map((_, i) => rowData(i));
    rows.sort((a, b) => { const x = a[sortKey], y = b[sortKey]; return (x < y ? -1 : x > y ? 1 : 0) * sortDir; });
    const thead = cols.map((c) => `<th data-k="${c[0]}">${c[1]}${c[0] === sortKey ? (sortDir > 0 ? " ▲" : " ▼") : ""}</th>`).join("");
    const body = rows.map((r) => `<tr data-i="${r.i}" class="${r.i === state.selected ? "sel" : ""}">` + cols.map((c) => {
      const v = r[c[0]];
      if (c[0].startsWith("d_")) return `<td class="${r["h_" + c[0].slice(2)] ? "hit" : ""}">${v === Infinity ? "no shared path" : v.toFixed(1)}</td>`;
      return `<td>${v}</td>`;
    }).join("") + "</tr>").join("");
    $("pick-table").innerHTML = `<thead><tr>${thead}</tr></thead><tbody>${body}</tbody>`;
    $("pick-table").querySelectorAll("th").forEach((th) => th.addEventListener("click", () => { const k = th.dataset.k; if (k === sortKey) sortDir = -sortDir; else { sortKey = k; sortDir = 1; } fillTable(); }));
    $("pick-table").querySelectorAll("tbody tr").forEach((tr) => tr.addEventListener("click", () => centreOn(Number(tr.dataset.i))));
  }
  $("copy-csv").addEventListener("click", () => {
    const head = ["mapped_head"].concat(surf.map((g) => `${g.key}_distance_m,${g.key}_hit_at_${X}m`)).join(",");
    const lines = picks.map((p, i) => [p.id].concat(surf.map((g) => `${g.nearMapped[i] === Infinity ? "" : g.nearMapped[i].toFixed(1)},${g.hit[i]}`)).join(","));
    const csv = [head].concat(lines).join("\n");
    const msg = $("copy-msg");
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(csv).then(() => { msg.textContent = "copied"; }, (err) => { msg.textContent = "the browser refused the clipboard: " + err; });
    } else { msg.textContent = "no clipboard API in this browser"; }
  });

  // ------------------------------------------------------------------ start
  document.querySelectorAll("input.layer").forEach((cb) => { state.layers[cb.dataset.layer] = cb.checked; cb.addEventListener("change", () => { state.layers[cb.dataset.layer] = cb.checked; draw(); }); });
  window.addEventListener("resize", resize);
  roadsCv = rasterLayer(A.decode(D.layers.roads, "u16"), [120, 90, 60]);
  $("counts").innerHTML = surf.map((g) => `<span class="sw" style="background:${g.colour}"></span><strong>${g.short}</strong>: heads ${g.nHeads}, hit ${(g.nHit / picks.length).toFixed(2)} (${g.nHit} of ${picks.length} mapped heads), accuracy ${(g.nWithin / g.nHeads).toFixed(2)} (${g.nWithin} of its heads)`).join("<br>");
  hsImg.onload = () => { draw(); };
  hsImg.src = D.hillshade;
  resize();
  fitView();
  builtInCheck();
  fillTable();
  draw();
  window.__a35 = { state, centreOn, surf, draw, selectPick: (id) => { const i = picks.findIndex((p) => p.id === id); if (i >= 0) centreOn(i); } };
})();
