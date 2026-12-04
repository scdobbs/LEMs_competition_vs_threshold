/* Addendum 29 viewer page logic (inlined into a29_ttv_hollows.html by a29_viewer.py): the Addendum 28 page with the head line of each hollow, the
   new upper hollow (flow version filled, geometric version as an outline), the Addendum 28 strip, each model's channel position with the
   Addendum 29 classes at the field threshold or at the self-calibrated one, the cells at the slope limit on the nonlinear model's own
   first-pass network, and the channel cells that network gained and lost (D.a28 holds all of it). The built-in check still uses the 64
   version-1 picks of Addendum 23 (D.check_picks). No network, no storage, no dialogs. */
(function () {
  "use strict";
  const A = window.A24;
  const D = JSON.parse(document.getElementById("a24-data").textContent);
  const meta = D.meta;
  const NY = meta.ny, NX = meta.nx;
  const picks = D.picks;
  const $ = (id) => document.getElementById(id);

  // ------------------------------------------------------------------ state
  const state = { variant: meta.base_key, C: meta.C_field, tol: meta.tol_default, flowArea: 2000, selected: -1, hover: -1,
                  view: { scale: 0.35, r0: 0, c0: 0 }, layers: {}, thr29: "C_star" };
  const varCache = {};
  function variant(key) {
    if (varCache[key]) return varCache[key];
    const v = D.variants[key];
    const n = v.nbr * v.nbc;
    const obj = { key, b: v.b, off: v.off, routing: v.routing, plain: v.plain, nbr: v.nbr, nbc: v.nbc, C_self: v.C_self, pickRC: v.pickRC, pickT: v.pickT, pickA: v.pickA, prof: v.prof,
                  recv: A.decode(v.recv, "i32"), T: A.decode(v.T, "f32"), M: A.decode(v.M, v.M_kind || "f32"), A: A.decode(v.A, "f32"), inside: A.unpackBits(A.decode(v.inside_bits, "u8"), n) };
    obj.Mdon = A.computeMdon(obj.M, obj.recv);
    varCache[key] = obj;
    return obj;
  }
  function centre(v, R, C) { return [v.off + v.b * R + Math.floor(v.b / 2), v.off + v.b * C + Math.floor(v.b / 2)]; }

  // ------------------------------------------------------------------ results
  let res = null;
  function recompute() {
    const v = variant(state.variant);
    const cells = A.headCells(v.M, v.Mdon, v.inside, state.C);
    const heads = cells.map((k) => centre(v, Math.floor(k / v.nbc), k % v.nbc));
    const mapped = picks.map((p) => [p.row, p.col]);
    const mt = A.matchHeads(mapped, heads, state.tol);
    const pickMatch = new Array(picks.length).fill(null);
    for (const [i, j, d] of mt.pairs) pickMatch[i] = { head: heads[j], dist: d, j };
    const cross = picks.map((p) => {
      const pr = v.prof[p.id];
      if (!pr) return null;
      const cr = A.crossing(pr.M, pr.dist, pr.ipick, state.C);
      return cr.found ? { i: cr.i, signed: cr.signed, cells: pr.cells, ipick: pr.ipick } : { i: -1, signed: null, cells: pr.cells, ipick: pr.ipick };
    });
    res = { v, heads, mt, pickMatch, cross, cells };
    $("counts").textContent = `heads ${mt.nHeads} · matched ${mt.nMatched} · missed ${mt.nMissed} · extra ${mt.nExtra} · share found ${mt.shareFound.toFixed(2)} · share real ${(mt.shareReal || 0).toFixed(2)} · threshold ${state.C.toFixed(0)} m² · tolerance ${state.tol} m · ${v.plain}`;
    draw();
    fillTable();
    if (state.selected >= 0) showPanel(state.selected);
  }

  // ------------------------------------------------------------------ built-in check
  function builtInCheck() {
    const v = variant(meta.base_key);
    const cells = A.headCells(v.M, v.Mdon, v.inside, meta.C_field);
    const heads = cells.map((k) => centre(v, Math.floor(k / v.nbc), k % v.nbc));
    const mt = A.matchHeads(D.check_picks, heads, 25);
    const got = [mt.nHeads, mt.nMatched, mt.nExtra];
    const exp = meta.a23_expected;
    const ok = got[0] === exp[0] && got[1] === exp[1] && got[2] === exp[2];
    const el = $("check");
    el.textContent = ok ? `Check: matches Addendum 23 (${exp.join(" / ")})` : `Check: does NOT match Addendum 23 (expected ${exp.join(" / ")}, got ${got.join(" / ")})`;
    el.className = ok ? "ok" : "bad";
    window.__a24_check = { ok, got, expected: exp };
  }

  // ------------------------------------------------------------------ raster layers (offscreen canvases at 1 px per metre)
  function rasterLayer(pairs, colour) {
    const cv = document.createElement("canvas");
    cv.width = NX; cv.height = NY;
    const ctx = cv.getContext("2d");
    const img = ctx.createImageData(NX, NY);
    const data = img.data;
    for (let i = 0; i < pairs.length; i += 2) {
      const r = pairs[i], c = pairs[i + 1];
      const k = (r * NX + c) * 4;
      data[k] = colour[0]; data[k + 1] = colour[1]; data[k + 2] = colour[2]; data[k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return cv;
  }
  function runLayer(runs, colour) {
    const cv = document.createElement("canvas");
    cv.width = NX; cv.height = NY;
    const c2 = cv.getContext("2d");
    c2.fillStyle = colour;
    for (let i = 0; i < runs.length; i += 3) c2.fillRect(runs[i + 1], runs[i], runs[i + 2] - runs[i + 1], 1);
    return cv;
  }
  const hsImg = new Image();
  let roadsCv = null, axesCv = null, ulCv = null, ugCv = null, stripCv = null, clipCv = null, gainCv = null, lostCv = null;
  function posOf(key) { const B = D.a28; return (state.thr29 === "C_self" && B.pos_cself[key]) ? B.pos_cself[key] : B.pos[key]; }
  const mdChannels = A.decode(D.layers.md_channels, "f32");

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
    const s = Math.min(canvas.width / NX, canvas.height / NY);
    state.view.scale = s;
    state.view.c0 = (NX - canvas.width / s) / 2;
    state.view.r0 = (NY - canvas.height / s) / 2;
  }
  function tri(x, y, size) { ctx.beginPath(); ctx.moveTo(x, y - size); ctx.lineTo(x - size * 0.9, y + size * 0.7); ctx.lineTo(x + size * 0.9, y + size * 0.7); ctx.closePath(); }
  function a27Marker(shape, x, y, r) {
    ctx.beginPath();
    if (shape === "square") ctx.rect(x - r, y - r, 2 * r, 2 * r);
    else if (shape === "diamond") { ctx.moveTo(x, y - r * 1.3); ctx.lineTo(x + r * 1.3, y); ctx.lineTo(x, y + r * 1.3); ctx.lineTo(x - r * 1.3, y); ctx.closePath(); }
    else if (shape === "down") { ctx.moveTo(x, y + r * 1.2); ctx.lineTo(x - r * 1.1, y - r * 0.9); ctx.lineTo(x + r * 1.1, y - r * 0.9); ctx.closePath(); }
    else if (shape === "plus") { const w = r * 0.45; ctx.rect(x - r * 1.2, y - w, 2.4 * r, 2 * w); ctx.rect(x - w, y - r * 1.2, 2 * w, 2.4 * r); }
    else if (shape === "up") { ctx.moveTo(x, y - r * 1.2); ctx.lineTo(x - r * 1.1, y + r * 0.9); ctx.lineTo(x + r * 1.1, y + r * 0.9); ctx.closePath(); }
    else if (shape === "star") { for (let k = 0; k < 10; k++) { const a = -Math.PI / 2 + Math.PI / 5 * k; const q = k % 2 ? r * 0.6 : r * 1.4; const px = x + q * Math.cos(a), py = y + q * Math.sin(a); if (k) ctx.lineTo(px, py); else ctx.moveTo(px, py); } ctx.closePath(); }
    else if (shape === "hex") { for (let k = 0; k < 6; k++) { const a = Math.PI / 3 * k; const px = x + r * 1.15 * Math.cos(a), py = y + r * 1.15 * Math.sin(a); if (k) ctx.lineTo(px, py); else ctx.moveTo(px, py); } ctx.closePath(); }
    else ctx.arc(x, y, r, 0, 2 * Math.PI);
  }
  function draw() {
    if (!res) return;
    const L = state.layers;
    const s = state.view.scale;
    ctx.save();
    ctx.fillStyle = "#e8e8e8";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    const [ox, oy] = toScreen(0, 0);
    ctx.imageSmoothingEnabled = s < 1;
    if (hsImg.complete && hsImg.naturalWidth) ctx.drawImage(hsImg, ox, oy, NX * s, NY * s);
    if (L.roads && roadsCv) ctx.drawImage(roadsCv, ox, oy, NX * s, NY * s);
    if (L.axes && axesCv) ctx.drawImage(axesCv, ox, oy, NX * s, NY * s);
    // outlines
    if (L.outlines) {
      ctx.lineWidth = 1.2;
      ctx.strokeStyle = "#1f78b4";
      for (const poly of D.layers.domain_outline) { ctx.beginPath(); poly.forEach((p, i) => { const [x, y] = toScreen(p[0], p[1]); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }); ctx.stroke(); }
      ctx.strokeStyle = "#000"; ctx.setLineDash([6, 4]);
      ctx.beginPath(); D.layers.md_polygon.forEach((p, i) => { const [x, y] = toScreen(p[0], p[1]); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }); ctx.closePath(); ctx.stroke();
      ctx.setLineDash([]);
    }
    // M&D channels
    if (L.md) {
      ctx.strokeStyle = "#d7191c"; ctx.lineWidth = 1;
      ctx.beginPath();
      let pen = false;
      for (let i = 0; i < mdChannels.length; i += 2) {
        const r = mdChannels[i], c = mdChannels[i + 1];
        if (r !== r) { pen = false; continue; }
        const [x, y] = toScreen(r, c);
        if (pen) ctx.lineTo(x, y); else ctx.moveTo(x, y);
        pen = true;
      }
      ctx.stroke();
    }
    // flow lines of the current variant
    const v = res.v;
    if (L.flow) {
      ctx.strokeStyle = "#2b6cb0"; ctx.lineWidth = Math.max(0.8, Math.min(2.5, s * 2));
      ctx.beginPath();
      const n = v.nbr * v.nbc;
      for (let k = 0; k < n; k++) {
        const a = v.A[k];
        if (!(a >= state.flowArea)) continue;
        const q = v.recv[k];
        if (q < 0) continue;
        const [r1, c1] = centre(v, Math.floor(k / v.nbc), k % v.nbc);
        const [r2, c2] = centre(v, Math.floor(q / v.nbc), q % v.nbc);
        const [x1, y1] = toScreen(r1, c1), [x2, y2] = toScreen(r2, c2);
        ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
      }
      ctx.stroke();
    }
    // crossings and the path from the pick to the crossing
    if (L.cross) {
      picks.forEach((p, i) => {
        const cr = res.cross[i];
        if (!cr || cr.i < 0) return;
        const a = Math.min(cr.i, cr.ipick), b = Math.max(cr.i, cr.ipick);
        ctx.strokeStyle = "#6a3d9a"; ctx.lineWidth = 1.5;
        ctx.beginPath();
        for (let q = a; q <= b; q++) { const [rr, cc] = centre(v, cr.cells[q][0], cr.cells[q][1]); const [x, y] = toScreen(rr, cc); if (q === a) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
        ctx.stroke();
        const [rr, cc] = centre(v, cr.cells[cr.i][0], cr.cells[cr.i][1]);
        const [x, y] = toScreen(rr, cc);
        ctx.fillStyle = "#6a3d9a"; ctx.fillRect(x - 4, y - 4, 8, 8);
      });
    }
    // finder heads and pair lines
    if (L.heads) {
      res.heads.forEach((h, j) => {
        const [x, y] = toScreen(h[0], h[1]);
        ctx.beginPath(); ctx.arc(x, y, 5, 0, 2 * Math.PI);
        if (res.mt.headMatched[j]) { ctx.fillStyle = "#1a9850"; ctx.fill(); ctx.strokeStyle = "#000"; ctx.lineWidth = 0.8; ctx.stroke(); }
        else { ctx.strokeStyle = "#1a9850"; ctx.lineWidth = 1.5; ctx.stroke(); }
      });
      ctx.strokeStyle = "#1a9850"; ctx.lineWidth = 1;
      picks.forEach((p, i) => { const m = res.pickMatch[i]; if (!m) return; const [x1, y1] = toScreen(p.row, p.col), [x2, y2] = toScreen(m.head[0], m.head[1]); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke(); });
    }
    // snapped and shifted picks
    if (L.snapped) { picks.forEach((p) => { if (!p.snapped) return; const [x, y] = toScreen(p.snapped_row, p.snapped_col); ctx.fillStyle = "#ff7f00"; ctx.beginPath(); ctx.moveTo(x, y - 5); ctx.lineTo(x + 5, y); ctx.lineTo(x, y + 5); ctx.lineTo(x - 5, y); ctx.closePath(); ctx.fill(); }); }
    if (L.shifted) { picks.forEach((p) => { const [x, y] = toScreen(p.shifted_row, p.shifted_col); ctx.strokeStyle = "#984ea3"; ctx.lineWidth = 1.5; tri(x, y, 6); ctx.stroke(); }); }
    // Addendum 27: the hollow axes and each model's channel start along them
    if (D.a27) {
      if (L.a27_axes) {
        ctx.strokeStyle = "#ffe14d"; ctx.lineWidth = 1.3;
        for (const id in D.a27.axes) { const ax = D.a27.axes[id]; ctx.beginPath(); for (let q = 0; q < ax.length; q += 2) { const [x, y] = toScreen(ax[q] + 0.5, ax[q + 1] + 0.5); if (q) ctx.lineTo(x, y); else ctx.moveTo(x, y); } ctx.stroke(); }
      }
      for (const m of (D.a27.models || [])) {
        if (!L["a27_" + m.key]) continue;
        for (const st of D.a27.starts[m.key]) {
          if (st[1] < 0) continue;
          const [x, y] = toScreen(st[1] + 0.5, st[2] + 0.5);
          a27Marker(m.shape, x, y, 5.5);
          ctx.fillStyle = m.colour; ctx.fill(); ctx.strokeStyle = "#000"; ctx.lineWidth = 0.8; ctx.stroke();
        }
      }
    }
    // Addendum 28: the traced hollows, their upper part, the downslope reference paths, the toes, and each model's position
    if (D.a28) {
      const B = D.a28;
      if (L.a29_UL && ulCv) ctx.drawImage(ulCv, ox, oy, NX * s, NY * s);
      if (L.a29_strip && stripCv) ctx.drawImage(stripCv, ox, oy, NX * s, NY * s);
      if (L.a29_UG && ugCv) ctx.drawImage(ugCv, ox, oy, NX * s, NY * s);
      if (L.a29_clip && clipCv) ctx.drawImage(clipCv, ox, oy, NX * s, NY * s);
      if (L.a29_gain && gainCv) ctx.drawImage(gainCv, ox, oy, NX * s, NY * s);
      if (L.a29_lost && lostCv) ctx.drawImage(lostCv, ox, oy, NX * s, NY * s);
      if (L.a28_hollows) {
        ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.6;
        for (let pass = 0; pass < 2; pass++) {
          for (const id in B.hollows) { const g = B.hollows[id]; ctx.beginPath(); for (let q = 0; q < g.length; q += 2) { const [x, y] = toScreen(g[q], g[q + 1]); if (q) ctx.lineTo(x, y); else ctx.moveTo(x, y); } ctx.closePath(); ctx.stroke(); }
          ctx.strokeStyle = "#7a4a00"; ctx.lineWidth = 1.3;
        }
      }
      if (L.a28_paths) {
        ctx.strokeStyle = "#00c8ff"; ctx.lineWidth = 1.4;
        for (const id in B.paths) { const g = B.paths[id]; ctx.beginPath(); for (let q = 0; q < g.length; q += 2) { const [x, y] = toScreen(g[q] + 0.5, g[q + 1] + 0.5); if (q) ctx.lineTo(x, y); else ctx.moveTo(x, y); } ctx.stroke(); }
      }
      if (L.a29_lines) {
        for (let pass = 0; pass < 2; pass++) {
          ctx.strokeStyle = pass ? "#e7298a" : "#ffffff"; ctx.lineWidth = pass ? 2.4 : 4.4;
          for (const id in B.lines) { const g = B.lines[id]; const [xa, ya] = toScreen(g[0], g[1]), [xb, yb] = toScreen(g[2], g[3]); ctx.beginPath(); ctx.moveTo(xa, ya); ctx.lineTo(xb, yb); ctx.stroke(); }
        }
      }
      if (L.a28_toes) {
        for (const id in B.toes) { const t = B.toes[id]; const [x, y] = toScreen(t[0] + 0.5, t[1] + 0.5); ctx.strokeStyle = "#fff"; ctx.lineWidth = 4; ctx.beginPath(); ctx.moveTo(x - 6, y - 6); ctx.lineTo(x + 6, y + 6); ctx.moveTo(x - 6, y + 6); ctx.lineTo(x + 6, y - 6); ctx.stroke();
          ctx.strokeStyle = "#000"; ctx.lineWidth = 2; ctx.stroke(); }
      }
      for (const m of B.models) {
        if (!L["a28_" + m.key]) continue;
        for (const st of posOf(m.key)) {
          if (st[1] < 0) continue;
          const [x, y] = toScreen(st[1] + 0.5, st[2] + 0.5);
          a27Marker(m.shape, x, y, 5.5);
          ctx.fillStyle = B.class_colours[st[6]]; ctx.fill(); ctx.strokeStyle = "#000"; ctx.lineWidth = 0.9; ctx.stroke();
        }
      }
    }
    // mapped heads
    if (L.picks) {
      picks.forEach((p, i) => {
        const [x, y] = toScreen(p.row, p.col);
        tri(x, y, i === state.selected ? 10 : 7);
        ctx.fillStyle = "#e6550d"; ctx.fill(); ctx.strokeStyle = i === state.selected ? "#fff" : "#000"; ctx.lineWidth = i === state.selected ? 2 : 0.8; ctx.stroke();
        if (p.wrong) { ctx.strokeStyle = "#d7191c"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(x, y, 12, 0, 2 * Math.PI); ctx.stroke(); }
        if (s >= 1.2 || i === state.selected) { ctx.fillStyle = "#000"; ctx.font = "11px sans-serif"; ctx.fillText(String(p.id), x + 9, y - 6); }
      });
    }
    // hover tooltip
    if (state.hover >= 0) {
      const p = picks[state.hover];
      const [x, y] = toScreen(p.row, p.col);
      ctx.font = "12px sans-serif";
      const txt = `pick ${p.id}`;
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

  // ------------------------------------------------------------------ interaction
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
    let best = -1, bd = px;
    picks.forEach((p, i) => { const [sx, sy] = toScreen(p.row, p.col); const d = Math.hypot(sx - x, sy - y); if (d < bd) { bd = d; best = i; } });
    return best;
  }
  function centreOn(i) {
    const p = picks[i];
    if (state.view.scale < 1.5) state.view.scale = 1.5;
    state.view.r0 = p.row - canvas.height / 2 / state.view.scale;
    state.view.c0 = p.col - canvas.width / 2 / state.view.scale;
    state.selected = i;
    showPanel(i);
    draw();
  }
  $("zoom-in").addEventListener("click", () => zoomAt(canvas.width / 2, canvas.height / 2, 1.4));
  $("zoom-out").addEventListener("click", () => zoomAt(canvas.width / 2, canvas.height / 2, 1 / 1.4));
  $("zoom-fit").addEventListener("click", () => { fitView(); draw(); });

  // ------------------------------------------------------------------ panel
  function fmt(v, nd) { return v === null || v === undefined || v !== v ? "–" : Number(v).toFixed(nd === undefined ? 1 : nd); }
  function showPanel(i) {
    const p = picks[i];
    const v = res.v;
    const m = res.pickMatch[i];
    const cr = res.cross[i];
    const crF = v.prof[p.id] ? A.crossing(v.prof[p.id].M, v.prof[p.id].dist, v.prof[p.id].ipick, meta.C_field) : null;
    const crS = v.prof[p.id] ? A.crossing(v.prof[p.id].M, v.prof[p.id].dist, v.prof[p.id].ipick, v.C_self) : null;
    const rows = [
      ["mapped head", `${p.id} (tile ${p.tile || "none"})`],
      ["coordinates (EPSG:6339)", `${p.x.toFixed(1)} E, ${p.y.toFixed(1)} N`],
      ["12 m statistic at the pick, this variant (area × slope², m²; cross window)", `${fmt(v.pickT[i], 0)} (area ${fmt(v.pickA[i], 0)} m²)`],
      ["base case: at the pick's own cell: T / upstream maximum M / area", `${fmt(p.T12_cell, 0)} / ${fmt(p.M12_cell, 0)} / ${fmt(p.A12_cell, 0)}`],
      ["1 m statistics at the pick (largest within 3 m): multiple-flow / smoothed 3 m / smoothed 6 m", `${fmt(p.T1m_mfd, 0)} / ${fmt(p.T1m_d8s3, 0)} / ${fmt(p.T1m_d8s6, 0)} m²`],
      ["lateral offset to the nearest 12 m flow line (≥ 2,000 / ≥ 1,000 m²)", `${fmt(p.lateral2000)} / ${fmt(p.lateral1000)} m`],
      ["wrong-hollow (base case)", p.wrong ? `yes (100 m median separation ${fmt(p.median_sep)} m; outlets ${fmt(p.end_sep, 0)} m apart)` : `no (100 m median separation ${fmt(p.median_sep)} m)`],
      ["snapped pick", p.snapped ? `moved ${fmt(p.snap_move)} m` : "not moved"],
      ["signed distance along the hollow, this variant, at 876 m² / at its own median", `${crF && crF.found ? fmt(crF.signed, 0) : "no crossing"} / ${crS && crS.found ? fmt(crS.signed, 0) : "no crossing"} m (+ upslope)`],
      ["signed distance at the current threshold", cr && cr.i >= 0 ? `${fmt(cr.signed, 0)} m` : "no crossing within the profile"],
      ["distance from the divide along the hollow (base case)", `${fmt(p.L_divide, 0)} m`],
      ["predicted signed distance from the pick's own statistic (base case, 876 / self)", `${fmt(p.predicted_field, 0)} / ${fmt(p.predicted_self, 0)} m`],
      ["matched at the current threshold and tolerance", m ? `yes, to the head at row ${m.head[0]}, col ${m.head[1]} (${fmt(m.dist)} m)` : "no"],
    ];
    if (p.v2_note) rows.splice(1, 0, ["version 2 of the mapped heads", p.v2_note]);
    if (D.a28) {
      const B = D.a28;
      const f = B.field[p.id];
      if (f) rows.push(["traced colluvial hollow", `area ${fmt(f.area, 0)} m²; toe distance T ${fmt(f.T, 0)} m below the head; head line (fill width at the head) ${fmt(f.width, 0)} m`]);
      if (f) rows.push(["upper hollow", `flow version ${fmt(f.UL, 0)} m² (${fmt(100 * f.UL / f.cells, 0)} % of the polygon), reaching ${fmt(f.extent, 0)} m above the head line; geometric version ${fmt(f.UG, 0)} m² (${fmt(100 * f.UG / f.cells, 0)} %); Addendum 28 strip ${fmt(f.strip, 0)} m² (${fmt(100 * f.strip / f.cells, 0)} %)`]);
      const thrName = state.thr29 === "C_self" ? `the self-calibrated threshold (${B.C_self.toFixed(0)} m²)` : `the field threshold (${B.C_star.toFixed(0)} m²)`;
      for (const mm of B.models) {
        const useSelf = state.thr29 === "C_self" && B.pos_cself[mm.key];
        const st = posOf(mm.key).find((q) => q[0] === p.id);
        if (!st) continue;
        rows.push([`channel start, ${mm.label}${useSelf ? " — at " + thrName : (state.thr29 === "C_self" ? " — field threshold (not run at the self-calibrated one)" : "")}`,
                   `class ${st[6]}: ${B.class_names[st[6]]}; p ${st[3] === null ? "none (no channel within 300 m)" : fmt(st[3], 0) + " m"} (+ above the head line); d ${fmt(st[4], 0)} m, u ${fmt(st[5], 0)} m (geometric version ${fmt(st[7], 0)} m, class ${st[8]}); Δ against the real landscape ${st[9] === null ? "–" : fmt(st[9], 0) + " m"}`]);
      }
    }
    $("panel-body").innerHTML = rows.map((r) => `<tr><th>${r[0]}</th><td>${r[1]}</td></tr>`).join("");
    $("panel").style.display = "block";
    drawProfile(p, v);
  }
  function hidePanel() { $("panel").style.display = "none"; }
  $("panel-close").addEventListener("click", () => { state.selected = -1; hidePanel(); draw(); });
  function drawProfile(p, v) {
    const cv = $("profile");
    const c2 = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    c2.clearRect(0, 0, W, H);
    const pr = v.prof[p.id];
    if (!pr) { c2.fillStyle = "#555"; c2.font = "12px sans-serif"; c2.fillText("No Addendum 24 profile for this head", 12, 24); c2.fillText("(added or moved in version 2).", 12, 42); return; }
    const ml = 48, mr = 10, mt = 10, mb = 30;
    const xmax = Math.max(...pr.dist) || 1;
    const vals = pr.T.concat(pr.M, [state.C, meta.C_field]).filter((q) => q === q && q > 0);
    let ymin = Math.log10(Math.max(1, Math.min(...vals))) - 0.2, ymax = Math.log10(Math.max(...vals)) + 0.2;
    if (!(ymax > ymin)) { ymin = 0; ymax = 4; }
    const X = (d) => ml + (d / xmax) * (W - ml - mr);
    const Y = (q) => mt + (1 - (Math.log10(Math.max(q, 1)) - ymin) / (ymax - ymin)) * (H - mt - mb);
    c2.strokeStyle = "#999"; c2.lineWidth = 1; c2.strokeRect(ml, mt, W - ml - mr, H - mt - mb);
    // threshold
    c2.strokeStyle = "#444"; c2.setLineDash([4, 3]); c2.beginPath(); c2.moveTo(ml, Y(state.C)); c2.lineTo(W - mr, Y(state.C)); c2.stroke(); c2.setLineDash([]);
    c2.fillStyle = "#444"; c2.font = "10px sans-serif"; c2.fillText(`threshold ${state.C.toFixed(0)}`, ml + 4, Y(state.C) - 3);
    // T and M
    const line = (arr, colour, w) => { c2.strokeStyle = colour; c2.lineWidth = w; c2.beginPath(); let pen = false; arr.forEach((q, i) => { if (!(q === q && q > 0)) { pen = false; return; } const x = X(pr.dist[i]), y = Y(q); if (pen) c2.lineTo(x, y); else c2.moveTo(x, y); pen = true; }); c2.stroke(); };
    line(pr.T, "#1f78b4", 1.2);
    line(pr.M, "#000", 1.8);
    // pick position
    c2.strokeStyle = "#e6550d"; c2.lineWidth = 2; c2.beginPath(); c2.moveTo(X(pr.dist[pr.ipick]), mt); c2.lineTo(X(pr.dist[pr.ipick]), H - mb); c2.stroke();
    c2.fillStyle = "#e6550d"; c2.fillText("mapped head", X(pr.dist[pr.ipick]) + 3, mt + 10);
    const cr = A.crossing(pr.M, pr.dist, pr.ipick, state.C);
    if (cr.found) { c2.fillStyle = "#6a3d9a"; c2.fillRect(X(pr.dist[cr.i]) - 4, Y(state.C) - 4, 8, 8); c2.fillText("crossing", X(pr.dist[cr.i]) + 6, Y(state.C) + 12); }
    // axes labels
    c2.fillStyle = "#000"; c2.font = "10px sans-serif";
    c2.fillText("distance from the divide along the hollow (m)", ml, H - 8);
    c2.fillText(`${xmax.toFixed(0)}`, W - mr - 24, H - mb + 12);
    c2.fillText("0", ml, H - mb + 12);
    c2.save(); c2.translate(12, H / 2); c2.rotate(-Math.PI / 2); c2.fillText("area × slope² (m², log scale)", -70, 0); c2.restore();
    for (let e = Math.ceil(ymin); e <= Math.floor(ymax); e++) { c2.fillText(`10^${e}`, 14, Y(Math.pow(10, e)) + 3); }
    c2.fillStyle = "#1f78b4"; c2.fillText("T (cell)", W - mr - 100, mt + 12);
    c2.fillStyle = "#000"; c2.fillText("M (upstream max)", W - mr - 100, mt + 24);
  }

  // ------------------------------------------------------------------ table
  let sortKey = "id", sortDir = 1;
  const cols = [
    ["id", "pick"], ["tile", "tile"], ["T12", "T 12 m (m²)"], ["lateral2000", "lateral (m)"], ["wrong", "wrong-hollow"], ["snapped", "snapped"],
    ["signed_field", "signed 876 (m)"], ["signed_self", "signed self (m)"], ["signed_now", "signed now (m)"], ["matched", "matched now"], ["match_dist", "head dist (m)"],
  ];
  function rowData(i) {
    const p = picks[i];
    const m = res.pickMatch[i];
    const cr = res.cross[i];
    return { id: p.id, tile: p.tile || "none", T12: p.T12, lateral2000: p.lateral2000, wrong: p.wrong ? 1 : 0, snapped: p.snapped ? 1 : 0, signed_field: p.signed_field, signed_self: p.signed_self,
             signed_now: cr && cr.i >= 0 ? cr.signed : null, matched: m ? 1 : 0, match_dist: m ? m.dist : null, i };
  }
  function fillTable() {
    const rows = picks.map((_, i) => rowData(i));
    rows.sort((a, b) => { const x = a[sortKey], y = b[sortKey]; if (x === null || x === undefined) return 1; if (y === null || y === undefined) return -1; return (x < y ? -1 : x > y ? 1 : 0) * sortDir; });
    const thead = cols.map((c) => `<th data-k="${c[0]}">${c[1]}${c[0] === sortKey ? (sortDir > 0 ? " ▲" : " ▼") : ""}</th>`).join("");
    const body = rows.map((r) => `<tr data-i="${r.i}" class="${r.i === state.selected ? "sel" : ""}">` + cols.map((c) => { const v = r[c[0]]; let t; if (c[0] === "wrong" || c[0] === "snapped" || c[0] === "matched") t = v ? "yes" : "no"; else if (typeof v === "number") t = (c[0] === "T12" || c[0] === "id") ? v.toFixed(0) : v.toFixed(c[0].startsWith("signed") ? 0 : 1); else t = v === null || v === undefined ? "–" : v; return `<td>${t}</td>`; }).join("") + "</tr>").join("");
    $("pick-table").innerHTML = `<thead><tr>${thead}</tr></thead><tbody>${body}</tbody>`;
    $("pick-table").querySelectorAll("th").forEach((th) => th.addEventListener("click", () => { const k = th.dataset.k; if (k === sortKey) sortDir = -sortDir; else { sortKey = k; sortDir = 1; } fillTable(); }));
    $("pick-table").querySelectorAll("tbody tr").forEach((tr) => tr.addEventListener("click", () => centreOn(Number(tr.dataset.i))));
  }
  $("copy-csv").addEventListener("click", () => {
    const rows = picks.map((_, i) => rowData(i));
    const head = cols.map((c) => c[1]).join(",");
    const lines = rows.map((r) => cols.map((c) => { const v = r[c[0]]; return v === null || v === undefined ? "" : String(v); }).join(","));
    const csv = [head].concat(lines).join("\n");
    const msg = $("copy-msg");
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(csv).then(() => { msg.textContent = "copied"; }, (err) => { msg.textContent = "the browser refused the clipboard: " + err; });
    } else { msg.textContent = "no clipboard API in this browser"; }
  });

  // ------------------------------------------------------------------ controls
  const sl = $("thr");
  const lo = Math.log10(100), hi = Math.log10(5000);
  function sliderToC(v) { return Math.pow(10, lo + (hi - lo) * (v / 1000)); }
  function cToSlider(C) { return Math.round(1000 * (Math.log10(C) - lo) / (hi - lo)); }
  function setC(C, fromSlider) { state.C = C; $("thr-val").textContent = `${C.toFixed(C < 1000 ? 1 : 0)} m²`; if (!fromSlider) sl.value = cToSlider(C); recompute(); }
  sl.addEventListener("input", () => setC(sliderToC(Number(sl.value)), true));
  $("thr-field").addEventListener("click", () => setC(meta.C_field, false));
  $("thr-self").addEventListener("click", () => setC(variant(state.variant).C_self, false));
  const tl = $("tol");
  tl.addEventListener("input", () => { state.tol = Number(tl.value); $("tol-val").textContent = `${state.tol} m`; recompute(); });
  const vs = $("variant");
  for (const k of meta.variant_keys) { const o = document.createElement("option"); o.value = k; o.textContent = D.variants[k].plain + (k === meta.base_key ? " — base case" : "") + (k === meta.best_key ? " — best variant" : ""); vs.appendChild(o); }
  vs.value = meta.base_key;
  vs.addEventListener("change", () => { state.variant = vs.value; $("thr-self").textContent = `set to this variant's own median (${variant(state.variant).C_self.toFixed(0)} m²)`; recompute(); });
  $("flow-area").addEventListener("change", () => { state.flowArea = Number($("flow-area").value); draw(); });
  document.querySelectorAll("input.layer").forEach((cb) => { state.layers[cb.dataset.layer] = cb.checked; cb.addEventListener("change", () => { state.layers[cb.dataset.layer] = cb.checked; draw(); }); });
  window.addEventListener("resize", resize);

  // ------------------------------------------------------------------ start
  roadsCv = rasterLayer(A.decode(D.layers.roads, "u16"), [90, 90, 90]);
  axesCv = rasterLayer(A.decode(D.layers.axes, "u16"), [31, 120, 180]);
  $("thr-val").textContent = `${meta.C_field.toFixed(1)} m²`;
  sl.value = cToSlider(meta.C_field);
  tl.value = meta.tol_default;
  $("tol-val").textContent = `${meta.tol_default} m`;
  $("thr-self").textContent = `set to this variant's own median (${variant(meta.base_key).C_self.toFixed(0)} m²)`;
  hsImg.onload = () => { draw(); };
  hsImg.src = D.hillshade;
  resize();
  fitView();
  builtInCheck();
  recompute();
  if (D.a28) {
    ulCv = runLayer(A.decode(D.a28.UL_runs, "u16"), "rgba(255,225,77,0.32)");
    ugCv = runLayer(A.decode(D.a28.UG_runs, "u16"), "rgba(31,120,180,0.95)");
    stripCv = runLayer(A.decode(D.a28.strip_runs, "u16"), "rgba(215,25,28,0.50)");
    clipCv = runLayer(A.decode(D.a28.clip_runs, "u16"), "rgba(215,25,28,0.90)");
    gainCv = runLayer(A.decode(D.a28.gain_runs, "u16"), "rgba(0,229,255,1)");
    lostCv = runLayer(A.decode(D.a28.lost_runs, "u16"), "rgba(255,255,255,1)");
    const sel = $("a29-thr");
    if (sel) sel.addEventListener("change", () => { state.thr29 = sel.value; draw(); if (state.selected >= 0) showPanel(state.selected); });
  }
  draw();
  const cnt = (pos) => [1, 2, 3, 4].map((k) => pos.filter((q) => q[6] === k).length);
  window.__a29 = D.a28 ? { nLines: Object.keys(D.a28.lines).length, cselfModels: Object.keys(D.a28.pos_cself), classCountsCself: Object.keys(D.a28.pos_cself).map((k) => cnt(D.a28.pos_cself[k])), mdChannels: mdChannels.length, mdHeads: D.layers.md_heads.length, thr: () => state.thr29,
                           hasRule2: D.a28.models.some((m) => m.key === "AD2") } : null;
  window.__a28 = D.a28 ? { nHollows: Object.keys(D.a28.hollows).length, nToes: Object.keys(D.a28.toes).length, nPaths: Object.keys(D.a28.paths).length, nPicks: picks.length, models: D.a28.models.map((m) => m.key),
                           classCounts: D.a28.models.map((m) => [1, 2, 3, 4].map((k) => D.a28.pos[m.key].filter((q) => q[6] === k).length)) } : null;
  window.__a27 = D.a27 ? { nAxes: Object.keys(D.a27.axes).length, models: (D.a27.models || []).map((m) => m.key) } : null;
  window.__a24 = { state, recompute, centreOn, getRes: () => res, selectPick: (id) => { const i = picks.findIndex((p) => p.id === id); if (i >= 0) centreOn(i); }, setC, variant };
})();
