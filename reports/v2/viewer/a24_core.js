/* Addendum 24 viewer core: head finding on the embedded coarse arrays and the one-to-one (Hungarian) matching, the same rule as
   the Python (`match_heads`: minimise total distance with pairs farther than the tolerance costing a large constant, so the
   assignment first maximises the number of pairs within the tolerance, then minimises their total distance; pairs beyond the
   tolerance are dropped). Loaded inline by a24_ttv_heads.html and by Node for the check against the Python result. */
(function (root) {
  "use strict";
  const BIG = 1e6;

  function b64ToBytes(s) {
    if (typeof atob === "function") {
      const bin = atob(s);
      const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out;
    }
    return new Uint8Array(Buffer.from(s, "base64"));
  }
  function decode(s, kind) {
    const bytes = b64ToBytes(s);
    const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    if (kind === "i32") return new Int32Array(buf);
    if (kind === "f32") return new Float32Array(buf);
    if (kind === "f64") return new Float64Array(buf);
    if (kind === "u16") return new Uint16Array(buf);
    if (kind === "u8") return new Uint8Array(buf);
    throw new Error("unknown kind " + kind);
  }
  function unpackBits(bytes, n) {
    const out = new Uint8Array(n);
    for (let i = 0; i < n; i++) out[i] = (bytes[i >> 3] >> (7 - (i & 7))) & 1;
    return out;
  }

  /* Mdon[k] = max over donors d (recv[d] == k) of M[d]; -Infinity where no donor. NaN M (no donor, divides) never counts. */
  function computeMdon(M, recv) {
    const n = M.length;
    const Mdon = new Float64Array(n).fill(-Infinity);
    for (let d = 0; d < n; d++) {
      const k = recv[d];
      if (k >= 0) {
        const m = M[d];
        if (m === m && m > Mdon[k]) Mdon[k] = m; // m === m excludes NaN
      }
    }
    return Mdon;
  }

  /* heads at C: finite M >= C, not (Mdon >= C), inside mask; returns flat cell indices */
  function headCells(M, Mdon, inside, C) {
    const out = [];
    for (let k = 0; k < M.length; k++) {
      const m = M[k];
      if (m === m && m >= C && !(Mdon[k] >= C) && inside[k]) out.push(k);
    }
    return out;
  }

  /* Hungarian algorithm for an n x m cost matrix with n <= m (rows = picks). Returns col assigned to each row. */
  function hungarian(a, n, m) {
    const INF = Number.POSITIVE_INFINITY;
    const u = new Float64Array(n + 1), v = new Float64Array(m + 1);
    const p = new Int32Array(m + 1), way = new Int32Array(m + 1);
    for (let i = 1; i <= n; i++) {
      p[0] = i;
      let j0 = 0;
      const minv = new Float64Array(m + 1).fill(INF);
      const used = new Uint8Array(m + 1);
      do {
        used[j0] = 1;
        const i0 = p[j0];
        let delta = INF, j1 = 0;
        for (let j = 1; j <= m; j++) {
          if (!used[j]) {
            const cur = a[(i0 - 1) * m + (j - 1)] - u[i0] - v[j];
            if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
            if (minv[j] < delta) { delta = minv[j]; j1 = j; }
          }
        }
        for (let j = 0; j <= m; j++) {
          if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else { minv[j] -= delta; }
        }
        j0 = j1;
      } while (p[j0] !== 0);
      do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
    }
    const rowToCol = new Int32Array(n).fill(-1);
    for (let j = 1; j <= m; j++) if (p[j] > 0) rowToCol[p[j] - 1] = j - 1;
    return rowToCol;
  }

  /* mapped: array of [r, c]; heads: array of [r, c]; tol in the same units. Candidate heads are those within tol of any pick
     (every other head is extra whatever the assignment); dummy columns at BIG cost make the matrix n x (k + n). */
  function matchHeads(mapped, heads, tol) {
    const n = mapped.length, nh = heads.length;
    const result = { nMapped: n, nHeads: nh, pairs: [], nMatched: 0, nMissed: n, nExtra: nh, shareFound: n ? 0 : null, shareReal: nh ? 0 : null, headMatched: new Uint8Array(nh) };
    if (n === 0 || nh === 0) return result;
    const cand = [];
    const candFlag = new Uint8Array(nh);
    for (let j = 0; j < nh; j++) {
      const hr = heads[j][0], hc = heads[j][1];
      for (let i = 0; i < n; i++) {
        const d = Math.hypot(mapped[i][0] - hr, mapped[i][1] - hc);
        if (d <= tol) { candFlag[j] = 1; break; }
      }
      if (candFlag[j]) cand.push(j);
    }
    const k = cand.length;
    const m = k + n;
    const a = new Float64Array(n * m).fill(BIG);
    for (let i = 0; i < n; i++) {
      for (let q = 0; q < k; q++) {
        const j = cand[q];
        const d = Math.hypot(mapped[i][0] - heads[j][0], mapped[i][1] - heads[j][1]);
        a[i * m + q] = d <= tol ? d : BIG;
      }
    }
    const rowToCol = hungarian(a, n, m);
    for (let i = 0; i < n; i++) {
      const q = rowToCol[i];
      if (q >= 0 && q < k) {
        const j = cand[q];
        const d = a[i * m + q];
        if (d <= tol) { result.pairs.push([i, j, d]); result.headMatched[j] = 1; }
      }
    }
    result.nMatched = result.pairs.length;
    result.nMissed = n - result.nMatched;
    result.nExtra = nh - result.nMatched;
    result.shareFound = result.nMatched / n;
    result.shareReal = result.nMatched / nh;
    return result;
  }

  /* crossing along a profile: first index whose M reaches C; signed = dist[ipick] - dist[icross] */
  function crossing(profM, profDist, ipick, C) {
    for (let i = 0; i < profM.length; i++) {
      const m = profM[i];
      if (m === m && m >= C) return { found: true, i: i, signed: profDist[ipick] - profDist[i] };
    }
    return { found: false, i: -1, signed: null };
  }

  const api = { BIG, decode, unpackBits, computeMdon, headCells, hungarian, matchHeads, crossing };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.A24 = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
