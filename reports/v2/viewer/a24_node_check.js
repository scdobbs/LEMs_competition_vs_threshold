/* Addendum 24: run the page's head finding and matching code in Node against the Python result.
   usage: node a24_node_check.js <viewer_check.json> <out.json> */
"use strict";
const fs = require("fs");
const path = require("path");
const A = require(path.join(__dirname, "a24_core.js"));
const [, , inPath, outPath] = process.argv;
const D = JSON.parse(fs.readFileSync(inPath, "utf8"));
const v = D.variant;
const n = v.nbr * v.nbc;
const recv = A.decode(v.recv, "i32");
const M = A.decode(v.M, v.M_kind || "f32");
const inside = A.unpackBits(A.decode(v.inside_bits, "u8"), n);
const Mdon = A.computeMdon(M, recv);
const centre = (R, C) => [v.off + v.b * R + Math.floor(v.b / 2), v.off + v.b * C + Math.floor(v.b / 2)];
const results = [];
let allPass = true;
for (const chk of D.checks) {
  const cells = A.headCells(M, Mdon, inside, chk.C);
  const heads = cells.map((k) => centre(Math.floor(k / v.nbc), k % v.nbc));
  const mt = A.matchHeads(D.picks, heads, chk.tol);
  const total = mt.pairs.reduce((s, p) => s + p[2], 0);
  const pass = mt.nHeads === chk.n_heads && mt.nMatched === chk.n_matched && mt.nExtra === chk.n_extra && Math.abs(total - chk.total_dist) < 1e-6;
  allPass = allPass && pass;
  results.push({ C: chk.C, tol: chk.tol, python: [chk.n_heads, chk.n_matched, chk.n_extra, chk.total_dist], node: [mt.nHeads, mt.nMatched, mt.nExtra, total], pass });
}
const base = results.find((r) => Math.abs(r.C - D.C_field) < 1e-9 && r.tol === 25);
const a23 = base && base.node[0] === D.expected_a23[0] && base.node[1] === D.expected_a23[1] && base.node[2] === D.expected_a23[2];
const out = { all_pass: allPass, a23_row_reproduced: !!a23, n_checks: results.length, results, node: process.version };
fs.writeFileSync(outPath, JSON.stringify(out, null, 1));
console.log(JSON.stringify({ all_pass: allPass, a23_row_reproduced: !!a23, n_checks: results.length, node: process.version }));
process.exit(allPass && a23 ? 0 : 1);
