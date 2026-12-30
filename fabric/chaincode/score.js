'use strict';
// Equations (2)-(8) of the manuscript. Pure functions so they can be tested off-chain.
function measures(records) {
  const mean = records.map(r => r.rt.length ? r.rt.reduce((a, b) => a + b, 0) / r.rt.length : 1.0);
  const lo = Math.min(...mean), hi = Math.max(...mean);
  return records.map((r, i) => {
    const n = r.out.length;                       // out: [correct, genuine, falseReject]
    let va = 0.5, fs = 1.0, tc = 0.5, av = 1.0;
    if (n) {
      let c = 0, g = 0, f = 0;
      for (const o of r.out) { c += o[0]; g += o[1]; f += o[2]; }
      va = c / n; fs = 1 - (g > 0 ? f / g : 0);
    }
    if (r.rt.length) {
      let ss = 0;
      for (const x of r.rt) ss += (x - mean[i]) * (x - mean[i]);
      tc = 1 - Math.min(1, mean[i] > 0 ? Math.sqrt(ss / r.rt.length) / mean[i] : 0);
    }
    if (r.hb.length) av = r.hb.reduce((a, b) => a + b, 0) / r.hb.length;
    const nrt = hi - lo < 1e-12 ? 0.5 : 1 - (mean[i] - lo) / (hi - lo);
    return [va, nrt, tc, av, fs];
  });
}
function score(records, w) {
  return measures(records).map(m => m.reduce((s, x, j) => s + w[j] * x, 0));
}
module.exports = { measures, score };
