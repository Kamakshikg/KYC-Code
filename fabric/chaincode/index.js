'use strict';
const { Contract } = require('fabric-contract-api');
const crypto = require('crypto');
const { score } = require('./score');

const W = 50, H = 168, K = 3;
const WEIGHTS = [0.4, 0.1, 0.2, 0.0, 0.3];          // tuned weights, main study
const vkey = (n, i) => `V_${n}_${i}`;
const hash = s => crypto.createHash('sha256').update(s).digest('hex');

class KycScoreContract extends Contract {
  async InitValidators(ctx, n) {
    const N = Number(n);
    for (let i = 0; i < N; i++) {                   // deterministic, full-length records
      const rec = { out: [], rt: [], hb: Array(H).fill(1) };
      for (let t = 0; t < W; t++) {
        const genuine = t % 10 === 0 ? 0 : 1;
        const correct = (t * 7 + i * 3) % 23 === 0 ? 0 : 1;
        rec.out.push([correct, genuine, genuine && !correct ? 1 : 0]);
        rec.rt.push(0.6 + 0.3 * (i % 7) + 0.01 * (t % 5));
      }
      await ctx.stub.putState(vkey(N, i), Buffer.from(JSON.stringify(rec)));
    }
  }

  // Baseline: record a case decision with no selection logic.
  async RecordCase(ctx, caseId, decision) {
    await ctx.stub.putState(`C_${caseId}`, Buffer.from(JSON.stringify({ decision })));
  }

  // Read all N records, score, pick the top K, write the case.
  async SelectValidators(ctx, caseId, n) {
    const N = Number(n), records = [];
    for (let i = 0; i < N; i++) records.push(await this._get(ctx, vkey(N, i)));
    const cs = score(records, WEIGHTS);
    const selected = cs.map((s, i) => ({ i, s, tie: hash(`${caseId}|${i}`) }))
      .sort((a, b) => b.s - a.s || a.tie.localeCompare(b.tie)).slice(0, K).map(x => x.i);
    await ctx.stub.putState(`C_${caseId}`, Buffer.from(JSON.stringify({ selected })));
    return JSON.stringify(selected);
  }

  // Direct update: read-modify-write of each participating validator (MVCC conflicts possible).
  // results: JSON [[id, correct, genuine, falseReject, responseTime], ...]
  async UpdateScores(ctx, n, results) {
    for (const [i, c, g, f, rt] of JSON.parse(results)) {
      const rec = await this._get(ctx, vkey(Number(n), i));
      this._push(rec, c, g, f, rt);
      await ctx.stub.putState(vkey(Number(n), i), Buffer.from(JSON.stringify(rec)));
    }
  }

  // Append-only update: write new keys without reading, so concurrent cases do not conflict.
  async AppendOutcome(ctx, n, caseId, results) {
    for (const [i, c, g, f, rt] of JSON.parse(results)) {
      const key = ctx.stub.createCompositeKey('delta', [String(n), String(i), caseId]);
      await ctx.stub.putState(key, Buffer.from(JSON.stringify([c, g, f, rt])));
    }
  }

  // Fold up to max pending outcomes into one validator record.
  async Aggregate(ctx, n, i, max) {
    const rec = await this._get(ctx, vkey(Number(n), Number(i)));
    const it = await ctx.stub.getStateByPartialCompositeKey('delta', [String(n), String(i)]);
    let done = 0;
    for (let r = await it.next(); !r.done && done < Number(max); r = await it.next()) {
      this._push(rec, ...JSON.parse(Buffer.from(r.value.value).toString()));
      await ctx.stub.deleteState(r.value.key);
      done++;
    }
    await it.close();
    await ctx.stub.putState(vkey(Number(n), Number(i)), Buffer.from(JSON.stringify(rec)));
    return String(done);
  }

  _push(rec, c, g, f, rt) {
    rec.out.push([c, g, f]); rec.rt.push(rt);
    while (rec.out.length > W) rec.out.shift();
    while (rec.rt.length > W) rec.rt.shift();
  }

  async _get(ctx, key) {
    const b = await ctx.stub.getState(key);
    if (!b || !b.length) throw new Error(`missing ${key}: run InitValidators first`);
    return JSON.parse(Buffer.from(b).toString());
  }
}
module.exports.contracts = [KycScoreContract];
