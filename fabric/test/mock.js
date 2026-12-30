// Runs every contract function against an in-memory ledger stub.
const path = require('path');
const { contracts } = require(path.resolve(__dirname, '../chaincode'));
const S = new Map();
const stub = {
  putState: async (k, v) => S.set(k, v), getState: async k => S.get(k) || Buffer.alloc(0), deleteState: async k => S.delete(k),
  createCompositeKey: (t, a) => [t, ...a, ''].join('~'),
  getStateByPartialCompositeKey: async (t, a) => { const p = [t, ...a, ''].join('~');
    const ks = [...S.keys()].filter(k => k.startsWith(p)); let i = 0;
    return { next: async () => i < ks.length ? { done: false, value: { key: ks[i], value: S.get(ks[i++]) } } : { done: true }, close: async () => {} }; }
};
(async () => {
  const c = new contracts[0](), ctx = { stub }, assert = require('assert');
  await c.InitValidators(ctx, '5'); await c.RecordCase(ctx, 'a', 'approve');
  assert.strictEqual(JSON.parse(await c.SelectValidators(ctx, 'b', '5')).length, 3);
  const r = JSON.stringify([[0,1,1,0,1.0],[1,0,1,1,1.2]]);
  await c.UpdateScores(ctx, '5', r); await c.AppendOutcome(ctx, '5', 'x', r);
  assert.strictEqual(await c.Aggregate(ctx, '5', '0', '100'), '1');
  assert.strictEqual(JSON.parse(S.get('V_5_0')).out.length, 50);
  console.log('all contract functions ran');
})();
