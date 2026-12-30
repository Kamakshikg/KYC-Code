# Writes benchmark.yaml. Load sweep at N=5, then size sweep at 50 TPS.
def rnd(label, op, n, tps=None, num=None):
    ctrl = f"{{ type: fixed-rate, opts: {{ tps: {tps or 1} }} }}"
    length = f"txNumber: {num}" if num else "txDuration: 60"
    return (f"  - label: {label}\n    {length}\n    rateControl: {ctrl}\n"
            f"    workload: {{ module: workload.js, arguments: {{ op: {op}, n: {n} }} }}\n")
out = "test:\n  name: kyc-score\n  workers: { number: 4 }\n  rounds:\n"
for n in (5, 10, 20, 50):
    out += rnd(f"init-N{n}", "init", n, num=4)
for tps in (25, 50, 100, 200):
    for op in ("record", "select", "update", "append"):
        out += rnd(f"{op}-N5-{tps}tps", op, 5, tps)
for n in (10, 20, 50):
    for op in ("select", "update", "append"):
        out += rnd(f"{op}-N{n}-50tps", op, n, 50)
open("benchmark.yaml", "w").write(out)
