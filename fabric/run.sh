#!/usr/bin/env bash
# Run from the kyc-fabric folder; fabric-samples must sit next to it. Three repetitions, fresh network each time.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; NET="$ROOT/../fabric-samples/test-network"
mkdir -p "$ROOT/results"
( cd "$ROOT/caliper" && [ -d node_modules ] || { npm install --omit=dev @hyperledger/caliper-cli@0.6.0 && npx caliper bind --caliper-bind-sut fabric:fabric-gateway; } )
for rep in 1 2 3; do
  ( cd "$NET" && ./network.sh down && ./network.sh up createChannel && ./network.sh deployCC -ccn kyccs -ccp "$ROOT/chaincode" -ccl javascript )
  ( cd "$ROOT/caliper" && npx caliper launch manager --caliper-workspace . --caliper-networkconfig network.yaml \
      --caliper-benchconfig benchmark.yaml --caliper-flow-only-test --caliper-report-path "../results/report_$rep.html" 2>&1 | tee "$ROOT/results/log_$rep.txt" )
done
( cd "$NET" && ./network.sh down )
python3 "$ROOT/collect.py"
