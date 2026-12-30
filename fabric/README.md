# Fabric overhead benchmark

Needs: Linux or WSL2, Docker with Compose, Node.js 18, Python 3 with pandas and lxml,
about 8 GB free RAM. Close other heavy programs while it runs.

1. In the folder that contains `kyc-fabric/`:
   curl -sSLO https://raw.githubusercontent.com/hyperledger/fabric/main/scripts/install-fabric.sh
   bash install-fabric.sh --fabric-version 2.5.16 docker samples binary
2. cd kyc-fabric && ./run.sh        (about 1.5-2 hours for three repetitions)
3. Send back `results/summary.csv`, one `report_*.html`, and your CPU, RAM, OS and Docker version.

Unit test (no Docker): cd test && python3 parity.py

## What is measured
record = baseline write; select = read N records, score, write; update = direct
read-modify-write of 3 validator records; append = write-only outcome keys.

## Read before interpreting
- Latency includes ordering. The test network waits up to 2 s to fill a block, so compare
  operations with each other rather than quoting absolute latency.
- `update` is expected to fail some transactions (MVCC read conflicts) under load. Report them.
- `append` defers work to Aggregate, which this benchmark does not time.
- One machine, two organisations, one orderer: it does not show geographic or
  multi-institution behaviour. Validators are ledger records, not separate peers.
