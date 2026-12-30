# Round 2 specification (written BEFORE any Round 2 run)

Purpose: test CS in conditions where the extra parameters (TC, AV, FRR_Score) and adaptive statistics
could matter, and where the Round 1 simulator favoured simple accuracy-based selection.
These scenarios are stress tests designed by the author. They are NOT evidence about real KYC data.

## Scenarios (each includes M5-style degradation at evaluation case 250; 500 eval cases, 50 warm-up, k=3, 2-of-3)
- R1 Realistic base: direct per-validator false-reject (FR) and false-accept (FA) rates, 97% genuine customers.
- R2 Delayed + noisy feedback: R1, but correctness labels reach the score 40 cases late and 10% of labels are wrong.
- R3 Operational unreliability: R1, but (a) validator 1 has erratic response times (mean 1.2, sd 1.8), (b) task abandonment
  probability = 0.5 x (1 - uptime) (a chosen validator may go silent mid-task; no result), (c) validators 2 and 5 have lower uptime.
Unresolved cases (fewer than 2 agreeing responses) count as incorrect for accuracy and are reported separately.

## Design variants (apply to every method that uses score statistics)
- Stats mode W50: rolling window of last 50 performed tasks (Round 1 setting)
- Stats mode EMA: exponentially decayed statistics, decay 0.95 (about the last 20 tasks) = adaptive update

## Seeds and tuning
- Tuning seeds 201-230, held-out seeds 301-330 (fresh; Round 1 seeds not reused).
- ONE pooled CS-tuned weight vector for all scenarios: highest mean tuning accuracy over R1-R3 among 0.1-step weight
  settings whose mean (decision time / accuracy-only decision time) over R1-R3 is <= 0.85. Tuned in W50 mode. Locked to file before held-out run.
- CS-default (0.35/0.20/0.15/0.15/0.15) and Round-1 CS-tuned (0.4/0.1/0.2/0.0/0.3) are also reported.

## Hypotheses (thresholds fixed now; primary variant = pooled CS-tuned, W50 mode unless stated)
- X1 Trade-off holds under stress: in each of R1, R2, R3, accuracy gap to accuracy-only <= 2 pp AND decision time <= 0.85 x accuracy-only.
- X2 CS can beat accuracy-only: in at least one of R2, R3, CS-tuned accuracy > accuracy-only and > decayed-reputation, with paired 95% CI excluding 0.
- X3 Quality-blind comparison: in each of R1-R3, CS-tuned has higher accuracy than random and round-robin (paired 95% CI excludes 0).
- X4 Extra parameters matter under stress: in R3, removing AV or TC (from CS-default and from CS-tuned, weights renormalised) changes
  accuracy by >= 0.5 pp (either direction) or decision time by >= 5%. (If a variant's weight for that parameter is already 0, it is reported as 'not applicable'.)
- X5 Adaptivity: in R1, CS-tuned under EMA mode has mean recovery <= 50 cases AND lower than under W50 (paired CI excludes 0).

All outcomes will be reported, including failures.
