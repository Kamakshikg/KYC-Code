# Accuracy-floor selection: rules written before any run
Method: online validators with VA >= (best online VA - delta) are ranked by lowest mean response time.
If fewer than 3 qualify, remaining places go to the next highest VA.
delta grid: 0.00 to 0.20 step 0.01. Tuning seeds 501-530, held-out seeds 601-630 (unused before).
Tuning rule: lowest mean decision-time ratio to accuracy-only, subject to mean accuracy >= accuracy-only - 0.5 points.
One delta for the main study; one pooled delta for R1-R3.
Pass rule per setting (held-out, paired 95% CI): accuracy loss vs accuracy-only has upper bound <= 0.5 points AND decision time <= 0.85 x accuracy-only.
Also reported: comparison with the existing tuned/pooled score, recovery, network size (delta unchanged). All outcomes reported.
