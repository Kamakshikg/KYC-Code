# Contribution-aware validator selection for KYC verification

Code for the manuscript of the same topic. All simulation data are synthetic.

Results are kept separately: https://github.com/Kamakshikg/KYC-Data.git. To redraw figures or summaries without rerunning,
copy the data folders `r1`, `r2` and `fabric` into this folder first.

| Folder | Contents |
|---|---|
| `r1/` | Main study: simulator, weight tuning, held-out tests |
| `r2/` | Stress scenarios, sensitivity, network size, accuracy-floor variant; rule files `SPEC_*.md` |
| `fabric/` | Chaincode and Caliper benchmark scripts (see `fabric/README.md`) |

## Reproducing the simulation
    pip install -r requirements.txt
    cd r1 && python tune.py && python heldout.py
    cd ../r2 && python tune2.py && python heldout2.py && python ext.py && python chk.py && python floor.py
    cd .. && mkdir -p fig && python figs.py

## Fabric results
    cd fabric && python fab.py && node c.js && python fig9.py
`fab.py` summarises the three reports from the data repository, `c.js` is the block-conflict model and `fig9.py` draws the benchmark figure.
To rerun the benchmark itself, follow `fabric/README.md`.
