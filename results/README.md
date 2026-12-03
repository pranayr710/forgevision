# Results

| file | produced by | what |
|---|---|---|
| `metrology_repeatability.json` | `bench/metrology_repeatability.py` | the same bolt in 10 positions: length and diameter spread, comparing the original engine, the edge-pair fix with fixed windows, and located windows |
| `subpixel.json` | `metrology/tests/subpixel_bench` (CI re-runs it) | edge-location error of the parabolic and ERF estimators over blur, noise and sub-pixel phase |
| `anomaly.json` | `bench/anomaly.py --data data/mvtec/screw` | image and pixel AUROC, AUPRO, memory, CPU latency and two-fold triage per backend |

CPU timings come from a 4-thread x86_64 cloud VM. Expect different absolute
numbers on other machines, but the same ordering.
