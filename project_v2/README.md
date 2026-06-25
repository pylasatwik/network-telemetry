# Network Telemetry Fault Detection

## Setup & Run

```bash
pip install -r requirements.txt
python run_all.py

# Re-run with a different seed (for the live defence)
python run_all.py --seed 1234
```

## Structure

```
├── run_all.py
├── config.yaml            # fault schedule, site profiles, seed
├── requirements.txt
├── code/
│   ├── generate.py        # synthetic telemetry + fault injection
│   ├── detect.py          # anomaly detection + root cause attribution
│   ├── evaluate.py        # evaluation protocol (only file reading ground_truth/)
│   └── plot.py            # figures
├── data/
│   ├── telemetry.csv
│   └── scored_telemetry.csv
├── ground_truth/
│   └── fault_labels.csv   # never imported by detect.py
├── outputs/
│   ├── alerts.csv
│   └── metrics.json
└── plots/
```

## Design Notes

**Generator** — 10 sites across 4 profiles (urban-high, urban-mid, suburban, rural). KPIs are correlated via shared demand signal: traffic drives CPU, CPU drives temperature, interference degrades signal and drop rate. Double-peak daily seasonality (morning + evening rush) with a 28% weekend reduction. 25 fault events across all 6 archetypes; 3 faint ones in the training window to simulate dirty training data.

**Detector** — Isolation Forest (200 trees, contamination=3%) trained per site on days 1–10. Rank-averaged 60/40 with a per-KPI robust z-score baseline. Threshold chosen to stay within ≤2 false alarms per site per day without using test labels.

**Evaluation** — Event-level P/R/F1 with a 10% overlap rule. Point-level F1 reported with and without point-adjust (PA inflates recall by crediting the entire GT window once any predicted point overlaps — standard F1 is the operationally honest number). Per-archetype breakdown, detection delay, attribution hit-rate, and a failure case study on the hardest class (F2 — clock sync drift).

**Anti-gaming** — F2 severity is kept at 0.43–0.52, producing only a 3–5% handover degradation. At least one archetype (F2) achieves recall=0, which is expected and not papered over.

```bash
# verify detect.py never reads ground truth
grep -r "ground_truth" code/detect.py code/generate.py   # should return nothing
```
