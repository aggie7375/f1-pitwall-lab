# Data Sources, Reproducibility, and Licensing Audit

## Unofficial Project Notice

**F1 Pitwall Lab** (`f1sim2026`) is an **unofficial open-source project** and is not affiliated with, endorsed by, or associated in any way with Formula One Licensing B.V., Formula One Management, the FIA, or any Formula 1 team or driver. All team, driver, and circuit names appear strictly as nominative sporting references. All visuals in this repository are original matplotlib graphics containing no Formula 1 or team logos or brand assets.

---

## Data Cutoff and Sources

- **Data cutoff:** `2026-12-05T00:00:00Z`
- **2026 coverage:** All **22 completed 2026 Grands Prix and Qualifying sessions** (Rounds 1–22, Melbourne 2026-03-08 through Lusail 2026-11-29; Abu Dhabi Round 23 runs 2026-12-06 and is excluded).
- **2025 era-distinguished prior:** All **24 completed 2025 Grands Prix and Qualifying sessions**, used **strictly** for teammate-relative driver skill shrinkage (`w25 = 0.30`) and unseen-circuit base lap anchoring (`era="2025_ground_effect_drs"`). Legacy 2025 team pace and 2025 DRS overtaking parameters are never carried into 2026.

| Data Source | What Was Used | Upstream License / Terms | Raw Data Included Here? |
| --- | --- | --- | --- |
| [OpenF1 API](https://github.com/br-g/openf1) | Unauthenticated 2026 & 2025 lap timing, sectors, stints, pit durations, intervals, lap-end positions, weather, race control messages, overtakes, starting grids | **CC BY-NC-SA 4.0** (Attribution-NonCommercial-ShareAlike 4.0 International) | **No** (omitted) |
| [FastF1](https://github.com/theOehrly/Fast-F1) (Jolpica / Ergast results only) | Official schedules, starting grid positions, classifications, retirement statuses, and official Q1/Q2/Q3 times (no F1TV / live-timing auth used) | **MIT License** (library); Formula 1 Digital Products Terms restrict live-timing scraping/redistribution (live-timing endpoints were not used) | **No** (omitted) |

---

## Licensing and Upstream Attribution

- **Source code (`src/`, `tests/`, `scripts/`, `docs/`, `configs/rules_2026.json`):** Licensed under the **[MIT License](LICENSE)** (Copyright © 2026 Agathiya Ramalingam).
- **Raw timing datasets:** Intentionally **omitted** from this repository.
- **Bundled fitted parameters (`params/fitted_params_2026.json`, `src/f1sim2026/data/fitted_params_2026.json`):** Compact derived statistical aggregates fitted on historical API data from [OpenF1](https://github.com/br-g/openf1) (**CC BY-NC-SA 4.0**, attribution to OpenF1 / Bruno Godefroy) and [FastF1](https://github.com/theOehrly/Fast-F1) Jolpica results (**MIT**). Users deploying the bundled OpenF1-derived parameter files in commercial products should verify compliance with OpenF1's CC BY-NC-SA 4.0 license terms or refit parameters locally from a commercially licensed data source using the reproduction workflow below.

---

## Reproducing the Fit Locally

To fetch fresh data from OpenF1 and FastF1/Jolpica and refit all parameters from scratch:

```bash
pip install -e ".[dev,retrain]"

# 1. Fetch and audit completed 2026 weekends and lean 2025 driver-prior weekends
python scripts/fetch_and_audit_data.py --years 2026 --out-dir research/data
python scripts/fetch_and_audit_data.py --years 2025 --out-dir research/data_2025

# 2. Build strictly causal lap-level Race and Qualifying feature tables
python scripts/build_modeling_tables.py --data-dir research/data
python scripts/build_modeling_tables.py --data-dir research/data_2025

# 3. Run Dev ablations (R1-14 -> R15-18) and untouched Final Holdout (R1-18 -> R19-22)
python scripts/run_validation_suite.py --phase dev
python scripts/run_validation_suite.py --phase final_holdout

# 4. Refit production parameters on all 22 completed 2026 rounds (w25=0.30)
python scripts/train_and_ablate.py --train-max-round 22 --prior-weight 0.30 --out params/fitted_params_2026.json
cp params/fitted_params_2026.json src/f1sim2026/data/fitted_params_2026.json
```
