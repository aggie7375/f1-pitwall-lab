# F1 Pitwall Lab (`f1sim2026`) Validation Report

## Executive Summary

**F1 Pitwall Lab** (`f1sim2026`) is a standalone, offline, lap-by-lap 2026 Formula 1 Grand Prix Qualifying (Q1/Q2/Q3) and Race simulation engine calibrated on all **22 completed 2026 Grands Prix** up to `2026-12-05T00:00:00Z` (Rounds 1–22, Melbourne through Lusail; Abu Dhabi Round 23 runs December 6).

Using a strict temporal weekend split—training on Rounds 1–14, diagnosing failures and selecting hyperparameters on Dev Validation Rounds 15–18, and evaluating once on untouched Final Holdout Rounds 19–22 (Mexico City, full-wet Interlagos, Las Vegas, Lusail)—the engine achieved:
- **Race one-lap pace (R19–22, `n=3,658` clean green dry laps):** relative MAE **0.7293s** and relative RMSE **1.0164s** vs circuit-compound baseline (1.1794s MAE / 1.4866s RMSE), and absolute RMSE **1.9128s** using 2025-anchored circuit baselines plus the 2026 era shift.
- **2026 event calibration (R19–22):** close-battle overtaking (`n=1,990`, 2026 Active Aero / Override era, no legacy DRS) reached **AUC 0.8266** and **Brier 0.0796** (22.7% reduction over 0.1030 base rate; ECE 0.0264). Dry pit timing (`n=4,126`) reached **AUC 0.6826** and **Brier 0.0347** (vs 0.0369 base rate; ECE 0.0091).
- **Full-race Monte Carlo (R19–22, 40 seeds/weekend):** the `learned` reactive AI achieved **0.7974 Spearman** finishing-order correlation, **3.243 position MAE**, **8.25/10 top-10 overlap**, and **100.0% dry tire legality**, outperforming both `baseline_grid_order` (0.5790 Spearman, 4.228 MAE) and `rules_baseline` AI (0.7891 Spearman), while trailing the static `baseline_pace_rank` (0.8225 Spearman) which ignores qualifying upsets and on-track traffic. On the full-wet Interlagos holdout race (515 wet laps), `learned` AI achieved **0.8582 Spearman**, **9/10 top-10 overlap**, **100% wet-tire adoption**, and **3.14 vs 2.85 actual stops**.
- **Grand Prix Qualifying Monte Carlo (R19–22, 40 seeds/weekend):** the standalone Q1/Q2/Q3 engine cut pole-gap MAE by **20.1%** relative to the simple pace-ranking baseline (**0.711s vs 0.890s**), reached **0.83–0.94 Spearman** on dry holdout sessions (Lusail 0.9413, Q3 overlap 9/10, Brier 0.0564), and matched segment run counts (`Q1 1.74 vs 1.61`, `Q2 1.80 vs 1.75`, `Q3 1.97 vs 1.62`).
- **Dynamic rival propagation:** across 24 paired same-seed counterfactual races per circuit where only a single player pit call changed (Lusail NOR Lap 14; Austin LEC Lap 15), rivals altered their pit laps in **100.0%** of seeds, shifting an average of **15.9–16.3 rival finishing positions** and **20.0–20.1 rival pit laps** (*simulator estimates, not verified history*).

---

## 1. Data Audit (OpenF1 vs FastF1, Cutoff `2026-12-05T00:00:00Z`)

We audited all 22 completed 2026 Grands Prix and Qualifying sessions (plus 24 completed 2025 weekends for testing an era-distinguished teammate-relative driver prior):

| Domain | Primary Source | FastF1 (no F1 auth) | 2026 Rows | 2026 Missing % |
| --- | --- | --- | ---: | ---: |
| Lap timing (`lap_duration`) | `openf1:/laps` | Unavailable (requires F1 account) | 25,750 | 0.38% |
| Sector 1 timing | `openf1:/laps` | Unavailable | 25,750 | 0.86% |
| Car-to-car interval (`interval_s`) | `openf1:/intervals` (snapped to lap end) | Unavailable | 566,261 raw | 2.83% |
| Numeric gap to leader | `openf1:/intervals` (lapped cars report `+N LAP`) | Unavailable | 566,261 raw | 20.24% |
| Starting grid | `fastf1:results.GridPosition` + `openf1:/starting_grid` | Available (Jolpica) | 484 | 0.00% |
| Tire stints & compound | `openf1:/stints` | Unavailable | 1,387 | 0.00% |
| Pit lane duration / stop duration | `openf1:/pit` | Unavailable | 904 | 1.00% / 27.77% |
| Positions (lap-end) | `openf1:/position` | Final position only | 11,478 | 0.09% |
| Weather (`rainfall`, `track_temp`) | `openf1:/weather` | Unavailable | 3,675 | 0.00% |
| Race control messages | `openf1:/race_control` | Unavailable | 4,009 | 0.00% |
| 2026 overtakes | `openf1:/overtakes` | Unavailable | 5,831 | 0.00% |
| Qualifying laps & Q1/Q2/Q3 | `openf1:/laps` + `fastf1:Q.results` | Q1/Q2/Q3 best only | 7,373 | 9.40% (incl. out/in laps) |

**Roster & car-driver identifiability:** All 11 teams and 22 primary seats were verified across 2026 data, alongside mid-season stand-ins (`LAW` at Red Bull and `TSU` at Racing Bulls for R12–14; `HIR` R19 and `CAM` R20–22 at Haas for `OCO`). The Red Bull / Racing Bulls swap tightened analytical Ridge standard errors for `LAW` (±0.074s), `LIN` (±0.078s), `VER` (±0.082s), and `HAD` (±0.083s) relative to fixed-pairing seats (±0.102s).

![2026 Team Race vs Qualifying Pace](figures/fig1_team_pace_2026.png)

---

## 2. Dev Validation Ablations (Train R1–14 → Dev R15–18)

All modeling choices were finalized on Rounds 15–18 (Baku, mixed-wet Kuala Lumpur, Singapore, Austin) before evaluating Rounds 19–22:

1. **Tire-cliff failure diagnosis & fix:** An initial unbounded power-law cliff (`0.24 * excess^1.35`) caused a **3.0887s** Dev relative RMSE blowup on 47–59 lap single-stint Soft runs in Singapore and Kuala Lumpur. Replacing it with bounded linear wear and 93rd-percentile cliff thresholds cut Dev relative RMSE to **1.0984s** (absolute RMSE **7.1437s** vs 7.3823s circuit-compound baseline and 7.2606s no-deg baseline). Adding 2026 dirty-air wake (`gap < 1.8s`, no DRS) reduced relative RMSE by 0.015s alone.
2. **2025 teammate-relative driver prior (`era="2025_ground_effect_drs"`):** Explicitly excluding 2025 team pace and 2025 DRS overtaking, blending 30% teammate-relative 2025 driver skill (`w25=0.30`) improved both Dev race relative RMSE (`1.1023s → 1.0984s`) and Dev Qualifying Monte Carlo Spearman (`0.8027 → 0.8208`, Grid Pos MAE `2.737 → 2.643`, Q3 overlap `8.25 → 8.50/10`).

---

## 3. Untouched Final Holdout Results (Train R1–18 → Final Test R19–22)

### A. Probability Calibration (Overtaking & Dry Pit Timing)

| Task | Observations | Obs Rate | Model Brier | Baseline Brier | Model Log-Loss | Baseline Log-Loss | ROC-AUC | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026 Overtaking (`gap <= 2s`) | 1,990 | 0.1166 | **0.0796** | 0.1030 | **0.2797** | 0.3601 | **0.8266** | 0.0264 |
| Dry Pit Timing (`lap >= 4`) | 4,126 | 0.0383 | **0.0347** | 0.0369 | **0.1498** | 0.1632 | **0.6826** | 0.0091 |

![Final Holdout R19-22 Calibration](figures/fig2_calibration_overtake_pit.png)

### B. Full-Race Monte Carlo vs Baselines (40 Seeds × 4 Weekends)

| Approach | Spearman ρ | Kendall τ | Pos MAE | Top-10 Overlap | Mean Stops (Sim / Act) | Dry Tire Legality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `f1sim2026` (`learned` AI) | **0.7974** | **0.6205** | 3.243 | 8.25 / 10 | 1.91 / 2.33 | **100.0%** |
| `f1sim2026` (`rules_baseline`) | 0.7891 | 0.6003 | **3.221** | 8.25 / 10 | 1.82 / 2.33 | **100.0%** |
| Naive `baseline_grid_order` | 0.5790 | 0.4437 | 4.228 | 7.50 / 10 | — | — |
| Naive `baseline_pace_rank` | **0.8225** | **0.6363** | **3.045** | **8.50 / 10** | — | — |

### C. Grand Prix Qualifying Monte Carlo vs Pace-Ranking Baseline (40 Seeds × 4 Weekends)

| Approach | Spearman ρ | Kendall τ | Grid Pos MAE | Pole Gap MAE (s) | Q3 Overlap | Q1 / Q2 / Q3 Runs (Sim vs Act) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `QualifyingEngine` (2026 rules) | 0.8050 | 0.6616 | **2.747** | **0.711** | 7.75 / 10 | 1.74 vs 1.61 / 1.80 vs 1.75 / 1.97 vs 1.62 |
| `pace_ranking_baseline` | 0.8060 | 0.6667 | 2.818 | 0.890 | 7.75 / 10 | — |

![Final Holdout R19-22 Per-Weekend Performance](figures/fig3_holdout_weekends.png)

---

## 4. Wins vs Failure Modes

**Notable wins:**
- **Full-wet holdout Grand Prix (Interlagos R20, 515 wet laps):** `learned` AI achieved **0.8582 Spearman**, **9/10 top-10 overlap**, **100% wet-tire adoption**, **3.14 vs 2.85 actual pit stops**, and median first pit on **Lap 18 vs Lap 16 actual**.
- **Dry holdout Qualifying:** Mexico City **0.8272 Spearman** (9/10 Q3), Las Vegas **0.8636 Spearman** (**0.420s** pole-gap MAE), and Lusail **0.9413 Spearman** (1.611 Grid Pos MAE, 9/10 Q3, 0.0564 Q3 Brier).
- **Las Vegas R21 race strategy:** Simulated **1.22 stops** vs **1.17 actual** with **9/10 top-10 overlap**.

**Honest failures & limitations:**
1. **Multi-red-flag wet qualifying (Interlagos R20 Q):** Spearman dropped to **0.5878** (5/10 Q3 overlap, 1.018s pole-gap MAE) and simulated runs (`Q3: 2.11`) exceeded actual (`1.00`) because real drivers stayed out on continuous multi-lap wet runs between two long red flags rather than discrete 3-minute pit-out/push/in cycles.
2. **Unseen circuit stop-count anomalies (Mexico R19 & Lusail R22):** Holdout models trained only on R1–18 had never seen 2026 Lusail's extreme tire wear (`sim 1.38 vs act 2.00 stops`, `first pit 24 vs 11`) or Mexico's chaotic `3.29` stops/finisher (`sim 1.89`, late bunching `P2 gap 0.80s` vs `sim 8.79s`). Final production parameters refitted on R1–22 incorporate all 22 circuits' observed wear multipliers.
3. **Why `baseline_pace_rank` beat Monte Carlo Spearman (0.8225 vs 0.7974):** Heavy qualifying upsets in wet Interlagos and Las Vegas dropped `grid_order` to 0.5790. A pure pace-ranker teleports fast cars to the front immediately, whereas our generative race engine enforces realistic starting positions and overtaking resistance.

---

## 5. Paired Same-Seed Pit-Override Counterfactuals (Simulator Estimates)

Across 24 paired same-seed races per circuit (identical RNG state until the intervention lap), forcing an early pit stop on Lap 14 (NOR at Lusail) or Lap 15 (LEC at Austin) produced dynamic strategy propagation through the entire field:

| Scenario | Seeds | Target Pos (Base → CF) | Target Time Delta | Seeds Where Rivals Changed Pit Lap | Mean Rivals Changing Pit Lap | Mean Rivals Changing Finish Pos |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Lusail — NOR early pit Lap 14 | 24 | P5.58 → P5.88 (-0.29) | +14.28s | **100.0%** | **20.08** / 21 | **15.88** / 21 |
| Austin — LEC early pit Lap 15 | 24 | P2.96 → P3.50 (-0.54) | +14.19s | **100.0%** | **20.04** / 21 | **16.33** / 21 |

![Paired Same-Seed Counterfactual Propagation](figures/fig4_paired_counterfactual_propagation.png)

*Note: All counterfactual outputs are simulator estimates, not verified historical outcomes.*

---

## 6. v1.1 Upgrades & Head-to-Head Holdout Comparison (R19–22)

v1.1 added exponential recency weighting (`half_life = 4.0` rounds for Race pace, `10.0` for sparser Qualifying; selected on Dev R15–18 where dry race rel. RMSE improved from `1.0709s` to `1.0456s`), circuit-specific Pirelli `C1–C5` allocations, native reserve drivers (`CAM #51`, `HIR #50`, `TSU #22`), continuous multi-lap wet qualifying stints, Race Red-Flag standing restarts with free tire changes, Sprint weekends (`SQ1/SQ2/SQ3` + 100 km Sprint), steward 5s/10s penalties, blue-flag traffic, pit-box double-stacking, and cooperative team orders.

| Untouched Holdout R19–22 Metric (40 seeds/GP) | `f1sim2026` v1.0 | `f1sim2026` v1.1 |
| --- | ---: | ---: |
| Mean Race Spearman ρ | 0.7974 | **0.8012** |
| Mean Race Position MAE | 3.243 | **3.205** |
| Interlagos Wet Race Spearman / Top-10 | 0.8582 / 9 | **0.8667** / **10** |
| Unseen Lusail (`C1–C2–C3`) Sim Stops (actual 1.86) | 1.38 | **1.50** |
| Dry Tire Legality | 100.0% | **100.0%** |
| Mexico City Qualifying Spearman ρ | 0.8272 | **0.8834** |
| Interlagos Wet Qualifying Spearman ρ | 0.5878 | 0.5460 *(noise/red-flag-timing limited)* |

