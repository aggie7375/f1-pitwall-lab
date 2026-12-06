# F1 Pitwall Lab

[![Offline Engine CI](https://github.com/aggie7375/f1-pitwall-lab/workflows/Offline%20Engine%20CI/badge.svg)](https://github.com/aggie7375/f1-pitwall-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**A data-driven race strategy engine for the 2026 Formula 1 grid.**

![F1 Pitwall Lab 2026 race strategy simulation showing baseline lap-by-lap running order with pit stops and a same-seed early pit override counterfactual](docs/assets/pitwall-hero-strategy.png)

**F1 Pitwall Lab** (`f1sim2026`) is a standalone, offline Python engine for simulating 2026 Formula 1 Grand Prix weekends across all **11 teams and 22 seats** (data cutoff: `2026-12-05T00:00:00Z`, Rounds 1–22). It packages the simulation engine, fitted parameters, 2026 sporting rules, and programmatic API—not a UI or finished game—so you can build strategy games, pit-wall tools, or Monte Carlo studies on top of it.

### What you can do with it
- **Simulate Grand Prix & Sprint Qualifying (`Q1/Q2/Q3` and `SQ1/SQ2/SQ3`):** Run playable 1-minute-tick Grand Prix Qualifying (18/15/13 min, 6/6/10 cut) or 2026 Sprint Qualifying (12/10/8 min, mandatory fresh `MEDIUM`/`MEDIUM`/`SOFT` dry tires), continuous multi-lap wet stints (`continuous_wet`), chronological tie-breaks, separate grid penalties, and tire-set handoff straight into the race.
- **Run a full Grand Prix or 100 km Sprint offline:** Step lap-by-lap across dry, wet, or changing weather with Pirelli `C1–C5` circuit-specific tire allocations, Safety Cars, VSCs, **Race Red-Flag standing restarts with free tire changes**, steward track-limits warnings & 5s/10s pit-served/post-race penalties, blue-flag lapped-car traffic, mistakes, retirements, and native 2026 reserve drivers (`CAM`, `HIR`, `TSU`)—no API keys or refitting needed.
- **Coordinate two cars & watch rivals react:** Issue lap-by-lap pit, compound, pace-mode (`CONSERVE` / `BALANCED` / `PUSH`), or **team-order swap (`swap_teammates` / `let_teammate_pass`)** calls, manage **pit-box double-stacking** queuing delays on same-lap teammate stops, or snapshot and branch from identical RNG states (`save_state()` / `load_state()`). Rival teams run reactive AI (`learned` or `rules_baseline`) and dynamically respond to your gaps, track position, and undercut attempts.

---

## Quickstart

Install offline using the pinned runtime lockfile (`numpy`, `scipy`, `pydantic`, `pyyaml`):

```bash
git clone https://github.com/aggie7375/f1-pitwall-lab.git
cd f1-pitwall-lab
pip install -r requirements.lock
pip install --no-deps .
```

Run an offline end-to-end Qualifying → Race demo (with a paired same-seed early-pit branch):

```bash
f1sim2026-demo --circuit Melbourne --seed 2026
f1sim2026-demo --circuit Silverstone --seed 42 --wet-late
f1sim2026-demo --circuit Shanghai --seed 2026 --sprint
```

*(Alias `pitwall-demo` runs the same CLI; `f1sim2026-demo` is preserved for full compatibility.)*

### Minimal Python Example

```python
from f1sim2026 import QualifyingEngine, RaceEngine

# 1. Run 2026 Grand Prix Qualifying (22 cars -> Q1/Q2/Q3) with a separate +5 grid penalty
q = QualifyingEngine()
q.reset(
    {
        "circuit": "Melbourne",
        "player_team": "McLaren",
        "grid_penalties": [
            {"driver_code": "VER", "penalty_type": "places", "places": 5, "reason": "PU penalty"}
        ],
    },
    seed=2026,
)
# Send NOR out immediately on fresh Softs, advance 3 minutes, then finish with AI
q.step({"driver_orders": {"NOR": {"send_out": True, "tire_set_id": "SOFT"}}, "advance_minutes": 3})
handoff = q.run_auto()  # Passes starting grid + remaining aged/fresh tire sets to the race

# 2. Start the Race from the Qualifying handoff, branch on Lap 16 with a player pit override
race = RaceEngine()
race.reset(
    {
        "circuit": "Melbourne",
        "player_team": "McLaren",
        "ai_policy": "learned",
        "grid_mode": "handoff",
        "qualifying_handoff": handoff.model_dump(),
    },
    seed=2026,
)

for _ in range(15):
    race.step({})
snapshot = race.save_state()  # Exact engine + RNG snapshot for same-seed branching

# Branch A: stay out on Lap 16
race.step({"driver_orders": {"NOR": {"pit_this_lap": False, "pace_mode": "BALANCED"}}})
while not race.get_state()["finished"]:
    race.step({})

# Branch B: force NOR to pit early on Lap 16 onto HARD tires (simulator estimate)
branch = RaceEngine()
branch.load_state(snapshot)
branch.step({"driver_orders": {"NOR": {"pit_this_lap": True, "next_compound": "HARD", "pace_mode": "PUSH"}}})
while not branch.get_state()["finished"]:
    branch.step({})

base_nor = next(c for c in race.get_state()["cars"] if c["driver_code"] == "NOR")
cf_nor = next(c for c in branch.get_state()["cars"] if c["driver_code"] == "NOR")
print(f"NOR baseline: P{base_nor['position']} (pits {base_nor['pit_laps']})")
print(f"NOR early pit L16 (simulator estimate): P{cf_nor['position']} (pits {cf_nor['pit_laps']})")
```

See **[docs/api.md](docs/api.md)** for full `reset` / `step` / `get_state` / `save_state` / `load_state` signatures, JSON schemas (`configs/json_schemas.json`), custom-grid overrides, changing-weather schedules (`configs/wet_interlagos_example.json`), and verbatim JSON responses.

---

## Validation Summary (Untouched Final Holdout: 2026 Rounds 19–22)

Models were developed on a strict temporal weekend split—**Train Rounds 1–14**, **Dev Ablation Rounds 15–18**, and **Untouched Final Holdout Rounds 19–22** (Mexico City, full-wet Interlagos Race & Qualifying, Las Vegas, Lusail)—evaluated across **40 Monte Carlo seeds per weekend**. Read the full **[Validation Report](docs/validation_report.md)** for reliability curves, per-weekend breakdowns, and Dev ablation results.

| Benchmark (Holdout R19–22) | Approach | Primary Metric | Secondary Metric |
| --- | --- | --- | --- |
| **One-lap race pace** (`n=3,658` dry laps) | `f1sim2026` hierarchical (`w25=0.30`) | **0.7293s** rel. MAE / 1.0164s rel. RMSE | 1.9128s abs. RMSE (unseen tracks) |
| | Circuit + compound baseline | 1.1794s rel. MAE / 1.4866s rel. RMSE | 2.1385s abs. RMSE |
| **2026 overtaking** (`n=1,990` close battles) | 2026 logistic model (no legacy DRS) | **0.8266 ROC-AUC** / **0.0796 Brier** | 0.0264 ECE (base-rate Brier: 0.1030) |
| **Dry pit timing** (`n=4,126` dry laps) | Learned causal logistic policy | **0.6826 ROC-AUC** / **0.0347 Brier** | 0.0091 ECE (base-rate Brier: 0.0369) |
| **Full-race Monte Carlo** (40 seeds × 4 GPs) | `f1sim2026` v1.1 (`learned` AI, `hl=4`, `C1–C5`) | **0.8012** Spearman ρ / **3.205** pos MAE | 8.25/10 top-10; **100%** tire legality |
| | `f1sim2026` v1.0 (`learned` AI) | 0.7974 Spearman ρ / 3.243 pos MAE | 8.25/10 top-10; **100%** tire legality |
| | `f1sim2026` v1.0 (`rules_baseline` AI) | 0.7891 Spearman ρ / 3.221 pos MAE | 8.25/10 top-10; **100%** tire legality |
| | Naive `baseline_grid_order` | 0.5790 Spearman ρ / 4.228 pos MAE | 7.50/10 top-10 |
| | Naive `baseline_pace_rank` | **0.8225** Spearman ρ / **3.045** pos MAE | Ignores grid order & traffic |
| **Qualifying Monte Carlo** (40 seeds × 4 Qs) | `QualifyingEngine` (Q1/Q2/Q3) | **0.711s** pole-gap MAE / 2.747 grid MAE | 0.8050 Spearman; Q1–Q3 runs calibrated |
| | Simple `pace_ranking_baseline` | 0.890s pole-gap MAE / 2.818 grid MAE | 0.8060 Spearman |

### Where It Won vs. Where It Lost
- **Wins:** Strong 2026 overtaking calibration without legacy DRS (`AUC 0.827`, 22.7% Brier reduction); 20.1% lower qualifying pole-gap MAE than pace ranking (`0.711s` vs `0.890s`) and **0.83–0.94 Spearman** on dry holdout qualifying (Lusail `0.941`, `9/10` Q3); plausible full-wet holdout Grand Prix behavior at Interlagos (`0.858` Spearman, `9/10` top-10, `100%` wet-tire switch, `3.14` vs `2.85` actual stops); `100%` dry two-compound legality; and confirmed dynamic rival propagation in paired same-seed pit-override tests (24 seeds each at Lusail and Austin: `100%` of seeds shifted rival pit laps, affecting `15.9–16.3` rival finishing positions on average—*simulator estimates, not verified history*).
- **Losses & failure modes:**
  - **Simpler `baseline_pace_rank` beat the race simulator on holdout Spearman (`0.8225` vs `0.7974`):** Because wet Interlagos and Las Vegas scrambled starting grids (`grid_order` dropped to `0.5790`), ranking purely by pace immediately teleports fast cars to the front, whereas the generative engine enforces realistic grid starts and on-track overtaking resistance.
  - **Multi-red-flag wet qualifying (Interlagos R20 Q):** Qualifying Spearman dropped to `0.5878` (`5/10` Q3 overlap; simulated `2.11` vs actual `1.00` Q3 runs) because real teams ran continuous multi-lap Intermediate stints between two red flags rather than discrete 3-minute out/push/in cycles.
  - **Unseen-circuit stop-count anomalies:** Without seeing 2026 Lusail or Mexico during R1–18 training, holdout rollouts under-predicted pit counts at Lusail (`1.38` vs `2.00` actual stops) and chaotic Mexico (`1.89` vs `3.29` stops, wider simulated P2/P10 gaps than Mexico's late-bunched finish). The shipped production parameters refit across all 22 completed rounds incorporate every circuit's observed degradation multiplier.

---

## Fitted vs. Rules-Based vs. Heuristic Components

| Component | Classification | Summary |
| --- | --- | --- |
| Team, driver, circuit race pace, fuel burn, track temp | **Fitted** | Regularized Ridge on 2026 clean green laps + 30% 2025 teammate-relative driver prior (`uncertainty` SEs stored in params) |
| Tire compound offsets, warm-up, bounded wear | **Fitted (physics-constrained)** | Monotone `SOFT > MEDIUM > HARD` ordering; bounded late-stint wear |
| 2026 dirty-air wake & close-battle overtaking/defending | **Fitted (2026-only)** | Fitted strictly on 2026 Active Aero / Override data; zero legacy DRS |
| Lap-1 starts, mistakes, retirements, SC/VSC hazards, green pit loss | **Fitted** | Empirical-Bayes shrunk 2026 driver, team, and circuit rates |
| AI `learned` pit-timing & compound-choice policy | **Fitted** | Causal logistic pit-timing + multinomial compound models with inventory/legality masking |
| Qualifying pace, track evolution, traffic, track-limits deletions | **Fitted (Qualifying data)** | Fitted directly on 2026 qualifying flying laps + race-control deletion logs |
| 2026 FIA Q1/Q2/Q3 (18/15/13 min, 6/6/10 cut), chronological tie-breaks, 107% check, separate grid penalties, Q3 soft return, race 2-compound rule, points (`25..1`, no FL point) | **Rules-based** | Deterministic 2026 FIA Sporting Regulations (`src/f1sim2026/rules.py`) |
| AI `rules_baseline` strategist | **Rules-based** | Weather crossovers, SC/VSC opportunistic stops, undercut/cover reaction, mandatory compound compliance |
| Late-stint tire cliffs, `CONSERVE`/`BALANCED`/`PUSH` trade-offs, SC/VSC pit discounts & bunching, extreme wet-dry mismatch penalties | **Heuristic / calibrated** | Physically grounded lap-resolution approximations |

### Unsupported Features
- **Sub-lap telemetry & chassis physics:** Corner-by-corner trajectories, straight-by-straight ERS battery deployment, brake/engine thermal modeling, and unsafe pit-release stewards inquiries are not modeled.
- **Ad hoc FIA circuit mandates:** Event-specific mandatory maximum stint lengths (such as special 25-lap caps) are not hardcoded by default unless configured via custom AI/player rules.

---

## Repository Structure, Reproduction, and Licensing

- `src/f1sim2026/` — Engine package (`QualifyingEngine`, `RaceEngine`, `models.py`, `ai_strategy.py`, `rules.py`, `schemas.py`, `cli.py`, bundled `data/fitted_params_2026.json`)
- `configs/` — Official 2026 11-team/22-seat roster, 2026 circuit parameters, FIA rules, sample dry/wet configs, and exported JSON schemas
- `tests/` — 25 automated invariant tests (tire legality, Q→Race tire handoff, timing/order consistency, seeded reproducibility, state branching, player overrides, 2026 GP & Sprint qualifying, continuous wet stints, race red-flag restarts, steward penalties, blue flags, double-stacking, team-order swaps, `C1–C5` allocations, native reserve drivers)
- `scripts/` — Reproducible OpenF1/FastF1 fetching, causal table building, training/ablation, validation, and hero-graphic scripts
- `docs/` — [API & Integration Guide](docs/api.md), [Validation Report](docs/validation_report.md), and figures
- `.github/workflows/ci.yml` — Offline CI running locked install, `pytest`, and dry/wet Qualifying-to-Race smoke demos

**License & data sources:** Engine source code is licensed under the **[MIT License](LICENSE)**. Fitted parameters are calibrated on completed 2026 Grands Prix Rounds 1–22 (cutoff `2026-12-05T00:00:00Z`) and 2025 driver-relative priors from [OpenF1](https://github.com/br-g/openf1) (CC BY-NC-SA 4.0) and [FastF1](https://github.com/theOehrly/Fast-F1) Jolpica results (MIT). Raw datasets are omitted. See **[DATA_AND_LICENSING.md](DATA_AND_LICENSING.md)** for full reproduction commands and upstream data-source attribution.

> **Unofficial Project Disclaimer:** F1 Pitwall Lab is an independent, unofficial project and is not affiliated with Formula One Licensing B.V., Formula One Management, the FIA, or any Formula 1 team. All trademarks belong to their respective owners.
