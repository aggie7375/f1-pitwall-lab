# F1 Pitwall Lab — API & Integration Reference

This reference documents the offline Python and JSON contract for integrating `f1sim2026` into a strategy game, simulation harness, or LLM agent. Machine-readable JSON Schemas for all config and action payloads are bundled in `configs/json_schemas.json` (and via `f1sim2026.export_json_schemas()`).

---

## 1. Engine Lifecycle

Both `QualifyingEngine` and `RaceEngine` expose the same five core methods:

| Method | Signature | Behavior |
| --- | --- | --- |
| `reset` | `reset(config: dict, seed: int = 42) -> dict` | Resets the session with deterministic RNG `seed` and returns the initial JSON-serializable state. |
| `step` | `step(player_actions: dict \| None = None) -> dict` | Advances 1 minute (Qualifying, or `advance_minutes`) or 1 lap (Race) and returns the updated state. |
| `get_state` | `get_state() -> dict` | Returns the current JSON-serializable state without advancing the simulation. |
| `save_state` | `save_state() -> dict` | Deep-copies full engine state and NumPy RNG `bit_generator.state` for exact branching. |
| `load_state` | `load_state(snapshot: dict) -> dict` | Restores exact engine state and RNG stream from `save_state()`. |

Qualifying-specific handoff helpers:
- `run_auto() -> QualifyingToRaceHandoff`: Runs Q1/Q2/Q3 to completion using AI teams and returns the race handoff object (`starting_grid`, `raw_qualifying_classification`, `remaining_tire_inventories`).
- `to_race_handoff() -> QualifyingToRaceHandoff`: Returns the handoff once `state["finished"] == True`.

---

## 2. Qualifying Actions (`QualifyingEngine.step`)

```json
{
  "driver_orders": {
    "NOR": {
      "send_out": true,
      "tire_set_id": "NOR_SOFT_1",
      "run_plan": "single_push"
    },
    "PIA": {
      "send_out": false
    }
  },
  "advance_minutes": 1
}
```

- `send_out`: release driver from garage onto track on this clock tick.
- `tire_set_id`: exact `set_id` from `state["player_drivers"][i]["available_tire_sets"]` (e.g. `"NOR_SOFT_1"`, `"NOR_SOFT_Q3"` in Q3) or compound shortcut (`"SOFT"`, `"MEDIUM"`, `"HARD"`, `"INTERMEDIATE"`, `"WET"`).
- `run_plan`: `"single_push"` (3 min: out + push + in) or `"double_push"` (5 min: out + push + cool + push + in).
- `advance_minutes`: integer `1..20` (default `1`).
- **Unsupported format:** Passing `session_format="sprint_qualifying"` in `QualifyingConfig` raises `UnsupportedSessionFormatError`.

### Qualifying-to-Race Tire Inventory Handoff
Every set used in Q1, Q2, or Q3 accumulates `age_laps` (`fresh=False`) and is carried intact into `RaceEngine` when using `grid_mode="handoff"` or `grid_mode="auto_qualifying"`. Under 2026 FIA rules, Q3 participants return their dedicated `*_SOFT_Q3` set (`returned=True`, blocked from race use), while Q1/Q2 eliminated drivers keep it unlocked and fresh for the race.

---

## 3. Race Actions (`RaceEngine.step`)

```json
{
  "driver_orders": {
    "NOR": {
      "pit_this_lap": true,
      "next_compound": "HARD",
      "next_tire_set_id": null,
      "pace_mode": "PUSH"
    },
    "PIA": {
      "pit_this_lap": false,
      "pace_mode": "CONSERVE"
    }
  }
}
```

- `pit_this_lap`: if `true`, the car pits at the end of the upcoming lap.
- `next_compound`: `"SOFT" | "MEDIUM" | "HARD" | "INTERMEDIATE" | "WET"`.
- `next_tire_set_id`: optional exact `set_id` from `state["player_drivers"][i]["available_tire_sets"]`.
- `pace_mode`: `"CONSERVE"` (+0.28s/lap, 0.80x wear, 0.70x mistake hazard), `"BALANCED"`, or `"PUSH"` (-0.22s/lap, 1.24x wear, 1.45x mistake hazard).
- Passing `{}` delegates player drivers to the configured AI policy (`"learned"` or `"rules_baseline"`).

---

## 4. Custom Grid, Custom Weather, and State Branching

### Custom Grid Override
```python
from f1sim2026 import RaceEngine

custom_grid = [
    "NOR", "PIA", "ANT", "RUS", "LEC", "HAM", "VER", "HAD", "SAI", "ALB",
    "LAW", "LIN", "BEA", "OCO", "HUL", "BOR", "GAS", "COL", "ALO", "STR",
    "PER", "BOT",
]
engine = RaceEngine()
state = engine.reset(
    {
        "circuit": "Monza",
        "grid_mode": "custom",
        "custom_grid": custom_grid,
        "starting_compounds": {"NOR": "SOFT", "PIA": "MEDIUM"},
        "player_team": "McLaren",
    },
    seed=42,
)
```

### Changing Weather Schedule (See also `configs/wet_interlagos_example.json`)
```python
state = engine.reset(
    {
        "circuit": "Interlagos",
        "grid_mode": "auto_qualifying",
        "player_team": "Ferrari",
        "weather_schedule": [
            {"start_step": 1,  "wetness": "DRY",  "rain_intensity": 0.0,  "track_temp_c": 32.0, "air_temp_c": 23.0},
            {"start_step": 20, "wetness": "DAMP", "rain_intensity": 0.45, "track_temp_c": 24.0, "air_temp_c": 19.0},
            {"start_step": 28, "wetness": "WET",  "rain_intensity": 0.78, "track_temp_c": 21.0, "air_temp_c": 18.0},
            {"start_step": 46, "wetness": "DRY",  "rain_intensity": 0.0,  "track_temp_c": 27.0, "air_temp_c": 21.0},
        ],
    },
    seed=99,
)
```

### Branching from a Saved State
```python
for _ in range(15):
    engine.step({})
snapshot = engine.save_state()  # JSON-serializable dict

alt = RaceEngine()
alt.load_state(snapshot)
alt.step({"driver_orders": {"NOR": {"pit_this_lap": True, "next_compound": "HARD", "pace_mode": "PUSH"}}})
```
*All branched counterfactual outcomes are simulator estimates, not verified historical results.*

---

## 5. Verbatim State Snapshots

### Qualifying Step (`Q1`, Minute 3)
```json
{
  "session_type": "GRAND_PRIX_QUALIFYING",
  "circuit": "Melbourne",
  "seed": 2026,
  "segment": "Q1",
  "minute_in_segment": 3,
  "minutes_remaining_in_segment": 15,
  "elapsed_session_min": 3,
  "finished": false,
  "weather": {"start_step": 0, "wetness": "DRY", "rain_intensity": 0.0, "track_temp_c": 32.0, "air_temp_c": 23.0},
  "red_flags_count": 0,
  "player_team": "McLaren",
  "leaderboard": [
    {"position": 1, "driver_code": "HAD", "team": "Red Bull Racing", "best_time_s": 80.382, "runs_in_segment": 1, "on_track": true, "invalidated_laps": 0, "in_elimination_zone": false},
    {"position": 2, "driver_code": "HAM", "team": "Ferrari", "best_time_s": 80.595, "runs_in_segment": 1, "on_track": true, "invalidated_laps": 0, "in_elimination_zone": false},
    {"position": 3, "driver_code": "NOR", "team": "McLaren", "best_time_s": 81.02, "runs_in_segment": 1, "on_track": false, "invalidated_laps": 0, "in_elimination_zone": false}
  ]
}
```

### Race Step (Lap 1)
```json
{
  "session_type": "GRAND_PRIX_RACE",
  "circuit": "Melbourne",
  "seed": 2026,
  "lap": 1,
  "total_laps": 58,
  "laps_remaining": 57,
  "finished": false,
  "track_status": "GREEN",
  "sc_count": 0,
  "vsc_count": 0,
  "wet_race_occurred": false,
  "weather": {"start_step": 1, "wetness": "DRY", "rain_intensity": 0.0, "track_temp_c": 33.0, "air_temp_c": 24.0},
  "cars": [
    {
      "position": 1, "driver_code": "ANT", "driver_number": 12, "team": "Mercedes",
      "grid_position": 1, "status": "RUNNING", "laps_completed": 1, "laps_down": 0,
      "cumulative_time_s": 94.097, "last_lap_time_s": 94.097,
      "gap_to_leader_s": 0.0, "interval_to_ahead_s": 0.0,
      "compound": "MEDIUM", "tire_age_laps": 1, "stint_number": 1, "pit_stops": 0,
      "pit_laps": [], "compounds_used": ["MEDIUM"], "dry_compounds_used": ["MEDIUM"],
      "tire_legality_ok": true, "pace_mode": "BALANCED", "points": 0
    }
  ]
}
```

---

## 6. Supported 2026 Circuits (`configs/tracks_2026.json`)
`Melbourne`, `Shanghai`, `Suzuka`, `Miami`, `Montreal`, `Monte Carlo`, `Catalunya`, `Spielberg`, `Silverstone`, `Spa-Francorchamps`, `Hungaroring`, `Zandvoort`, `Monza`, `Madring`, `Baku`, `Kuala Lumpur`, `Singapore`, `Austin`, `Mexico City`, `Interlagos`, `Las Vegas`, `Lusail`, and `Yas Marina Circuit` (2025-anchored template for Round 23).
