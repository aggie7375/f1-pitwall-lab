"""Playable lap-by-lap 2026 Formula 1 Grand Prix Race Simulation Engine.

Public API:
  - reset(config, seed) -> state dict
  - step(player_actions) -> state dict (advances 1 lap)
  - get_state() -> JSON-serializable state dict
  - save_state() / load_state(snapshot) -> exact deterministic branching

Supports:
  - Auto-qualifying (via QualifyingEngine), explicit QualifyingToRaceHandoff, or custom-grid override
  - All 11 teams and 22 seats under 2026 regulations (no legacy DRS assumptions)
  - Dry, wet, and changing weather schedules
  - Safety Car and Virtual Safety Car periods with pit-loss discounts & SC bunching
  - Tire inventory tracking and 2026 two-compound dry legality
  - Player strategy overrides with reactive rival AI (learned or rules_baseline)
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from f1sim2026.ai_strategy import decide_race_ai_action
from f1sim2026.models import SimulationParams
from f1sim2026.qualifying_engine import DEFAULT_PARAMS_PATH, QualifyingEngine
from f1sim2026.rules import (
    DRY_COMPOUNDS,
    WET_COMPOUNDS,
    check_race_tire_legality,
    default_race_only_inventory,
    race_points_for_position,
    select_tire_set_from_inventory,
)
from f1sim2026.schemas import (
    Compound,
    DriverRaceAction,
    QualifyingConfig,
    RaceConfig,
    RacePlayerActions,
    TireSet,
    WeatherSegment,
)


def _weather_at_lap(schedule: list[WeatherSegment], lap: int) -> WeatherSegment:
    active = schedule[0]
    for seg in sorted(schedule, key=lambda s: s.start_step):
        if seg.start_step <= lap:
            active = seg
    return active


class RaceEngine:
    """Standalone, deterministic, lap-by-lap 2026 Formula 1 Race Simulator."""

    def __init__(self, params_path: str | Path | None = None):
        self._default_params_path = Path(params_path) if params_path else DEFAULT_PARAMS_PATH
        self.params: SimulationParams | None = None
        self.config: RaceConfig | None = None
        self.rng: np.random.Generator | None = None
        self.seed: int = 42
        self._state: dict[str, Any] = {}

    def reset(self, config: dict[str, Any] | RaceConfig | None = None, seed: int = 42) -> dict[str, Any]:
        """Initialize a new 2026 Grand Prix race from lights out."""
        cfg = RaceConfig.model_validate(config or {})
        p_path = Path(cfg.params_path) if cfg.params_path else self._default_params_path
        self.params = SimulationParams.from_json(p_path)
        self.config = cfg
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        tr = self.params.get_track(cfg.circuit)
        total_laps = int(cfg.total_laps if cfg.total_laps is not None else tr["total_laps"])
        roster = cfg.roster_override if cfg.roster_override else self.params.roster
        roster_map = {str(r["driver_code"]): r for r in roster}

        # Resolve starting grid & tire inventories via handoff / auto_qualifying / custom
        handoff = cfg.qualifying_handoff
        if handoff is None and cfg.grid_mode == "auto_qualifying":
            q_eng = QualifyingEngine(params_path=p_path)
            q_cfg = QualifyingConfig(
                circuit=cfg.circuit,
                player_team=None,
                weather_schedule=cfg.qualifying_weather_schedule or [
                    WeatherSegment(start_step=0, wetness="DRY", rain_intensity=0.0, track_temp_c=float(tr.get("typical_track_temp_c", 33.0)), air_temp_c=23.0)
                ],
                grid_penalties=cfg.grid_penalties,
                custom_tire_inventories=cfg.custom_tire_inventories,
                roster_override=cfg.roster_override,
                params_path=str(p_path),
                ai_policy=cfg.ai_policy,
            )
            q_eng.reset(q_cfg, seed=self.seed + 100003)
            handoff = q_eng.run_auto()

        grid_slots: list[dict[str, Any]] = []
        inventories: dict[str, list[TireSet]] = {}
        if handoff is not None and cfg.grid_mode in ("auto_qualifying", "handoff"):
            for g in sorted(handoff.starting_grid, key=lambda x: x.grid_position):
                grid_slots.append({
                    "grid_position": g.grid_position,
                    "driver_code": g.driver_code,
                    "driver_number": g.driver_number,
                    "team": g.team,
                    "pit_lane_start": g.pit_lane_start,
                })
            inventories = deepcopy(handoff.remaining_tire_inventories)
            if cfg.custom_tire_inventories:
                for k, v in cfg.custom_tire_inventories.items():
                    inventories[k] = deepcopy(v)
        else:
            # Custom grid mode (or fallback to roster order)
            ordered_codes = list(cfg.custom_grid) if cfg.custom_grid else [str(r["driver_code"]) for r in roster]
            # Ensure all roster drivers present if partial custom_grid passed
            for r in roster:
                c = str(r["driver_code"])
                if c not in ordered_codes:
                    ordered_codes.append(c)
            for pos, code in enumerate(ordered_codes, start=1):
                rinfo = roster_map[code]
                grid_slots.append({
                    "grid_position": pos,
                    "driver_code": code,
                    "driver_number": int(rinfo["driver_number"]),
                    "team": str(rinfo["team"]),
                    "pit_lane_start": False,
                })
            for code in ordered_codes:
                if cfg.custom_tire_inventories and code in cfg.custom_tire_inventories:
                    inventories[code] = deepcopy(cfg.custom_tire_inventories[code])
                else:
                    inventories[code] = default_race_only_inventory(code)

        # Pick starting tires based on Lap-1 weather (or explicit starting_compounds override)
        w1 = _weather_at_lap(cfg.weather_schedule, 1)
        deg_mult = float(tr.get("tire_deg_multiplier", 1.0))

        cars: dict[str, dict[str, Any]] = {}
        for slot in grid_slots:
            code = slot["driver_code"]
            gpos = int(slot["grid_position"])
            inv = inventories[code]
            # Choose starting compound
            req_comp: str | None = cfg.starting_compounds.get(code) if cfg.starting_compounds else None
            if req_comp is None:
                if w1.wetness == "WET":
                    req_comp = "WET" if w1.rain_intensity >= 0.72 else "INTERMEDIATE"
                elif w1.wetness == "DAMP":
                    req_comp = "INTERMEDIATE"
                else:
                    # Realistic 2026 starting tire distribution: majority Medium, back/midfield mix of Hard & Soft
                    u = self.rng.random()
                    if deg_mult >= 1.15:
                        req_comp = "MEDIUM" if u < 0.72 else ("HARD" if u < 0.94 else "SOFT")
                    elif gpos <= 10:
                        req_comp = "MEDIUM" if u < 0.78 else ("SOFT" if u < 0.92 else "HARD")
                    else:
                        req_comp = "MEDIUM" if u < 0.50 else ("HARD" if u < 0.84 else "SOFT")

            ts = select_tire_set_from_inventory(inv, req_comp, allow_q3_reserved=False, prefer_fresh=True)
            if ts is None:
                for fallback in ("MEDIUM", "HARD", "SOFT", "INTERMEDIATE", "WET"):
                    ts = select_tire_set_from_inventory(inv, fallback, allow_q3_reserved=False, prefer_fresh=True)
                    if ts is not None:
                        break
            assert ts is not None, f"No available tire set for {code}"
            ts.in_use = True
            start_comp = ts.compound
            dry_used = [start_comp] if start_comp in DRY_COMPOUNDS else []
            used_wet = start_comp in WET_COMPOUNDS

            cars[code] = {
                "driver_code": code,
                "driver_number": slot["driver_number"],
                "full_name": str(roster_map.get(code, {}).get("full_name", code)),
                "team": slot["team"],
                "grid_position": gpos,
                "pit_lane_start": bool(slot["pit_lane_start"]),
                "position": gpos,
                "status": "RUNNING",
                "dnf_lap": None,
                "dnf_reason": None,
                "laps_completed": 0,
                "laps_down": 0,
                "cumulative_time_s": 0.0,
                "last_lap_time_s": None,
                "gap_to_leader_s": 0.0,
                "interval_to_ahead_s": 0.0,
                "active_tire_set_id": ts.set_id,
                "compound": start_comp,
                "tire_age_laps": ts.age_laps,
                "stint_number": 1,
                "pit_stops": 0,
                "pit_laps": [],
                "stint_history": [{"stint": 1, "compound": start_comp, "start_lap": 1, "end_lap": None, "fresh_start": ts.fresh}],
                "compounds_used": [start_comp],
                "dry_compounds_used": dry_used,
                "used_wet_tire": used_wet,
                "tire_legality_ok": True,
                "pace_mode": "BALANCED",
                "pitted_prev_lap": False,
                "inventory": inv,
                "points": 0,
            }

        self._state = {
            "circuit": cfg.circuit,
            "total_laps": total_laps,
            "lap": 0,
            "finished": False,
            "track_status": "GREEN",
            "sc_laps_remaining": 0,
            "vsc_laps_remaining": 0,
            "sc_count": 0,
            "vsc_count": 0,
            "wet_race_occurred": w1.wetness != "DRY",
            "cars": cars,
            "events_last_lap": [],
            "qualifying_handoff_used": handoff.model_dump() if handoff is not None else None,
        }
        return self.get_state()

    def _ordered_active_codes(self) -> list[str]:
        cars = self._state["cars"]
        active = [c for c, d in cars.items() if d["status"] == "RUNNING"]
        active.sort(key=lambda c: (cars[c]["position"], cars[c]["cumulative_time_s"], cars[c]["grid_position"]))
        return active

    def step(self, player_actions: dict[str, Any] | RacePlayerActions | None = None) -> dict[str, Any]:
        """Advance the race by exactly 1 lap and return the updated state."""
        if self.config is None or self.params is None or self.rng is None:
            raise RuntimeError("Call reset(config, seed) before step().")
        st = self._state
        if st["finished"]:
            return self.get_state()

        actions = RacePlayerActions.model_validate(player_actions or {})
        lap = int(st["lap"]) + 1
        total_laps = int(st["total_laps"])
        laps_remaining = total_laps - lap
        track_status = str(st["track_status"])
        w = _weather_at_lap(self.config.weather_schedule, lap)
        w_next = _weather_at_lap(self.config.weather_schedule, min(total_laps, lap + 2))
        if w.wetness != "DRY":
            st["wet_race_occurred"] = True

        tr = self.params.get_track(self.config.circuit)
        base_lap = float(tr["base_race_lap_s"])
        events: list[dict[str, Any]] = []

        active_before = self._ordered_active_codes()
        cars = st["cars"]

        # Map neighbors at END of lap t-1 (strictly causal!)
        neighbor_info: dict[str, dict[str, Any]] = {}
        for idx, code in enumerate(active_before):
            ahead_code = active_before[idx - 1] if idx > 0 else None
            behind_code = active_before[idx + 1] if idx + 1 < len(active_before) else None
            neighbor_info[code] = {
                "ahead_code": ahead_code,
                "behind_code": behind_code,
                "gap_ahead_s": cars[code]["interval_to_ahead_s"] if idx > 0 else None,
                "gap_behind_s": cars[behind_code]["interval_to_ahead_s"] if behind_code else None,
                "rival_ahead_pitted_prev_lap": bool(cars[ahead_code]["pitted_prev_lap"]) if ahead_code else False,
                "rival_behind_pitted_prev_lap": bool(cars[behind_code]["pitted_prev_lap"]) if behind_code else False,
            }

        # 1. Strategy decisions (player overrides + reactive AI for rivals)
        race_context = {
            "lap": lap,
            "total_laps": total_laps,
            "track_status": track_status,
            "wetness": w.wetness,
            "rain_intensity": w.rain_intensity,
            "next_wetness": w_next.wetness,
            "circuit": self.config.circuit,
            "wet_race_occurred": st["wet_race_occurred"],
        }
        decisions: dict[str, DriverRaceAction] = {}
        team_pitting: dict[str, bool] = {}

        for code in active_before:
            d = cars[code]
            is_player = (self.config.player_team is not None) and (d["team"] == self.config.player_team)
            if is_player and code in actions.driver_orders:
                dec = actions.driver_orders[code]
            elif is_player and actions.driver_orders:
                dec = DriverRaceAction(pit_this_lap=False, pace_mode=d["pace_mode"])
            else:
                nb = neighbor_info[code]
                car_view = {
                    "compound": d["compound"],
                    "tire_age_laps": d["tire_age_laps"],
                    "stint_number": d["stint_number"],
                    "inventory": d["inventory"],
                    "dry_compounds_used": d["dry_compounds_used"],
                    "used_wet_tire": d["used_wet_tire"],
                    "gap_ahead_s": nb["gap_ahead_s"],
                    "gap_behind_s": nb["gap_behind_s"],
                    "rival_ahead_pitted_prev_lap": nb["rival_ahead_pitted_prev_lap"],
                    "rival_behind_pitted_prev_lap": nb["rival_behind_pitted_prev_lap"],
                    "teammate_pitting_this_lap": team_pitting.get(d["team"], False),
                }
                dec = decide_race_ai_action(self.config.ai_policy, self.params, car_view, race_context, self.rng)
            decisions[code] = dec
            if dec.pit_this_lap:
                team_pitting[d["team"]] = True

        # 2. Compute lap times (Lap 1 standing start vs Laps 2..N racing)
        raw_lap_times: dict[str, float] = {}
        free_air_pace: dict[str, float] = {}
        pitting_now: set[str] = set()
        new_tire_choice: dict[str, TireSet] = {}

        if lap == 1:
            # Standing start + Lap 1 shuffle fitted from 2026 Lap-1 starts
            start_scores = {}
            for code in active_before:
                d = cars[code]
                if d["pit_lane_start"]:
                    start_scores[code] = 100.0 + d["grid_position"]
                else:
                    start_scores[code] = self.params.lap1_start_score(
                        grid_pos=d["grid_position"],
                        driver_code=code,
                        team=d["team"],
                        compound=d["compound"],
                        wetness=w.wetness,
                        rng=self.rng,
                    )
            l1_order = sorted(active_before, key=lambda c: start_scores[c])
            launch_pen = float(self.params.starts.get("lap1_launch_penalty_s", 5.8))
            cum = 0.0
            for idx, code in enumerate(l1_order):
                d = cars[code]
                mu = self.params.expected_green_lap_time(
                    circuit=self.config.circuit, team=d["team"], driver_code=code,
                    compound=d["compound"], age_laps=d["tire_age_laps"],
                    laps_remaining=laps_remaining, total_laps=total_laps,
                    gap_ahead_s=None if idx == 0 else 0.7,
                    wetness=w.wetness, rain_intensity=w.rain_intensity, track_temp_c=w.track_temp_c,
                    pace_mode=decisions[code].pace_mode,
                )
                if idx == 0:
                    t_l1 = mu + launch_pen + float(self.rng.normal(0.0, 0.35))
                    cum = t_l1
                else:
                    gap_step = float(self.rng.uniform(0.32, 0.88)) * (1.25 if w.wetness != "DRY" else 1.0)
                    if d["pit_lane_start"]:
                        gap_step += 5.5
                    cum += gap_step
                    t_l1 = cum
                raw_lap_times[code] = float(t_l1)
                free_air_pace[code] = float(mu)
                if d["grid_position"] != idx + 1 and abs(d["grid_position"] - (idx + 1)) >= 2:
                    events.append({
                        "type": "START_MOVE",
                        "lap": 1,
                        "driver_code": code,
                        "from_grid": d["grid_position"],
                        "to_pos": idx + 1,
                    })
        else:
            # Laps 2..total_laps
            # First validate & apply pit stop selections
            for code in active_before:
                d = cars[code]
                dec = decisions[code]
                d["pace_mode"] = dec.pace_mode
                if dec.pit_this_lap:
                    req = dec.next_tire_set_id or dec.next_compound or "MEDIUM"
                    ts = select_tire_set_from_inventory(d["inventory"], req, allow_q3_reserved=False, prefer_fresh=True)
                    if ts is None:
                        events.append({
                            "type": "PIT_DENIED_NO_TIRE",
                            "lap": lap,
                            "driver_code": code,
                            "requested": req,
                        })
                    else:
                        pitting_now.add(code)
                        new_tire_choice[code] = ts

            # Compute per-car raw lap time
            sc_mult = float(self.params.incidents.get("sc_lap_multiplier", 1.38))
            vsc_mult = float(self.params.incidents.get("vsc_lap_multiplier", 1.28))
            base_pit_loss = float(tr.get("pit_loss_green_s", 22.0))
            sc_pit_disc = float(self.params.incidents.get("sc_pit_discount_s", 9.5))
            vsc_pit_disc = float(self.params.incidents.get("vsc_pit_discount_s", 6.5))
            stop_sigma = float(self.params.incidents.get("pit_stop_sigma_s", 0.55))

            for code in active_before:
                d = cars[code]
                nb = neighbor_info[code]
                dec = decisions[code]
                mu_free = self.params.expected_green_lap_time(
                    circuit=self.config.circuit, team=d["team"], driver_code=code,
                    compound=d["compound"], age_laps=d["tire_age_laps"],
                    laps_remaining=laps_remaining, total_laps=total_laps,
                    gap_ahead_s=None,
                    wetness=w.wetness, rain_intensity=w.rain_intensity, track_temp_c=w.track_temp_c,
                    pace_mode=dec.pace_mode,
                )
                free_air_pace[code] = mu_free

                if track_status == "VSC":
                    lt = base_lap * vsc_mult + float(self.rng.normal(0.0, 0.18))
                elif track_status == "SC":
                    # Under SC, provisional time is green pace (leader capped at SC pace; bunching handled below)
                    lt = mu_free + float(self.rng.normal(0.0, 0.25))
                else:
                    mu = self.params.expected_green_lap_time(
                        circuit=self.config.circuit, team=d["team"], driver_code=code,
                        compound=d["compound"], age_laps=d["tire_age_laps"],
                        laps_remaining=laps_remaining, total_laps=total_laps,
                        gap_ahead_s=nb["gap_ahead_s"],
                        wetness=w.wetness, rain_intensity=w.rain_intensity, track_temp_c=w.track_temp_c,
                        pace_mode=dec.pace_mode,
                    )
                    sigma = self.params.driver_consistency_sigma(code) * (1.55 if w.wetness != "DRY" else 1.0)
                    lt = mu + float(self.rng.normal(0.0, sigma))

                    # Mistake check on green non-pit laps
                    if self.config.enable_mistakes and code not in pitting_now:
                        p_mis = self.params.lap_mistake_probability(code, w.wetness, d["tire_age_laps"], d["compound"], dec.pace_mode)
                        if self.rng.random() < p_mis:
                            loss = float(self.rng.uniform(3.2, 7.8)) * (1.25 if w.wetness != "DRY" else 1.0)
                            lt += loss
                            events.append({
                                "type": "MISTAKE",
                                "lap": lap,
                                "driver_code": code,
                                "time_loss_s": round(loss, 2),
                            })

                # Add pit-stop loss if pitting this lap
                if code in pitting_now:
                    pit_loss = base_pit_loss
                    if track_status == "SC":
                        pit_loss = max(8.5, base_pit_loss - sc_pit_disc)
                    elif track_status == "VSC":
                        pit_loss = max(10.5, base_pit_loss - vsc_pit_disc)
                    pit_loss += float(self.rng.normal(0.0, stop_sigma))
                    # 3.5% chance of slow pit stop (wheel nut / traffic release)
                    if self.rng.random() < 0.035:
                        slow = float(self.rng.uniform(1.8, 5.5))
                        pit_loss += slow
                        events.append({"type": "SLOW_PIT_STOP", "lap": lap, "driver_code": code, "extra_loss_s": round(slow, 2)})
                    lt += max(7.0, pit_loss)

                raw_lap_times[code] = float(lt)

        # 3. Resolve cumulative times, SC bunching, and 2026 on-track overtaking/defending
        new_cum: dict[str, float] = {}
        if lap == 1:
            for code in active_before:
                new_cum[code] = raw_lap_times[code]
        elif track_status == "SC":
            sc_mult = float(self.params.incidents.get("sc_lap_multiplier", 1.38))
            sc_lap_target = base_lap * sc_mult
            leader_code = active_before[0]
            leader_new_t = cars[leader_code]["cumulative_time_s"] + (
                raw_lap_times[leader_code] if leader_code in pitting_now else sc_lap_target
            )
            new_cum[leader_code] = leader_new_t
            prev_t = leader_new_t
            for idx, code in enumerate(active_before[1:], start=1):
                d = cars[code]
                if code in pitting_now:
                    new_cum[code] = d["cumulative_time_s"] + raw_lap_times[code]
                else:
                    # Catch up toward SC queue behind car ahead without exceeding safe catch-up pace
                    fastest_catchup = d["cumulative_time_s"] + max(base_lap * 1.05, raw_lap_times[code])
                    queue_slot = prev_t + float(self.rng.uniform(0.45, 0.72))
                    t_car = max(fastest_catchup, queue_slot)
                    new_cum[code] = t_car
                    prev_t = t_car
        else:
            # GREEN or VSC: start from provisional cumulative times
            for code in active_before:
                new_cum[code] = cars[code]["cumulative_time_s"] + raw_lap_times[code]

            # On GREEN laps, resolve pairwise on-track overtaking/defending in running order!
            if track_status == "GREEN":
                # Track running chain of non-pitting cars
                on_track_order = [c for c in active_before if c not in pitting_now]
                for i in range(1, len(on_track_order)):
                    att = on_track_order[i]
                    defn = on_track_order[i - 1]
                    gap_before = cars[att]["cumulative_time_s"] - cars[defn]["cumulative_time_s"]
                    # Only battle if within same lap and attacking car caught defender on this lap
                    if gap_before < 4.0 and new_cum[att] <= new_cum[defn] + 0.18:
                        pace_adv = free_air_pace[defn] - free_air_pace[att]
                        age_diff = float(cars[defn]["tire_age_laps"] - cars[att]["tire_age_laps"])
                        p_pass = self.params.overtake_probability(
                            pace_advantage_s=pace_adv,
                            gap_before_s=max(0.05, gap_before),
                            circuit=self.config.circuit,
                            attacker_code=att,
                            defender_code=defn,
                            tire_age_diff=age_diff,
                            wetness=w.wetness,
                            attacker_pace_mode=decisions[att].pace_mode,
                        )
                        if self.rng.random() < p_pass:
                            # Pass succeeds! Slight battle time cost; attacker clears ahead of defender
                            battle_cost = float(self.rng.uniform(0.12, 0.32))
                            new_cum[defn] += battle_cost
                            new_cum[att] = min(new_cum[att] + 0.10, new_cum[defn] - float(self.rng.uniform(0.15, 0.45)))
                            on_track_order[i - 1], on_track_order[i] = on_track_order[i], on_track_order[i - 1]
                            events.append({
                                "type": "OVERTAKE",
                                "lap": lap,
                                "attacker": att,
                                "defender": defn,
                                "pass_prob": round(p_pass, 3),
                            })
                        else:
                            # Held up behind defender! Crucial strategic consequence of track position.
                            hold_gap = float(self.rng.uniform(0.24, 0.58))
                            new_cum[att] = max(new_cum[att], new_cum[defn] + hold_gap)

        # 4. Commit lap timing, tire wear, pit-stop state changes, and retirements
        retirements_this_lap = 0
        for code in active_before:
            d = cars[code]
            lap_dur = new_cum[code] - d["cumulative_time_s"]
            d["last_lap_time_s"] = round(float(lap_dur), 3)
            d["cumulative_time_s"] = round(float(new_cum[code]), 3)
            d["laps_completed"] = lap
            d["pitted_prev_lap"] = code in pitting_now

            # Age current tire set
            cur_ts = next((t for t in d["inventory"] if t.set_id == d["active_tire_set_id"]), None)
            if cur_ts is not None:
                cur_ts.age_laps += 1
                cur_ts.fresh = False
            d["tire_age_laps"] += 1

            # Complete pit stop transition at end of lap
            if code in pitting_now:
                if cur_ts is not None:
                    cur_ts.in_use = False
                d["stint_history"][-1]["end_lap"] = lap
                nxt_ts = new_tire_choice[code]
                nxt_ts.in_use = True
                d["active_tire_set_id"] = nxt_ts.set_id
                d["compound"] = nxt_ts.compound
                d["tire_age_laps"] = nxt_ts.age_laps
                d["stint_number"] += 1
                d["pit_stops"] += 1
                d["pit_laps"].append(lap)
                d["stint_history"].append({
                    "stint": d["stint_number"],
                    "compound": nxt_ts.compound,
                    "start_lap": lap + 1,
                    "end_lap": None,
                    "fresh_start": nxt_ts.fresh,
                })
                if nxt_ts.compound not in d["compounds_used"]:
                    d["compounds_used"].append(nxt_ts.compound)
                if nxt_ts.compound in DRY_COMPOUNDS and nxt_ts.compound not in d["dry_compounds_used"]:
                    d["dry_compounds_used"].append(nxt_ts.compound)
                if nxt_ts.compound in WET_COMPOUNDS:
                    d["used_wet_tire"] = True
                events.append({
                    "type": "PIT_STOP",
                    "lap": lap,
                    "driver_code": code,
                    "new_compound": nxt_ts.compound,
                    "tire_set_id": nxt_ts.set_id,
                    "track_status": track_status,
                })

            # Check mechanical / incident retirement
            if self.config.enable_retirements and lap < total_laps:
                p_ret = self.params.lap_retirement_probability(d["team"], lap, w.wetness)
                if self.rng.random() < p_ret:
                    d["status"] = "DNF"
                    d["dnf_lap"] = lap
                    d["dnf_reason"] = "Incident" if (lap == 1 or w.wetness != "DRY") and self.rng.random() < 0.6 else "Mechanical"
                    retirements_this_lap += 1
                    events.append({
                        "type": "RETIREMENT",
                        "lap": lap,
                        "driver_code": code,
                        "reason": d["dnf_reason"],
                    })

        # 5. Recompute strictly consistent running order, gaps, and lapped status
        running = [d for d in cars.values() if d["status"] == "RUNNING"]
        dnf = [d for d in cars.values() if d["status"] != "RUNNING"]
        running.sort(key=lambda d: (d["cumulative_time_s"], d["grid_position"]))
        dnf.sort(key=lambda d: (-d["laps_completed"], d["cumulative_time_s"], d["grid_position"]))

        if running:
            leader_t = running[0]["cumulative_time_s"]
            prev_t = leader_t
            for idx, d in enumerate(running, start=1):
                d["position"] = idx
                gap_l = max(0.0, d["cumulative_time_s"] - leader_t)
                iv = 0.0 if idx == 1 else max(0.0, d["cumulative_time_s"] - prev_t)
                d["gap_to_leader_s"] = round(gap_l, 3)
                d["interval_to_ahead_s"] = round(iv, 3)
                d["laps_down"] = int(gap_l // base_lap)
                prev_t = d["cumulative_time_s"]

        base_dnf_pos = len(running) + 1
        for idx, d in enumerate(dnf, start=base_dnf_pos):
            d["position"] = idx
            d["gap_to_leader_s"] = None
            d["interval_to_ahead_s"] = None

        # 6. Update Safety Car / VSC state for the NEXT lap
        if track_status == "SC":
            st["sc_laps_remaining"] -= 1
            if st["sc_laps_remaining"] <= 0:
                st["track_status"] = "GREEN"
                events.append({"type": "SC_ENDING", "lap": lap})
        elif track_status == "VSC":
            st["vsc_laps_remaining"] -= 1
            if st["vsc_laps_remaining"] <= 0:
                st["track_status"] = "GREEN"
                events.append({"type": "VSC_ENDING", "lap": lap})
        elif self.config.enable_safety_cars and lap <= total_laps - 3:
            p_sc, p_vsc = self.params.sc_vsc_probabilities(self.config.circuit, lap, w.wetness, retirements_this_lap)
            u = self.rng.random()
            if u < p_sc:
                dur = int(self.rng.integers(3, 6))
                st["track_status"] = "SC"
                st["sc_laps_remaining"] = min(dur, max(1, total_laps - lap - 1))
                st["sc_count"] += 1
                events.append({"type": "SC_DEPLOYED", "lap": lap, "expected_laps": st["sc_laps_remaining"]})
            elif u < p_sc + p_vsc:
                dur = int(self.rng.integers(1, 3))
                st["track_status"] = "VSC"
                st["vsc_laps_remaining"] = min(dur, max(1, total_laps - lap - 1))
                st["vsc_count"] += 1
                events.append({"type": "VSC_DEPLOYED", "lap": lap, "expected_laps": st["vsc_laps_remaining"]})

        st["lap"] = lap
        st["events_last_lap"] = events

        # 7. Final classification, 2026 dry 2-compound legality audit, and points
        if lap >= total_laps:
            st["finished"] = True
            for d in running:
                d["stint_history"][-1]["end_lap"] = total_laps
                legal = check_race_tire_legality(set(d["compounds_used"]), wet_race_occurred=bool(st["wet_race_occurred"]))
                d["tire_legality_ok"] = legal
                if not legal:
                    d["status"] = "DSQ_TIRE_RULE"
                    events.append({"type": "DSQ_TIRE_LEGALITY", "lap": lap, "driver_code": d["driver_code"], "compounds_used": d["compounds_used"]})

            # Re-sort classified finishers ahead of DSQ/DNF
            classified = [d for d in cars.values() if d["status"] == "RUNNING"]
            disq = [d for d in cars.values() if d["status"] == "DSQ_TIRE_RULE"]
            classified.sort(key=lambda d: (d["cumulative_time_s"], d["grid_position"]))
            for pos, d in enumerate(classified, start=1):
                d["position"] = pos
                d["status"] = "FINISHED" if d["laps_down"] == 0 else f"+{d['laps_down']} LAP"
                d["points"] = race_points_for_position(pos, classified=True)
            offset = len(classified) + 1
            for d in dnf:
                d["position"] = offset
                d["points"] = 0
                offset += 1
            for d in disq:
                d["position"] = offset
                d["points"] = 0
                offset += 1

        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        """Return a complete, JSON-serializable snapshot of the current race state."""
        if self.config is None or self.params is None:
            raise RuntimeError("Call reset(config, seed) first.")
        st = self._state
        lap = int(st["lap"])
        total_laps = int(st["total_laps"])
        w = _weather_at_lap(self.config.weather_schedule, max(1, lap))
        forecast_5 = [
            {"lap": l, "wetness": _weather_at_lap(self.config.weather_schedule, l).wetness,
             "rain_intensity": _weather_at_lap(self.config.weather_schedule, l).rain_intensity}
            for l in range(lap + 1, min(total_laps, lap + 5) + 1)
        ]

        ordered = sorted(st["cars"].values(), key=lambda d: d["position"])
        cars_out = []
        player_drivers = []
        for d in ordered:
            cars_out.append({
                "position": d["position"],
                "driver_code": d["driver_code"],
                "driver_number": d["driver_number"],
                "team": d["team"],
                "grid_position": d["grid_position"],
                "status": d["status"],
                "laps_completed": d["laps_completed"],
                "laps_down": d["laps_down"],
                "cumulative_time_s": d["cumulative_time_s"],
                "last_lap_time_s": d["last_lap_time_s"],
                "gap_to_leader_s": d["gap_to_leader_s"],
                "interval_to_ahead_s": d["interval_to_ahead_s"],
                "compound": d["compound"],
                "tire_age_laps": d["tire_age_laps"],
                "stint_number": d["stint_number"],
                "pit_stops": d["pit_stops"],
                "pit_laps": list(d["pit_laps"]),
                "compounds_used": list(d["compounds_used"]),
                "dry_compounds_used": list(d["dry_compounds_used"]),
                "tire_legality_ok": d["tire_legality_ok"],
                "pace_mode": d["pace_mode"],
                "points": d["points"],
            })
            if self.config.player_team and d["team"] == self.config.player_team:
                avail_sets = [
                    {"set_id": ts.set_id, "compound": ts.compound, "fresh": ts.fresh, "age_laps": ts.age_laps}
                    for ts in d["inventory"]
                    if not ts.returned and not ts.in_use and not ts.q3_reserved
                ]
                player_drivers.append({
                    "driver_code": d["driver_code"],
                    "position": d["position"],
                    "status": d["status"],
                    "compound": d["compound"],
                    "tire_age_laps": d["tire_age_laps"],
                    "dry_compounds_used": list(d["dry_compounds_used"]),
                    "needs_second_dry_compound": (not st["wet_race_occurred"]) and (not d["used_wet_tire"]) and (len(d["dry_compounds_used"]) < 2),
                    "available_tire_sets": avail_sets,
                    "available_pace_modes": ["CONSERVE", "BALANCED", "PUSH"],
                })

        return {
            "session_type": "GRAND_PRIX_RACE",
            "circuit": st["circuit"],
            "seed": self.seed,
            "lap": lap,
            "total_laps": total_laps,
            "laps_remaining": max(0, total_laps - lap),
            "finished": st["finished"],
            "track_status": st["track_status"],
            "sc_count": st["sc_count"],
            "vsc_count": st["vsc_count"],
            "wet_race_occurred": st["wet_race_occurred"],
            "weather": w.model_dump(),
            "weather_forecast_next_5_laps": forecast_5,
            "player_team": self.config.player_team,
            "player_drivers": player_drivers,
            "cars": cars_out,
            "events_last_lap": st["events_last_lap"],
        }

    def save_state(self) -> dict[str, Any]:
        """Serialize complete deterministic race state + RNG state for branching."""
        if self.config is None or self.rng is None:
            raise RuntimeError("Engine not initialized.")
        cars_ser = {}
        for c, d in self._state["cars"].items():
            dc = deepcopy({k: v for k, v in d.items() if k != "inventory"})
            dc["inventory"] = [ts.model_dump() for ts in d["inventory"]]
            cars_ser[c] = dc
        st_ser = deepcopy({k: v for k, v in self._state.items() if k != "cars"})
        st_ser["cars"] = cars_ser
        return {
            "engine": "RaceEngine",
            "seed": self.seed,
            "config": self.config.model_dump(),
            "params_path": str(self._default_params_path),
            "rng_state": deepcopy(self.rng.bit_generator.state),
            "state": st_ser,
        }

    def load_state(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        """Restore exact deterministic race state from save_state() to branch alternatives."""
        cfg = RaceConfig.model_validate(snapshot["config"])
        p_path = Path(cfg.params_path) if cfg.params_path else Path(snapshot.get("params_path", self._default_params_path))
        self.params = SimulationParams.from_json(p_path)
        self.config = cfg
        self.seed = int(snapshot["seed"])
        self.rng = np.random.default_rng(self.seed)
        self.rng.bit_generator.state = deepcopy(snapshot["rng_state"])

        st = deepcopy(snapshot["state"])
        for c, d in st["cars"].items():
            d["inventory"] = [TireSet.model_validate(ts) for ts in d["inventory"]]
        self._state = st
        return self.get_state()
