"""Playable lap-by-lap 2026 Formula 1 Grand Prix & Sprint Race Simulation Engine (v1.1).

Supports:
  - Grand Prix Races (full distance, 2-compound dry rule, 25..1 points) & 100 km Sprint Races (no mandatory stop, 8..1 points)
  - Auto-qualifying (GP Q1/Q2/Q3 or Sprint SQ1/SQ2/SQ3), QualifyingToRaceHandoff, or custom-grid override
  - Native 2026 reserve drivers (CAM, HIR, TSU) via custom_grid or driver_substitutions
  - Circuit-specific Pirelli C1-C5 tire compound wear & cliffs
  - Race Red-Flag pauses with free tire swaps and standing restarts
  - Mid-race steward track-limits warnings (black-and-white flag + 5s penalty) & battle 5s/10s penalties (pit-served or post-race)
  - Blue-flag lapped-car traffic delays
  - Two-car team coordination: pit-box double-stack queuing delays & cooperative team-order swaps
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from f1sim2026.ai_strategy import choose_red_flag_free_tire, decide_race_ai_action
from f1sim2026.models import SimulationParams
from f1sim2026.qualifying_engine import DEFAULT_PARAMS_PATH, QualifyingEngine
from f1sim2026.rules import (
    DRY_COMPOUNDS,
    WET_COMPOUNDS,
    check_race_tire_legality,
    default_race_only_inventory,
    race_points_for_position,
    resolve_roster_with_substitutions,
    select_tire_set_from_inventory,
)
from f1sim2026.schemas import (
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
    """Standalone, deterministic, lap-by-lap 2026 Formula 1 Race & Sprint Simulator."""

    def __init__(self, params_path: str | Path | None = None):
        self._default_params_path = Path(params_path) if params_path else DEFAULT_PARAMS_PATH
        self.params: SimulationParams | None = None
        self.config: RaceConfig | None = None
        self.rng: np.random.Generator | None = None
        self.seed: int = 42
        self._state: dict[str, Any] = {}

    def reset(self, config: dict[str, Any] | RaceConfig | None = None, seed: int = 42) -> dict[str, Any]:
        """Initialize a new 2026 Grand Prix or Sprint race from lights out."""
        cfg = RaceConfig.model_validate(config or {})
        p_path = Path(cfg.params_path) if cfg.params_path else self._default_params_path
        self.params = SimulationParams.from_json(p_path)
        self.config = cfg
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        is_sprint = cfg.session_format == "sprint_race"
        tr = self.params.get_track(cfg.circuit)
        default_laps = int(tr.get("sprint_laps", max(15, round(int(tr["total_laps"]) / 3.0)))) if is_sprint else int(tr["total_laps"])
        total_laps = int(cfg.total_laps if cfg.total_laps is not None else default_laps)

        base_roster = cfg.roster_override if cfg.roster_override else self.params.roster
        roster = resolve_roster_with_substitutions(
            base_roster,
            reserve_drivers=self.params.reserve_drivers,
            substitutions=cfg.driver_substitutions,
            custom_grid=cfg.custom_grid if cfg.grid_mode == "custom" else None,
        )
        roster_map = {str(r["driver_code"]): r for r in roster}

        handoff = cfg.qualifying_handoff
        if handoff is None and cfg.grid_mode == "auto_qualifying":
            q_eng = QualifyingEngine(params_path=p_path)
            q_cfg = QualifyingConfig(
                session_format="sprint_qualifying" if is_sprint else "grand_prix_qualifying",
                circuit=cfg.circuit,
                player_team=None,
                weather_schedule=cfg.qualifying_weather_schedule or [
                    WeatherSegment(start_step=0, wetness="DRY", rain_intensity=0.0, track_temp_c=float(tr.get("typical_track_temp_c", 33.0)), air_temp_c=23.0)
                ],
                grid_penalties=cfg.grid_penalties,
                driver_substitutions=cfg.driver_substitutions,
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
            ordered_codes = list(cfg.custom_grid) if cfg.custom_grid else [str(r["driver_code"]) for r in roster]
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

        w1 = _weather_at_lap(cfg.weather_schedule, 1)
        deg_mult = float(tr.get("tire_deg_multiplier", 1.0))

        cars: dict[str, dict[str, Any]] = {}
        for slot in grid_slots:
            code = slot["driver_code"]
            gpos = int(slot["grid_position"])
            inv = inventories[code]
            req_comp: str | None = cfg.starting_compounds.get(code) if cfg.starting_compounds else None
            if req_comp is None:
                if w1.wetness == "WET":
                    req_comp = "WET" if w1.rain_intensity >= 0.72 else "INTERMEDIATE"
                elif w1.wetness == "DAMP":
                    req_comp = "INTERMEDIATE"
                elif is_sprint:
                    # 100 km Sprint races predominantly start on Medium (or Soft on low-deg tracks)
                    req_comp = "MEDIUM" if (deg_mult >= 1.05 or self.rng.random() < 0.75) else "SOFT"
                else:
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
                "red_flag_tire_changes": 0,
                "stint_history": [{"stint": 1, "compound": start_comp, "start_lap": 1, "end_lap": None, "fresh_start": ts.fresh}],
                "compounds_used": [start_comp],
                "dry_compounds_used": dry_used,
                "used_wet_tire": used_wet,
                "tire_legality_ok": True,
                "pace_mode": "BALANCED",
                "pitted_prev_lap": False,
                "track_limits_warnings": 0,
                "pending_penalty_s": 0,
                "total_penalty_s": 0,
                "blue_flag_encounters": 0,
                "double_stack_delay_total_s": 0.0,
                "inventory": inv,
                "points": 0,
            }

        self._state = {
            "session_format": cfg.session_format,
            "circuit": cfg.circuit,
            "total_laps": total_laps,
            "lap": 0,
            "finished": False,
            "track_status": "GREEN",
            "sc_laps_remaining": 0,
            "vsc_laps_remaining": 0,
            "sc_count": 0,
            "vsc_count": 0,
            "red_flag_count": 0,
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

    def _apply_tire_change(self, d: dict[str, Any], nxt_ts: TireSet, lap: int, count_as_pit_stop: bool) -> None:
        cur_ts = next((t for t in d["inventory"] if t.set_id == d["active_tire_set_id"]), None)
        if cur_ts is not None:
            cur_ts.in_use = False
        d["stint_history"][-1]["end_lap"] = lap
        nxt_ts.in_use = True
        d["active_tire_set_id"] = nxt_ts.set_id
        d["compound"] = nxt_ts.compound
        d["tire_age_laps"] = nxt_ts.age_laps
        d["stint_number"] += 1
        if count_as_pit_stop:
            d["pit_stops"] += 1
            d["pit_laps"].append(lap)
        else:
            d["red_flag_tire_changes"] += 1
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

    def step(self, player_actions: dict[str, Any] | RacePlayerActions | None = None) -> dict[str, Any]:
        """Advance the race by exactly 1 lap and return the updated state."""
        if self.config is None or self.params is None or self.rng is None:
            raise RuntimeError("Call reset(config, seed) before step().")
        st = self._state
        if st["finished"]:
            return self.get_state()

        actions = RacePlayerActions.model_validate(player_actions or {})
        is_sprint = self.config.session_format == "sprint_race"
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

        # Map causal neighbors & teammate gap at END of lap t-1
        neighbor_info: dict[str, dict[str, Any]] = {}
        team_pitting_time: dict[str, float] = {}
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

        race_context = {
            "lap": lap,
            "total_laps": total_laps,
            "track_status": track_status,
            "wetness": w.wetness,
            "rain_intensity": w.rain_intensity,
            "next_wetness": w_next.wetness,
            "circuit": self.config.circuit,
            "wet_race_occurred": st["wet_race_occurred"],
            "is_sprint": is_sprint,
        }

        # 1. Strategy decisions (player overrides + reactive AI for rivals)
        decisions: dict[str, DriverRaceAction] = {}
        for code in active_before:
            d = cars[code]
            is_player = (self.config.player_team is not None) and (d["team"] == self.config.player_team)
            if is_player and code in actions.driver_orders:
                dec = actions.driver_orders[code]
            elif is_player and actions.driver_orders:
                dec = DriverRaceAction(pit_this_lap=False, pace_mode=d["pace_mode"])
            else:
                nb = neighbor_info[code]
                tm_t = team_pitting_time.get(d["team"])
                tm_gap = abs(d["cumulative_time_s"] - tm_t) if tm_t is not None else 10.0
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
                    "teammate_pitting_this_lap": tm_t is not None,
                    "teammate_gap_s": tm_gap,
                }
                dec = decide_race_ai_action(self.config.ai_policy, self.params, car_view, race_context, self.rng)
            decisions[code] = dec
            if dec.pit_this_lap and d["team"] not in team_pitting_time:
                team_pitting_time[d["team"]] = d["cumulative_time_s"]

        # 2. Compute lap times (Lap 1 start OR Red-Flag standing restart vs normal racing laps)
        raw_lap_times: dict[str, float] = {}
        free_air_pace: dict[str, float] = {}
        pitting_now: set[str] = set()
        new_tire_choice: dict[str, TireSet] = {}
        is_standing_restart = (lap > 1 and track_status == "RED_FLAG")

        if lap == 1 or is_standing_restart:
            # Under RED_FLAG standing restart, allow free tire changes before lights out (counts toward 2-compound rule!)
            if is_standing_restart:
                for code in active_before:
                    d = cars[code]
                    dec = decisions[code]
                    req_rf = dec.red_flag_compound
                    if req_rf is None and not (self.config.player_team and d["team"] == self.config.player_team and code in actions.driver_orders):
                        req_rf = choose_red_flag_free_tire(self.params, d, race_context)
                    if req_rf is not None:
                        ts = select_tire_set_from_inventory(d["inventory"], req_rf, allow_q3_reserved=False, prefer_fresh=True)
                        if ts is not None:
                            self._apply_tire_change(d, ts, lap=lap - 1, count_as_pit_stop=False)
                            events.append({
                                "type": "RED_FLAG_TIRE_CHANGE",
                                "lap": lap,
                                "driver_code": code,
                                "new_compound": ts.compound,
                                "tire_set_id": ts.set_id,
                            })

            # Standing launch ordering from grid (Lap 1) or frozen running order (Red Flag restart)
            start_scores = {}
            for idx_pos, code in enumerate(active_before, start=1):
                d = cars[code]
                slot_pos = d["grid_position"] if lap == 1 else idx_pos
                if lap == 1 and d["pit_lane_start"]:
                    start_scores[code] = 100.0 + d["grid_position"]
                else:
                    start_scores[code] = self.params.lap1_start_score(
                        grid_pos=slot_pos,
                        driver_code=code,
                        team=d["team"],
                        compound=d["compound"],
                        wetness=w.wetness,
                        rng=self.rng,
                    )
            restart_order = sorted(active_before, key=lambda c: start_scores[c])
            launch_pen = float(self.params.starts.get("lap1_launch_penalty_s", 5.8))
            base_cum = cars[active_before[0]]["cumulative_time_s"] if is_standing_restart else 0.0
            cum = base_cum
            for idx, code in enumerate(restart_order):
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
                    cum = base_cum + mu + launch_pen + float(self.rng.normal(0.0, 0.35))
                else:
                    gap_step = float(self.rng.uniform(0.32, 0.88)) * (1.25 if w.wetness != "DRY" else 1.0)
                    if lap == 1 and d["pit_lane_start"]:
                        gap_step += 5.5
                    cum += gap_step
                raw_lap_times[code] = float(cum - d["cumulative_time_s"])
                free_air_pace[code] = float(mu)
                orig_slot = d["grid_position"] if lap == 1 else d["position"]
                if abs(orig_slot - (idx + 1)) >= 2:
                    events.append({
                        "type": "RESTART_MOVE" if is_standing_restart else "START_MOVE",
                        "lap": lap,
                        "driver_code": code,
                        "from_pos": orig_slot,
                        "to_pos": idx + 1,
                    })
            if is_standing_restart:
                events.append({"type": "STANDING_RESTART", "lap": lap, "leader": restart_order[0]})
        else:
            # Normal Laps 2..total_laps
            for code in active_before:
                d = cars[code]
                dec = decisions[code]
                d["pace_mode"] = dec.pace_mode
                if dec.pit_this_lap:
                    req = dec.next_tire_set_id or dec.next_compound or "MEDIUM"
                    ts = select_tire_set_from_inventory(d["inventory"], req, allow_q3_reserved=False, prefer_fresh=True)
                    if ts is None:
                        events.append({"type": "PIT_DENIED_NO_TIRE", "lap": lap, "driver_code": code, "requested": req})
                    else:
                        pitting_now.add(code)
                        new_tire_choice[code] = ts

            # Compute pit-box double-stack delays when both cars of a team pit on the same lap!
            double_stack_delays: dict[str, float] = {}
            if self.config.enable_double_stack and len(pitting_now) >= 2:
                by_team: dict[str, list[str]] = {}
                for code in active_before:
                    if code in pitting_now:
                        by_team.setdefault(cars[code]["team"], []).append(code)
                for tm, tcodes in by_team.items():
                    if len(tcodes) >= 2:
                        tcodes.sort(key=lambda c: cars[c]["cumulative_time_s"])
                        for i_t in range(1, len(tcodes)):
                            lead_c, trail_c = tcodes[i_t - 1], tcodes[i_t]
                            gap_tm = max(0.0, cars[trail_c]["cumulative_time_s"] - cars[lead_c]["cumulative_time_s"])
                            ds_delay = self.params.double_stack_delay_s(gap_tm, self.rng)
                            if ds_delay > 0.0:
                                double_stack_delays[trail_c] = ds_delay
                                cars[trail_c]["double_stack_delay_total_s"] = round(cars[trail_c]["double_stack_delay_total_s"] + ds_delay, 3)
                                events.append({
                                    "type": "DOUBLE_STACK",
                                    "lap": lap,
                                    "team": tm,
                                    "lead_driver": lead_c,
                                    "delayed_driver": trail_c,
                                    "gap_entering_pit_s": round(gap_tm, 2),
                                    "delay_s": ds_delay,
                                })

            sc_mult = float(self.params.incidents.get("sc_lap_multiplier", 1.38))
            vsc_mult = float(self.params.incidents.get("vsc_lap_multiplier", 1.28))
            base_pit_loss = float(tr.get("pit_loss_green_s", 22.0))
            sc_pit_disc = float(self.params.incidents.get("sc_pit_discount_s", 9.5))
            vsc_pit_disc = float(self.params.incidents.get("vsc_pit_discount_s", 6.5))
            stop_sigma = float(self.params.incidents.get("pit_stop_sigma_s", 0.55))

            # Precompute lapped-car fractional track phases for blue-flag traffic
            lapped_phases = [
                (c, cars[c]["cumulative_time_s"] % base_lap)
                for c in active_before
                if cars[c]["laps_down"] >= 1 and c not in pitting_now
            ]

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

                    # Blue-flag traffic when a lead-lap car encounters a backmarker in overlapping track phase
                    if self.config.enable_blue_flags and d["laps_down"] == 0 and code not in pitting_now and lapped_phases:
                        my_phase = d["cumulative_time_s"] % base_lap
                        for bm_code, bm_phase in lapped_phases:
                            if bm_code == code:
                                continue
                            phase_diff = (bm_phase - my_phase) % base_lap
                            if 0.0 < phase_diff <= 2.2:
                                bf_loss = self.params.blue_flag_traffic_delay(self.config.circuit, w.wetness, self.rng)
                                lt += bf_loss
                                d["blue_flag_encounters"] += 1
                                events.append({
                                    "type": "BLUE_FLAG_TRAFFIC",
                                    "lap": lap,
                                    "driver_code": code,
                                    "backmarker": bm_code,
                                    "time_loss_s": round(bf_loss, 3),
                                })
                                break

                    # Track-limits warnings & 5s steward penalty (3 warnings -> B&W flag; 4th -> 5s penalty)
                    if self.config.enable_steward_penalties and code not in pitting_now:
                        p_tl = self.params.race_track_limits_probability(self.config.circuit, code, w.wetness, dec.pace_mode)
                        if self.rng.random() < p_tl:
                            d["track_limits_warnings"] += 1
                            wk = d["track_limits_warnings"]
                            if wk == 3:
                                events.append({"type": "BLACK_AND_WHITE_FLAG", "lap": lap, "driver_code": code, "warnings": wk})
                            elif wk >= 4 and (wk == 4 or (wk - 4) % 2 == 0):
                                d["pending_penalty_s"] += 5
                                d["total_penalty_s"] += 5
                                events.append({
                                    "type": "STEWARD_PENALTY",
                                    "lap": lap,
                                    "driver_code": code,
                                    "seconds": 5,
                                    "reason": "TRACK_LIMITS",
                                    "warnings": wk,
                                })

                    # Mistake check on green non-pit laps
                    if self.config.enable_mistakes and code not in pitting_now:
                        p_mis = self.params.lap_mistake_probability(code, w.wetness, d["tire_age_laps"], d["compound"], dec.pace_mode)
                        if self.rng.random() < p_mis:
                            loss = float(self.rng.uniform(3.2, 7.8)) * (1.25 if w.wetness != "DRY" else 1.0)
                            lt += loss
                            events.append({"type": "MISTAKE", "lap": lap, "driver_code": code, "time_loss_s": round(loss, 2)})

                # Add pit-stop loss (+ double-stack delay + serving any pending steward time penalty!)
                if code in pitting_now:
                    pit_loss = base_pit_loss
                    if track_status == "SC":
                        pit_loss = max(8.5, base_pit_loss - sc_pit_disc)
                    elif track_status == "VSC":
                        pit_loss = max(10.5, base_pit_loss - vsc_pit_disc)
                    pit_loss += float(self.rng.normal(0.0, stop_sigma))
                    if self.rng.random() < 0.035:
                        slow = float(self.rng.uniform(1.8, 5.5))
                        pit_loss += slow
                        events.append({"type": "SLOW_PIT_STOP", "lap": lap, "driver_code": code, "extra_loss_s": round(slow, 2)})
                    if code in double_stack_delays:
                        pit_loss += double_stack_delays[code]
                    if d["pending_penalty_s"] > 0:
                        served = int(d["pending_penalty_s"])
                        pit_loss += float(served)
                        d["pending_penalty_s"] = 0
                        events.append({"type": "PENALTY_SERVED", "lap": lap, "driver_code": code, "seconds": served})
                    lt += max(7.0, pit_loss)

                raw_lap_times[code] = float(lt)

        # 3. Resolve cumulative times, SC bunching, team-order swaps, and 2026 on-track overtaking
        new_cum: dict[str, float] = {}
        if lap == 1 or is_standing_restart:
            for code in active_before:
                new_cum[code] = cars[code]["cumulative_time_s"] + raw_lap_times[code]
        elif track_status == "SC":
            sc_mult = float(self.params.incidents.get("sc_lap_multiplier", 1.38))
            sc_lap_target = base_lap * sc_mult
            leader_code = active_before[0]
            leader_new_t = cars[leader_code]["cumulative_time_s"] + (
                raw_lap_times[leader_code] if leader_code in pitting_now else sc_lap_target
            )
            new_cum[leader_code] = leader_new_t
            prev_t = leader_new_t
            for code in active_before[1:]:
                d = cars[code]
                if code in pitting_now:
                    new_cum[code] = d["cumulative_time_s"] + raw_lap_times[code]
                else:
                    fastest_catchup = d["cumulative_time_s"] + max(base_lap * 1.05, raw_lap_times[code])
                    queue_slot = prev_t + float(self.rng.uniform(0.45, 0.72))
                    t_car = max(fastest_catchup, queue_slot)
                    new_cum[code] = t_car
                    prev_t = t_car
        else:
            for code in active_before:
                new_cum[code] = cars[code]["cumulative_time_s"] + raw_lap_times[code]

            if track_status == "GREEN":
                on_track_order = [c for c in active_before if c not in pitting_now]
                yield_loss = float(self.params.incidents.get("team_order_yield_loss_s", 0.35))
                for i in range(1, len(on_track_order)):
                    att = on_track_order[i]
                    defn = on_track_order[i - 1]
                    same_team = cars[att]["team"] == cars[defn]["team"]
                    gap_before = cars[att]["cumulative_time_s"] - cars[defn]["cumulative_time_s"]

                    # Cooperative team-order swap when teammates are within 1.8s
                    want_swap = same_team and gap_before <= 1.8 and (
                        decisions[defn].let_teammate_pass
                        or (actions.swap_teammates and self.config.player_team == cars[att]["team"])
                    )
                    if want_swap:
                        new_cum[defn] = max(new_cum[defn] + yield_loss, new_cum[att] + 0.30)
                        new_cum[att] = min(new_cum[att], new_cum[defn] - 0.30)
                        on_track_order[i - 1], on_track_order[i] = on_track_order[i], on_track_order[i - 1]
                        events.append({
                            "type": "TEAM_ORDER_SWAP",
                            "lap": lap,
                            "team": cars[att]["team"],
                            "yielding_driver": defn,
                            "passing_driver": att,
                        })
                        continue

                    # Hold-position team order suppresses teammate overtake attempts
                    if same_team and decisions[att].hold_position:
                        if new_cum[att] <= new_cum[defn] + 0.35:
                            new_cum[att] = max(new_cum[att], new_cum[defn] + 0.40)
                        continue

                    # Standard 2026 on-track overtaking/defending battle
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
                            hold_gap = float(self.rng.uniform(0.24, 0.58))
                            new_cum[att] = max(new_cum[att], new_cum[defn] + hold_gap)

                        # Low-probability steward 5s/10s collision or forcing-off penalty during close battle
                        if self.config.enable_steward_penalties and not same_team:
                            pen_s = self.params.steward_battle_penalty_seconds(decisions[att].pace_mode, w.wetness, self.rng)
                            if pen_s > 0:
                                cars[att]["pending_penalty_s"] += pen_s
                                cars[att]["total_penalty_s"] += pen_s
                                events.append({
                                    "type": "STEWARD_PENALTY",
                                    "lap": lap,
                                    "driver_code": att,
                                    "seconds": pen_s,
                                    "reason": "CAUSING_COLLISION" if pen_s == 10 else "FORCING_OFF_TRACK",
                                    "involved_car": defn,
                                })

        # 4. Commit lap timing, tire wear, pit-stop transitions, and retirements
        retirements_this_lap = 0
        for code in active_before:
            d = cars[code]
            lap_dur = new_cum[code] - d["cumulative_time_s"]
            d["last_lap_time_s"] = round(float(lap_dur), 3)
            d["cumulative_time_s"] = round(float(new_cum[code]), 3)
            d["laps_completed"] = lap
            d["pitted_prev_lap"] = code in pitting_now

            cur_ts = next((t for t in d["inventory"] if t.set_id == d["active_tire_set_id"]), None)
            if cur_ts is not None:
                cur_ts.age_laps += 1
                cur_ts.fresh = False
            d["tire_age_laps"] += 1

            if code in pitting_now:
                nxt_ts = new_tire_choice[code]
                self._apply_tire_change(d, nxt_ts, lap=lap, count_as_pit_stop=True)
                events.append({
                    "type": "PIT_STOP",
                    "lap": lap,
                    "driver_code": code,
                    "new_compound": nxt_ts.compound,
                    "tire_set_id": nxt_ts.set_id,
                    "track_status": track_status,
                })

            if self.config.enable_retirements and lap < total_laps:
                p_ret = self.params.lap_retirement_probability(d["team"], lap, w.wetness)
                if self.rng.random() < p_ret:
                    d["status"] = "DNF"
                    d["dnf_lap"] = lap
                    d["dnf_reason"] = "Incident" if (lap == 1 or w.wetness != "DRY") and self.rng.random() < 0.6 else "Mechanical"
                    retirements_this_lap += 1
                    events.append({"type": "RETIREMENT", "lap": lap, "driver_code": code, "reason": d["dnf_reason"]})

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

        # 6. Update Race Control state (RED_FLAG, SC, VSC) for NEXT lap
        scripted_rf = lap in set(self.config.red_flag_laps)
        if track_status == "RED_FLAG":
            # Standing restart completed this lap -> return to GREEN
            st["track_status"] = "GREEN"
        elif scripted_rf and lap <= total_laps - 2:
            st["track_status"] = "RED_FLAG"
            st["sc_laps_remaining"] = 0
            st["vsc_laps_remaining"] = 0
            st["red_flag_count"] += 1
            events.append({"type": "RED_FLAG", "lap": lap, "standing_restart_next_lap": True, "scripted": True})
        elif track_status == "SC":
            st["sc_laps_remaining"] -= 1
            if st["sc_laps_remaining"] <= 0:
                st["track_status"] = "GREEN"
                events.append({"type": "SC_ENDING", "lap": lap})
        elif track_status == "VSC":
            st["vsc_laps_remaining"] -= 1
            if st["vsc_laps_remaining"] <= 0:
                st["track_status"] = "GREEN"
                events.append({"type": "VSC_ENDING", "lap": lap})
        elif lap <= total_laps - 3:
            # Check stochastic Race Red Flag first, then SC / VSC
            p_rf = self.params.red_flag_probability(self.config.circuit, lap, w.wetness, retirements_this_lap) if (self.config.enable_red_flags and st["red_flag_count"] < 2) else 0.0
            p_sc, p_vsc = self.params.sc_vsc_probabilities(self.config.circuit, lap, w.wetness, retirements_this_lap) if self.config.enable_safety_cars else (0.0, 0.0)
            u = self.rng.random()
            if u < p_rf:
                st["track_status"] = "RED_FLAG"
                st["red_flag_count"] += 1
                events.append({"type": "RED_FLAG", "lap": lap, "standing_restart_next_lap": True, "scripted": False})
            elif u < p_rf + p_sc:
                dur = int(self.rng.integers(3, 6))
                st["track_status"] = "SC"
                st["sc_laps_remaining"] = min(dur, max(1, total_laps - lap - 1))
                st["sc_count"] += 1
                events.append({"type": "SC_DEPLOYED", "lap": lap, "expected_laps": st["sc_laps_remaining"]})
            elif u < p_rf + p_sc + p_vsc:
                dur = int(self.rng.integers(1, 3))
                st["track_status"] = "VSC"
                st["vsc_laps_remaining"] = min(dur, max(1, total_laps - lap - 1))
                st["vsc_count"] += 1
                events.append({"type": "VSC_DEPLOYED", "lap": lap, "expected_laps": st["vsc_laps_remaining"]})

        st["lap"] = lap
        st["events_last_lap"] = events

        # 7. Final classification, post-race unserved steward penalties, 2026 tire legality, and points
        if lap >= total_laps:
            st["finished"] = True
            for d in running:
                d["stint_history"][-1]["end_lap"] = total_laps
                if d["pending_penalty_s"] > 0:
                    unserved = int(d["pending_penalty_s"])
                    d["cumulative_time_s"] = round(d["cumulative_time_s"] + float(unserved), 3)
                    d["pending_penalty_s"] = 0
                    events.append({"type": "PENALTY_APPLIED_POST_RACE", "lap": lap, "driver_code": d["driver_code"], "seconds": unserved})
                legal = check_race_tire_legality(set(d["compounds_used"]), wet_race_occurred=bool(st["wet_race_occurred"]), is_sprint=is_sprint)
                d["tire_legality_ok"] = legal
                if not legal:
                    d["status"] = "DSQ_TIRE_RULE"
                    events.append({"type": "DSQ_TIRE_LEGALITY", "lap": lap, "driver_code": d["driver_code"], "compounds_used": d["compounds_used"]})

            classified = [d for d in cars.values() if d["status"] == "RUNNING"]
            disq = [d for d in cars.values() if d["status"] == "DSQ_TIRE_RULE"]
            classified.sort(key=lambda d: (d["cumulative_time_s"], d["grid_position"]))
            if classified:
                leader_t = classified[0]["cumulative_time_s"]
                prev_t = leader_t
                for pos, d in enumerate(classified, start=1):
                    d["position"] = pos
                    gap_l = max(0.0, d["cumulative_time_s"] - leader_t)
                    iv = 0.0 if pos == 1 else max(0.0, d["cumulative_time_s"] - prev_t)
                    d["gap_to_leader_s"] = round(gap_l, 3)
                    d["interval_to_ahead_s"] = round(iv, 3)
                    d["laps_down"] = int(gap_l // base_lap)
                    d["status"] = "FINISHED" if d["laps_down"] == 0 else f"+{d['laps_down']} LAP"
                    d["points"] = race_points_for_position(pos, classified=True, is_sprint=is_sprint)
                    prev_t = d["cumulative_time_s"]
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
                "pirelli_c_compound": self.params.pirelli_c_compound_for(st["circuit"], d["compound"]),
                "tire_age_laps": d["tire_age_laps"],
                "stint_number": d["stint_number"],
                "pit_stops": d["pit_stops"],
                "pit_laps": list(d["pit_laps"]),
                "red_flag_tire_changes": d["red_flag_tire_changes"],
                "compounds_used": list(d["compounds_used"]),
                "dry_compounds_used": list(d["dry_compounds_used"]),
                "tire_legality_ok": d["tire_legality_ok"],
                "pace_mode": d["pace_mode"],
                "track_limits_warnings": d["track_limits_warnings"],
                "pending_penalty_s": d["pending_penalty_s"],
                "total_penalty_s": d["total_penalty_s"],
                "blue_flag_encounters": d["blue_flag_encounters"],
                "double_stack_delay_total_s": d["double_stack_delay_total_s"],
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
                    "needs_second_dry_compound": (self.config.session_format == "grand_prix") and (not st["wet_race_occurred"]) and (not d["used_wet_tire"]) and (len(d["dry_compounds_used"]) < 2),
                    "pending_penalty_s": d["pending_penalty_s"],
                    "track_limits_warnings": d["track_limits_warnings"],
                    "available_tire_sets": avail_sets,
                })

        return {
            "session_type": "SPRINT_RACE" if self.config.session_format == "sprint_race" else "GRAND_PRIX_RACE",
            "session_format": self.config.session_format,
            "circuit": st["circuit"],
            "pirelli_allocation": self.params.get_track(st["circuit"]).get("pirelli_allocation"),
            "seed": self.seed,
            "lap": lap,
            "total_laps": total_laps,
            "laps_remaining": max(0, total_laps - lap),
            "finished": st["finished"],
            "track_status": st["track_status"],
            "sc_count": st["sc_count"],
            "vsc_count": st["vsc_count"],
            "red_flag_count": st["red_flag_count"],
            "wet_race_occurred": st["wet_race_occurred"],
            "weather": w.model_dump(),
            "weather_forecast_5laps": forecast_5,
            "cars": cars_out,
            "player_team": self.config.player_team,
            "player_drivers": player_drivers,
            "events_last_lap": st["events_last_lap"],
        }

    def save_state(self) -> dict[str, Any]:
        if self.config is None or self.rng is None:
            raise RuntimeError("Call reset(config, seed) before save_state().")
        st_copy = deepcopy(self._state)
        for d in st_copy["cars"].values():
            d["inventory"] = [ts.model_dump() for ts in d["inventory"]]
        return {
            "engine": "RaceEngine",
            "seed": self.seed,
            "params_path": str(self.config.params_path or self._default_params_path),
            "config": self.config.model_dump(),
            "rng_state": deepcopy(self.rng.bit_generator.state),
            "state": st_copy,
        }

    def load_state(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        self.config = RaceConfig.model_validate(snapshot["config"])
        self.seed = int(snapshot["seed"])
        self.params = SimulationParams.from_json(snapshot["params_path"])
        self.rng = np.random.default_rng(self.seed)
        self.rng.bit_generator.state = deepcopy(snapshot["rng_state"])
        st = deepcopy(snapshot["state"])
        for d in st["cars"].values():
            d["inventory"] = [TireSet.model_validate(ts) for ts in d["inventory"]]
        self._state = st
        return self.get_state()
