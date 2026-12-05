"""Playable 2026 Formula 1 Grand Prix Qualifying Engine (Q1 / Q2 / Q3).

Implements 2026 FIA 22-car Grand Prix Qualifying rules:
  - Q1: 18 minutes, 22 cars, slowest 6 eliminated (P17-P22), 107% check (dry only)
  - Q2: 15 minutes, 16 cars, slowest 6 eliminated (P11-P16)
  - Q3: 13 minutes, 10 cars battle for P1-P10 (extra Q3 Soft set returned afterward)
  - Chronological tie-breaks (first setter wins identical 0.001s times)
  - Grid penalties applied separately from raw qualifying classification
  - Exports QualifyingToRaceHandoff (grid + exact remaining tire sets) for RaceEngine

Sprint Qualifying is intentionally kept separate and marked unsupported.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from f1sim2026.ai_strategy import decide_quali_ai_action
from f1sim2026.models import SimulationParams
from f1sim2026.rules import (
    QUALI_RULES_2026,
    UnsupportedSessionFormatError,
    apply_grid_penalties,
    apply_q3_soft_return_rule,
    check_107_percent_rule,
    default_pre_qualifying_inventory,
    rank_segment_entries,
    select_tire_set_from_inventory,
)
from f1sim2026.schemas import (
    DriverQualiAction,
    QualifyingClassificationRow,
    QualifyingConfig,
    QualifyingPlayerActions,
    QualifyingToRaceHandoff,
    TireSet,
    WeatherSegment,
)

_PKG_PARAMS_PATH = Path(__file__).resolve().parent / "data" / "fitted_params_2026.json"
_REPO_PARAMS_PATH = Path(__file__).resolve().parents[2] / "params" / "fitted_params_2026.json"
DEFAULT_PARAMS_PATH = _PKG_PARAMS_PATH if _PKG_PARAMS_PATH.exists() else _REPO_PARAMS_PATH
SEGMENTS_ORDER = ("Q1", "Q2", "Q3")


def _weather_at_minute(schedule: list[WeatherSegment], minute: int) -> WeatherSegment:
    active = schedule[0]
    for seg in sorted(schedule, key=lambda s: s.start_step):
        if seg.start_step <= minute:
            active = seg
    return active


def _rain_coming_soon(schedule: list[WeatherSegment], minute: int, horizon_min: int = 8) -> bool:
    cur = _weather_at_minute(schedule, minute)
    if cur.wetness != "DRY":
        return False
    for seg in schedule:
        if minute < seg.start_step <= minute + horizon_min and seg.wetness != "DRY":
            return True
    return False


class QualifyingEngine:
    """Standalone, deterministic, playable 2026 Grand Prix Qualifying simulator."""

    def __init__(self, params_path: str | Path | None = None):
        self._default_params_path = Path(params_path) if params_path else DEFAULT_PARAMS_PATH
        self.params: SimulationParams | None = None
        self.config: QualifyingConfig | None = None
        self.rng: np.random.Generator | None = None
        self.seed: int = 42
        self._state: dict[str, Any] = {}

    def reset(self, config: dict[str, Any] | QualifyingConfig | None = None, seed: int = 42) -> dict[str, Any]:
        """Initialize a new 2026 Grand Prix Qualifying session."""
        cfg = QualifyingConfig.model_validate(config or {})
        if cfg.session_format == "sprint_qualifying":
            raise UnsupportedSessionFormatError(
                "Sprint Qualifying is kept separate from Grand Prix Qualifying and is unsupported in f1sim2026."
            )

        p_path = Path(cfg.params_path) if cfg.params_path else self._default_params_path
        self.params = SimulationParams.from_json(p_path)
        self.config = cfg
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        roster = cfg.roster_override if cfg.roster_override else self.params.roster
        drivers: dict[str, dict[str, Any]] = {}
        for entry in roster:
            code = str(entry["driver_code"])
            if cfg.custom_tire_inventories and code in cfg.custom_tire_inventories:
                inv = deepcopy(cfg.custom_tire_inventories[code])
            else:
                inv = default_pre_qualifying_inventory(code)
            drivers[code] = {
                "driver_code": code,
                "driver_number": int(entry["driver_number"]),
                "full_name": str(entry.get("full_name", code)),
                "team": str(entry["team"]),
                "eliminated": False,
                "eliminated_in": None,
                "q1_best_s": None,
                "q2_best_s": None,
                "q3_best_s": None,
                "q1_best_ts": None,
                "q2_best_ts": None,
                "q3_best_ts": None,
                "seg_best_s": None,
                "seg_best_ts": None,
                "left_pit_in_seg": False,
                "runs_q1": 0,
                "runs_q2": 0,
                "runs_q3": 0,
                "runs_in_segment": 0,
                "invalidated_laps": 0,
                "on_track": False,
                "active_tire_set_id": None,
                "run_plan": "single_push",
                "run_phase_step": 0,
                "run_total_steps": 0,
                "last_lap_s": None,
                "last_lap_deleted": False,
                "inventory": inv,
                "prior_seg_rank": 99,
            }

        w0 = _weather_at_minute(cfg.weather_schedule, 0)
        self._state = {
            "circuit": cfg.circuit,
            "segment": "Q1",
            "minute_in_segment": 0,
            "segment_duration_min": int(QUALI_RULES_2026["segments"]["Q1"]["duration_min"]),
            "elapsed_session_min": 0,
            "finished": False,
            "red_flags_count": 0,
            "q1_wet_declared": w0.wetness != "DRY",
            "peak_wetness": w0.wetness,
            "drivers": drivers,
            "events_last_step": [],
            "raw_qualifying_classification": None,
            "starting_grid": None,
            "handoff": None,
        }
        return self.get_state()

    def _active_codes(self) -> list[str]:
        return [c for c, d in self._state["drivers"].items() if not d["eliminated"]]

    def _current_segment_rankings(self) -> list[dict[str, Any]]:
        active = self._active_codes()
        prior_map = {c: self._state["drivers"][c]["prior_seg_rank"] for c in active}
        entries = [
            {
                "driver_code": c,
                "best_time_s": self._state["drivers"][c]["seg_best_s"],
                "best_time_ts": self._state["drivers"][c]["seg_best_ts"],
                "left_pit_lane": self._state["drivers"][c]["left_pit_in_seg"],
            }
            for c in active
        ]
        return rank_segment_entries(entries, prior_rank_map=prior_map)

    def _update_peak_wetness(self, wetness: str) -> None:
        order = {"DRY": 0, "DAMP": 1, "WET": 2}
        if order.get(wetness, 0) > order.get(self._state["peak_wetness"], 0):
            self._state["peak_wetness"] = wetness

    def _release_driver(self, d: dict[str, Any], action: DriverQualiAction, seg: str, events: list[dict[str, Any]]) -> None:
        allow_q3 = seg == "Q3"
        req = action.tire_set_id or "SOFT"
        ts = select_tire_set_from_inventory(d["inventory"], req, allow_q3_reserved=allow_q3, prefer_fresh=True)
        if ts is None:
            # Fallback to any available dry/wet tire if requested set unavailable
            for c in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"):
                ts = select_tire_set_from_inventory(d["inventory"], c, allow_q3_reserved=allow_q3, prefer_fresh=True)
                if ts is not None:
                    break
        if ts is None:
            return
        ts.in_use = True
        d["on_track"] = True
        d["active_tire_set_id"] = ts.set_id
        d["run_plan"] = action.run_plan
        d["run_phase_step"] = 0  # 0=out-lap, 1=push1, 2=in-lap (or cool), 3=push2, 4=in-lap
        d["run_total_steps"] = 3 if action.run_plan == "single_push" else 5
        d["left_pit_in_seg"] = True
        d["runs_in_segment"] += 1
        d[f"runs_{seg.lower()}"] += 1
        events.append({
            "type": "LEAVE_GARAGE",
            "segment": seg,
            "minute": self._state["minute_in_segment"],
            "driver_code": d["driver_code"],
            "tire_set_id": ts.set_id,
            "compound": ts.compound,
            "fresh": ts.fresh,
            "run_plan": action.run_plan,
        })

    def _return_driver_to_garage(self, d: dict[str, Any], extra_age_laps: int = 1) -> None:
        tid = d["active_tire_set_id"]
        if tid:
            for ts in d["inventory"]:
                if ts.set_id == tid:
                    ts.age_laps += extra_age_laps
                    ts.fresh = False
                    ts.in_use = False
                    break
        d["on_track"] = False
        d["active_tire_set_id"] = None
        d["run_phase_step"] = 0
        d["run_total_steps"] = 0

    def _step_one_minute(self, player_orders: dict[str, DriverQualiAction]) -> list[dict[str, Any]]:
        assert self.params is not None and self.config is not None and self.rng is not None
        st = self._state
        if st["finished"]:
            return []

        seg = st["segment"]
        min_in_seg = st["minute_in_segment"]
        seg_dur = st["segment_duration_min"]
        elapsed_total = st["elapsed_session_min"]
        w = _weather_at_minute(self.config.weather_schedule, elapsed_total)
        self._update_peak_wetness(w.wetness)
        if seg == "Q1" and w.wetness != "DRY":
            st["q1_wet_declared"] = True

        events: list[dict[str, Any]] = []

        # Live cut-line reference for AI tactical decisions
        rankings = self._current_segment_rankings()
        rank_map = {r["driver_code"]: i + 1 for i, r in enumerate(rankings)}
        cutoff_idx = 15 if seg == "Q1" else (9 if seg == "Q2" else 0)
        cutoff_time = rankings[cutoff_idx]["best_time_s"] if len(rankings) > cutoff_idx else None

        seg_context = {
            "segment": seg,
            "minute_in_segment": min_in_seg,
            "segment_duration_min": seg_dur,
            "wetness": w.wetness,
            "rain_intensity": w.rain_intensity,
            "rain_coming_soon": _rain_coming_soon(self.config.weather_schedule, elapsed_total),
        }

        # 1. Release decisions (garage -> track)
        for code in self._active_codes():
            d = st["drivers"][code]
            if d["on_track"]:
                continue
            is_player = (self.config.player_team is not None) and (d["team"] == self.config.player_team)
            if is_player and code in player_orders:
                act = player_orders[code]
            elif is_player and player_orders:
                # Player supplied explicit dict for their team; omitted player car stays in garage
                act = DriverQualiAction(send_out=False)
            else:
                # AI decision (also used if player passes empty orders in auto mode)
                d_view = {
                    "on_track": d["on_track"],
                    "eliminated": d["eliminated"],
                    "runs_in_segment": d["runs_in_segment"],
                    "best_time_s": d["seg_best_s"],
                    "current_rank": rank_map.get(code, 22),
                    "margin_to_cutoff_s": (d["seg_best_s"] - cutoff_time) if (d["seg_best_s"] is not None and cutoff_time is not None) else None,
                    "inventory": d["inventory"],
                }
                act = decide_quali_ai_action(self.params, d_view, seg_context, self.rng)
            if act.send_out:
                self._release_driver(d, act, seg, events)

        # 2. Count concurrent cars on track for traffic modeling
        on_track_codes = [c for c in self._active_codes() if st["drivers"][c]["on_track"]]
        n_on_track = len(on_track_codes)

        # Check low-probability red flag (aborting current flying laps)
        rf_prob = float(self.params.qualifying.get("red_flag_prob_per_min", 0.0045))
        if w.wetness != "DRY":
            rf_prob *= 2.2
        if n_on_track >= 5 and min_in_seg >= 2 and self.rng.random() < rf_prob:
            st["red_flags_count"] += 1
            for c in on_track_codes:
                self._return_driver_to_garage(st["drivers"][c], extra_age_laps=1)
            events.append({
                "type": "RED_FLAG",
                "segment": seg,
                "minute": min_in_seg,
                "cars_returned": len(on_track_codes),
            })
            # Clock stops during red flag; advance elapsed_session_min by 2 (track pause) without losing segment clock
            st["elapsed_session_min"] += 2
            return events

        # 3. Advance cars on track & evaluate flying laps
        for idx_c, code in enumerate(on_track_codes):
            d = st["drivers"][code]
            step_i = d["run_phase_step"]
            is_flying = (step_i == 1) or (d["run_plan"] == "double_push" and step_i == 3)
            if is_flying:
                ts_obj = next((t for t in d["inventory"] if t.set_id == d["active_tire_set_id"]), None)
                comp = ts_obj.compound if ts_obj else "SOFT"
                is_fresh = (ts_obj.fresh if ts_obj else True) and (step_i == 1)
                age_now = (ts_obj.age_laps if ts_obj else 0) + step_i

                mu = self.params.expected_quali_lap_time(
                    circuit=self.config.circuit,
                    team=d["team"],
                    driver_code=code,
                    compound=comp,
                    is_fresh=is_fresh,
                    tyre_age=age_now,
                    segment=seg,
                    elapsed_session_min=float(elapsed_total),
                    concurrent_cars=max(0, n_on_track - 1),
                    wetness=w.wetness,
                    rain_intensity=w.rain_intensity,
                    track_temp_c=w.track_temp_c,
                )
                base_sigma = float(self.params.qualifying.get("lap_noise_sigma_s", 0.24))
                drv_sigma_ratio = self.params.driver_consistency_sigma(code) / max(
                    float(self.params.race_pace.get("global_lap_sigma_s", 0.42)), 0.1
                )
                sigma = base_sigma * float(np.clip(drv_sigma_ratio, 0.75, 1.35))
                if w.wetness != "DRY":
                    sigma *= 1.65

                lap_s = round(float(mu + self.rng.normal(0.0, sigma)), 3)
                lap_ts = float(elapsed_total) + 0.01 * idx_c + float(self.rng.uniform(0.0, 0.008))

                # Track limits / invalidation check
                p_inv = self.params.quali_invalidation_probability(self.config.circuit, code, w.wetness, seg)
                invalidated = bool(self.rng.random() < p_inv)
                d["last_lap_s"] = lap_s
                d["last_lap_deleted"] = invalidated
                if invalidated:
                    d["invalidated_laps"] += 1
                    events.append({
                        "type": "LAP_INVALIDATED",
                        "segment": seg,
                        "minute": min_in_seg,
                        "driver_code": code,
                        "lap_time_s": lap_s,
                        "compound": comp,
                        "reason": "TRACK_LIMITS",
                    })
                else:
                    improved = (d["seg_best_s"] is None) or (lap_s < d["seg_best_s"])
                    if improved:
                        d["seg_best_s"] = lap_s
                        d["seg_best_ts"] = lap_ts
                        d[f"{seg.lower()}_best_s"] = lap_s
                        d[f"{seg.lower()}_best_ts"] = lap_ts
                    events.append({
                        "type": "FLYING_LAP",
                        "segment": seg,
                        "minute": min_in_seg,
                        "driver_code": code,
                        "lap_time_s": lap_s,
                        "compound": comp,
                        "improved": improved,
                        "concurrent_cars": max(0, n_on_track - 1),
                    })

            d["run_phase_step"] += 1
            if d["run_phase_step"] >= d["run_total_steps"]:
                self._return_driver_to_garage(d, extra_age_laps=d["run_total_steps"])

        # Advance clock
        st["minute_in_segment"] += 1
        st["elapsed_session_min"] += 1

        # 4. Segment completion & eliminations
        if st["minute_in_segment"] >= seg_dur:
            # Any car already out on track finishes its current flying lap (chequered flag rule!)
            for idx_c, code in enumerate(self._active_codes()):
                d = st["drivers"][code]
                if d["on_track"]:
                    if d["run_phase_step"] <= 1:
                        # Started out-lap before chequered flag -> completes flying lap!
                        ts_obj = next((t for t in d["inventory"] if t.set_id == d["active_tire_set_id"]), None)
                        comp = ts_obj.compound if ts_obj else "SOFT"
                        is_fresh = ts_obj.fresh if ts_obj else True
                        age_now = (ts_obj.age_laps if ts_obj else 0) + 1
                        mu = self.params.expected_quali_lap_time(
                            circuit=self.config.circuit, team=d["team"], driver_code=code,
                            compound=comp, is_fresh=is_fresh, tyre_age=age_now, segment=seg,
                            elapsed_session_min=float(st["elapsed_session_min"]),
                            concurrent_cars=max(0, n_on_track - 1),
                            wetness=w.wetness, rain_intensity=w.rain_intensity, track_temp_c=w.track_temp_c,
                        )
                        sigma = float(self.params.qualifying.get("lap_noise_sigma_s", 0.24)) * (1.65 if w.wetness != "DRY" else 1.0)
                        lap_s = round(float(mu + self.rng.normal(0.0, sigma)), 3)
                        lap_ts = float(st["elapsed_session_min"]) + 0.01 * idx_c
                        if self.rng.random() < self.params.quali_invalidation_probability(self.config.circuit, code, w.wetness, seg):
                            d["invalidated_laps"] += 1
                            events.append({"type": "LAP_INVALIDATED", "segment": seg, "minute": seg_dur, "driver_code": code, "lap_time_s": lap_s, "reason": "TRACK_LIMITS"})
                        else:
                            if d["seg_best_s"] is None or lap_s < d["seg_best_s"]:
                                d["seg_best_s"] = lap_s
                                d["seg_best_ts"] = lap_ts
                                d[f"{seg.lower()}_best_s"] = lap_s
                                d[f"{seg.lower()}_best_ts"] = lap_ts
                            events.append({"type": "FLYING_LAP_CHEQUERED", "segment": seg, "minute": seg_dur, "driver_code": code, "lap_time_s": lap_s, "compound": comp})
                    self._return_driver_to_garage(d, extra_age_laps=max(2, d["run_total_steps"]))

            self._close_segment(events)

        return events

    def _close_segment(self, events: list[dict[str, Any]]) -> None:
        assert self.config is not None
        st = self._state
        seg = st["segment"]
        ranked = self._current_segment_rankings()
        elim_count = int(QUALI_RULES_2026["segments"][seg]["eliminated"])

        if seg in ("Q1", "Q2"):
            n_adv = max(0, len(ranked) - elim_count)
            advancing = ranked[:n_adv]
            eliminated = ranked[n_adv:]
            for idx, r in enumerate(advancing, start=1):
                st["drivers"][r["driver_code"]]["prior_seg_rank"] = idx
            for idx, r in enumerate(eliminated, start=n_adv + 1):
                d = st["drivers"][r["driver_code"]]
                d["eliminated"] = True
                d["eliminated_in"] = seg
                d["prior_seg_rank"] = idx

            events.append({
                "type": "SEGMENT_END",
                "segment": seg,
                "eliminated": [r["driver_code"] for r in eliminated],
                "cutoff_time_s": advancing[-1]["best_time_s"] if advancing else None,
            })

            # Transition to next segment (reset segment lap times per FIA rules)
            next_seg = "Q2" if seg == "Q1" else "Q3"
            st["segment"] = next_seg
            st["minute_in_segment"] = 0
            st["segment_duration_min"] = int(QUALI_RULES_2026["segments"][next_seg]["duration_min"])
            st["elapsed_session_min"] += 7  # 7-minute break between segments in 2026
            for c in self._active_codes():
                d = st["drivers"][c]
                d["seg_best_s"] = None
                d["seg_best_ts"] = None
                d["left_pit_in_seg"] = False
                d["runs_in_segment"] = 0
        else:
            # Finalize Q3 & full qualifying classification + grid penalties + tire handoff!
            for idx, r in enumerate(ranked, start=1):
                st["drivers"][r["driver_code"]]["prior_seg_rank"] = idx
                st["drivers"][r["driver_code"]]["eliminated_in"] = "Q3"

            q3_drivers = {r["driver_code"] for r in ranked}
            # 107% check on Q1 times
            q1_times = {c: d["q1_best_s"] for c, d in st["drivers"].items()}
            rule_107 = check_107_percent_rule(q1_times, track_declared_wet=bool(st["q1_wet_declared"]))

            # Assemble P1..P22 raw qualifying classification
            # Q3 cars (1..10), then Q2 eliminated (11..16), then Q1 eliminated (17..22)
            ordered_drivers = sorted(
                st["drivers"].values(),
                key=lambda d: (
                    0 if d["eliminated_in"] == "Q3" else (1 if d["eliminated_in"] == "Q2" else 2),
                    d["prior_seg_rank"],
                ),
            )
            raw_cls: list[QualifyingClassificationRow] = []
            for pos, d in enumerate(ordered_drivers, start=1):
                seg_key = (d["eliminated_in"] or "Q1").lower()
                raw_cls.append(
                    QualifyingClassificationRow(
                        position=pos,
                        driver_code=d["driver_code"],
                        driver_number=d["driver_number"],
                        team=d["team"],
                        eliminated_in=d["eliminated_in"],
                        q1_best_s=d["q1_best_s"],
                        q2_best_s=d["q2_best_s"],
                        q3_best_s=d["q3_best_s"],
                        best_time_timestamp_min=d.get(f"{seg_key}_best_ts"),
                        runs_q1=d["runs_q1"],
                        runs_q2=d["runs_q2"],
                        runs_q3=d["runs_q3"],
                        invalidated_laps=d["invalidated_laps"],
                        exceeded_107_pct=rule_107.get(d["driver_code"], False),
                    )
                )

            # Apply Q3 Soft return rule to remaining tire inventories
            raw_invs = {c: d["inventory"] for c, d in st["drivers"].items()}
            post_quali_invs = apply_q3_soft_return_rule(raw_invs, q3_drivers=q3_drivers)
            for c, inv in post_quali_invs.items():
                st["drivers"][c]["inventory"] = inv

            # Apply grid penalties SEPARATELY from raw qualifying classification
            starting_grid = apply_grid_penalties(raw_cls, self.config.grid_penalties)

            pole_time = raw_cls[0].q3_best_s if raw_cls and raw_cls[0].q3_best_s is not None else None
            handoff = QualifyingToRaceHandoff(
                circuit=self.config.circuit,
                raw_qualifying_classification=raw_cls,
                starting_grid=starting_grid,
                remaining_tire_inventories=post_quali_invs,
                qualifying_weather_peak_wetness=st["peak_wetness"],
                pole_time_s=pole_time,
                red_flags_count=st["red_flags_count"],
            )

            st["finished"] = True
            st["segment"] = "FINISHED"
            st["raw_qualifying_classification"] = [r.model_dump() for r in raw_cls]
            st["starting_grid"] = [g.model_dump() for g in starting_grid]
            st["handoff"] = handoff.model_dump()
            events.append({
                "type": "QUALIFYING_COMPLETE",
                "pole_sitter": raw_cls[0].driver_code if raw_cls else None,
                "pole_time_s": pole_time,
                "grid_p1": starting_grid[0].driver_code if starting_grid else None,
            })

    def step(self, player_actions: dict[str, Any] | QualifyingPlayerActions | None = None) -> dict[str, Any]:
        """Advance qualifying by 1 (or advance_minutes) clock ticks."""
        if self.config is None or self.rng is None:
            raise RuntimeError("Call reset(config, seed) before step().")
        actions = QualifyingPlayerActions.model_validate(player_actions or {})
        all_events: list[dict[str, Any]] = []
        for i in range(actions.advance_minutes):
            if self._state["finished"]:
                break
            # Apply player release orders on the first tick of multi-minute advance
            orders = actions.driver_orders if i == 0 else {}
            ev = self._step_one_minute(orders)
            all_events.extend(ev)
        self._state["events_last_step"] = all_events
        return self.get_state()

    def run_auto(self) -> QualifyingToRaceHandoff:
        """Run Q1/Q2/Q3 to completion using AI policies for all teams and return the race handoff."""
        if self.config is None:
            raise RuntimeError("Call reset(config, seed) before run_auto().")
        # Temporarily let AI handle all teams if player_team was set
        orig_player = self.config.player_team
        self.config.player_team = None
        try:
            guard = 0
            while not self._state["finished"] and guard < 120:
                self.step({"advance_minutes": 1})
                guard += 1
        finally:
            self.config.player_team = orig_player
        return self.to_race_handoff()

    def to_race_handoff(self) -> QualifyingToRaceHandoff:
        if not self._state.get("finished") or self._state.get("handoff") is None:
            raise RuntimeError("Qualifying has not finished yet.")
        return QualifyingToRaceHandoff.model_validate(self._state["handoff"])

    def get_state(self) -> dict[str, Any]:
        """Return a complete, JSON-serializable view of the current Qualifying state."""
        if self.config is None:
            raise RuntimeError("Call reset(config, seed) first.")
        st = self._state
        w = _weather_at_minute(self.config.weather_schedule, st["elapsed_session_min"])
        ranked = self._current_segment_rankings() if not st["finished"] else []
        leaderboard = []
        for pos, r in enumerate(ranked, start=1):
            d = st["drivers"][r["driver_code"]]
            leaderboard.append({
                "position": pos,
                "driver_code": d["driver_code"],
                "team": d["team"],
                "best_time_s": d["seg_best_s"],
                "runs_in_segment": d["runs_in_segment"],
                "on_track": d["on_track"],
                "invalidated_laps": d["invalidated_laps"],
                "in_elimination_zone": (st["segment"] == "Q1" and pos > 16) or (st["segment"] == "Q2" and pos > 10),
            })

        player_drivers = []
        if self.config.player_team and not st["finished"]:
            allow_q3 = st["segment"] == "Q3"
            for code, d in st["drivers"].items():
                if d["team"] == self.config.player_team:
                    avail_sets = [
                        {"set_id": ts.set_id, "compound": ts.compound, "fresh": ts.fresh, "age_laps": ts.age_laps, "q3_reserved": ts.q3_reserved}
                        for ts in d["inventory"]
                        if not ts.returned and not ts.in_use and (allow_q3 or not ts.q3_reserved)
                    ]
                    player_drivers.append({
                        "driver_code": code,
                        "eliminated": d["eliminated"],
                        "on_track": d["on_track"],
                        "best_time_s": d["seg_best_s"],
                        "runs_in_segment": d["runs_in_segment"],
                        "can_send_out": (not d["eliminated"]) and (not d["on_track"]) and (st["segment_duration_min"] - st["minute_in_segment"] >= 2) and len(avail_sets) > 0,
                        "available_tire_sets": avail_sets,
                    })

        return {
            "session_type": "GRAND_PRIX_QUALIFYING",
            "circuit": st["circuit"],
            "seed": self.seed,
            "segment": st["segment"],
            "minute_in_segment": st["minute_in_segment"],
            "minutes_remaining_in_segment": max(0, st["segment_duration_min"] - st["minute_in_segment"]) if not st["finished"] else 0,
            "elapsed_session_min": st["elapsed_session_min"],
            "finished": st["finished"],
            "weather": w.model_dump(),
            "red_flags_count": st["red_flags_count"],
            "leaderboard": leaderboard,
            "player_team": self.config.player_team,
            "player_drivers": player_drivers,
            "events_last_step": st["events_last_step"],
            "raw_qualifying_classification": st["raw_qualifying_classification"],
            "starting_grid": st["starting_grid"],
            "handoff": st["handoff"],
        }

    def save_state(self) -> dict[str, Any]:
        """Serialize full deterministic engine state + RNG state for branching."""
        if self.config is None or self.rng is None:
            raise RuntimeError("Engine not initialized.")
        drivers_ser = {}
        for c, d in self._state["drivers"].items():
            d_copy = deepcopy({k: v for k, v in d.items() if k != "inventory"})
            d_copy["inventory"] = [ts.model_dump() for ts in d["inventory"]]
            drivers_ser[c] = d_copy
        st_copy = deepcopy({k: v for k, v in self._state.items() if k != "drivers"})
        st_copy["drivers"] = drivers_ser
        return {
            "engine": "QualifyingEngine",
            "seed": self.seed,
            "config": self.config.model_dump(),
            "params_path": str(self._default_params_path),
            "rng_state": deepcopy(self.rng.bit_generator.state),
            "state": st_copy,
        }

    def load_state(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        """Restore exact deterministic state from save_state() to branch simulations."""
        cfg = QualifyingConfig.model_validate(snapshot["config"])
        p_path = Path(cfg.params_path) if cfg.params_path else Path(snapshot.get("params_path", self._default_params_path))
        self.params = SimulationParams.from_json(p_path)
        self.config = cfg
        self.seed = int(snapshot["seed"])
        self.rng = np.random.default_rng(self.seed)
        self.rng.bit_generator.state = deepcopy(snapshot["rng_state"])

        st = deepcopy(snapshot["state"])
        for c, d in st["drivers"].items():
            d["inventory"] = [TireSet.model_validate(ts) for ts in d["inventory"]]
        self._state = st
        return self.get_state()
