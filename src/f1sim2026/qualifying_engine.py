"""Playable 2026 Formula 1 Grand Prix Qualifying (Q1/Q2/Q3) and Sprint Qualifying (SQ1/SQ2/SQ3) Engine (v1.1).

Supports:
  - 2026 Grand Prix Qualifying: Q1 (18m, 6 out), Q2 (15m, 6 out), Q3 (13m, 10 shootout, Q3 soft return)
  - 2026 Sprint Qualifying: SQ1 (12m, 6 out, fresh MEDIUM), SQ2 (10m, 6 out, fresh MEDIUM), SQ3 (8m, 10 shootout, SOFT)
  - Continuous multi-lap wet qualifying stints ('continuous_wet') under DAMP/WET conditions
  - Native 2026 reserve driver seat substitutions (CAM, HIR, TSU)
  - Chronological 0.001s tie-breaks, 107% check, separate grid penalties, and tire handoff to RaceEngine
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
    SPRINT_RULES_2026,
    UnsupportedSessionFormatError,
    apply_grid_penalties,
    apply_q3_soft_return_rule,
    check_107_percent_rule,
    default_pre_qualifying_inventory,
    default_sprint_qualifying_inventory,
    rank_segment_entries,
    resolve_roster_with_substitutions,
    select_tire_set_from_inventory,
    sprint_mandatory_dry_compound,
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
    """Standalone, deterministic, playable 2026 Grand Prix & Sprint Qualifying simulator."""

    def __init__(self, params_path: str | Path | None = None):
        self._default_params_path = Path(params_path) if params_path else DEFAULT_PARAMS_PATH
        self.params: SimulationParams | None = None
        self.config: QualifyingConfig | None = None
        self.rng: np.random.Generator | None = None
        self.seed: int = 42
        self._state: dict[str, Any] = {}

    def _seg_rules(self) -> dict[str, Any]:
        assert self.config is not None
        return SPRINT_RULES_2026["segments"] if self.config.session_format == "sprint_qualifying" else QUALI_RULES_2026["segments"]

    def _seg_names(self) -> tuple[str, str, str]:
        assert self.config is not None
        return ("SQ1", "SQ2", "SQ3") if self.config.session_format == "sprint_qualifying" else ("Q1", "Q2", "Q3")

    def reset(self, config: dict[str, Any] | QualifyingConfig | None = None, seed: int = 42) -> dict[str, Any]:
        """Initialize a new 2026 Grand Prix Qualifying or Sprint Qualifying session."""
        cfg = QualifyingConfig.model_validate(config or {})
        if cfg.session_format not in ("grand_prix_qualifying", "sprint_qualifying"):
            raise UnsupportedSessionFormatError(f"Unsupported qualifying format: {cfg.session_format}")

        p_path = Path(cfg.params_path) if cfg.params_path else self._default_params_path
        self.params = SimulationParams.from_json(p_path)
        self.config = cfg
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        is_sprint = cfg.session_format == "sprint_qualifying"
        base_roster = cfg.roster_override if cfg.roster_override else self.params.roster
        roster = resolve_roster_with_substitutions(
            base_roster,
            reserve_drivers=self.params.reserve_drivers,
            substitutions=cfg.driver_substitutions,
        )

        drivers: dict[str, dict[str, Any]] = {}
        for entry in roster:
            code = str(entry["driver_code"])
            if cfg.custom_tire_inventories and code in cfg.custom_tire_inventories:
                inv = deepcopy(cfg.custom_tire_inventories[code])
            elif is_sprint:
                inv = default_sprint_qualifying_inventory(code)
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
                "wet_stint_bias_s": 0.0,
                "last_lap_s": None,
                "last_lap_deleted": False,
                "inventory": inv,
                "prior_seg_rank": 99,
            }

        s1, _, _ = self._seg_names()
        w0 = _weather_at_minute(cfg.weather_schedule, 0)
        self._state = {
            "session_format": cfg.session_format,
            "circuit": cfg.circuit,
            "segment": s1,
            "minute_in_segment": 0,
            "segment_duration_min": int(self._seg_rules()[s1]["duration_min"]),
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

    def _release_driver(
        self,
        d: dict[str, Any],
        action: DriverQualiAction,
        seg: str,
        wetness: str,
        events: list[dict[str, Any]],
    ) -> None:
        assert self.config is not None and self.rng is not None
        seg_norm = seg.replace("SQ", "Q")
        allow_q3 = seg_norm == "Q3"
        is_sprint = self.config.session_format == "sprint_qualifying"

        # Enforce 2026 Sprint Qualifying mandatory dry compound rule (M in SQ1/SQ2, S in SQ3)
        mand = sprint_mandatory_dry_compound(seg, wetness) if is_sprint else None
        req = action.tire_set_id or mand or "SOFT"
        if mand is not None:
            # Verify requested set/compound complies with mandatory dry compound
            ts_try = select_tire_set_from_inventory(d["inventory"], req, allow_q3_reserved=True, prefer_fresh=True)
            if ts_try is None or ts_try.compound != mand:
                ts = select_tire_set_from_inventory(d["inventory"], mand, allow_q3_reserved=True, prefer_fresh=True)
            else:
                ts = ts_try
        else:
            ts = select_tire_set_from_inventory(d["inventory"], req, allow_q3_reserved=allow_q3, prefer_fresh=True)
            if ts is None:
                for c in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"):
                    ts = select_tire_set_from_inventory(d["inventory"], c, allow_q3_reserved=allow_q3, prefer_fresh=True)
                    if ts is not None:
                        break
        if ts is None:
            return

        # Determine run plan & duration (continuous multi-lap wet stints vs dry single/double push)
        plan = action.run_plan
        if wetness in ("DAMP", "WET") and plan == "single_push" and ts.compound in ("INTERMEDIATE", "WET"):
            plan = "continuous_wet"

        min_left = max(2, int(self._state["segment_duration_min"]) - int(self._state["minute_in_segment"]))
        if plan == "continuous_wet":
            # Out-lap + 3..5 consecutive timed flying laps + in-lap (clamped to remaining clock)
            desired_push = int(self.rng.integers(3, 6))
            total_steps = max(3, min(desired_push + 2, min_left + 1))
        elif plan == "double_push":
            total_steps = 5
        else:
            total_steps = 3

        ts.in_use = True
        d["on_track"] = True
        d["active_tire_set_id"] = ts.set_id
        d["run_plan"] = plan
        d["run_phase_step"] = 0
        d["run_total_steps"] = total_steps
        # Small persistent stint-level wet-grip bias so multi-lap wet stints evolve smoothly
        d["wet_stint_bias_s"] = float(self.rng.normal(0.0, 0.22)) if plan == "continuous_wet" else 0.0
        d["left_pit_in_seg"] = True
        d["runs_in_segment"] += 1
        d[f"runs_{seg_norm.lower()}"] += 1
        events.append({
            "type": "LEAVE_GARAGE",
            "segment": seg,
            "minute": self._state["minute_in_segment"],
            "driver_code": d["driver_code"],
            "tire_set_id": ts.set_id,
            "compound": ts.compound,
            "fresh": ts.fresh,
            "run_plan": plan,
            "planned_steps": total_steps,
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
        d["wet_stint_bias_s"] = 0.0

    def _step_one_minute(self, player_orders: dict[str, DriverQualiAction]) -> list[dict[str, Any]]:
        assert self.params is not None and self.config is not None and self.rng is not None
        st = self._state
        if st["finished"]:
            return []

        seg = st["segment"]
        seg_norm = seg.replace("SQ", "Q")
        min_in_seg = st["minute_in_segment"]
        seg_dur = st["segment_duration_min"]
        elapsed_total = st["elapsed_session_min"]
        w = _weather_at_minute(self.config.weather_schedule, elapsed_total)
        self._update_peak_wetness(w.wetness)
        if seg_norm == "Q1" and w.wetness != "DRY":
            st["q1_wet_declared"] = True

        events: list[dict[str, Any]] = []

        rankings = self._current_segment_rankings()
        rank_map = {r["driver_code"]: i + 1 for i, r in enumerate(rankings)}
        cutoff_idx = 15 if seg_norm == "Q1" else (9 if seg_norm == "Q2" else 0)
        cutoff_time = rankings[cutoff_idx]["best_time_s"] if len(rankings) > cutoff_idx else None

        seg_context = {
            "segment": seg,
            "minute_in_segment": min_in_seg,
            "segment_duration_min": seg_dur,
            "wetness": w.wetness,
            "rain_intensity": w.rain_intensity,
            "rain_coming_soon": _rain_coming_soon(self.config.weather_schedule, elapsed_total),
        }

        # 1. Release decisions
        for code in self._active_codes():
            d = st["drivers"][code]
            if d["on_track"]:
                continue
            is_player = (self.config.player_team is not None) and (d["team"] == self.config.player_team)
            if is_player and code in player_orders:
                act = player_orders[code]
            elif is_player and player_orders:
                act = DriverQualiAction(send_out=False)
            else:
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
                self._release_driver(d, act, seg, w.wetness, events)

        on_track_codes = [c for c in self._active_codes() if st["drivers"][c]["on_track"]]
        n_on_track = len(on_track_codes)

        # Red-flag interruption check
        rf_prob = float(self.params.qualifying.get("red_flag_prob_per_min", 0.0045))
        if w.wetness != "DRY":
            rf_prob *= 2.2
        if n_on_track >= 5 and min_in_seg >= 2 and self.rng.random() < rf_prob:
            st["red_flags_count"] += 1
            for c in on_track_codes:
                self._return_driver_to_garage(st["drivers"][c], extra_age_laps=max(1, st["drivers"][c]["run_phase_step"]))
            events.append({
                "type": "RED_FLAG",
                "segment": seg,
                "minute": min_in_seg,
                "cars_returned": len(on_track_codes),
            })
            st["elapsed_session_min"] += 2
            return events

        # 3. Advance cars on track & evaluate flying laps
        for idx_c, code in enumerate(on_track_codes):
            d = st["drivers"][code]
            step_i = d["run_phase_step"]
            if d["run_plan"] == "continuous_wet":
                # Continuous multi-lap wet stint: every lap from step 1 up to (total_steps - 2) is a timed push lap!
                is_flying = 1 <= step_i <= max(1, d["run_total_steps"] - 2)
            elif d["run_plan"] == "double_push":
                is_flying = step_i in (1, 3)
            else:
                is_flying = step_i == 1

            if is_flying:
                ts_obj = next((t for t in d["inventory"] if t.set_id == d["active_tire_set_id"]), None)
                comp = ts_obj.compound if ts_obj else "SOFT"
                # On continuous wet stints, consecutive laps warm up Intermediates/Wets cleanly instead of penalizing like scrubbed dry softs
                is_fresh = (ts_obj.fresh if ts_obj else True) and (step_i == 1 or d["run_plan"] == "continuous_wet")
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
                # Consecutive wet laps warm tires into optimal window (~0.18s faster on push laps 2-3 before slight thermal fade)
                if d["run_plan"] == "continuous_wet":
                    wet_warmup_gain = -0.18 * min(step_i - 1, 2) + 0.04 * max(0, step_i - 3)
                    mu += wet_warmup_gain + d["wet_stint_bias_s"]

                base_sigma = float(self.params.qualifying.get("lap_noise_sigma_s", 0.24))
                drv_sigma_ratio = self.params.driver_consistency_sigma(code) / max(
                    float(self.params.race_pace.get("global_lap_sigma_s", 0.42)), 0.1
                )
                sigma = base_sigma * float(np.clip(drv_sigma_ratio, 0.75, 1.35))
                if w.wetness != "DRY":
                    # Lower per-lap white noise inside a continuous wet stint (since stint bias captures track/spray uncertainty)
                    sigma *= 1.15 if d["run_plan"] == "continuous_wet" else 1.65

                lap_s = round(float(mu + self.rng.normal(0.0, sigma)), 3)
                lap_ts = float(elapsed_total) + 0.01 * idx_c + float(self.rng.uniform(0.0, 0.008))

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
                        d[f"{seg_norm.lower()}_best_s"] = lap_s
                        d[f"{seg_norm.lower()}_best_ts"] = lap_ts
                    events.append({
                        "type": "FLYING_LAP",
                        "segment": seg,
                        "minute": min_in_seg,
                        "driver_code": code,
                        "lap_time_s": lap_s,
                        "compound": comp,
                        "improved": improved,
                        "run_plan": d["run_plan"],
                        "concurrent_cars": max(0, n_on_track - 1),
                    })

            d["run_phase_step"] += 1
            if d["run_phase_step"] >= d["run_total_steps"]:
                self._return_driver_to_garage(d, extra_age_laps=d["run_total_steps"])

        st["minute_in_segment"] += 1
        st["elapsed_session_min"] += 1

        # 4. Segment completion & chequered flag lap
        if st["minute_in_segment"] >= seg_dur:
            for idx_c, code in enumerate(self._active_codes()):
                d = st["drivers"][code]
                if d["on_track"]:
                    if d["run_phase_step"] <= 1 or d["run_plan"] == "continuous_wet":
                        ts_obj = next((t for t in d["inventory"] if t.set_id == d["active_tire_set_id"]), None)
                        comp = ts_obj.compound if ts_obj else "SOFT"
                        is_fresh = (ts_obj.fresh if ts_obj else True) or d["run_plan"] == "continuous_wet"
                        age_now = (ts_obj.age_laps if ts_obj else 0) + max(1, d["run_phase_step"])
                        mu = self.params.expected_quali_lap_time(
                            circuit=self.config.circuit, team=d["team"], driver_code=code,
                            compound=comp, is_fresh=is_fresh, tyre_age=age_now, segment=seg,
                            elapsed_session_min=float(st["elapsed_session_min"]),
                            concurrent_cars=max(0, n_on_track - 1),
                            wetness=w.wetness, rain_intensity=w.rain_intensity, track_temp_c=w.track_temp_c,
                        )
                        if d["run_plan"] == "continuous_wet":
                            mu += d["wet_stint_bias_s"] - 0.25
                        sigma = float(self.params.qualifying.get("lap_noise_sigma_s", 0.24)) * (1.15 if d["run_plan"] == "continuous_wet" else (1.65 if w.wetness != "DRY" else 1.0))
                        lap_s = round(float(mu + self.rng.normal(0.0, sigma)), 3)
                        lap_ts = float(st["elapsed_session_min"]) + 0.01 * idx_c
                        if self.rng.random() < self.params.quali_invalidation_probability(self.config.circuit, code, w.wetness, seg):
                            d["invalidated_laps"] += 1
                            events.append({"type": "LAP_INVALIDATED", "segment": seg, "minute": seg_dur, "driver_code": code, "lap_time_s": lap_s, "reason": "TRACK_LIMITS"})
                        else:
                            if d["seg_best_s"] is None or lap_s < d["seg_best_s"]:
                                d["seg_best_s"] = lap_s
                                d["seg_best_ts"] = lap_ts
                                d[f"{seg_norm.lower()}_best_s"] = lap_s
                                d[f"{seg_norm.lower()}_best_ts"] = lap_ts
                            events.append({"type": "FLYING_LAP_CHEQUERED", "segment": seg, "minute": seg_dur, "driver_code": code, "lap_time_s": lap_s, "compound": comp})
                    self._return_driver_to_garage(d, extra_age_laps=max(2, d["run_phase_step"]))

            self._close_segment(events)

        return events

    def _close_segment(self, events: list[dict[str, Any]]) -> None:
        assert self.config is not None
        st = self._state
        seg = st["segment"]
        s1, s2, s3 = self._seg_names()
        seg_rules = self._seg_rules()
        ranked = self._current_segment_rankings()
        elim_count = int(seg_rules[seg]["eliminated"])
        is_sprint = self.config.session_format == "sprint_qualifying"

        if seg in (s1, s2):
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

            next_seg = s2 if seg == s1 else s3
            st["segment"] = next_seg
            st["minute_in_segment"] = 0
            st["segment_duration_min"] = int(seg_rules[next_seg]["duration_min"])
            st["elapsed_session_min"] += 5 if is_sprint else 7
            for c in self._active_codes():
                d = st["drivers"][c]
                d["seg_best_s"] = None
                d["seg_best_ts"] = None
                d["left_pit_in_seg"] = False
                d["runs_in_segment"] = 0
        else:
            for idx, r in enumerate(ranked, start=1):
                st["drivers"][r["driver_code"]]["prior_seg_rank"] = idx
                st["drivers"][r["driver_code"]]["eliminated_in"] = s3

            q3_drivers = {r["driver_code"] for r in ranked}
            q1_times = {c: d["q1_best_s"] for c, d in st["drivers"].items()}
            rule_107 = check_107_percent_rule(q1_times, track_declared_wet=bool(st["q1_wet_declared"]))

            ordered_drivers = sorted(
                st["drivers"].values(),
                key=lambda d: (
                    0 if d["eliminated_in"] == s3 else (1 if d["eliminated_in"] == s2 else 2),
                    d["prior_seg_rank"],
                ),
            )
            raw_cls: list[QualifyingClassificationRow] = []
            for pos, d in enumerate(ordered_drivers, start=1):
                seg_key = (d["eliminated_in"] or s1).replace("SQ", "Q").lower()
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

            raw_invs = {c: d["inventory"] for c, d in st["drivers"].items()}
            if is_sprint:
                post_quali_invs = deepcopy(raw_invs)
                for inv in post_quali_invs.values():
                    for ts in inv:
                        ts.in_use = False
            else:
                post_quali_invs = apply_q3_soft_return_rule(raw_invs, q3_drivers=q3_drivers)
            for c, inv in post_quali_invs.items():
                st["drivers"][c]["inventory"] = inv

            starting_grid = apply_grid_penalties(raw_cls, self.config.grid_penalties)
            pole_time = raw_cls[0].q3_best_s if raw_cls and raw_cls[0].q3_best_s is not None else None
            handoff = QualifyingToRaceHandoff(
                circuit=self.config.circuit,
                session_format=self.config.session_format,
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
                "session_format": self.config.session_format,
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
            orders = actions.driver_orders if i == 0 else {}
            ev = self._step_one_minute(orders)
            all_events.extend(ev)
        self._state["events_last_step"] = all_events
        return self.get_state()

    def run_auto(self) -> QualifyingToRaceHandoff:
        """Run Q1/Q2/Q3 (or SQ1/SQ2/SQ3) to completion using AI policies and return the race handoff."""
        if self.config is None:
            raise RuntimeError("Call reset(config, seed) before run_auto().")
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
        if self.config is None:
            raise RuntimeError("Call reset(config, seed) first.")
        st = self._state
        s1, s2, s3 = self._seg_names()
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
                "in_elimination_zone": (st["segment"] == s1 and pos > 16) or (st["segment"] == s2 and pos > 10),
            })

        player_drivers = []
        if self.config.player_team and not st["finished"]:
            allow_q3 = st["segment"] == s3
            mand = sprint_mandatory_dry_compound(st["segment"], w.wetness) if self.config.session_format == "sprint_qualifying" else None
            for code, d in st["drivers"].items():
                if d["team"] == self.config.player_team:
                    avail_sets = [
                        {"set_id": ts.set_id, "compound": ts.compound, "fresh": ts.fresh, "age_laps": ts.age_laps, "q3_reserved": ts.q3_reserved}
                        for ts in d["inventory"]
                        if not ts.returned and not ts.in_use and (allow_q3 or not ts.q3_reserved) and (mand is None or ts.compound == mand)
                    ]
                    player_drivers.append({
                        "driver_code": code,
                        "eliminated": d["eliminated"],
                        "on_track": d["on_track"],
                        "best_time_s": d["seg_best_s"],
                        "runs_in_segment": d["runs_in_segment"],
                        "mandatory_compound": mand,
                        "can_send_out": (not d["eliminated"]) and (not d["on_track"]) and (st["segment_duration_min"] - st["minute_in_segment"] >= 2) and len(avail_sets) > 0,
                        "available_tire_sets": avail_sets,
                    })

        return {
            "session_type": "SPRINT_QUALIFYING" if self.config.session_format == "sprint_qualifying" else "GRAND_PRIX_QUALIFYING",
            "session_format": self.config.session_format,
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
        }

    def save_state(self) -> dict[str, Any]:
        if self.config is None or self.rng is None:
            raise RuntimeError("Call reset(config, seed) before save_state().")
        st_copy = deepcopy(self._state)
        for d in st_copy["drivers"].values():
            d["inventory"] = [ts.model_dump() for ts in d["inventory"]]
        return {
            "engine": "QualifyingEngine",
            "seed": self.seed,
            "params_path": str(self.config.params_path or self._default_params_path),
            "config": self.config.model_dump(),
            "rng_state": deepcopy(self.rng.bit_generator.state),
            "state": st_copy,
        }

    def load_state(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        self.config = QualifyingConfig.model_validate(snapshot["config"])
        self.seed = int(snapshot["seed"])
        self.params = SimulationParams.from_json(snapshot["params_path"])
        self.rng = np.random.default_rng(self.seed)
        self.rng.bit_generator.state = deepcopy(snapshot["rng_state"])
        st = deepcopy(snapshot["state"])
        for d in st["drivers"].values():
            d["inventory"] = [TireSet.model_validate(ts) for ts in d["inventory"]]
        self._state = st
        return self.get_state()
