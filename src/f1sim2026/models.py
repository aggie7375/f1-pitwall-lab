"""Parameter container and pure-NumPy statistical/physical models for f1sim2026.

Every sub-model documents its provenance:
  - 'fitted': estimated from 2026 (+ validated 2025 prior where empirically helpful) OpenF1/FastF1 data
  - 'rules_based': directly governed by 2026 FIA Sporting Regulations
  - 'heuristic': physically grounded approximation where lap-resolution data is sparse (e.g., extreme tire-weather mismatch)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -30.0, 30.0))
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass
class SimulationParams:
    """Container for all fitted, rules-based, and heuristic parameters loaded from JSON."""
    metadata: dict[str, Any]
    component_provenance: dict[str, str]
    roster: list[dict[str, Any]]
    tracks: dict[str, dict[str, Any]]
    race_pace: dict[str, Any]
    tires: dict[str, Any]
    traffic: dict[str, Any]
    starts: dict[str, Any]
    overtaking: dict[str, Any]
    incidents: dict[str, Any]
    pit_policy: dict[str, Any]
    qualifying: dict[str, Any]
    uncertainty: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "SimulationParams":
        with Path(path).open("r") as f:
            raw = json.load(f)
        return cls(
            metadata=raw["metadata"],
            component_provenance=raw["component_provenance"],
            roster=raw["roster"],
            tracks=raw["tracks"],
            race_pace=raw["race_pace"],
            tires=raw["tires"],
            traffic=raw["traffic"],
            starts=raw["starts"],
            overtaking=raw["overtaking"],
            incidents=raw["incidents"],
            pit_policy=raw["pit_policy"],
            qualifying=raw["qualifying"],
            uncertainty=raw.get("uncertainty", {}),
        )

    def get_track(self, circuit: str) -> dict[str, Any]:
        if circuit in self.tracks:
            return self.tracks[circuit]
        # Case-insensitive or substring match
        low = circuit.lower()
        for k, v in self.tracks.items():
            if k.lower() == low or low in k.lower():
                return v
        # Fallback to median circuit template
        return self.tracks.get("DEFAULT", next(iter(self.tracks.values())))

    # ------------------------------------------------------------------
    # RACE PACE & TIRE MODELS (fitted + physics-constrained)
    # ------------------------------------------------------------------
    def team_race_pace_delta(self, team: str, circuit: str) -> float:
        base = float(self.race_pace["team_base_delta_s"].get(team, 0.5))
        tc_key = f"{team}||{circuit}"
        track_adj = float(self.race_pace.get("team_track_delta_s", {}).get(tc_key, 0.0))
        return base + track_adj

    def driver_race_pace_delta(self, driver_code: str) -> float:
        return float(self.race_pace["driver_delta_s"].get(driver_code, 0.0))

    def driver_consistency_sigma(self, driver_code: str) -> float:
        base_sigma = float(self.race_pace.get("global_lap_sigma_s", 0.42))
        return float(self.race_pace.get("driver_sigma_s", {}).get(driver_code, base_sigma))

    def driver_tire_mgmt_factor(self, driver_code: str) -> float:
        return float(self.tires.get("driver_deg_multiplier", {}).get(driver_code, 1.0))

    def tire_compound_delta(
        self,
        compound: str,
        age_laps: int,
        circuit: str,
        driver_code: str,
        wetness: str,
        rain_intensity: float,
        pace_mode: str = "BALANCED",
    ) -> float:
        """Compute tire grip offset + warm-up + age degradation + cliff + weather mismatch (seconds)."""
        tr = self.get_track(circuit)
        comp = compound.upper()
        c_cfg = self.tires["compounds"].get(comp, self.tires["compounds"]["MEDIUM"])

        base_offset = float(c_cfg["base_offset_s"])
        warmup = float(c_cfg.get("warmup_lap0_s", 0.35)) if age_laps == 0 else 0.0

        deg_lin = float(c_cfg["deg_linear_s"])
        deg_quad = float(c_cfg["deg_quad_s"])
        cliff_age = float(c_cfg["cliff_age"])
        cliff_slope = float(c_cfg.get("cliff_slope_s", 0.22))

        track_deg_mult = float(tr.get("tire_deg_multiplier", 1.0))
        drv_deg_mult = self.driver_tire_mgmt_factor(driver_code)

        # Pace mode scaling (heuristic/calibrated trade-off)
        mode_deg_mult = {"CONSERVE": 0.80, "BALANCED": 1.00, "PUSH": 1.24}.get(pace_mode, 1.0)
        mode_pace_delta = {"CONSERVE": 0.28, "BALANCED": 0.0, "PUSH": -0.22}.get(pace_mode, 0.0)

        eff_age = max(0.0, float(age_laps))
        # Bounded quadratic term so very long stints (40-55 laps on low-deg street circuits) remain physical
        deg = (deg_lin * eff_age + deg_quad * (min(eff_age, 40.0) ** 2)) * track_deg_mult * drv_deg_mult * mode_deg_mult
        if eff_age > cliff_age:
            excess = min(eff_age - cliff_age, 22.0)
            deg += cliff_slope * excess * track_deg_mult

        # Weather & tire-mismatch physics (calibrated dry/wet deltas + heuristic mismatch penalties)
        w_pen = 0.0
        if wetness == "DRY":
            if comp == "INTERMEDIATE":
                w_pen = 4.5 + 0.35 * eff_age
            elif comp == "WET":
                w_pen = 9.0 + 0.50 * eff_age
        elif wetness == "DAMP":
            ri = max(0.25, float(rain_intensity))
            if comp in ("SOFT", "MEDIUM", "HARD"):
                w_pen = 5.0 + 10.0 * ri
            elif comp == "INTERMEDIATE":
                w_pen = 6.0 + 3.5 * ri
            elif comp == "WET":
                w_pen = 8.5 + 2.5 * ri
        elif wetness == "WET":
            ri = max(0.55, float(rain_intensity))
            if comp in ("SOFT", "MEDIUM", "HARD"):
                w_pen = 16.0 + 14.0 * ri
            elif comp == "INTERMEDIATE":
                w_pen = 9.5 + 5.5 * ri
            elif comp == "WET":
                w_pen = 10.5 + 3.0 * ri

        return base_offset + warmup + deg + w_pen + mode_pace_delta

    def dirty_air_penalty(self, gap_ahead_s: float | None, wetness: str = "DRY") -> float:
        """2026 dirty-air / wake following penalty (fitted from 2026 clean green laps; no legacy DRS)."""
        if gap_ahead_s is None or gap_ahead_s <= 0.0:
            return 0.0
        cutoff = float(self.traffic.get("dirty_air_cutoff_s", 1.8))
        if gap_ahead_s >= cutoff:
            return 0.0
        max_pen = float(self.traffic.get("dirty_air_max_penalty_s", 0.32))
        decay = float(self.traffic.get("dirty_air_decay_s", 0.85))
        pen = max_pen * float(np.exp(-gap_ahead_s / max(decay, 0.1)))
        if wetness != "DRY":
            pen *= 1.35  # Spray / visibility penalty in wet conditions
        return pen

    def expected_green_lap_time(
        self,
        circuit: str,
        team: str,
        driver_code: str,
        compound: str,
        age_laps: int,
        laps_remaining: int,
        total_laps: int,
        gap_ahead_s: float | None,
        wetness: str,
        rain_intensity: float,
        track_temp_c: float,
        pace_mode: str = "BALANCED",
    ) -> float:
        tr = self.get_track(circuit)
        base_lap = float(tr["base_race_lap_s"])
        team_d = self.team_race_pace_delta(team, circuit)
        drv_d = self.driver_race_pace_delta(driver_code)

        fuel_coeff = float(self.race_pace.get("fuel_s_per_lap", 0.055))
        fuel_ref = total_laps * 0.5
        fuel_d = fuel_coeff * (laps_remaining - fuel_ref)

        temp_ref = float(tr.get("typical_track_temp_c", 33.0))
        temp_coeff = float(self.race_pace.get("track_temp_s_per_c", -0.015))
        temp_d = temp_coeff * np.clip(track_temp_c - temp_ref, -15.0, 15.0)

        tire_d = self.tire_compound_delta(
            compound=compound,
            age_laps=age_laps,
            circuit=circuit,
            driver_code=driver_code,
            wetness=wetness,
            rain_intensity=rain_intensity,
            pace_mode=pace_mode,
        )
        dirty_d = self.dirty_air_penalty(gap_ahead_s, wetness=wetness)

        # Wet driver skill adjustment (subtle, fitted/shrunk)
        wet_drv_d = 0.0
        if wetness != "DRY":
            wet_drv_d = float(self.race_pace.get("driver_wet_delta_s", {}).get(driver_code, 0.0))

        return base_lap + team_d + drv_d + fuel_d + temp_d + tire_d + dirty_d + wet_drv_d

    # ------------------------------------------------------------------
    # RACE DECISIONS & INTERACTIONS (starts, 2026 passing, incidents, pit policy)
    # ------------------------------------------------------------------
    def lap1_start_score(
        self,
        grid_pos: int,
        driver_code: str,
        team: str,
        compound: str,
        wetness: str,
        rng: np.random.Generator,
    ) -> float:
        """Sample Lap-1 end-of-lap ordering score (lower = further ahead) from fitted start model."""
        drv_gain = float(self.starts.get("driver_start_gain", {}).get(driver_code, 0.0))
        team_gain = float(self.starts.get("team_start_gain", {}).get(team, 0.0))
        # Soft tire gets slightly better traction off the line than Hard
        comp_gain = {"SOFT": 0.25, "MEDIUM": 0.0, "HARD": -0.25, "INTERMEDIATE": 0.0, "WET": 0.0}.get(compound, 0.0)
        # Odd grid slots (clean racing line side) slight advantage
        clean_side = 0.12 if (grid_pos % 2 == 1) else -0.12
        sigma = float(self.starts.get("start_pos_sigma", 1.35))
        if wetness != "DRY":
            sigma *= 1.25
        expected_pos = grid_pos - drv_gain - team_gain - comp_gain - clean_side
        return float(expected_pos + rng.normal(0.0, sigma))

    def overtake_probability(
        self,
        pace_advantage_s: float,
        gap_before_s: float,
        circuit: str,
        attacker_code: str,
        defender_code: str,
        tire_age_diff: float,
        wetness: str,
        attacker_pace_mode: str = "BALANCED",
    ) -> float:
        """2026 Active Aero + Manual Override Mode overtaking probability (fitted on 2026 only)."""
        ov = self.overtaking
        tr = self.get_track(circuit)
        intercept = float(ov["intercept"])
        b_pace = float(ov["coef_pace_adv"])
        b_gap = float(ov["coef_gap_before"])
        b_age = float(ov["coef_tire_age_diff"])
        b_wet = float(ov.get("coef_wet", -0.25))
        track_diff = float(tr.get("overtake_difficulty_logit", 0.0))

        att_skill = float(ov.get("driver_attack_logit", {}).get(attacker_code, 0.0))
        def_skill = float(ov.get("driver_defend_logit", {}).get(defender_code, 0.0))
        mode_bonus = {"CONSERVE": -0.35, "BALANCED": 0.0, "PUSH": 0.30}.get(attacker_pace_mode, 0.0)

        logit = (
            intercept
            + b_pace * np.clip(pace_advantage_s, -2.5, 4.0)
            + b_gap * np.clip(gap_before_s, 0.0, 2.0)
            + b_age * np.clip(tire_age_diff, -25.0, 25.0)
            + b_wet * (1.0 if wetness != "DRY" else 0.0)
            + track_diff
            + att_skill
            - def_skill
            + mode_bonus
        )
        return float(np.clip(_sigmoid(logit), 0.005, 0.92))

    def lap_mistake_probability(
        self,
        driver_code: str,
        wetness: str,
        tire_age: int,
        compound: str,
        pace_mode: str,
    ) -> float:
        base_p = float(self.incidents.get("mistake_base_prob", 0.009))
        drv_mult = float(self.incidents.get("driver_mistake_mult", {}).get(driver_code, 1.0))
        wet_mult = {"DRY": 1.0, "DAMP": 2.1, "WET": 2.8}.get(wetness, 1.0)
        mode_mult = {"CONSERVE": 0.70, "BALANCED": 1.0, "PUSH": 1.45}.get(pace_mode, 1.0)
        cliff = float(self.tires["compounds"].get(compound, self.tires["compounds"]["MEDIUM"])["cliff_age"])
        wear_mult = 1.0 + (0.08 * max(0.0, tire_age - cliff))
        mismatch_mult = 3.0 if (wetness == "WET" and compound in ("SOFT", "MEDIUM", "HARD")) else 1.0
        return float(np.clip(base_p * drv_mult * wet_mult * mode_mult * wear_mult * mismatch_mult, 0.0005, 0.35))

    def lap_retirement_probability(self, team: str, lap_number: int, wetness: str) -> float:
        base_p = float(self.incidents.get("retirement_base_prob", 0.0018))
        team_mult = float(self.incidents.get("team_retirement_mult", {}).get(team, 1.0))
        l1_mult = float(self.incidents.get("lap1_retirement_mult", 4.5)) if lap_number == 1 else 1.0
        wet_mult = 1.45 if wetness != "DRY" else 1.0
        return float(np.clip(base_p * team_mult * l1_mult * wet_mult, 0.0001, 0.12))

    def sc_vsc_probabilities(self, circuit: str, lap_number: int, wetness: str, retirements_this_lap: int) -> tuple[float, float]:
        """Return (p_sc, p_vsc) on a green lap."""
        tr = self.get_track(circuit)
        sc_mult = float(tr.get("sc_rate_multiplier", 1.0))
        base_sc = float(self.incidents.get("sc_base_prob_per_lap", 0.014)) * sc_mult
        base_vsc = float(self.incidents.get("vsc_base_prob_per_lap", 0.011)) * sc_mult

        wet_mult = 1.65 if wetness != "DRY" else 1.0
        l1_mult = 2.8 if lap_number == 1 else 1.0
        ret_boost_sc = 0.22 * min(retirements_this_lap, 2)
        ret_boost_vsc = 0.18 * min(retirements_this_lap, 2)

        p_sc = float(np.clip(base_sc * wet_mult * l1_mult + ret_boost_sc, 0.0, 0.65))
        p_vsc = float(np.clip(base_vsc * wet_mult * l1_mult + ret_boost_vsc, 0.0, 0.55))
        return p_sc, p_vsc

    # ------------------------------------------------------------------
    # QUALIFYING ONE-LAP & RUN-TIMING MODELS (fitted on actual Qualifying data)
    # ------------------------------------------------------------------
    def expected_quali_lap_time(
        self,
        circuit: str,
        team: str,
        driver_code: str,
        compound: str,
        is_fresh: bool,
        tyre_age: int,
        segment: str,
        elapsed_session_min: float,
        concurrent_cars: int,
        wetness: str,
        rain_intensity: float,
        track_temp_c: float,
    ) -> float:
        q = self.qualifying
        tr = self.get_track(circuit)
        base_q = float(tr["base_quali_lap_s"])

        team_d = float(q["team_quali_delta_s"].get(team, 0.6))
        tc_key = f"{team}||{circuit}"
        team_trk_d = float(q.get("team_track_quali_delta_s", {}).get(tc_key, 0.0))
        drv_d = float(q["driver_quali_delta_s"].get(driver_code, 0.0))

        comp_d = float(q["compound_delta_s"].get(compound.upper(), 0.0))
        used_pen = 0.0 if is_fresh else float(q.get("used_tyre_base_penalty_s", 0.14)) + float(q.get("used_tyre_per_lap_s", 0.035)) * max(1, tyre_age)

        # Track evolution: track gets faster over the 60-min qualifying hour (diminishing returns)
        evo_per_min = float(q.get("track_evolution_s_per_min", -0.014))
        seg_bonus = float(q.get("segment_evolution_s", {}).get(segment, 0.0))
        evo_d = evo_per_min * min(float(elapsed_session_min), 60.0) + seg_bonus

        # Traffic effect when many cars are on track simultaneously
        traf_thresh = int(q.get("traffic_car_threshold", 8))
        traf_slope = float(q.get("traffic_s_per_extra_car", 0.022))
        traffic_d = traf_slope * max(0, concurrent_cars - traf_thresh)

        # Temperature effect
        temp_ref = float(tr.get("typical_track_temp_c", 33.0))
        temp_d = float(q.get("track_temp_s_per_c", -0.012)) * np.clip(track_temp_c - temp_ref, -15.0, 15.0)

        # Weather effect
        w_pen = 0.0
        comp = compound.upper()
        if wetness == "DRY":
            if comp == "INTERMEDIATE":
                w_pen = 5.5
            elif comp == "WET":
                w_pen = 10.5
        elif wetness == "DAMP":
            ri = max(0.25, float(rain_intensity))
            if comp in ("SOFT", "MEDIUM", "HARD"):
                w_pen = 6.5 + 10.0 * ri
            elif comp == "INTERMEDIATE":
                w_pen = 6.5 + 3.5 * ri
            else:
                w_pen = 9.0 + 2.5 * ri
        elif wetness == "WET":
            ri = max(0.55, float(rain_intensity))
            if comp in ("SOFT", "MEDIUM", "HARD"):
                w_pen = 17.0 + 14.0 * ri
            elif comp == "INTERMEDIATE":
                w_pen = 10.0 + 5.0 * ri
            else:
                w_pen = 10.5 + 3.0 * ri

        wet_drv_d = float(q.get("driver_wet_quali_delta_s", {}).get(driver_code, 0.0)) if wetness != "DRY" else 0.0

        return base_q + team_d + team_trk_d + drv_d + comp_d + used_pen + evo_d + traffic_d + temp_d + w_pen + wet_drv_d

    def quali_invalidation_probability(self, circuit: str, driver_code: str, wetness: str, segment: str) -> float:
        q = self.qualifying
        base_p = float(q.get("invalidation_base_prob", 0.045))
        tr = self.get_track(circuit)
        tr_mult = float(tr.get("track_limits_multiplier", 1.0))
        drv_mult = float(q.get("driver_invalidation_mult", {}).get(driver_code, 1.0))
        wet_mult = 1.45 if wetness != "DRY" else 1.0
        seg_mult = {"Q1": 0.95, "Q2": 1.05, "Q3": 1.15}.get(segment, 1.0)
        return float(np.clip(base_p * tr_mult * drv_mult * wet_mult * seg_mult, 0.005, 0.35))
