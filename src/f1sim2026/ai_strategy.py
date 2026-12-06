"""Reactive AI team strategy policies for Race, Sprint Race, GP Qualifying, and Sprint Qualifying (v1.1)."""
from __future__ import annotations

from typing import Any
import numpy as np

from f1sim2026.models import SimulationParams, _sigmoid
from f1sim2026.rules import (
    DRY_COMPOUNDS,
    WET_COMPOUNDS,
    select_tire_set_from_inventory,
    sprint_mandatory_dry_compound,
)
from f1sim2026.schemas import Compound, DriverQualiAction, DriverRaceAction, TireSet


def _available_compounds(inventory: list[TireSet], allow_q3_reserved: bool = False) -> set[str]:
    return {
        ts.compound
        for ts in inventory
        if not ts.returned and not ts.in_use and (allow_q3_reserved or not ts.q3_reserved)
    }


def _choose_weather_compound(
    wetness: str,
    rain_intensity: float,
    available: set[str],
) -> Compound | None:
    if wetness == "WET" and rain_intensity >= 0.72:
        for c in ("WET", "INTERMEDIATE"):
            if c in available:
                return c  # type: ignore[return-value]
    if wetness in ("DAMP", "WET"):
        for c in ("INTERMEDIATE", "WET"):
            if c in available:
                return c  # type: ignore[return-value]
    return None


def _choose_dry_compound_rules(
    laps_remaining: int,
    available: set[str],
    dry_used: set[str],
    track_deg_mult: float,
    wet_race_occurred: bool,
    is_sprint: bool = False,
) -> Compound:
    """Rules-based dry compound selector respecting 2-compound legality and physical inventory."""
    avail_dry = [c for c in ("HARD", "MEDIUM", "SOFT") if c in available]
    if not avail_dry:
        return next(iter(available))  # type: ignore[return-value]

    need_new_dry = (not is_sprint) and (not wet_race_occurred) and (len(dry_used) < 2)
    candidates = [c for c in avail_dry if (not need_new_dry or c not in dry_used)]
    if not candidates:
        candidates = avail_dry

    eff_rem = laps_remaining * track_deg_mult
    if eff_rem >= 26:
        pref = ["HARD", "MEDIUM", "SOFT"]
    elif eff_rem >= 14:
        pref = ["MEDIUM", "HARD", "SOFT"]
    else:
        pref = ["SOFT", "MEDIUM", "HARD"]

    for c in pref:
        if c in candidates:
            return c  # type: ignore[return-value]
    return candidates[0]  # type: ignore[return-value]


def _choose_dry_compound_learned(
    params: SimulationParams,
    laps_remaining: int,
    total_laps: int,
    current_compound: str,
    available: set[str],
    dry_used: set[str],
    track_deg_mult: float,
    wet_race_occurred: bool,
    rng: np.random.Generator,
    deterministic: bool = False,
    is_sprint: bool = False,
) -> Compound:
    """Fitted multinomial softmax compound selector masked by inventory and 2-compound legality."""
    avail_dry = [c for c in ("SOFT", "MEDIUM", "HARD") if c in available]
    if not avail_dry:
        return next(iter(available))  # type: ignore[return-value]

    need_new_dry = (not is_sprint) and (not wet_race_occurred) and (len(dry_used) < 2)
    legal = [c for c in avail_dry if (not need_new_dry or c not in dry_used)]
    if not legal:
        legal = avail_dry
    if len(legal) == 1:
        return legal[0]  # type: ignore[return-value]

    cm = params.pit_policy.get("compound_model", {})
    rem_frac = float(laps_remaining) / max(float(total_laps), 1.0)
    logits = {}
    for comp in legal:
        w = cm.get(comp, {"intercept": 0.0, "coef_rem_frac": 0.0, "coef_deg_mult": 0.0, "coef_same_comp": -1.0})
        val = (
            float(w.get("intercept", 0.0))
            + float(w.get("coef_rem_frac", 0.0)) * rem_frac
            + float(w.get("coef_deg_mult", 0.0)) * track_deg_mult
            + float(w.get("coef_same_comp", -0.8)) * (1.0 if comp == current_compound else 0.0)
        )
        logits[comp] = val

    keys = list(logits.keys())
    arr = np.array([logits[k] for k in keys], dtype=float)
    arr -= arr.max()
    probs = np.exp(arr)
    probs /= probs.sum()
    if deterministic:
        return keys[int(np.argmax(probs))]  # type: ignore[return-value]
    return keys[int(rng.choice(len(keys), p=probs))]  # type: ignore[return-value]


def choose_red_flag_free_tire(
    params: SimulationParams,
    car_state: dict[str, Any],
    race_context: dict[str, Any],
) -> Compound | None:
    """Choose an optimal free tire change under a Race Red Flag (counts toward 2-compound dry rule)."""
    laps_remaining = int(race_context["total_laps"]) - int(race_context["lap"])
    wetness = str(race_context["wetness"])
    rain_intensity = float(race_context["rain_intensity"])
    circuit = str(race_context["circuit"])
    is_sprint = bool(race_context.get("is_sprint", False))
    tr = params.get_track(circuit)
    track_deg_mult = float(tr.get("tire_deg_multiplier", 1.0))

    inventory: list[TireSet] = car_state["inventory"]
    available = _available_compounds(inventory, allow_q3_reserved=False)
    if not available:
        return None
    dry_used = set(car_state["dry_compounds_used"])
    wet_race_occurred = bool(race_context["wet_race_occurred"]) or bool(car_state["used_wet_tire"])

    if wetness in ("DAMP", "WET"):
        return _choose_weather_compound(wetness, rain_intensity, available)

    # Under dry Red Flag: take a free fresh set (especially if we still need a second dry compound or tires have >=3 laps)
    need_second = (not is_sprint) and (not wet_race_occurred) and (len(dry_used) < 2)
    if need_second or int(car_state["tire_age_laps"]) >= 3:
        return _choose_dry_compound_rules(laps_remaining, available, dry_used, track_deg_mult, wet_race_occurred, is_sprint=is_sprint)
    return None


def decide_race_ai_action(
    policy_name: str,
    params: SimulationParams,
    car_state: dict[str, Any],
    race_context: dict[str, Any],
    rng: np.random.Generator,
) -> DriverRaceAction:
    """Compute a reactive AI race decision for one car at the start of lap `lap`."""
    lap = int(race_context["lap"])
    total_laps = int(race_context["total_laps"])
    laps_remaining = total_laps - lap
    track_status = str(race_context["track_status"])
    wetness = str(race_context["wetness"])
    rain_intensity = float(race_context["rain_intensity"])
    next_wetness = str(race_context.get("next_wetness", wetness))
    circuit = str(race_context["circuit"])
    is_sprint = bool(race_context.get("is_sprint", False))
    tr = params.get_track(circuit)
    track_deg_mult = float(tr.get("tire_deg_multiplier", 1.0))

    comp = str(car_state["compound"])
    age = int(car_state["tire_age_laps"])
    inventory: list[TireSet] = car_state["inventory"]
    dry_used: set[str] = set(car_state["dry_compounds_used"])
    wet_race_occurred: bool = bool(race_context["wet_race_occurred"]) or bool(car_state["used_wet_tire"])
    available = _available_compounds(inventory, allow_q3_reserved=False)

    need_second_dry = (not is_sprint) and (not wet_race_occurred) and (len(dry_used) < 2)
    if not available:
        return DriverRaceAction(pit_this_lap=False, pace_mode="BALANCED")

    # 1. Immediate weather-tire mismatch check
    on_dry = comp in DRY_COMPOUNDS
    on_wet = comp in WET_COMPOUNDS
    weather_switch_needed = False
    target_weather_comp: Compound | None = None

    if wetness in ("DAMP", "WET") and on_dry and laps_remaining >= 2:
        target_weather_comp = _choose_weather_compound(wetness, rain_intensity, available)
        if target_weather_comp is not None:
            weather_switch_needed = True
    elif wetness == "DRY" and next_wetness == "DRY" and on_wet and laps_remaining >= 3:
        weather_switch_needed = True
    elif wetness == "WET" and rain_intensity >= 0.78 and comp == "INTERMEDIATE" and "WET" in available and laps_remaining >= 4:
        target_weather_comp = "WET"
        weather_switch_needed = True
    elif wetness == "DAMP" and rain_intensity <= 0.40 and comp == "WET" and "INTERMEDIATE" in available and laps_remaining >= 4:
        target_weather_comp = "INTERMEDIATE"
        weather_switch_needed = True

    if weather_switch_needed:
        if target_weather_comp is None:
            target_weather_comp = _choose_dry_compound_rules(laps_remaining, available, dry_used, track_deg_mult, wet_race_occurred, is_sprint=is_sprint)
        return DriverRaceAction(pit_this_lap=True, next_compound=target_weather_comp, pace_mode="BALANCED")

    # In a dry 100 km Sprint Race, no mandatory pit stop — stay out unless extreme tire cliff
    cliff_age = params.effective_cliff_age(comp, circuit)
    if is_sprint:
        pace_mode = "CONSERVE" if track_status in ("SC", "VSC") else ("PUSH" if laps_remaining <= 5 else "BALANCED")
        if age >= int(cliff_age * 1.15) and laps_remaining >= 5 and wetness == "DRY":
            nxt = _choose_dry_compound_rules(laps_remaining, available, dry_used, track_deg_mult, wet_race_occurred, is_sprint=True)
            return DriverRaceAction(pit_this_lap=True, next_compound=nxt, pace_mode=pace_mode)
        return DriverRaceAction(pit_this_lap=False, pace_mode=pace_mode)

    # Never pit on final lap unless forced for dry-compound legality
    if laps_remaining <= 1:
        if need_second_dry and laps_remaining == 1 and wetness == "DRY":
            nxt = _choose_dry_compound_rules(1, available, dry_used, track_deg_mult, wet_race_occurred)
            return DriverRaceAction(pit_this_lap=True, next_compound=nxt, pace_mode="PUSH")
        return DriverRaceAction(pit_this_lap=False, pace_mode="PUSH")

    # Double-stack avoidance on GREEN laps when teammate ahead is pitting within <4.0s
    teammate_pitting = bool(car_state.get("teammate_pitting_this_lap", False))
    teammate_gap = float(car_state.get("teammate_gap_s", 10.0))
    if teammate_pitting and track_status == "GREEN" and teammate_gap < 4.5 and age < int(cliff_age):
        return DriverRaceAction(pit_this_lap=False, pace_mode="BALANCED")

    # Mandatory 2-compound safety net
    if need_second_dry and wetness == "DRY" and laps_remaining <= 3:
        nxt = _choose_dry_compound_rules(laps_remaining, available, dry_used, track_deg_mult, wet_race_occurred)
        return DriverRaceAction(pit_this_lap=True, next_compound=nxt, pace_mode="PUSH")

    rival_ahead_pitted = bool(car_state.get("rival_ahead_pitted_prev_lap", False))
    rival_behind_pitted = bool(car_state.get("rival_behind_pitted_prev_lap", False))
    gap_ahead = float(car_state.get("gap_ahead_s") or 10.0)
    gap_behind = float(car_state.get("gap_behind_s") or 10.0)
    stint_num = int(car_state.get("stint_number", 1))
    sc_active = track_status == "SC"
    vsc_active = track_status == "VSC"

    pace_mode = "BALANCED"
    if track_status in ("SC", "VSC"):
        pace_mode = "CONSERVE"
    elif gap_ahead < 1.3 and age < cliff_age * 0.85:
        pace_mode = "PUSH"
    elif rival_behind_pitted and gap_behind < 3.5 and age > 8:
        pace_mode = "PUSH"
    elif age > cliff_age * 0.80 and laps_remaining > 6:
        pace_mode = "CONSERVE"

    if policy_name == "rules_baseline":
        should_pit = False
        min_pit_lap = 10 if comp == "SOFT" else 14
        if lap >= min_pit_lap and laps_remaining >= 4:
            if (sc_active or vsc_active) and age >= max(10, int(0.38 * cliff_age)):
                if need_second_dry or (laps_remaining > 12 and age >= int(0.52 * cliff_age)):
                    should_pit = True
            elif rival_behind_pitted and gap_behind <= 3.8 and age >= max(12, int(0.52 * cliff_age)) and laps_remaining >= 10:
                should_pit = True
            elif gap_ahead <= 1.6 and age >= max(14, int(0.60 * cliff_age)) and laps_remaining >= 12 and not rival_ahead_pitted:
                should_pit = True
            elif age >= int(0.84 * cliff_age) and (need_second_dry or laps_remaining >= 10):
                should_pit = True
            elif need_second_dry and lap >= int(0.45 * total_laps) and age >= int(0.62 * cliff_age):
                should_pit = True

        if should_pit:
            if wetness != "DRY":
                nxt = _choose_weather_compound(wetness, rain_intensity, available) or _choose_dry_compound_rules(
                    laps_remaining, available, dry_used, track_deg_mult, wet_race_occurred
                )
            else:
                nxt = _choose_dry_compound_rules(laps_remaining, available, dry_used, track_deg_mult, wet_race_occurred)
            return DriverRaceAction(pit_this_lap=True, next_compound=nxt, pace_mode=pace_mode)
        return DriverRaceAction(pit_this_lap=False, pace_mode=pace_mode)

    # --- LEARNED POLICY ---
    pm = params.pit_policy["pit_timing_model"]
    if lap < 4:
        return DriverRaceAction(pit_this_lap=False, pace_mode=pace_mode)

    age_ratio = float(age) / max(cliff_age, 8.0)
    rem_frac = float(laps_remaining) / max(float(total_laps), 1.0)
    can_finish_on_current = 1.0 if ((not need_second_dry) and ((age + laps_remaining) <= cliff_age * 1.05)) else 0.0
    undercut_threat = 1.0 if (rival_behind_pitted and gap_behind <= 4.0 and age >= 7) else 0.0
    ahead_pitted_close = 1.0 if (rival_ahead_pitted and gap_ahead <= 4.0 and age >= 7) else 0.0
    stuck_in_traffic = 1.0 if (gap_ahead <= 1.5 and age >= 9) else 0.0

    logit = (
        float(pm["intercept"])
        + float(pm["coef_age_ratio"]) * age_ratio
        + float(pm["coef_age_ratio_sq"]) * (age_ratio ** 2)
        + float(pm["coef_rem_frac"]) * rem_frac
        + float(pm["coef_sc"]) * (1.0 if sc_active else 0.0)
        + float(pm["coef_vsc"]) * (1.0 if vsc_active else 0.0)
        + float(pm["coef_need_second_dry"]) * (1.0 if need_second_dry else 0.0)
        + float(pm.get("coef_can_finish_on_current", -1.5)) * can_finish_on_current
        + float(pm["coef_undercut_threat"]) * undercut_threat
        + float(pm["coef_ahead_pitted"]) * ahead_pitted_close
        + float(pm["coef_traffic"]) * stuck_in_traffic
        + float(pm["coef_is_soft"]) * (1.0 if comp == "SOFT" else 0.0)
        + float(pm["coef_is_hard"]) * (1.0 if comp == "HARD" else 0.0)
        + float(pm["coef_stint_ge2"]) * (1.0 if stint_num >= 2 else 0.0)
        + float(pm.get("coef_stint_ge3", -1.2)) * (1.0 if stint_num >= 3 else 0.0)
    )
    min_green_age = 9 if comp == "SOFT" else 13
    if age < min_green_age and not sc_active and not vsc_active:
        p_pit = 0.0
    elif age <= 6 and (sc_active or vsc_active):
        p_pit = 0.0
    elif laps_remaining <= 5 and not need_second_dry and not sc_active and age < cliff_age:
        p_pit = 0.0
    elif can_finish_on_current > 0.5 and not sc_active and not vsc_active and age < cliff_age * 0.85:
        p_pit = min(_sigmoid(logit), 0.012)
    else:
        p_pit = _sigmoid(logit)

    if age >= int(cliff_age * 1.18) and laps_remaining >= 6:
        p_pit = max(p_pit, 0.85)

    if rng.random() < p_pit:
        if wetness != "DRY":
            nxt = _choose_weather_compound(wetness, rain_intensity, available) or _choose_dry_compound_learned(
                params, laps_remaining, total_laps, comp, available, dry_used, track_deg_mult, wet_race_occurred, rng
            )
        else:
            nxt = _choose_dry_compound_learned(
                params, laps_remaining, total_laps, comp, available, dry_used, track_deg_mult, wet_race_occurred, rng
            )
        return DriverRaceAction(pit_this_lap=True, next_compound=nxt, pace_mode=pace_mode)

    return DriverRaceAction(pit_this_lap=False, pace_mode=pace_mode)


def decide_quali_ai_action(
    params: SimulationParams,
    driver_state: dict[str, Any],
    seg_context: dict[str, Any],
    rng: np.random.Generator,
) -> DriverQualiAction:
    """Decide whether an AI car leaves the garage on the current 1-minute qualifying tick.

    Supports both Grand Prix Qualifying (Q1/Q2/Q3), Sprint Qualifying (SQ1/SQ2/SQ3 with mandatory
    M/M/S compounds), and continuous multi-lap wet stints when the track is damp or wet.
    """
    seg = str(seg_context["segment"])
    is_sprint_q = seg.startswith("SQ")
    seg_norm = seg.replace("SQ", "Q")
    min_elapsed = int(seg_context["minute_in_segment"])
    seg_dur = int(seg_context["segment_duration_min"])
    min_left = seg_dur - min_elapsed
    wetness = str(seg_context["wetness"])
    rain_intensity = float(seg_context["rain_intensity"])
    rain_coming_soon = bool(seg_context.get("rain_coming_soon", False))

    if driver_state["on_track"] or driver_state["eliminated"]:
        return DriverQualiAction(send_out=False)
    if min_left < 2:
        return DriverQualiAction(send_out=False)

    runs_done = int(driver_state["runs_in_segment"])
    has_valid_time = driver_state["best_time_s"] is not None
    cur_pos = int(driver_state.get("current_rank", 22))
    cut_margin_s = driver_state.get("margin_to_cutoff_s")
    inventory: list[TireSet] = driver_state["inventory"]
    allow_q3 = seg_norm == "Q3"
    available = _available_compounds(inventory, allow_q3_reserved=allow_q3)
    if not available:
        return DriverQualiAction(send_out=False)

    # Continuous multi-lap wet qualifying behavior: teams go out early and stay out for 4-6 min continuous stints
    if wetness in ("DAMP", "WET"):
        # In wet sessions (like Interlagos), teams usually do 1 long continuous stint (or 2 if aborted by red flag)
        max_wet_runs = 2 if seg_norm in ("Q1", "Q2") else 2
        if runs_done >= max_wet_runs:
            return DriverQualiAction(send_out=False)
        if runs_done == 0:
            send_prob = 0.72 if min_elapsed >= 0 else 0.0
        else:
            # Second wet stint only if still in danger / no time / red-flag restart with >=3 min left
            if (not has_valid_time or seg_norm == "Q3" or (cut_margin_s is not None and cut_margin_s > -0.40)) and min_left >= 3:
                send_prob = 0.55 if min_left <= 6 else 0.20
            else:
                send_prob = 0.0
        if rng.random() >= send_prob:
            return DriverQualiAction(send_out=False)
        w_comp = _choose_weather_compound(wetness, rain_intensity, available)
        ts = select_tire_set_from_inventory(inventory, w_comp or "INTERMEDIATE", allow_q3_reserved=allow_q3, prefer_fresh=True)
        return DriverQualiAction(send_out=ts is not None, tire_set_id=ts.set_id if ts else None, run_plan="continuous_wet")

    # Sprint Qualifying dry clocks (12m / 10m / 8m) -> compact 1-2 runs with mandatory M / M / S
    q_ai = params.qualifying.get("ai_run_policy", {})
    if is_sprint_q:
        mand = sprint_mandatory_dry_compound(seg, wetness) or "SOFT"
        max_runs = 2 if seg == "SQ1" else 1
        if runs_done >= max_runs:
            return DriverQualiAction(send_out=False)
        if runs_done == 0:
            if seg == "SQ3":
                # Single shootout run in 8-min SQ3 (minutes 2..5)
                send_prob = 0.50 if min_elapsed >= 2 else 0.15
                if min_left <= 3:
                    send_prob = 0.95
            else:
                send_prob = 0.40 if min_elapsed >= 1 else 0.15
                if min_left <= 4:
                    send_prob = 0.95
        else:
            if (not has_valid_time or (cut_margin_s is not None and cut_margin_s > -0.25)) and (2 <= min_left <= 4):
                send_prob = 0.80
            else:
                send_prob = 0.0
        if rng.random() >= send_prob:
            return DriverQualiAction(send_out=False)
        # Mandatory fresh Medium in SQ1/SQ2, Soft in SQ3 (fall back to scrubbed mandatory compound if needed)
        ts = select_tire_set_from_inventory(inventory, mand, allow_q3_reserved=True, prefer_fresh=True, require_fresh=(runs_done == 0 and seg in ("SQ1", "SQ2")))
        if ts is None:
            ts = select_tire_set_from_inventory(inventory, mand, allow_q3_reserved=True, prefer_fresh=True)
        return DriverQualiAction(send_out=ts is not None, tire_set_id=ts.set_id if ts else None, run_plan="single_push")

    # Standard dry Grand Prix Qualifying (Q1/Q2/Q3)
    max_runs = 3 if seg == "Q1" else 2
    if rain_coming_soon:
        max_runs = 3
    if runs_done >= max_runs:
        return DriverQualiAction(send_out=False)

    send_prob = 0.0
    if runs_done == 0:
        if rain_coming_soon:
            send_prob = 0.85
        elif seg == "Q1":
            if min_elapsed >= 1:
                send_prob = 0.25 if min_elapsed < 4 else (0.55 if min_elapsed < 8 else 0.95)
        elif seg == "Q2":
            if min_elapsed >= 1:
                send_prob = 0.35 if min_elapsed < 4 else (0.70 if min_elapsed < 7 else 0.95)
        else:
            if min_elapsed >= 1:
                send_prob = 0.45 if min_elapsed < 4 else (0.85 if min_elapsed < 6 else 0.98)
    elif runs_done == 1:
        safe_threshold = float(q_ai.get("safe_margin_s", {}).get(seg, -0.35))
        if seg in ("Q1", "Q2") and has_valid_time and cut_margin_s is not None and cut_margin_s < safe_threshold and not rain_coming_soon:
            send_prob = 0.06 if (3 <= min_left <= 4) else 0.0
        elif not has_valid_time:
            send_prob = 0.78 if min_left <= 9 else 0.35
        elif seg == "Q3":
            if 2 <= min_left <= 4:
                send_prob = 0.52
            elif 5 <= min_left <= 6:
                send_prob = 0.20
        else:
            if 2 <= min_left <= 4:
                send_prob = 0.65
            elif 5 <= min_left <= 6:
                send_prob = 0.25
            elif rain_coming_soon and min_left >= 4:
                send_prob = 0.70
    else:
        if (not has_valid_time or (cut_margin_s is not None and cut_margin_s > -0.15)) and (2 <= min_left <= 4):
            send_prob = 0.85 if seg == "Q1" else 0.45

    if rng.random() >= send_prob:
        return DriverQualiAction(send_out=False)

    fresh_softs = [ts for ts in inventory if ts.compound == "SOFT" and ts.fresh and not ts.returned and not ts.in_use and (allow_q3 or not ts.q3_reserved)]
    used_softs = [ts for ts in inventory if ts.compound == "SOFT" and not ts.fresh and not ts.returned and not ts.in_use and (allow_q3 or not ts.q3_reserved)]

    chosen: TireSet | None = None
    if seg == "Q3":
        if runs_done == 0 and len(fresh_softs) == 1 and used_softs:
            chosen = used_softs[0]
        elif runs_done >= 1:
            q3_sets = [ts for ts in fresh_softs if ts.q3_reserved]
            chosen = q3_sets[0] if q3_sets else (fresh_softs[0] if fresh_softs else (used_softs[0] if used_softs else None))
        else:
            non_q3_fresh = [ts for ts in fresh_softs if not ts.q3_reserved]
            chosen = non_q3_fresh[0] if non_q3_fresh else (fresh_softs[0] if fresh_softs else None)
    else:
        if seg == "Q1" and runs_done == 0 and cur_pos <= 6 and "MEDIUM" in available and rng.random() < 0.08:
            chosen = select_tire_set_from_inventory(inventory, "MEDIUM", allow_q3_reserved=False, prefer_fresh=True)
        elif runs_done == 0 and used_softs and len(fresh_softs) <= 2:
            chosen = used_softs[0]
        else:
            chosen = select_tire_set_from_inventory(inventory, "SOFT", allow_q3_reserved=False, prefer_fresh=True)

    if chosen is None:
        for c in ("SOFT", "MEDIUM", "HARD"):
            chosen = select_tire_set_from_inventory(inventory, c, allow_q3_reserved=allow_q3, prefer_fresh=True)
            if chosen is not None:
                break

    return DriverQualiAction(
        send_out=chosen is not None,
        tire_set_id=chosen.set_id if chosen else None,
        run_plan="single_push",
    )
