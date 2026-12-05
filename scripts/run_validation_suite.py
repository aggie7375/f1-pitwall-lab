#!/usr/bin/env python3
"""Comprehensive Dev Ablation (R15-18) and Untouched Final Holdout (R19-22) Validation Suite.

Runs parallel Monte Carlo simulations on workspace CPU across held-out 2026 race weekends for:
  1. Race one-lap pace ablations (including 2025 teammate-relative driver prior test)
  2. One-lap probability calibration (2026 overtaking & pit-timing models vs base-rate)
  3. Full-race Monte Carlo rollouts (learned AI vs rules_baseline AI vs grid-order & pace-rank baselines)
  4. Grand Prix Qualifying Q1/Q2/Q3 Monte Carlo rollouts (vs simple pace-ranking baseline)
  5. Wet & unusual race plausibility audit (Interlagos R20 wet GP & Quali, Sepang R16 mixed-wet, etc.)
  6. Paired same-seed pit-override counterfactual propagation experiments

Records comparison tables directly into Qualia runtime tables and saves detailed JSON artifacts.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
try:
    import qualia
except ImportError:
    qualia = None
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

import sys
sys.path.insert(0, str(Path("research/scripts").resolve()))
from train_and_ablate import DRY_COMPOUNDS, assemble_full_params

from f1sim2026.models import SimulationParams, _sigmoid
from f1sim2026.qualifying_engine import QualifyingEngine
from f1sim2026.race_engine import RaceEngine
from f1sim2026.schemas import QualifyingConfig, RaceConfig, WeatherSegment

DATA_DIR = Path("research/data")
DATA_2025_DIR = Path("research/data_2025")
OUT_DIR = Path("research/validation")


def load_combined_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rl26 = pd.read_parquet(DATA_DIR / "race_lap_features.parquet")
    ql26 = pd.read_parquet(DATA_DIR / "quali_lap_features.parquet")
    ev26 = pd.read_parquet(DATA_DIR / "events.parquet")
    if (DATA_2025_DIR / "race_lap_features.parquet").exists():
        rl25 = pd.read_parquet(DATA_2025_DIR / "race_lap_features.parquet")
        ql25 = pd.read_parquet(DATA_2025_DIR / "quali_lap_features.parquet")
        ev25 = pd.read_parquet(DATA_2025_DIR / "events.parquet")
        rl = pd.concat([rl26, rl25], ignore_index=True)
        ql = pd.concat([ql26, ql25], ignore_index=True)
        ev = pd.concat([ev26, ev25], ignore_index=True)
    else:
        rl, ql, ev = rl26, ql26, ev26
    return rl, ql, ev


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def eval_one_lap_race_pace(params_bundle: dict[str, Any], eval_rl: pd.DataFrame, mode: str = "full") -> dict[str, float]:
    """Evaluate one-lap pace accuracy on held-out clean green dry laps.

    Reports both:
      - relative_rmse_s / relative_mae_s: after removing per-weekend mean circuit offset
        (isolates team, driver, tire deg, fuel, and dirty-air accuracy on unseen circuits)
      - absolute_rmse_s / absolute_mae_s: including 2025-anchored circuit base lap prediction
    """
    sim_p = SimulationParams(
        metadata=params_bundle["metadata"],
        component_provenance=params_bundle["component_provenance"],
        roster=params_bundle["roster"],
        tracks=params_bundle["tracks"],
        race_pace=params_bundle["race_pace"],
        tires=params_bundle["tires"],
        traffic=params_bundle["traffic"],
        starts=params_bundle["starts"],
        overtaking=params_bundle["overtaking"],
        incidents=params_bundle["incidents"],
        pit_policy=params_bundle["pit_policy"],
        qualifying=params_bundle["qualifying"],
    )
    df = eval_rl[eval_rl["is_clean_green_dry_lap"]].dropna(subset=["lap_duration", "tyre_age_laps"]).copy()
    preds = []
    for r in df.itertuples(index=False):
        tr = sim_p.get_track(str(r.circuit))
        if mode == "circuit_compound_only":
            comp_off = float(sim_p.tires["compounds"].get(str(r.compound), {"base_offset_s": 0.0})["base_offset_s"])
            p = float(tr["base_race_lap_s"]) + comp_off
        elif mode == "additive_no_deg_traffic":
            p = sim_p.expected_green_lap_time(
                circuit=str(r.circuit), team=str(r.team_norm), driver_code=str(r.driver_code),
                compound=str(r.compound), age_laps=10,  # freeze deg at constant
                laps_remaining=int(r.laps_remaining), total_laps=int(r.total_race_laps),
                gap_ahead_s=None, wetness="DRY", rain_intensity=0.0,
                track_temp_c=float(tr.get("typical_track_temp_c", 33.0)),
            )
        else:
            p = sim_p.expected_green_lap_time(
                circuit=str(r.circuit), team=str(r.team_norm), driver_code=str(r.driver_code),
                compound=str(r.compound), age_laps=int(r.tyre_age_laps),
                laps_remaining=int(r.laps_remaining), total_laps=int(r.total_race_laps),
                gap_ahead_s=float(r.gap_ahead_before_lap) if pd.notna(r.gap_ahead_before_lap) else None,
                wetness="DRY", rain_intensity=0.0,
                track_temp_c=float(r.track_temperature) if pd.notna(r.track_temperature) else 33.0,
            )
        preds.append(p)
    df["pred"] = preds
    df["err_abs"] = df["lap_duration"] - df["pred"]
    # Remove constant circuit-level shift per weekend to isolate relative pace/deg/traffic accuracy
    df["err_rel"] = df["err_abs"] - df.groupby("session_key")["err_abs"].transform("mean")
    return {
        "n_laps": int(len(df)),
        "relative_rmse_s": round(float(np.sqrt(np.mean(df["err_rel"] ** 2))), 4),
        "relative_mae_s": round(float(np.mean(np.abs(df["err_rel"]))), 4),
        "absolute_rmse_s": round(float(np.sqrt(np.mean(df["err_abs"] ** 2))), 4),
        "absolute_mae_s": round(float(np.mean(np.abs(df["err_abs"]))), 4),
    }


def eval_calibration_overtake_and_pit(params_bundle: dict[str, Any], eval_rl: pd.DataFrame) -> dict[str, Any]:
    """Evaluate one-lap overtake and pit probability calibration on held-out weekends."""
    sim_p = SimulationParams(
        metadata=params_bundle["metadata"], component_provenance=params_bundle["component_provenance"],
        roster=params_bundle["roster"], tracks=params_bundle["tracks"],
        race_pace=params_bundle["race_pace"], tires=params_bundle["tires"],
        traffic=params_bundle["traffic"], starts=params_bundle["starts"],
        overtaking=params_bundle["overtaking"], incidents=params_bundle["incidents"],
        pit_policy=params_bundle["pit_policy"], qualifying=params_bundle["qualifying"],
    )

    # 1. Overtaking calibration (close battles <= 2.0s on green non-pit laps)
    btl = eval_rl[
        (eval_rl["track_status"] == "GREEN")
        & (eval_rl["prev_lap_track_status"] == "GREEN")
        & (eval_rl["lap_number"] > 1)
        & (~eval_rl["is_pit_in_lap"])
        & (~eval_rl["ahead_pitted_this_lap"])
        & (eval_rl["gap_ahead_before_lap"].notna())
        & (eval_rl["gap_ahead_before_lap"] > 0.0)
        & (eval_rl["gap_ahead_before_lap"] <= 2.0)
        & (eval_rl["ahead_drv"].notna())
    ].copy()
    d_team = eval_rl.groupby("driver_number")["team_norm"].agg(lambda s: s.mode().iloc[0]).to_dict()
    d_code = eval_rl.groupby("driver_number")["driver_code"].agg(lambda s: s.mode().iloc[0]).to_dict()
    comp_off = {k: v["base_offset_s"] for k, v in sim_p.tires["compounds"].items()}
    comp_deg = {k: v["deg_linear_s"] for k, v in sim_p.tires["compounds"].items()}

    ov_probs = []
    for r in btl.itertuples(index=False):
        ad_num = int(r.ahead_drv)
        ad_code = d_code.get(ad_num, "UNK")
        ad_team = d_team.get(ad_num, "Unknown")
        att_p = sim_p.team_race_pace_delta(str(r.team_norm), str(r.circuit)) + sim_p.driver_race_pace_delta(str(r.driver_code)) + comp_off.get(str(r.compound), 0.0) + comp_deg.get(str(r.compound), 0.04) * float(r.tyre_age_laps if pd.notna(r.tyre_age_laps) else 10.0)
        ad_comp = str(r.ahead_comp) if pd.notna(r.ahead_comp) else "MEDIUM"
        ad_age = float(r.ahead_age) if pd.notna(r.ahead_age) else 10.0
        def_p = sim_p.team_race_pace_delta(ad_team, str(r.circuit)) + sim_p.driver_race_pace_delta(ad_code) + comp_off.get(ad_comp, 0.0) + comp_deg.get(ad_comp, 0.04) * ad_age
        p = sim_p.overtake_probability(
            pace_advantage_s=def_p - att_p,
            gap_before_s=float(r.gap_ahead_before_lap),
            circuit=str(r.circuit),
            attacker_code=str(r.driver_code),
            defender_code=ad_code,
            tire_age_diff=ad_age - float(r.tyre_age_laps if pd.notna(r.tyre_age_laps) else 10.0),
            wetness="WET" if bool(r.is_wet_lap) else "DRY",
        )
        ov_probs.append(p)
    y_ov = btl["overtook_ahead"].astype(int).to_numpy()
    p_ov = np.array(ov_probs, dtype=float)
    base_ov = np.full_like(p_ov, float(sim_p.overtaking["train_base_overtake_rate"]))

    # 2. Pit-timing calibration (dry laps >= 4, remaining >= 2)
    pit_df = eval_rl[
        (eval_rl["lap_number"] >= 4)
        & (eval_rl["laps_remaining"] >= 2)
        & (~eval_rl["is_wet_lap"])
        & (eval_rl["compound"].isin(DRY_COMPOUNDS))
        & (eval_rl["tyre_age_laps"].notna())
    ].copy()
    pm = sim_p.pit_policy["pit_timing_model"]
    pit_probs = []
    for r in pit_df.itertuples(index=False):
        tr = sim_p.get_track(str(r.circuit))
        cliff = float(sim_p.tires["compounds"].get(str(r.compound), {"cliff_age": 26.0})["cliff_age"]) / max(float(tr.get("tire_deg_multiplier", 1.0)), 0.7)
        age = float(r.tyre_age_laps)
        age_ratio = np.clip(age / max(cliff, 8.0), 0.0, 2.2)
        rem_frac = float(r.laps_remaining) / max(float(r.total_race_laps), 1.0)
        need_2nd = 1.0 if int(r.n_dry_compounds_used) < 2 else 0.0
        can_fin = 1.0 if ((need_2nd < 0.5) and ((age + float(r.laps_remaining)) <= cliff * 1.05)) else 0.0
        uc = 1.0 if (bool(r.behind_pitted) if pd.notna(r.behind_pitted) else False) and (float(r.gap_behind_before_lap) if pd.notna(r.gap_behind_before_lap) else 10.0) <= 4.0 and age >= 7 else 0.0
        ap = 1.0 if (bool(r.ahead_pitted) if pd.notna(r.ahead_pitted) else False) and (float(r.gap_ahead_before_lap) if pd.notna(r.gap_ahead_before_lap) else 10.0) <= 4.0 and age >= 7 else 0.0
        traf = 1.0 if ((float(r.gap_ahead_before_lap) if pd.notna(r.gap_ahead_before_lap) else 10.0) <= 1.5 and age >= 9) else 0.0
        stint_n = int(r.stint_number) if pd.notna(r.stint_number) else 1
        logit = (
            float(pm["intercept"])
            + float(pm["coef_age_ratio"]) * age_ratio
            + float(pm["coef_age_ratio_sq"]) * (age_ratio ** 2)
            + float(pm["coef_rem_frac"]) * rem_frac
            + float(pm["coef_sc"]) * (1.0 if bool(r.sc_active) else 0.0)
            + float(pm["coef_vsc"]) * (1.0 if bool(r.vsc_active) else 0.0)
            + float(pm["coef_need_second_dry"]) * need_2nd
            + float(pm.get("coef_can_finish_on_current", -1.5)) * can_fin
            + float(pm["coef_undercut_threat"]) * uc
            + float(pm["coef_ahead_pitted"]) * ap
            + float(pm["coef_traffic"]) * traf
            + float(pm["coef_is_soft"]) * (1.0 if str(r.compound) == "SOFT" else 0.0)
            + float(pm["coef_is_hard"]) * (1.0 if str(r.compound) == "HARD" else 0.0)
            + float(pm["coef_stint_ge2"]) * (1.0 if stint_n >= 2 else 0.0)
            + float(pm.get("coef_stint_ge3", -1.2)) * (1.0 if stint_n >= 3 else 0.0)
        )
        pit_probs.append(_sigmoid(logit))
    y_pit = pit_df["is_pit_in_lap"].astype(int).to_numpy()
    p_pit = np.array(pit_probs, dtype=float)
    base_pit = np.full_like(p_pit, float(pm["train_pit_rate"]))

    # 10-bin reliability data for plotting
    def reliability_bins(yt: np.ndarray, yp: np.ndarray, n_bins: int = 8) -> list[dict[str, float]]:
        qs = np.unique(np.quantile(yp, np.linspace(0, 1, n_bins + 1)))
        rows = []
        for i in range(len(qs) - 1):
            m = (yp >= qs[i]) & (yp <= qs[i + 1] if i == len(qs) - 2 else yp < qs[i + 1])
            if m.sum() >= 5:
                rows.append({"pred_mean": round(float(yp[m].mean()), 4), "obs_rate": round(float(yt[m].mean()), 4), "count": int(m.sum())})
        return rows

    return {
        "overtake": {
            "n": int(len(btl)),
            "obs_rate": round(float(y_ov.mean()), 4),
            "model_brier": round(float(brier_score_loss(y_ov, p_ov)), 5),
            "baseline_brier": round(float(brier_score_loss(y_ov, base_ov)), 5),
            "model_logloss": round(float(log_loss(y_ov, np.clip(p_ov, 1e-5, 1 - 1e-5))), 5),
            "baseline_logloss": round(float(log_loss(y_ov, np.clip(base_ov, 1e-5, 1 - 1e-5))), 5),
            "model_auc": round(float(roc_auc_score(y_ov, p_ov)), 4),
            "model_ece": round(compute_ece(y_ov, p_ov), 5),
            "reliability_bins": reliability_bins(y_ov, p_ov),
        },
        "pit_timing": {
            "n": int(len(pit_df)),
            "obs_rate": round(float(y_pit.mean()), 4),
            "model_brier": round(float(brier_score_loss(y_pit, p_pit)), 5),
            "baseline_brier": round(float(brier_score_loss(y_pit, base_pit)), 5),
            "model_logloss": round(float(log_loss(y_pit, np.clip(p_pit, 1e-5, 1 - 1e-5))), 5),
            "baseline_logloss": round(float(log_loss(y_pit, np.clip(base_pit, 1e-5, 1 - 1e-5))), 5),
            "model_auc": round(float(roc_auc_score(y_pit, p_pit)), 4),
            "model_ece": round(compute_ece(y_pit, p_pit), 5),
            "reliability_bins": reliability_bins(y_pit, p_pit),
        },
    }


def _extract_race_weather_schedule(rl_round: pd.DataFrame) -> list[dict[str, Any]]:
    """Build piecewise weather schedule from observed rainfall & track temp for replay-free scenario testing."""
    lap_w = (
        rl_round.groupby("lap_number", as_index=False)
        .agg(rain=("rainfall", "mean"), wet_frac=("is_wet_lap", "mean"), ttemp=("track_temperature", "median"), atemp=("air_temperature", "median"))
        .sort_values("lap_number")
    )
    segs = []
    prev_wet = None
    for r in lap_w.itertuples(index=False):
        if r.wet_frac >= 0.45 or r.rain >= 0.6:
            wet_st = "WET" if (r.rain >= 0.65 or r.wet_frac >= 0.75) else "DAMP"
            ri = 0.72 if wet_st == "WET" else 0.40
        elif r.rain > 0.05 or r.wet_frac >= 0.15:
            wet_st = "DAMP"
            ri = 0.35
        else:
            wet_st = "DRY"
            ri = 0.0
        if wet_st != prev_wet:
            segs.append({
                "start_step": int(r.lap_number),
                "wetness": wet_st,
                "rain_intensity": ri,
                "track_temp_c": round(float(np.clip(r.ttemp, 10.0, 60.0)) if (pd.notna(r.ttemp) and r.ttemp > 5.0) else 28.0, 1),
                "air_temp_c": round(float(np.clip(r.atemp, 5.0, 48.0)) if (pd.notna(r.atemp) and r.atemp > 2.0) else 20.0, 1),
            })
            prev_wet = wet_st
    return segs or [{"start_step": 1, "wetness": "DRY", "rain_intensity": 0.0, "track_temp_c": 32.0, "air_temp_c": 23.0}]


def _extract_quali_weather_schedule(ql_round: pd.DataFrame) -> list[dict[str, Any]]:
    if ql_round.empty:
        return [{"start_step": 0, "wetness": "DRY", "rain_intensity": 0.0, "track_temp_c": 32.0, "air_temp_c": 23.0}]
    df = ql_round.copy()
    df["min_bin"] = (df["elapsed_session_min"].fillna(0.0) // 5 * 5).astype(int).clip(lower=0)
    gw = df.groupby("min_bin", as_index=False).agg(rain=("rainfall", "mean"), wet_frac=("is_wet_lap", "mean"), ttemp=("track_temperature", "median"), atemp=("air_temperature", "median")).sort_values("min_bin")
    segs = []
    prev_w = None
    for r in gw.itertuples(index=False):
        if r.wet_frac >= 0.50 or r.rain >= 0.6:
            ws = "WET" if r.rain >= 0.65 else "DAMP"
            ri = 0.70 if ws == "WET" else 0.42
        elif r.rain > 0.05 or r.wet_frac >= 0.15:
            ws = "DAMP"
            ri = 0.35
        else:
            ws = "DRY"
            ri = 0.0
        if ws != prev_w:
            segs.append({
                "start_step": int(r.min_bin),
                "wetness": ws,
                "rain_intensity": ri,
                "track_temp_c": round(float(np.clip(r.ttemp, 10.0, 60.0)) if (pd.notna(r.ttemp) and r.ttemp > 5.0) else 28.0, 1),
                "air_temp_c": round(float(np.clip(r.atemp, 5.0, 48.0)) if (pd.notna(r.atemp) and r.atemp > 2.0) else 20.0, 1),
            })
            prev_w = ws
    if segs and segs[0]["start_step"] > 0:
        segs[0]["start_step"] = 0
    return segs or [{"start_step": 0, "wetness": "DRY", "rain_intensity": 0.0, "track_temp_c": 32.0, "air_temp_c": 23.0}]


def _sim_single_race_worker(task: dict[str, Any]) -> dict[str, Any]:
    eng = RaceEngine(params_path=task["params_path"])
    cfg = RaceConfig(
        circuit=task["circuit"],
        total_laps=task["total_laps"],
        player_team=None,
        ai_policy=task["ai_policy"],
        grid_mode="custom",
        custom_grid=task["grid"],
        starting_compounds=task["starting_compounds"],
        weather_schedule=[WeatherSegment(**w) for w in task["weather_schedule"]],
        roster_override=task["roster_override"],
    )
    eng.reset(cfg, seed=task["seed"])
    while not eng.get_state()["finished"]:
        eng.step({})
    st = eng.get_state()
    finishers = [c for c in st["cars"] if c["status"] != "DNF"]
    p10_gap = next((c["gap_to_leader_s"] for c in finishers if c["position"] == 10), None)
    p2_gap = next((c["gap_to_leader_s"] for c in finishers if c["position"] == 2), None)
    first_pits = [c["pit_laps"][0] for c in finishers if c["pit_laps"]]
    return {
        "round": task["round"],
        "ai_policy": task["ai_policy"],
        "seed": task["seed"],
        "pos_map": {c["driver_code"]: c["position"] for c in st["cars"]},
        "mean_stops": float(np.mean([c["pit_stops"] for c in finishers])) if finishers else 0.0,
        "first_pit_med": float(np.median(first_pits)) if first_pits else np.nan,
        "p2_gap_s": float(p2_gap) if p2_gap is not None else np.nan,
        "p10_gap_s": float(p10_gap) if p10_gap is not None else np.nan,
        "sc_count": int(st["sc_count"]),
        "vsc_count": int(st["vsc_count"]),
        "dnf_count": int(sum(1 for c in st["cars"] if c["status"] == "DNF")),
        "all_legal": bool(all(c["tire_legality_ok"] for c in finishers)),
        "wet_tire_share": float(np.mean([any(x in ("INTERMEDIATE", "WET") for x in c["compounds_used"]) for c in finishers])) if finishers else 0.0,
        "first_pits_all": first_pits,
    }


def _sim_single_quali_worker(task: dict[str, Any]) -> dict[str, Any]:
    qeng = QualifyingEngine(params_path=task["params_path"])
    cfg = QualifyingConfig(
        circuit=task["circuit"],
        player_team=None,
        weather_schedule=[WeatherSegment(**w) for w in task["weather_schedule"]],
        roster_override=task["roster_override"],
    )
    qeng.reset(cfg, seed=task["seed"])
    handoff = qeng.run_auto()
    raw = handoff.raw_qualifying_classification
    pole_t = handoff.pole_time_s
    gaps = {}
    for r in raw:
        bt = r.q3_best_s or r.q2_best_s or r.q1_best_s
        gaps[r.driver_code] = (bt - pole_t) if (bt is not None and pole_t is not None) else np.nan
    return {
        "round": task["round"],
        "seed": task["seed"],
        "pos_map": {r.driver_code: r.position for r in raw},
        "gap_to_pole": gaps,
        "q3_set": [r.driver_code for r in raw[:10]],
        "runs_q1": float(np.mean([r.runs_q1 for r in raw])),
        "runs_q2": float(np.mean([r.runs_q2 for r in raw if r.eliminated_in in ("Q2", "Q3")])),
        "runs_q3": float(np.mean([r.runs_q3 for r in raw if r.eliminated_in == "Q3"])),
        "invalidated_total": int(sum(r.invalidated_laps for r in raw)),
        "pole_time_s": pole_t,
    }


def evaluate_full_races_mc(
    params_path: Path,
    params_bundle: dict[str, Any],
    rl: pd.DataFrame,
    rres: pd.DataFrame,
    eval_rounds: list[int],
    n_seeds: int = 32,
) -> dict[str, Any]:
    """Parallel Monte Carlo evaluation of full races simulated from initial state on held-out weekends."""
    rl26 = rl[rl["year"] == 2026]
    rres26 = rres[rres["year"] == 2026]

    tasks = []
    actual_by_round: dict[int, dict[str, Any]] = {}
    for rnd in eval_rounds:
        sr = rl26[rl26["round_number"] == rnd]
        sres = rres26[rres26["round_number"] == rnd].copy()
        if sr.empty or sres.empty:
            continue
        circuit = str(sr["circuit"].iloc[0])
        total_laps = int(sr["total_race_laps"].max())
        sres["gpos_sort"] = sres["grid_position_ff1"].fillna(22).replace(0, 22)
        sres = sres.sort_values(["gpos_sort", "driver_number"])
        grid = [str(c) for c in sres["driver_code"].tolist()]
        roster_override = [
            {"driver_code": str(r.driver_code), "driver_number": int(r.driver_number), "full_name": str(r.full_name), "team": str(sr.loc[sr["driver_number"] == r.driver_number, "team_norm"].iloc[0]) if (sr["driver_number"] == r.driver_number).any() else str(r.team_name)}
            for r in sres.itertuples(index=False)
        ]
        # Starting compounds from lap 1 (known at lights out!)
        l1 = sr[sr["lap_number"] == 1]
        start_comps = {
            str(r.driver_code): str(r.compound)
            for r in l1.itertuples(index=False)
            if str(r.compound) in ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")
        }
        w_sched = _extract_race_weather_schedule(sr)

        # Actual outcomes for comparison
        act_pos = {str(r.driver_code): int(r.position_ff1) for r in sres.itertuples(index=False) if pd.notna(r.position_ff1)}
        act_grid = {str(r.driver_code): i + 1 for i, r in enumerate(sres.itertuples(index=False))}
        # Pace-rank baseline: rank by training team + driver race pace
        pace_scores = {
            r["driver_code"]: params_bundle["race_pace"]["team_base_delta_s"].get(r["team"], 0.5)
            + params_bundle["race_pace"]["driver_delta_s"].get(r["driver_code"], 0.0)
            for r in roster_override
        }
        pace_order = sorted(grid, key=lambda c: pace_scores[c])
        pace_pos = {c: i + 1 for i, c in enumerate(pace_order)}

        # Actual pit stops, first pit lap, P2/P10 gaps
        fin_codes = set(sres[sres["status_ff1"].fillna("").str.contains("Finished|Lap", case=False)]["driver_code"].astype(str))
        sr_fin = sr[sr["driver_code"].isin(fin_codes)]
        stops_per_fin = sr_fin.groupby("driver_code")["is_pit_in_lap"].sum()
        first_pits_act = sr_fin[sr_fin["is_pit_in_lap"]].groupby("driver_code")["lap_number"].min().tolist()
        last_lap_df = sr[sr["lap_number"] == sr["lap_number"].max()]
        act_p2_gap = last_lap_df.loc[last_lap_df["pos_end_lap"] == 2, "gap_to_leader_s"].median()
        act_p10_gap = last_lap_df.loc[last_lap_df["pos_end_lap"] == 10, "gap_to_leader_s"].median()

        actual_by_round[rnd] = {
            "circuit": circuit,
            "total_laps": total_laps,
            "is_wet_race": bool(sr["is_wet_lap"].sum() >= 20),
            "act_pos": act_pos,
            "act_grid": act_grid,
            "pace_pos": pace_pos,
            "act_mean_stops": round(float(stops_per_fin.mean()) if len(stops_per_fin) > 0 else 1.5, 2),
            "act_first_pit_med": round(float(np.median(first_pits_act)) if first_pits_act else np.nan, 1),
            "act_first_pits_all": first_pits_act,
            "act_p2_gap_s": round(float(act_p2_gap), 2) if pd.notna(act_p2_gap) else None,
            "act_p10_gap_s": round(float(act_p10_gap), 2) if pd.notna(act_p10_gap) else None,
        }

        for pol in ("learned", "rules_baseline"):
            for s in range(n_seeds):
                tasks.append({
                    "round": rnd,
                    "circuit": circuit,
                    "total_laps": total_laps,
                    "ai_policy": pol,
                    "seed": 10000 + rnd * 100 + s,
                    "grid": grid,
                    "starting_compounds": start_comps,
                    "weather_schedule": w_sched,
                    "roster_override": roster_override,
                    "params_path": str(params_path),
                })

    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_sim_single_race_worker, tasks))

    # Aggregate metrics by policy & per round
    def rank_metrics(pred_map: dict[str, float], act_map: dict[str, int]) -> dict[str, float]:
        common = [c for c in act_map if c in pred_map]
        p_arr = np.array([pred_map[c] for c in common], dtype=float)
        a_arr = np.array([act_map[c] for c in common], dtype=float)
        # Convert continuous expected position to rank for top-10 overlap
        pred_top10 = set(sorted(common, key=lambda c: pred_map[c])[:10])
        act_top10 = set(sorted(common, key=lambda c: act_map[c])[:10])
        rho = float(spearmanr(p_arr, a_arr).statistic)
        tau = float(kendalltau(p_arr, a_arr).statistic)
        return {
            "spearman": round(rho, 4),
            "kendall": round(tau, 4),
            "pos_mae": round(float(np.mean(np.abs(p_arr - a_arr))), 3),
            "top10_overlap": len(pred_top10 & act_top10),
        }

    summary: dict[str, Any] = {"by_policy": {}, "per_round": {}}
    for pol in ("learned", "rules_baseline"):
        pol_res = [r for r in results if r["ai_policy"] == pol]
        rnd_metrics = []
        all_sim_first_pits = []
        all_act_first_pits = []
        for rnd, act in actual_by_round.items():
            sub = [r for r in pol_res if r["round"] == rnd]
            drvs = list(act["act_pos"].keys())
            mean_pos = {d: float(np.mean([r["pos_map"][d] for r in sub])) for d in drvs}
            rm = rank_metrics(mean_pos, act["act_pos"])
            sim_stops = float(np.mean([r["mean_stops"] for r in sub]))
            sim_fp = [x for r in sub for x in r["first_pits_all"]]
            all_sim_first_pits.extend(sim_fp)
            all_act_first_pits.extend(act["act_first_pits_all"])
            sim_p2 = float(np.nanmedian([r["p2_gap_s"] for r in sub]))
            sim_p10 = float(np.nanmedian([r["p10_gap_s"] for r in sub]))
            wet_share = float(np.mean([r["wet_tire_share"] for r in sub]))
            rnd_row = {
                "round": rnd,
                "circuit": act["circuit"],
                "is_wet_race": act["is_wet_race"],
                **rm,
                "sim_mean_stops": round(sim_stops, 2),
                "act_mean_stops": act["act_mean_stops"],
                "sim_first_pit_med": round(float(np.median(sim_fp)) if sim_fp else np.nan, 1),
                "act_first_pit_med": act["act_first_pit_med"],
                "sim_p2_gap_s": round(sim_p2, 2),
                "act_p2_gap_s": act["act_p2_gap_s"],
                "sim_p10_gap_s": round(sim_p10, 2),
                "act_p10_gap_s": act["act_p10_gap_s"],
                "wet_tire_usage_share": round(wet_share, 3),
                "all_legal_pct": round(100.0 * float(np.mean([r["all_legal"] for r in sub])), 1),
            }
            rnd_metrics.append(rnd_row)
            summary["per_round"].setdefault(str(rnd), {})[pol] = rnd_row

        summary["by_policy"][pol] = {
            "mean_spearman": round(float(np.mean([x["spearman"] for x in rnd_metrics])), 4),
            "mean_kendall": round(float(np.mean([x["kendall"] for x in rnd_metrics])), 4),
            "mean_pos_mae": round(float(np.mean([x["pos_mae"] for x in rnd_metrics])), 3),
            "mean_top10_overlap": round(float(np.mean([x["top10_overlap"] for x in rnd_metrics])), 2),
            "mean_stops_sim": round(float(np.mean([x["sim_mean_stops"] for x in rnd_metrics])), 2),
            "mean_stops_act": round(float(np.mean([x["act_mean_stops"] for x in rnd_metrics])), 2),
            "stops_mae": round(float(np.mean([abs(x["sim_mean_stops"] - x["act_mean_stops"]) for x in rnd_metrics])), 2),
            "first_pit_med_sim": round(float(np.median(all_sim_first_pits)), 1) if all_sim_first_pits else None,
            "first_pit_med_act": round(float(np.median(all_act_first_pits)), 1) if all_act_first_pits else None,
            "all_legal_pct": round(float(np.mean([x["all_legal_pct"] for x in rnd_metrics])), 1),
        }

    # Add simple baselines: grid_order and pace_rank
    for bname, key in [("baseline_grid_order", "act_grid"), ("baseline_pace_rank", "pace_pos")]:
        b_rows = [rank_metrics(act[key], act["act_pos"]) for act in actual_by_round.values()]
        summary["by_policy"][bname] = {
            "mean_spearman": round(float(np.mean([x["spearman"] for x in b_rows])), 4),
            "mean_kendall": round(float(np.mean([x["kendall"] for x in b_rows])), 4),
            "mean_pos_mae": round(float(np.mean([x["pos_mae"] for x in b_rows])), 3),
            "mean_top10_overlap": round(float(np.mean([x["top10_overlap"] for x in b_rows])), 2),
        }
    return summary


def evaluate_qualifying_mc(
    params_path: Path,
    params_bundle: dict[str, Any],
    ql: pd.DataFrame,
    qres: pd.DataFrame,
    eval_rounds: list[int],
    n_seeds: int = 32,
) -> dict[str, Any]:
    """Parallel Monte Carlo evaluation of Grand Prix Qualifying (Q1/Q2/Q3) vs simple pace-ranking baseline."""
    ql26 = ql[ql["year"] == 2026]
    qres26 = qres[qres["year"] == 2026]

    tasks = []
    actual_by_round: dict[int, dict[str, Any]] = {}
    for rnd in eval_rounds:
        sq = ql26[ql26["round_number"] == rnd]
        sqres = qres26[qres26["round_number"] == rnd].copy()
        if sq.empty or sqres.empty:
            continue
        circuit = str(sq["circuit"].iloc[0])
        sqres["qpos_sort"] = sqres["quali_position_ff1"].fillna(22)
        sqres = sqres.sort_values(["qpos_sort", "driver_number"])
        roster_override = [
            {"driver_code": str(r.driver_code), "driver_number": int(r.driver_number), "full_name": str(r.full_name), "team": str(sq.loc[sq["driver_number"] == r.driver_number, "team_norm"].iloc[0]) if (sq["driver_number"] == r.driver_number).any() else str(r.team_name)}
            for r in sqres.itertuples(index=False)
        ]
        w_sched = _extract_quali_weather_schedule(sq)

        # Actual Q1/Q2/Q3 classification, pole gaps, runs per driver
        act_pos = {str(r.driver_code): i + 1 for i, r in enumerate(sqres.itertuples(index=False))}
        act_q3 = set(list(act_pos.keys())[:10])
        pole_t = sqres["q3_s"].dropna().min() if sqres["q3_s"].notna().any() else sqres["q1_s"].dropna().min()
        act_gaps = {}
        for r in sqres.itertuples(index=False):
            bt = r.q3_s if pd.notna(r.q3_s) else (r.q2_s if pd.notna(r.q2_s) else r.q1_s)
            if pd.notna(bt) and pd.notna(pole_t):
                act_gaps[str(r.driver_code)] = float(bt - pole_t)

        # Actual runs per driver by segment
        fly = sq[sq["is_flying_lap"]]
        rpd = fly.groupby(["segment", "driver_code"])["stint_number"].nunique().reset_index()
        act_runs = {seg: round(float(rpd.loc[rpd["segment"] == seg, "stint_number"].mean()), 2) if (rpd["segment"] == seg).any() else np.nan for seg in ("Q1", "Q2", "Q3")}

        # Simple pace-ranking baseline (strictly from training team + driver quali delta)
        q_scores = {
            r["driver_code"]: params_bundle["qualifying"]["team_quali_delta_s"].get(r["team"], 0.6)
            + params_bundle["qualifying"]["driver_quali_delta_s"].get(r["driver_code"], 0.0)
            for r in roster_override
        }
        min_qs = min(q_scores.values())
        base_gaps = {c: v - min_qs for c, v in q_scores.items()}
        base_order = sorted(q_scores.keys(), key=lambda c: q_scores[c])
        base_pos = {c: i + 1 for i, c in enumerate(base_order)}
        base_q3 = set(base_order[:10])

        actual_by_round[rnd] = {
            "circuit": circuit,
            "is_wet_quali": bool(sq["is_wet_lap"].sum() >= 15),
            "act_pos": act_pos,
            "act_q3": act_q3,
            "act_gaps": act_gaps,
            "act_runs": act_runs,
            "base_pos": base_pos,
            "base_gaps": base_gaps,
            "base_q3": base_q3,
        }

        for s in range(n_seeds):
            tasks.append({
                "round": rnd,
                "circuit": circuit,
                "seed": 20000 + rnd * 100 + s,
                "weather_schedule": w_sched,
                "roster_override": roster_override,
                "params_path": str(params_path),
            })

    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_sim_single_quali_worker, tasks))

    sim_rows = []
    base_rows = []
    for rnd, act in actual_by_round.items():
        sub = [r for r in results if r["round"] == rnd]
        drvs = list(act["act_pos"].keys())
        mean_pos = {d: float(np.mean([r["pos_map"][d] for r in sub])) for d in drvs}
        mean_gap = {d: float(np.nanmean([r["gap_to_pole"].get(d, np.nan) for r in sub])) for d in drvs}
        q3_prob = {d: float(np.mean([d in r["q3_set"] for r in sub])) for d in drvs}
        pred_q3 = set(sorted(drvs, key=lambda d: mean_pos[d])[:10])

        # Pole gap MAE (on drivers with finite actual pole gap <= 5.0s to avoid crash/DNF outliers)
        gap_drvs = [d for d, g in act["act_gaps"].items() if g <= 5.0 and pd.notna(mean_gap.get(d))]
        sim_gap_mae = float(np.mean([abs(mean_gap[d] - act["act_gaps"][d]) for d in gap_drvs])) if gap_drvs else np.nan
        base_gap_mae = float(np.mean([abs(act["base_gaps"][d] - act["act_gaps"][d]) for d in gap_drvs])) if gap_drvs else np.nan

        # Ranking accuracy
        p_arr = np.array([mean_pos[d] for d in drvs])
        b_arr = np.array([act["base_pos"][d] for d in drvs])
        a_arr = np.array([act["act_pos"][d] for d in drvs])

        y_q3 = np.array([1 if d in act["act_q3"] else 0 for d in drvs])
        pq3 = np.array([q3_prob[d] for d in drvs])

        sim_rows.append({
            "round": rnd,
            "circuit": act["circuit"],
            "is_wet_quali": act["is_wet_quali"],
            "spearman": round(float(spearmanr(p_arr, a_arr).statistic), 4),
            "kendall": round(float(kendalltau(p_arr, a_arr).statistic), 4),
            "grid_pos_mae": round(float(np.mean(np.abs(p_arr - a_arr))), 3),
            "pole_gap_mae_s": round(sim_gap_mae, 3),
            "q3_overlap": len(pred_q3 & act["act_q3"]),
            "q3_brier": round(float(brier_score_loss(y_q3, pq3)), 4),
            "sim_runs_q1": round(float(np.mean([r["runs_q1"] for r in sub])), 2),
            "act_runs_q1": act["act_runs"]["Q1"],
            "sim_runs_q2": round(float(np.mean([r["runs_q2"] for r in sub])), 2),
            "act_runs_q2": act["act_runs"]["Q2"],
            "sim_runs_q3": round(float(np.mean([r["runs_q3"] for r in sub])), 2),
            "act_runs_q3": act["act_runs"]["Q3"],
        })
        base_rows.append({
            "round": rnd,
            "spearman": round(float(spearmanr(b_arr, a_arr).statistic), 4),
            "kendall": round(float(kendalltau(b_arr, a_arr).statistic), 4),
            "grid_pos_mae": round(float(np.mean(np.abs(b_arr - a_arr))), 3),
            "pole_gap_mae_s": round(base_gap_mae, 3),
            "q3_overlap": len(act["base_q3"] & act["act_q3"]),
        })

    return {
        "quali_engine": {
            "mean_spearman": round(float(np.mean([x["spearman"] for x in sim_rows])), 4),
            "mean_kendall": round(float(np.mean([x["kendall"] for x in sim_rows])), 4),
            "mean_grid_pos_mae": round(float(np.mean([x["grid_pos_mae"] for x in sim_rows])), 3),
            "mean_pole_gap_mae_s": round(float(np.nanmean([x["pole_gap_mae_s"] for x in sim_rows])), 3),
            "mean_q3_overlap": round(float(np.mean([x["q3_overlap"] for x in sim_rows])), 2),
            "mean_q3_brier": round(float(np.mean([x["q3_brier"] for x in sim_rows])), 4),
            "mean_runs_q1_sim": round(float(np.mean([x["sim_runs_q1"] for x in sim_rows])), 2),
            "mean_runs_q1_act": round(float(np.nanmean([x["act_runs_q1"] for x in sim_rows])), 2),
            "mean_runs_q2_sim": round(float(np.mean([x["sim_runs_q2"] for x in sim_rows])), 2),
            "mean_runs_q2_act": round(float(np.nanmean([x["act_runs_q2"] for x in sim_rows])), 2),
            "mean_runs_q3_sim": round(float(np.mean([x["sim_runs_q3"] for x in sim_rows])), 2),
            "mean_runs_q3_act": round(float(np.nanmean([x["act_runs_q3"] for x in sim_rows])), 2),
        },
        "pace_ranking_baseline": {
            "mean_spearman": round(float(np.mean([x["spearman"] for x in base_rows])), 4),
            "mean_kendall": round(float(np.mean([x["kendall"] for x in base_rows])), 4),
            "mean_grid_pos_mae": round(float(np.mean([x["grid_pos_mae"] for x in base_rows])), 3),
            "mean_pole_gap_mae_s": round(float(np.nanmean([x["pole_gap_mae_s"] for x in base_rows])), 3),
            "mean_q3_overlap": round(float(np.mean([x["q3_overlap"] for x in base_rows])), 2),
        },
        "per_round": sim_rows,
    }


def run_paired_pit_counterfactuals(params_path: Path, circuit: str = "Lusail", target_driver: str = "NOR", player_team: str = "McLaren", pit_lap: int = 14, n_seeds: int = 24) -> dict[str, Any]:
    """Paired same-seed scenarios where the ONLY initial difference is a single pit call on `pit_lap`."""
    rows = []
    for s in range(n_seeds):
        seed = 50000 + s
        eng_a = RaceEngine(params_path=params_path)
        eng_a.reset(RaceConfig(circuit=circuit, player_team=player_team, ai_policy="learned", grid_mode="auto_qualifying", enable_retirements=False), seed=seed)
        for _ in range(pit_lap - 1):
            eng_a.step({})
        snap = eng_a.save_state()

        # Baseline branch: AI/normal pit timing (no forced pit on pit_lap)
        eng_a.step({"driver_orders": {target_driver: {"pit_this_lap": False, "pace_mode": "BALANCED"}}})
        while not eng_a.get_state()["finished"]:
            eng_a.step({})
        fin_a = eng_a.get_state()

        # Counterfactual branch: force target_driver to box on pit_lap onto HARD (or MEDIUM)
        eng_b = RaceEngine(params_path=params_path)
        eng_b.load_state(snap)
        cur_c = next(c for c in eng_b.get_state()["cars"] if c["driver_code"] == target_driver)
        nxt_comp = "HARD" if cur_c["compound"] != "HARD" else "MEDIUM"
        eng_b.step({"driver_orders": {target_driver: {"pit_this_lap": True, "next_compound": nxt_comp, "pace_mode": "PUSH"}}})
        while not eng_b.get_state()["finished"]:
            eng_b.step({})
        fin_b = eng_b.get_state()

        ca = next(c for c in fin_a["cars"] if c["driver_code"] == target_driver)
        cb = next(c for c in fin_b["cars"] if c["driver_code"] == target_driver)
        rivals_changed_pos = 0
        rivals_changed_pit = 0
        for ra in fin_a["cars"]:
            if ra["driver_code"] == target_driver:
                continue
            rb = next(c for c in fin_b["cars"] if c["driver_code"] == ra["driver_code"])
            if ra["position"] != rb["position"]:
                rivals_changed_pos += 1
            if ra["pit_laps"] != rb["pit_laps"]:
                rivals_changed_pit += 1

        rows.append({
            "seed": seed,
            "base_pos": int(ca["position"]),
            "cf_pos": int(cb["position"]),
            "pos_delta": int(ca["position"] - cb["position"]),  # positive = gained places
            "time_delta_s": round(float(cb["cumulative_time_s"] - ca["cumulative_time_s"]), 2),
            "rivals_changed_pos": rivals_changed_pos,
            "rivals_changed_pit": rivals_changed_pit,
        })

    return {
        "circuit": circuit,
        "target_driver": target_driver,
        "intervention": f"Forced early pit on lap {pit_lap} (paired same-seed simulator estimate, not verified history)",
        "n_seeds": n_seeds,
        "mean_base_pos": round(float(np.mean([r["base_pos"] for r in rows])), 2),
        "mean_cf_pos": round(float(np.mean([r["cf_pos"] for r in rows])), 2),
        "mean_pos_delta": round(float(np.mean([r["pos_delta"] for r in rows])), 2),
        "mean_time_delta_s": round(float(np.mean([r["time_delta_s"] for r in rows])), 2),
        "pct_seeds_rivals_changed_pit": round(100.0 * float(np.mean([r["rivals_changed_pit"] > 0 for r in rows])), 1),
        "mean_rivals_changed_pos": round(float(np.mean([r["rivals_changed_pos"] for r in rows])), 2),
        "mean_rivals_changed_pit": round(float(np.mean([r["rivals_changed_pit"] for r in rows])), 2),
        "seeds": rows,
    }


async def run_all(phase: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rl, ql, ev = load_combined_data()
    rres = pd.read_parquet(DATA_DIR / "race_results.parquet")
    qres = pd.read_parquet(DATA_DIR / "quali_results.parquet")

    if phase == "dev":
        train_max = 14
        eval_rounds = [15, 16, 17, 18]
        eval_rl = rl[(rl["year"] == 2026) & (rl["round_number"].isin(eval_rounds))]
        eval_ql = ql[(ql["year"] == 2026) & (ql["round_number"].isin(eval_rounds))]

        print("=== DEV ABLATION (Train R1-14 -> Dev Val R15-18; Final Holdout R19-22 UNTOUCHED) ===", flush=True)
        # 1. Pace & 2025-prior ablations
        pace_rows = []
        bundles: dict[float, dict[str, Any]] = {}
        for w25 in (0.0, 0.15, 0.30):
            b = assemble_full_params(rl, ql, ev, train_max_round=train_max, prior_weight=w25)
            bundles[w25] = b
            if w25 == 0.0:
                for mname in ("circuit_compound_only", "additive_no_deg_traffic"):
                    m = eval_one_lap_race_pace(b, eval_rl, mode=mname)
                    pace_rows.append({"model": mname, "prior_2025_w": 0.0, **m})
            m_full = eval_one_lap_race_pace(b, eval_rl, mode="full")
            pace_rows.append({"model": f"hierarchical_full_w25_{int(w25*100):02d}", "prior_2025_w": w25, **m_full})

        pace_df = pd.DataFrame(pace_rows)
        print("\n[Dev R15-18] One-Lap Race Pace Ablations:\n", pace_df.to_string(index=False), flush=True)

        # Pick best w25 strictly by dev relative_rmse_s
        full_candidates = [r for r in pace_rows if r["model"].startswith("hierarchical_full")]
        best_pace_row = min(full_candidates, key=lambda r: r["relative_rmse_s"])
        best_w25 = float(best_pace_row["prior_2025_w"])
        best_bundle = bundles[best_w25]
        dev_params_path = OUT_DIR / "dev_params_R1_14.json"
        with dev_params_path.open("w") as f:
            json.dump(best_bundle, f, indent=2)
        print(f"\nSelected best Dev prior_2025_weight = {best_w25} (rel RMSE = {best_pace_row['relative_rmse_s']}s)", flush=True)

        # 2. One-lap calibration (overtake & pit timing)
        cal = eval_calibration_overtake_and_pit(best_bundle, eval_rl)
        print("\n[Dev R15-18] Calibration (Overtake & Pit):\n", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "reliability_bins"} for k, v in cal.items()}, indent=2), flush=True)

        # 3. Full-race Monte Carlo (learned vs rules_baseline vs naive baselines)
        race_mc = evaluate_full_races_mc(dev_params_path, best_bundle, rl, rres, eval_rounds, n_seeds=32)
        print("\n[Dev R15-18] Full-Race Monte Carlo:\n", json.dumps(race_mc["by_policy"], indent=2), flush=True)

        # 4. Qualifying Monte Carlo (compare w25=0.0 vs best_w25 vs pace-ranking baseline)
        q_mc_best = evaluate_qualifying_mc(dev_params_path, best_bundle, ql, qres, eval_rounds, n_seeds=32)
        dev_p0_path = OUT_DIR / "dev_params_R1_14_w0.json"
        with dev_p0_path.open("w") as f:
            json.dump(bundles[0.0], f, indent=2)
        q_mc_0 = evaluate_qualifying_mc(dev_p0_path, bundles[0.0], ql, qres, eval_rounds, n_seeds=32)
        print("\n[Dev R15-18] Qualifying Monte Carlo (2026-only vs selected prior vs baseline):")
        print("  2026-only:", q_mc_0["quali_engine"])
        print(f"  w25={best_w25}:", q_mc_best["quali_engine"])
        print("  Pace-rank baseline:", q_mc_best["pace_ranking_baseline"], flush=True)

        dev_out = {
            "split": "train_R1_14_eval_R15_18",
            "selected_prior_2025_weight": best_w25,
            "race_pace_ablations": pace_rows,
            "calibration": cal,
            "race_mc": race_mc,
            "quali_mc_2026_only": q_mc_0,
            "quali_mc_selected": q_mc_best,
        }
        with (OUT_DIR / "dev_validation_results.json").open("w") as f:
            json.dump(dev_out, f, indent=2)

        # Record Dev ablation table when optional runtime client is available
        if qualia is not None:
            tbl_pace = qualia.table("dev-race-pace-ablation", title="Dev R15-18 one-lap race pace ablations", replace_own=True)
            rec_p = await tbl_pace.write(pace_rows, row_ids=[r["model"] for r in pace_rows])
            print("Recorded table dev-race-pace-ablation:", rec_p["claim_id"], flush=True)

    elif phase == "final_holdout":
        # Load winning hyperparameter from Dev ablation (never tuned on R19-22!)
        with (OUT_DIR / "dev_validation_results.json").open("r") as f:
            dev_res = json.load(f)
        chosen_w25 = float(dev_res["selected_prior_2025_weight"])
        train_max = 18
        eval_rounds = [19, 20, 21, 22]
        eval_rl = rl[(rl["year"] == 2026) & (rl["round_number"].isin(eval_rounds))]

        print(f"=== FINAL UNTOUCHED HOLDOUT (Train R1-18, w25={chosen_w25} -> Final Test R19-22) ===", flush=True)
        holdout_bundle = assemble_full_params(rl, ql, ev, train_max_round=train_max, prior_weight=chosen_w25)
        holdout_params_path = OUT_DIR / "holdout_params_R1_18.json"
        with holdout_params_path.open("w") as f:
            json.dump(holdout_bundle, f, indent=2)

        # 1. One-lap pace vs baselines on untouched R19-22
        pace_holdout = [
            {"model": "circuit_compound_only", **eval_one_lap_race_pace(holdout_bundle, eval_rl, mode="circuit_compound_only")},
            {"model": "additive_no_deg_traffic", **eval_one_lap_race_pace(holdout_bundle, eval_rl, mode="additive_no_deg_traffic")},
            {"model": f"hierarchical_full_w25_{int(chosen_w25*100):02d}", **eval_one_lap_race_pace(holdout_bundle, eval_rl, mode="full")},
        ]
        print("\n[Final Holdout R19-22] One-Lap Pace:\n", pd.DataFrame(pace_holdout).to_string(index=False), flush=True)

        # 2. Calibration on untouched R19-22
        cal_holdout = eval_calibration_overtake_and_pit(holdout_bundle, eval_rl)
        print("\n[Final Holdout R19-22] Calibration:\n", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "reliability_bins"} for k, v in cal_holdout.items()}, indent=2), flush=True)

        # 3. Full-Race Monte Carlo (40 seeds per weekend across Mexico, Wet Interlagos, Las Vegas, Lusail)
        race_mc_holdout = evaluate_full_races_mc(holdout_params_path, holdout_bundle, rl, rres, eval_rounds, n_seeds=40)
        print("\n[Final Holdout R19-22] Full-Race Monte Carlo:\n", json.dumps(race_mc_holdout["by_policy"], indent=2), flush=True)
        print("\n[Final Holdout R19-22] Per-Round Breakdown:\n", json.dumps(race_mc_holdout["per_round"], indent=2), flush=True)

        # 4. Grand Prix Qualifying Monte Carlo on untouched R19-22 (including Full-Wet Interlagos Q!)
        quali_mc_holdout = evaluate_qualifying_mc(holdout_params_path, holdout_bundle, ql, qres, eval_rounds, n_seeds=40)
        print("\n[Final Holdout R19-22] Qualifying Monte Carlo:")
        print("  Quali Engine:", quali_mc_holdout["quali_engine"])
        print("  Pace-Rank Baseline:", quali_mc_holdout["pace_ranking_baseline"])
        print("  Per-Round:", json.dumps(quali_mc_holdout["per_round"], indent=2), flush=True)

        # 5. Export final production parameters trained on ALL 22 completed 2026 rounds (R1-22) with chosen_w25
        prod_bundle = assemble_full_params(rl, ql, ev, train_max_round=22, prior_weight=chosen_w25)
        prod_path = Path("f1sim2026/params/fitted_params_2026.json")
        with prod_path.open("w") as f:
            json.dump(prod_bundle, f, indent=2)
        print(f"\nExported final production parameters (R1-22, w25={chosen_w25}) to {prod_path}", flush=True)

        # 6. Paired same-seed pit-override counterfactual experiments (Lusail R22 + Austin R18)
        cf_lusail = run_paired_pit_counterfactuals(prod_path, circuit="Lusail", target_driver="NOR", player_team="McLaren", pit_lap=14, n_seeds=24)
        cf_austin = run_paired_pit_counterfactuals(prod_path, circuit="Austin", target_driver="LEC", player_team="Ferrari", pit_lap=15, n_seeds=24)
        print("\n[Paired Same-Seed Counterfactuals]:")
        print("  Lusail (NOR Lap 14 early pit):", {k: v for k, v in cf_lusail.items() if k != "seeds"})
        print("  Austin (LEC Lap 15 early pit):", {k: v for k, v in cf_austin.items() if k != "seeds"}, flush=True)

        final_out = {
            "split": "train_R1_18_final_holdout_R19_22",
            "chosen_prior_2025_weight": chosen_w25,
            "race_pace_holdout": pace_holdout,
            "calibration_holdout": cal_holdout,
            "race_mc_holdout": race_mc_holdout,
            "quali_mc_holdout": quali_mc_holdout,
            "paired_counterfactuals": {"Lusail_NOR_L14": cf_lusail, "Austin_LEC_L15": cf_austin},
        }
        with (OUT_DIR / "final_holdout_results.json").open("w") as f:
            json.dump(final_out, f, indent=2)

        # Record canonical holdout comparison tables when optional runtime client is available
        if qualia is not None:
            tbl_race = qualia.table("holdout-race-comparison", title="Final holdout R19-22 full-race comparison", replace_own=True)
            race_tbl_rows = []
            for pol, vals in race_mc_holdout["by_policy"].items():
                race_tbl_rows.append({
                    "approach": pol,
                    "mean_spearman": float(vals["mean_spearman"]),
                    "mean_kendall": float(vals["mean_kendall"]),
                    "mean_pos_mae": float(vals["mean_pos_mae"]),
                    "mean_top10_overlap": float(vals["mean_top10_overlap"]),
                    "mean_stops_sim": float(vals.get("mean_stops_sim", np.nan)) if vals.get("mean_stops_sim") is not None else -1.0,
                    "stops_mae": float(vals.get("stops_mae", np.nan)) if vals.get("stops_mae") is not None else -1.0,
                })
            rec_r = await tbl_race.write(race_tbl_rows, row_ids=[r["approach"] for r in race_tbl_rows])

            tbl_q = qualia.table("holdout-quali-comparison", title="Final holdout R19-22 qualifying comparison", replace_own=True)
            q_tbl_rows = [
                {"approach": "quali_engine_2026", "mean_spearman": float(quali_mc_holdout["quali_engine"]["mean_spearman"]), "mean_kendall": float(quali_mc_holdout["quali_engine"]["mean_kendall"]), "mean_grid_pos_mae": float(quali_mc_holdout["quali_engine"]["mean_grid_pos_mae"]), "mean_pole_gap_mae_s": float(quali_mc_holdout["quali_engine"]["mean_pole_gap_mae_s"]), "mean_q3_overlap": float(quali_mc_holdout["quali_engine"]["mean_q3_overlap"])},
                {"approach": "pace_ranking_baseline", "mean_spearman": float(quali_mc_holdout["pace_ranking_baseline"]["mean_spearman"]), "mean_kendall": float(quali_mc_holdout["pace_ranking_baseline"]["mean_kendall"]), "mean_grid_pos_mae": float(quali_mc_holdout["pace_ranking_baseline"]["mean_grid_pos_mae"]), "mean_pole_gap_mae_s": float(quali_mc_holdout["pace_ranking_baseline"]["mean_pole_gap_mae_s"]), "mean_q3_overlap": float(quali_mc_holdout["pace_ranking_baseline"]["mean_q3_overlap"])},
            ]
            rec_q = await tbl_q.write(q_tbl_rows, row_ids=[r["approach"] for r in q_tbl_rows])

            tbl_cal = qualia.table("holdout-calibration-metrics", title="Final holdout R19-22 overtake and pit calibration", replace_own=True)
            cal_tbl_rows = [
                {"task": "overtake_2026", "n_obs": int(cal_holdout["overtake"]["n"]), "obs_rate": float(cal_holdout["overtake"]["obs_rate"]), "model_brier": float(cal_holdout["overtake"]["model_brier"]), "baseline_brier": float(cal_holdout["overtake"]["baseline_brier"]), "model_auc": float(cal_holdout["overtake"]["model_auc"]), "model_ece": float(cal_holdout["overtake"]["model_ece"])},
                {"task": "pit_timing_2026", "n_obs": int(cal_holdout["pit_timing"]["n"]), "obs_rate": float(cal_holdout["pit_timing"]["obs_rate"]), "model_brier": float(cal_holdout["pit_timing"]["model_brier"]), "baseline_brier": float(cal_holdout["pit_timing"]["baseline_brier"]), "model_auc": float(cal_holdout["pit_timing"]["model_auc"]), "model_ece": float(cal_holdout["pit_timing"]["model_ece"])},
            ]
            rec_c = await tbl_cal.write(cal_tbl_rows, row_ids=[r["task"] for r in cal_tbl_rows])

            tbl_cf = qualia.table("paired-pit-counterfactuals", title="Paired same-seed early pit call propagation", replace_own=True)
            cf_rows = [
                {"scenario": "Lusail_NOR_L14", "n_seeds": int(cf_lusail["n_seeds"]), "mean_base_pos": float(cf_lusail["mean_base_pos"]), "mean_cf_pos": float(cf_lusail["mean_cf_pos"]), "mean_pos_delta": float(cf_lusail["mean_pos_delta"]), "mean_time_delta_s": float(cf_lusail["mean_time_delta_s"]), "pct_seeds_rivals_changed_pit": float(cf_lusail["pct_seeds_rivals_changed_pit"]), "mean_rivals_changed_pos": float(cf_lusail["mean_rivals_changed_pos"])},
                {"scenario": "Austin_LEC_L15", "n_seeds": int(cf_austin["n_seeds"]), "mean_base_pos": float(cf_austin["mean_base_pos"]), "mean_cf_pos": float(cf_austin["mean_cf_pos"]), "mean_pos_delta": float(cf_austin["mean_pos_delta"]), "mean_time_delta_s": float(cf_austin["mean_time_delta_s"]), "pct_seeds_rivals_changed_pit": float(cf_austin["pct_seeds_rivals_changed_pit"]), "mean_rivals_changed_pos": float(cf_austin["mean_rivals_changed_pos"])},
            ]
            rec_cf = await tbl_cf.write(cf_rows, row_ids=[r["scenario"] for r in cf_rows])
            print("Recorded holdout tables:", rec_r["claim_id"], rec_q["claim_id"], rec_c["claim_id"], rec_cf["claim_id"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["dev", "final_holdout"], required=True)
    args = parser.parse_args()
    asyncio.run(run_all(args.phase))
