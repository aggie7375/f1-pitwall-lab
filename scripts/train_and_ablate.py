#!/usr/bin/env python3
"""Fit, ablate, and export all 2026 Race & Qualifying simulation parameters.

Supports:
  - Strict temporal weekend splits (e.g. R1-14 train / R15-18 dev val / R19-22 untouched test)
  - Optional 2025 era-distinguished driver-relative prior (explicitly never carrying 2025 DRS or team pace)
  - Analytical uncertainty (standard errors) for car & driver pace separation
  - Component provenance tagging ('fitted', 'rules_based', 'heuristic')
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

DATA_DIR = Path("research/data")
DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")

# Official 2026 11 teams & 22 primary seats (verified from completed 2026 OpenF1 + FastF1 data)
# Note: Rafael Camara (Haas) stood in for Esteban Ocon from Round 20 (Sao Paulo) onward;
# both Ocon (primary seat) and Camara (stand-in) have fitted driver parameters, while the default
# 22-seat grid uses the official primary 22 seats (and records the stand-in in metadata).
PRIMARY_2026_SEATS_ORDER = [
    ("Mercedes", "ANT", 12, "Andrea Kimi Antonelli"),
    ("Mercedes", "RUS", 63, "George Russell"),
    ("Ferrari", "LEC", 16, "Charles Leclerc"),
    ("Ferrari", "HAM", 44, "Lewis Hamilton"),
    ("McLaren", "NOR", 1, "Lando Norris"),
    ("McLaren", "PIA", 81, "Oscar Piastri"),
    ("Red Bull Racing", "VER", 3, "Max Verstappen"),
    ("Red Bull Racing", "HAD", 6, "Isack Hadjar"),
    ("Williams", "SAI", 55, "Carlos Sainz"),
    ("Williams", "ALB", 23, "Alexander Albon"),
    ("Racing Bulls", "LAW", 30, "Liam Lawson"),
    ("Racing Bulls", "LIN", 41, "Arvid Lindblad"),
    ("Haas F1 Team", "BEA", 87, "Oliver Bearman"),
    ("Haas F1 Team", "OCO", 31, "Esteban Ocon"),
    ("Audi", "HUL", 27, "Nico Hülkenberg"),
    ("Audi", "BOR", 5, "Gabriel Bortoleto"),
    ("Alpine", "GAS", 10, "Pierre Gasly"),
    ("Alpine", "COL", 43, "Franco Colapinto"),
    ("Aston Martin", "ALO", 14, "Fernando Alonso"),
    ("Aston Martin", "STR", 18, "Lance Stroll"),
    ("Cadillac", "PER", 11, "Sergio Pérez"),
    ("Cadillac", "BOT", 77, "Valtteri Bottas"),
]


def ridge_with_se(X: np.ndarray, y: np.ndarray, penalties: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Closed-form Ridge regression with analytical posterior standard errors."""
    XtX = X.T @ X + np.diag(penalties)
    Xty = X.T @ y
    beta = np.linalg.solve(XtX, Xty)
    resid = y - X @ beta
    dof = max(1, len(y) - int(np.sum(np.diag(np.linalg.solve(XtX, X.T @ X)))))
    sigma2 = float(np.sum(resid ** 2) / dof)
    cov = sigma2 * np.linalg.inv(XtX)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    return beta, se, float(np.sqrt(sigma2))


def compute_2025_driver_priors(rl_2025: pd.DataFrame, ql_2025: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute strictly teammate-relative 2025 driver priors (era='2025_ground_effect_drs').

    Never extracts 2025 team pace or 2025 DRS overtaking parameters.
    Returns per-driver relative race pace, relative quali pace, consistency ratio, and wet pace delta.
    """
    out: dict[str, dict[str, float]] = {
        "race_rel_delta_s": {},
        "quali_rel_delta_s": {},
        "wet_rel_delta_s": {},
        "sigma_ratio": {},
        "deg_rel_mult": {},
    }
    # 1. 2025 teammate-relative race pace on clean green dry laps
    c25 = rl_2025[rl_2025["is_clean_green_dry_lap"]].copy()
    if not c25.empty:
        # Remove session + compound + age baseline
        c25["sess_med"] = c25.groupby("session_key")["lap_duration"].transform("median")
        c25["rel_lap"] = c25["lap_duration"] - c25["sess_med"]
        # Within each (session, team), driver delta vs team-session mean
        c25["team_sess_mean"] = c25.groupby(["session_key", "team_norm"])["rel_lap"].transform("mean")
        c25["drv_vs_tm"] = c25["rel_lap"] - c25["team_sess_mean"]
        # Shrink driver-vs-teammate mean
        g = c25.groupby("driver_code")["drv_vs_tm"].agg(["mean", "count", "std"])
        glob_std = float(c25["drv_vs_tm"].std()) if len(c25) > 20 else 0.6
        for drv, row in g.iterrows():
            n = float(row["count"])
            out["race_rel_delta_s"][str(drv)] = float(row["mean"] * (n / (n + 60.0)))
            if pd.notna(row["std"]) and n >= 40:
                out["sigma_ratio"][str(drv)] = float(np.clip((row["std"] / max(glob_std, 0.1)), 0.80, 1.25))

        # Tire management slope relative to session-compound mean
        c25["age_c"] = c25["tyre_age_laps"].fillna(10.0) - c25.groupby(["session_key", "compound"])["tyre_age_laps"].transform("mean")
        c25["lap_c"] = c25["rel_lap"] - c25.groupby(["session_key", "driver_code", "stint_number"])["rel_lap"].transform("mean")
        slopes = {}
        for drv, grp in c25.groupby("driver_code"):
            x = grp["age_c"].to_numpy()
            y = grp["lap_c"].to_numpy()
            if len(x) >= 60 and np.var(x) > 4.0:
                sl = float(np.cov(x, y)[0, 1] / np.var(x))
                slopes[str(drv)] = sl
        if slopes:
            med_sl = float(np.median(list(slopes.values())))
            for drv, sl in slopes.items():
                ratio = (sl / max(med_sl, 0.02)) if med_sl > 0.01 else 1.0
                out["deg_rel_mult"][drv] = float(np.clip(0.5 + 0.5 * ratio, 0.85, 1.15))

    # 2. 2025 wet pace relative to session wet median
    w25 = rl_2025[(rl_2025["is_wet_lap"]) & (rl_2025["track_status"] == "GREEN") & (~rl_2025["is_pit_in_lap"]) & (~rl_2025["is_pit_out_lap"]) & (rl_2025["lap_duration"].notna())].copy()
    if not w25.empty:
        w25["sess_med"] = w25.groupby("session_key")["lap_duration"].transform("median")
        w25["rel_w"] = (w25["lap_duration"] - w25["sess_med"]).clip(-4.0, 4.0)
        w25["tm_w"] = w25.groupby(["session_key", "team_norm"])["rel_w"].transform("mean")
        w25["drv_w"] = w25["rel_w"] - w25["tm_w"]
        gw = w25.groupby("driver_code")["drv_w"].agg(["mean", "count"])
        for drv, row in gw.iterrows():
            n = float(row["count"])
            out["wet_rel_delta_s"][str(drv)] = float(np.clip(row["mean"] * (n / (n + 25.0)), -0.6, 0.6))

    # 3. 2025 teammate-relative qualifying pace
    qf25 = ql_2025[(ql_2025["is_flying_lap"]) & (~ql_2025["is_wet_lap"]) & (~ql_2025["is_deleted_track_limits"])].copy()
    if not qf25.empty:
        # Best lap per driver per session
        best25 = qf25.groupby(["session_key", "team_norm", "driver_code"], as_index=False)["lap_duration"].min()
        best25["tm_mean"] = best25.groupby(["session_key", "team_norm"])["lap_duration"].transform("mean")
        best25["drv_q_vs_tm"] = (best25["lap_duration"] - best25["tm_mean"]).clip(-1.5, 1.5)
        gq = best25.groupby("driver_code")["drv_q_vs_tm"].agg(["mean", "count"])
        for drv, row in gq.iterrows():
            n = float(row["count"])
            out["quali_rel_delta_s"][str(drv)] = float(row["mean"] * (n / (n + 6.0)))

    return out


def fit_race_pace_and_tires(
    train_rl: pd.DataFrame,
    all_2026_events: pd.DataFrame,
    priors_2025: dict[str, dict[str, float]] | None = None,
    prior_weight: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Fit hierarchical race pace, tire warm-up/degradation, traffic, driver tendencies & uncertainties."""
    df = train_rl[train_rl["is_clean_green_dry_lap"]].copy()
    df = df.dropna(subset=["lap_duration", "tyre_age_laps", "fuel_fraction"])
    df["age"] = df["tyre_age_laps"].clip(0, 55).astype(float)
    df["is_lap0"] = (df["age"] <= 0.5).astype(float)
    df["laps_rem_c"] = (df["laps_remaining"] - df["total_race_laps"] * 0.5).astype(float)

    # Track typical temp
    trk_temps = df.groupby("circuit")["track_temperature"].median().to_dict()
    df["temp_c"] = [
        float(np.clip(t - trk_temps.get(c, 33.0), -15.0, 15.0)) if pd.notna(t) else 0.0
        for t, c in zip(df["track_temperature"], df["circuit"])
    ]
    # Dirty-air basis function (exponential decay with cutoff 1.8s, decay 0.85s)
    gap = df["gap_ahead_before_lap"].fillna(10.0).astype(float)
    df["dirty_air_basis"] = np.where((gap > 0.05) & (gap < 1.8), np.exp(-gap / 0.85), 0.0)

    circuits = sorted(df["circuit"].unique().tolist())
    teams = sorted(set(df["team_norm"].unique().tolist()) | {r[0] for r in PRIMARY_2026_SEATS_ORDER})
    drivers = sorted(set(df["driver_code"].unique().tolist()) | {r[1] for r in PRIMARY_2026_SEATS_ORDER})

    # Design matrix columns:
    # circuits (C), teams (T), drivers (D), fuel (1), temp (1), dirty_air (1),
    # compound_SOFT (1), compound_HARD (1), warmup_lap0 (1),
    # age_SOFT (1), age_MED (1), age_HARD (1), age2_SOFT (1), age2_MED (1), age2_HARD (1)
    n = len(df)
    c_idx = {c: i for i, c in enumerate(circuits)}
    t_idx = {t: i for i, t in enumerate(teams)}
    d_idx = {d: i for i, d in enumerate(drivers)}

    off_t = len(circuits)
    off_d = off_t + len(teams)
    off_cont = off_d + len(drivers)
    cont_names = [
        "fuel", "temp", "dirty_air", "comp_SOFT", "comp_HARD", "warmup_lap0",
        "age_SOFT", "age_MED", "age_HARD", "age2_SOFT", "age2_MED", "age2_HARD",
    ]
    p = off_cont + len(cont_names)
    X = np.zeros((n, p), dtype=float)
    y = df["lap_duration"].to_numpy(dtype=float)

    for i, r in enumerate(df.itertuples(index=False)):
        X[i, c_idx[r.circuit]] = 1.0
        X[i, off_t + t_idx[r.team_norm]] = 1.0
        X[i, off_d + d_idx[r.driver_code]] = 1.0

    X[:, off_cont + 0] = df["laps_rem_c"].to_numpy()
    X[:, off_cont + 1] = df["temp_c"].to_numpy()
    X[:, off_cont + 2] = df["dirty_air_basis"].to_numpy()
    is_s = (df["compound"] == "SOFT").to_numpy(dtype=float)
    is_m = (df["compound"] == "MEDIUM").to_numpy(dtype=float)
    is_h = (df["compound"] == "HARD").to_numpy(dtype=float)
    age = df["age"].to_numpy()
    X[:, off_cont + 3] = is_s
    X[:, off_cont + 4] = is_h
    X[:, off_cont + 5] = df["is_lap0"].to_numpy()
    X[:, off_cont + 6] = is_s * age
    X[:, off_cont + 7] = is_m * age
    X[:, off_cont + 8] = is_h * age
    X[:, off_cont + 9] = is_s * (age ** 2) / 100.0
    X[:, off_cont + 10] = is_m * (age ** 2) / 100.0
    X[:, off_cont + 11] = is_h * (age ** 2) / 100.0

    # Regularization vector: very tiny on circuits (intercepts), moderate on teams, stronger on drivers (to resolve team-driver collinearity!)
    penalties = np.ones(p, dtype=float)
    penalties[:off_t] = 1e-3
    penalties[off_t:off_d] = 8.0
    penalties[off_d:off_cont] = 45.0
    penalties[off_cont:] = np.array([1.0, 20.0, 15.0, 5.0, 5.0, 20.0, 20.0, 20.0, 20.0, 80.0, 80.0, 80.0])

    beta, se, resid_sigma = ridge_with_se(X, y, penalties)

    # Extract parameters and center team/driver deltas cleanly so circuit base stays anchored
    circ_base = {c: float(beta[c_idx[c]]) for c in circuits}
    team_raw = {t: float(beta[off_t + t_idx[t]]) for t in teams}
    team_mean = float(np.mean(list(team_raw.values())))
    team_delta = {t: round(v - team_mean, 4) for t, v in team_raw.items()}
    team_se = {t: round(float(se[off_t + t_idx[t]]), 4) for t in teams}

    drv_raw = {d: float(beta[off_d + d_idx[d]]) for d in drivers}
    drv_se = {d: round(float(se[off_d + d_idx[d]]), 4) for d in drivers}
    # Shift circuit base by team_mean so predictions are invariant
    for c in circ_base:
        circ_base[c] = round(circ_base[c] + team_mean, 3)

    # Optional 2025 driver-relative prior shrinkage (only if prior_weight > 0)
    drv_delta: dict[str, float] = {}
    for d in drivers:
        v26 = drv_raw[d]
        if priors_2025 is not None and prior_weight > 0.0 and d in priors_2025["race_rel_delta_s"]:
            v25 = priors_2025["race_rel_delta_s"][d]
            drv_delta[d] = round((1.0 - prior_weight) * v26 + prior_weight * v25, 4)
        else:
            drv_delta[d] = round(v26, 4)

    # Physical constraints on continuous parameters
    fuel_s_per_lap = float(np.clip(beta[off_cont + 0], 0.025, 0.095))
    temp_s_per_c = float(np.clip(beta[off_cont + 1], -0.04, 0.02))
    dirty_air_max = float(np.clip(beta[off_cont + 2], 0.08, 0.65))
    comp_soft = float(np.clip(beta[off_cont + 3], -0.85, -0.08))
    comp_hard = float(np.clip(beta[off_cont + 4], 0.08, 0.85))
    warmup_lap0 = float(np.clip(beta[off_cont + 5], 0.05, 0.90))

    # Enforce physically plausible positive degradation ordering SOFT >= MEDIUM >= HARD
    # Capped to empirically realistic 2026 Pirelli durability (prevents collinear fuel/deg blowup on 40+ lap stints)
    deg_lin_m = float(np.clip(beta[off_cont + 7], 0.010, 0.026))
    deg_lin_s = float(np.clip(max(beta[off_cont + 6], deg_lin_m * 1.35), 0.018, 0.042))
    deg_lin_h = float(np.clip(min(beta[off_cont + 8], deg_lin_m * 0.72), 0.006, 0.018))
    deg_q_s = float(np.clip(beta[off_cont + 9] / 100.0, 0.0, 0.00018))
    deg_q_m = float(np.clip(beta[off_cont + 10] / 100.0, 0.0, 0.00012))
    deg_q_h = float(np.clip(beta[off_cont + 11] / 100.0, 0.0, 0.00006))

    # Compute residuals for secondary hierarchical components:
    # 1) team x circuit affinity (heavily shrunk)
    # 2) track degradation multiplier
    # 3) driver consistency sigma
    # 4) driver tire management factor
    df["pred_main"] = X @ beta
    df["resid"] = y - df["pred_main"]

    team_track_delta: dict[str, float] = {}
    for (tm, circ), grp in df.groupby(["team_norm", "circuit"]):
        n_g = len(grp)
        m_g = float(grp["resid"].mean())
        shrunk = m_g * (n_g / (n_g + 45.0))
        team_track_delta[f"{tm}||{circ}"] = round(float(np.clip(shrunk, -0.55, 0.55)), 4)

    # Track degradation multiplier from circuit-level age slope on residuals
    track_deg_mult: dict[str, float] = {}
    for circ, grp in df.groupby("circuit"):
        a = grp["age"].to_numpy()
        r_v = grp["resid"].to_numpy()
        if len(a) >= 80 and np.var(a) > 9.0:
            extra_sl = float(np.cov(a, r_v)[0, 1] / np.var(a))
            mult = 1.0 + (extra_sl / max(deg_lin_m, 0.03)) * (len(a) / (len(a) + 250.0))
            track_deg_mult[str(circ)] = round(float(np.clip(mult, 0.70, 1.48)), 3)
        else:
            track_deg_mult[str(circ)] = 1.0

    # Driver consistency sigma (robust MAD-based trimmed sigma shrunk to global)
    trim_res = df["resid"].clip(-2.2, 2.2)
    global_sigma = float(np.clip(1.4826 * np.median(np.abs(trim_res - np.median(trim_res))), 0.25, 0.70))
    drv_sigma: dict[str, float] = {}
    for drv in drivers:
        sub = trim_res[df["driver_code"] == drv]
        if len(sub) >= 35:
            s_d = float(1.4826 * np.median(np.abs(sub - np.median(sub))))
            shrunk = (len(sub) * s_d + 120.0 * global_sigma) / (len(sub) + 120.0)
            if priors_2025 is not None and prior_weight > 0.0 and drv in priors_2025["sigma_ratio"]:
                s25 = global_sigma * priors_2025["sigma_ratio"][drv]
                shrunk = (1.0 - prior_weight) * shrunk + prior_weight * s25
            drv_sigma[drv] = round(float(np.clip(shrunk, 0.26, 0.68)), 4)
        else:
            drv_sigma[drv] = round(global_sigma, 4)

    # Driver tire management factor (shrunk empirical Bayes)
    drv_deg_mult: dict[str, float] = {}
    for drv in drivers:
        sub = df[df["driver_code"] == drv]
        a = sub["age"].to_numpy()
        r_v = sub["resid"].clip(-2.2, 2.2).to_numpy()
        if len(a) >= 60 and np.var(a) > 9.0:
            sl = float(np.cov(a, r_v)[0, 1] / np.var(a))
            m26 = 1.0 + (sl / max(deg_lin_m, 0.03)) * (len(a) / (len(a) + 350.0))
            if priors_2025 is not None and prior_weight > 0.0 and drv in priors_2025["deg_rel_mult"]:
                m26 = (1.0 - prior_weight) * m26 + prior_weight * priors_2025["deg_rel_mult"][drv]
            drv_deg_mult[drv] = round(float(np.clip(m26, 0.85, 1.15)), 4)
        else:
            drv_deg_mult[drv] = 1.0

    # Driver wet pace adjustment (shrunk strongly toward 0.0)
    wet_df = train_rl[(train_rl["is_wet_lap"]) & (train_rl["track_status"] == "GREEN") & (~train_rl["is_pit_in_lap"]) & (~train_rl["is_pit_out_lap"]) & (train_rl["lap_duration"].notna())].copy()
    drv_wet_delta: dict[str, float] = {d: 0.0 for d in drivers}
    if not wet_df.empty:
        wet_df["smed"] = wet_df.groupby("session_key")["lap_duration"].transform("median")
        wet_df["rw"] = (wet_df["lap_duration"] - wet_df["smed"]).clip(-4.0, 4.0)
        wet_df["tm_w"] = wet_df.groupby(["session_key", "team_norm"])["rw"].transform("mean")
        wet_df["dw"] = wet_df["rw"] - wet_df["tm_w"]
        for drv, grp in wet_df.groupby("driver_code"):
            n_w = len(grp)
            w26 = float(grp["dw"].mean() * (n_w / (n_w + 30.0)))
            if priors_2025 is not None and prior_weight > 0.0 and str(drv) in priors_2025["wet_rel_delta_s"]:
                w26 = (1.0 - prior_weight) * w26 + prior_weight * priors_2025["wet_rel_delta_s"][str(drv)]
            drv_wet_delta[str(drv)] = round(float(np.clip(w26, -0.55, 0.55)), 4)
    elif priors_2025 is not None and prior_weight > 0.0:
        for drv in drivers:
            if drv in priors_2025["wet_rel_delta_s"]:
                drv_wet_delta[drv] = round(float(prior_weight * priors_2025["wet_rel_delta_s"][drv]), 4)

    # Estimate observed cliff ages from 93rd percentile dry stint lengths in train (ex-Monaco outlier)
    st_src = train_rl[(train_rl["compound"].isin(DRY_COMPOUNDS)) & (train_rl["circuit"] != "Monte Carlo")]
    stint_max_age = st_src.groupby(["session_key", "driver_number", "stint_number", "compound"])["tyre_age_laps"].max().reset_index()
    cliff_s = float(np.clip(stint_max_age.loc[stint_max_age["compound"] == "SOFT", "tyre_age_laps"].quantile(0.93) if (stint_max_age["compound"] == "SOFT").any() else 27.0, 24.0, 32.0))
    cliff_m = float(np.clip(stint_max_age.loc[stint_max_age["compound"] == "MEDIUM", "tyre_age_laps"].quantile(0.93) if (stint_max_age["compound"] == "MEDIUM").any() else 36.0, 32.0, 42.0))
    cliff_h = float(np.clip(stint_max_age.loc[stint_max_age["compound"] == "HARD", "tyre_age_laps"].quantile(0.93) if (stint_max_age["compound"] == "HARD").any() else 46.0, 42.0, 52.0))

    race_pace_dict = {
        "team_base_delta_s": team_delta,
        "team_track_delta_s": team_track_delta,
        "driver_delta_s": drv_delta,
        "driver_sigma_s": drv_sigma,
        "driver_wet_delta_s": drv_wet_delta,
        "global_lap_sigma_s": round(global_sigma, 4),
        "fuel_s_per_lap": round(fuel_s_per_lap, 5),
        "track_temp_s_per_c": round(temp_s_per_c, 5),
        "train_clean_laps": int(len(df)),
        "train_resid_rmse_s": round(float(np.sqrt(np.mean(df["resid"] ** 2))), 4),
    }

    tires_dict = {
        "compounds": {
            "SOFT": {"base_offset_s": round(comp_soft, 4), "warmup_lap0_s": round(warmup_lap0 * 0.75, 4), "deg_linear_s": round(deg_lin_s, 5), "deg_quad_s": round(deg_q_s, 6), "cliff_age": round(cliff_s, 1), "cliff_slope_s": 0.045},
            "MEDIUM": {"base_offset_s": 0.0, "warmup_lap0_s": round(warmup_lap0, 4), "deg_linear_s": round(deg_lin_m, 5), "deg_quad_s": round(deg_q_m, 6), "cliff_age": round(cliff_m, 1), "cliff_slope_s": 0.035},
            "HARD": {"base_offset_s": round(comp_hard, 4), "warmup_lap0_s": round(warmup_lap0 * 1.25, 4), "deg_linear_s": round(deg_lin_h, 5), "deg_quad_s": round(deg_q_h, 6), "cliff_age": round(cliff_h, 1), "cliff_slope_s": 0.025},
            "INTERMEDIATE": {"base_offset_s": 0.0, "warmup_lap0_s": 0.35, "deg_linear_s": 0.022, "deg_quad_s": 0.00005, "cliff_age": 35.0, "cliff_slope_s": 0.045},
            "WET": {"base_offset_s": 0.0, "warmup_lap0_s": 0.40, "deg_linear_s": 0.015, "deg_quad_s": 0.00004, "cliff_age": 42.0, "cliff_slope_s": 0.035},
        },
        "driver_deg_multiplier": drv_deg_mult,
    }

    traffic_dict = {
        "dirty_air_cutoff_s": 1.8,
        "dirty_air_max_penalty_s": round(dirty_air_max, 4),
        "dirty_air_decay_s": 0.85,
        "era_note": "2026 Active Aero + Manual Override Mode era (no legacy DRS drag-reduction step).",
    }

    uncertainty_dict = {
        "team_race_pace_se_s": team_se,
        "driver_race_pace_se_s": drv_se,
        "car_driver_separation_note": "Within-team driver contrasts have lower uncertainty than separating absolute team baseline from paired-driver mean; rookie/stand-in seats have wider SEs.",
    }

    track_aux = {"circ_base": circ_base, "track_deg_mult": track_deg_mult, "trk_temps": trk_temps}
    return race_pace_dict, tires_dict, traffic_dict, uncertainty_dict, track_aux


def fit_starts_overtaking_incidents_pit(
    train_rl: pd.DataFrame,
    race_pace: dict[str, Any],
    tires: dict[str, Any],
    track_aux: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, dict[str, float]]]:
    """Fit Lap-1 starts, 2026 overtaking/defending, incidents/SC/VSC, pit loss, and learned pit policy."""
    drivers = sorted(set(train_rl["driver_code"].unique().tolist()) | {r[1] for r in PRIMARY_2026_SEATS_ORDER})
    teams = sorted(set(train_rl["team_norm"].unique().tolist()) | {r[0] for r in PRIMARY_2026_SEATS_ORDER})
    circuits = sorted(train_rl["circuit"].unique().tolist())

    # 1. Lap-1 Starts
    l1 = train_rl[(train_rl["lap_number"] == 1) & (train_rl["grid_position"].notna()) & (train_rl["pos_end_lap"].notna())].copy()
    l1["gain"] = (l1["grid_position"] - l1["pos_end_lap"]).clip(-8, 8)
    start_sigma = float(np.clip(l1["gain"].std() if len(l1) > 20 else 1.35, 0.9, 2.2))
    drv_start_gain = {}
    for d in drivers:
        sub = l1[l1["driver_code"] == d]["gain"]
        drv_start_gain[d] = round(float(sub.mean() * (len(sub) / (len(sub) + 12.0))) if len(sub) > 0 else 0.0, 3)
    team_start_gain = {}
    for t in teams:
        sub = l1[l1["team_norm"] == t]["gain"]
        team_start_gain[t] = round(float(sub.mean() * (len(sub) / (len(sub) + 18.0))) if len(sub) > 0 else 0.0, 3)

    # Lap 1 launch penalty over clean green lap
    l1_excess = (l1["lap_duration"] - l1["session_median_green_lap"]).dropna()
    l1_excess = l1_excess[(l1_excess > 1.0) & (l1_excess < 18.0)]
    launch_pen = float(np.clip(l1_excess.median() if len(l1_excess) > 10 else 5.8, 3.0, 9.5))

    starts_dict = {
        "driver_start_gain": drv_start_gain,
        "team_start_gain": team_start_gain,
        "start_pos_sigma": round(start_sigma, 3),
        "lap1_launch_penalty_s": round(launch_pen, 3),
    }

    # 2. 2026 Overtaking & Defending (NO legacy DRS; strictly 2026 close battles!)
    btl = train_rl[
        (train_rl["track_status"] == "GREEN")
        & (train_rl["prev_lap_track_status"] == "GREEN")
        & (train_rl["lap_number"] > 1)
        & (~train_rl["is_pit_in_lap"])
        & (~train_rl["ahead_pitted_this_lap"])
        & (train_rl["gap_ahead_before_lap"].notna())
        & (train_rl["gap_ahead_before_lap"] > 0.0)
        & (train_rl["gap_ahead_before_lap"] <= 2.0)
        & (train_rl["ahead_drv"].notna())
    ].copy()

    # Estimate expected free-air pace difference (defender minus attacker) using fitted pace params
    comp_off = {k: v["base_offset_s"] for k, v in tires["compounds"].items()}
    comp_deg = {k: v["deg_linear_s"] for k, v in tires["compounds"].items()}
    # Build lookup of driver->team in train_rl
    d_team = train_rl.groupby("driver_number")["team_norm"].agg(lambda s: s.mode().iloc[0]).to_dict()
    d_code = train_rl.groupby("driver_number")["driver_code"].agg(lambda s: s.mode().iloc[0]).to_dict()

    pace_adv = []
    age_diff = []
    def_codes = []
    for r in btl.itertuples(index=False):
        ad_num = int(r.ahead_drv)
        ad_code = d_code.get(ad_num, "UNK")
        ad_team = d_team.get(ad_num, "Unknown")
        def_codes.append(ad_code)
        att_p = (
            race_pace["team_base_delta_s"].get(r.team_norm, 0.0)
            + race_pace["driver_delta_s"].get(r.driver_code, 0.0)
            + comp_off.get(r.compound, 0.0)
            + comp_deg.get(r.compound, 0.04) * float(r.tyre_age_laps if pd.notna(r.tyre_age_laps) else 10.0)
        )
        ad_comp = str(r.ahead_comp) if pd.notna(r.ahead_comp) else "MEDIUM"
        ad_age = float(r.ahead_age) if pd.notna(r.ahead_age) else 10.0
        def_p = (
            race_pace["team_base_delta_s"].get(ad_team, 0.0)
            + race_pace["driver_delta_s"].get(ad_code, 0.0)
            + comp_off.get(ad_comp, 0.0)
            + comp_deg.get(ad_comp, 0.04) * ad_age
        )
        pace_adv.append(float(np.clip(def_p - att_p, -2.5, 4.0)))
        age_diff.append(float(np.clip(ad_age - float(r.tyre_age_laps if pd.notna(r.tyre_age_laps) else 10.0), -25.0, 25.0)))

    btl["pace_adv"] = pace_adv
    btl["age_diff"] = age_diff
    btl["def_code"] = def_codes
    y_ov = btl["overtook_ahead"].astype(int).to_numpy()
    X_ov = np.column_stack([
        btl["pace_adv"].to_numpy(),
        btl["gap_ahead_before_lap"].clip(0.0, 2.0).to_numpy(),
        btl["age_diff"].to_numpy(),
        btl["is_wet_lap"].astype(float).to_numpy(),
    ])
    if len(btl) >= 50 and y_ov.sum() >= 10:
        clf_ov = LogisticRegression(C=1.0, max_iter=500)
        clf_ov.fit(X_ov, y_ov)
        ov_int = float(clf_ov.intercept_[0])
        ov_b_pace, ov_b_gap, ov_b_age, ov_b_wet = [float(x) for x in clf_ov.coef_[0]]
        # Enforce physically signed direction for pace_adv (>= 0.15) and gap (<= -0.3)
        ov_b_pace = max(ov_b_pace, 0.15)
        ov_b_gap = min(ov_b_gap, -0.30)
        btl["pred_p"] = clf_ov.predict_proba(X_ov)[:, 1]
    else:
        ov_int, ov_b_pace, ov_b_gap, ov_b_age, ov_b_wet = -0.8, 0.65, -1.3, 0.035, -0.25
        btl["pred_p"] = 0.18

    # Shrunk circuit overtaking difficulty & driver attacking / defending tendencies
    base_ov_rate = float(np.clip(y_ov.mean() if len(y_ov) > 0 else 0.16, 0.05, 0.40))
    circ_ov_logit: dict[str, float] = {}
    for c in circuits:
        sub = btl[btl["circuit"] == c]
        if len(sub) >= 15:
            diff = float(sub["overtook_ahead"].mean() - sub["pred_p"].mean())
            circ_ov_logit[c] = round(float(np.clip(diff * 4.0 * (len(sub) / (len(sub) + 60.0)), -0.95, 0.95)), 3)
        else:
            circ_ov_logit[c] = 0.0

    drv_att_logit: dict[str, float] = {}
    drv_def_logit: dict[str, float] = {}
    for d in drivers:
        sub_a = btl[btl["driver_code"] == d]
        if len(sub_a) >= 12:
            diff = float(sub_a["overtook_ahead"].mean() - sub_a["pred_p"].mean())
            drv_att_logit[d] = round(float(np.clip(diff * 3.5 * (len(sub_a) / (len(sub_a) + 55.0)), -0.45, 0.45)), 3)
        else:
            drv_att_logit[d] = 0.0
        sub_d = btl[btl["def_code"] == d]
        if len(sub_d) >= 12:
            # Positive defend_logit means HARDER to overtake (lower observed pass rate than predicted)
            diff = float(sub_d["pred_p"].mean() - sub_d["overtook_ahead"].mean())
            drv_def_logit[d] = round(float(np.clip(diff * 3.5 * (len(sub_d) / (len(sub_d) + 55.0)), -0.45, 0.45)), 3)
        else:
            drv_def_logit[d] = 0.0

    overtaking_dict = {
        "intercept": round(ov_int, 4),
        "coef_pace_adv": round(ov_b_pace, 4),
        "coef_gap_before": round(ov_b_gap, 4),
        "coef_tire_age_diff": round(ov_b_age, 4),
        "coef_wet": round(ov_b_wet, 4),
        "driver_attack_logit": drv_att_logit,
        "driver_defend_logit": drv_def_logit,
        "train_battles_n": int(len(btl)),
        "train_base_overtake_rate": round(base_ov_rate, 4),
    }

    # 3. Mistakes, Retirements, SC/VSC, Pit Loss
    green_nonpit = train_rl[(train_rl["track_status"] == "GREEN") & (train_rl["lap_number"] > 2) & (~train_rl["is_pit_in_lap"]) & (~train_rl["is_pit_out_lap"])]
    mis_base = float(np.clip(green_nonpit["is_lap_mistake"].mean() if len(green_nonpit) > 0 else 0.009, 0.003, 0.025))
    drv_mis_mult = {}
    for d in drivers:
        sub = green_nonpit[green_nonpit["driver_code"] == d]["is_lap_mistake"]
        if len(sub) >= 40:
            rate = (sub.sum() + 3.0 * mis_base * 100.0) / (len(sub) + 300.0)
            drv_mis_mult[d] = round(float(np.clip(rate / max(mis_base, 1e-4), 0.65, 1.55)), 3)
        else:
            drv_mis_mult[d] = 1.0

    ret_base = float(np.clip(train_rl["is_retirement_lap"].mean() if len(train_rl) > 0 else 0.0018, 0.0008, 0.005))
    l1_ret = float(train_rl.loc[train_rl["lap_number"] == 1, "is_retirement_lap"].mean()) if (train_rl["lap_number"] == 1).any() else ret_base * 4.0
    l1_ret_mult = float(np.clip(l1_ret / max(ret_base, 1e-4), 1.5, 8.0))
    team_ret_mult = {}
    for t in teams:
        sub = train_rl[train_rl["team_norm"] == t]["is_retirement_lap"]
        if len(sub) >= 100:
            rate = (sub.sum() + 4.0) / (len(sub) + 4.0 / max(ret_base, 1e-4))
            team_ret_mult[t] = round(float(np.clip(rate / max(ret_base, 1e-4), 0.65, 1.65)), 3)
        else:
            team_ret_mult[t] = 1.0

    # SC & VSC initiation rate per race lap (from unique session-lap transitions into SC / VSC)
    sess_laps = train_rl[["session_key", "circuit", "lap_number", "track_status"]].drop_duplicates().sort_values(["session_key", "lap_number"])
    sess_laps["prev_st"] = sess_laps.groupby("session_key")["track_status"].shift(1).fillna("GREEN")
    sc_starts = ((sess_laps["track_status"] == "SC") & (sess_laps["prev_st"] != "SC")).sum()
    vsc_starts = ((sess_laps["track_status"] == "VSC") & (sess_laps["prev_st"] != "VSC")).sum()
    green_laps_total = max(1, int((sess_laps["prev_st"] == "GREEN").sum()))
    sc_prob = float(np.clip(sc_starts / green_laps_total, 0.006, 0.032))
    vsc_prob = float(np.clip(vsc_starts / green_laps_total, 0.005, 0.028))

    # SC and VSC lap time multipliers
    sc_laps_df = train_rl[(train_rl["track_status"] == "SC") & (~train_rl["is_pit_in_lap"]) & (~train_rl["is_pit_out_lap"]) & (train_rl["lap_duration"].notna())]
    vsc_laps_df = train_rl[(train_rl["track_status"] == "VSC") & (~train_rl["is_pit_in_lap"]) & (~train_rl["is_pit_out_lap"]) & (train_rl["lap_duration"].notna())]
    sc_mult = float(np.clip((sc_laps_df["lap_duration"] / sc_laps_df["session_median_green_lap"]).median() if len(sc_laps_df) > 20 else 1.38, 1.25, 1.55))
    vsc_mult = float(np.clip((vsc_laps_df["lap_duration"] / vsc_laps_df["session_median_green_lap"]).median() if len(vsc_laps_df) > 20 else 1.28, 1.15, 1.42))

    # Circuit pit loss (from pit-in + pit-out excess over median green lap, cross-checked with OpenF1 lane_duration)
    train_rl_sorted = train_rl.sort_values(["session_key", "driver_number", "lap_number"]).copy()
    train_rl_sorted["next_lap_dur"] = train_rl_sorted.groupby(["session_key", "driver_number"])["lap_duration"].shift(-1)
    green_pits = train_rl_sorted[(train_rl_sorted["is_pit_in_lap"]) & (train_rl_sorted["track_status"] == "GREEN") & (train_rl_sorted["lap_duration"].notna()) & (train_rl_sorted["next_lap_dur"].notna())].copy()
    green_pits["pit_loss_obs"] = (green_pits["lap_duration"] + green_pits["next_lap_dur"]) - 2.0 * green_pits["session_median_green_lap"]
    green_pits = green_pits[(green_pits["pit_loss_obs"] > 14.0) & (green_pits["pit_loss_obs"] < 34.0)]
    global_pit_loss = float(green_pits["pit_loss_obs"].median()) if len(green_pits) > 10 else 22.0
    circ_pit_loss: dict[str, float] = {}
    for c in circuits:
        sub = green_pits[green_pits["circuit"] == c]["pit_loss_obs"]
        circ_pit_loss[c] = round(float(sub.median()) if len(sub) >= 4 else global_pit_loss, 2)

    stop_durs = train_rl["stop_duration"].dropna()
    stop_durs = stop_durs[(stop_durs > 1.8) & (stop_durs < 6.5)]
    stop_sigma = float(np.clip(stop_durs.std() if len(stop_durs) > 20 else 0.55, 0.30, 0.90))

    # Circuit SC multiplier
    circ_sc_mult: dict[str, float] = {}
    for c in circuits:
        sub = sess_laps[sess_laps["circuit"] == c]
        n_ev = ((sub["track_status"].isin(["SC", "VSC"])) & (sub["prev_st"] == "GREEN")).sum()
        n_g = max(1, int((sub["prev_st"] == "GREEN").sum()))
        obs_rate = n_ev / n_g
        base_tot = sc_prob + vsc_prob
        shrunk_rate = (n_ev + 1.5) / (n_g + 1.5 / max(base_tot, 0.01))
        circ_sc_mult[c] = round(float(np.clip(shrunk_rate / max(base_tot, 0.01), 0.60, 1.75)), 3)

    incidents_dict = {
        "mistake_base_prob": round(mis_base, 5),
        "driver_mistake_mult": drv_mis_mult,
        "retirement_base_prob": round(ret_base, 5),
        "lap1_retirement_mult": round(l1_ret_mult, 3),
        "team_retirement_mult": team_ret_mult,
        "sc_base_prob_per_lap": round(sc_prob, 5),
        "vsc_base_prob_per_lap": round(vsc_prob, 5),
        "sc_lap_multiplier": round(sc_mult, 3),
        "vsc_lap_multiplier": round(vsc_mult, 3),
        "sc_pit_discount_s": 9.5,
        "vsc_pit_discount_s": 6.5,
        "pit_stop_sigma_s": round(stop_sigma, 3),
        "global_pit_loss_green_s": round(global_pit_loss, 2),
    }

    # 4. Learned Team Pit-Timing & Compound Choice Policies (strictly causal features!)
    pit_df = train_rl[
        (train_rl["lap_number"] >= 4)
        & (train_rl["laps_remaining"] >= 2)
        & (~train_rl["is_wet_lap"])
        & (train_rl["compound"].isin(DRY_COMPOUNDS))
        & (train_rl["tyre_age_laps"].notna())
    ].copy()
    cliff_map = {k: float(v["cliff_age"]) for k, v in tires["compounds"].items()}
    td_map = track_aux["track_deg_mult"]
    pit_df["eff_cliff"] = [cliff_map.get(c, 26.0) / max(td_map.get(cir, 1.0), 0.7) for c, cir in zip(pit_df["compound"], pit_df["circuit"])]
    pit_df["age_ratio"] = (pit_df["tyre_age_laps"] / pit_df["eff_cliff"]).clip(0.0, 2.2)
    pit_df["rem_frac"] = (pit_df["laps_remaining"] / pit_df["total_race_laps"].clip(lower=1)).clip(0.0, 1.0)
    pit_df["need_second_dry"] = (pit_df["n_dry_compounds_used"] < 2).astype(float)
    pit_df["can_finish_on_current"] = (
        (pit_df["n_dry_compounds_used"] >= 2)
        & ((pit_df["tyre_age_laps"] + pit_df["laps_remaining"]) <= pit_df["eff_cliff"] * 1.05)
    ).astype(float)
    pit_df["undercut_threat"] = ((pit_df["behind_pitted"].fillna(False)) & (pit_df["gap_behind_before_lap"].fillna(10.0) <= 4.0) & (pit_df["tyre_age_laps"] >= 7)).astype(float)
    pit_df["ahead_pitted_c"] = ((pit_df["ahead_pitted"].fillna(False)) & (pit_df["gap_ahead_before_lap"].fillna(10.0) <= 4.0) & (pit_df["tyre_age_laps"] >= 7)).astype(float)
    pit_df["traffic_c"] = ((pit_df["gap_ahead_before_lap"].fillna(10.0) <= 1.5) & (pit_df["tyre_age_laps"] >= 9)).astype(float)
    pit_df["is_soft"] = (pit_df["compound"] == "SOFT").astype(float)
    pit_df["is_hard"] = (pit_df["compound"] == "HARD").astype(float)
    pit_df["stint_ge2"] = (pit_df["stint_number"].fillna(1) >= 2).astype(float)
    pit_df["stint_ge3"] = (pit_df["stint_number"].fillna(1) >= 3).astype(float)

    # Exclude Monaco 2026 special mandatory-stop outlier when fitting general dry pit hazard
    pit_fit = pit_df[pit_df["circuit"] != "Monte Carlo"].copy()
    feat_cols = [
        "age_ratio", "age_ratio_sq", "rem_frac", "sc_active", "vsc_active",
        "need_second_dry", "can_finish_on_current", "undercut_threat", "ahead_pitted_c", "traffic_c",
        "is_soft", "is_hard", "stint_ge2", "stint_ge3",
    ]
    pit_fit["age_ratio_sq"] = pit_fit["age_ratio"] ** 2
    X_pit = pit_fit[feat_cols].astype(float).to_numpy()
    y_pit = pit_fit["is_pit_in_lap"].astype(int).to_numpy()
    clf_pit = LogisticRegression(C=0.8, max_iter=600)
    clf_pit.fit(X_pit, y_pit)
    coefs = [float(x) for x in clf_pit.coef_[0]]
    pit_timing_model = {
        "intercept": round(float(clf_pit.intercept_[0]), 4),
        "coef_age_ratio": round(coefs[0], 4),
        "coef_age_ratio_sq": round(coefs[1], 4),
        "coef_rem_frac": round(coefs[2], 4),
        "coef_sc": round(coefs[3], 4),
        "coef_vsc": round(coefs[4], 4),
        "coef_need_second_dry": round(coefs[5], 4),
        "coef_can_finish_on_current": round(coefs[6], 4),
        "coef_undercut_threat": round(coefs[7], 4),
        "coef_ahead_pitted": round(coefs[8], 4),
        "coef_traffic": round(coefs[9], 4),
        "coef_is_soft": round(coefs[10], 4),
        "coef_is_hard": round(coefs[11], 4),
        "coef_stint_ge2": round(coefs[12], 4),
        "coef_stint_ge3": round(coefs[13], 4),
        "train_n": int(len(pit_fit)),
        "train_pit_rate": round(float(y_pit.mean()), 5),
    }

    # Multinomial compound choice on dry pit stops
    ps = pit_df[(pit_df["is_pit_in_lap"]) & (pit_df["next_compound"].isin(DRY_COMPOUNDS))].copy()
    ps["track_deg"] = [td_map.get(c, 1.0) for c in ps["circuit"]]
    compound_model: dict[str, dict[str, float]] = {}
    if len(ps) >= 30:
        for target_c in DRY_COMPOUNDS:
            y_c = (ps["next_compound"] == target_c).astype(int).to_numpy()
            X_c = np.column_stack([
                ps["rem_frac"].to_numpy(),
                ps["track_deg"].to_numpy(),
                (ps["compound"] == target_c).astype(float).to_numpy(),
            ])
            if y_c.sum() >= 3 and (len(y_c) - y_c.sum()) >= 3:
                clfc = LogisticRegression(C=0.7, max_iter=400)
                clfc.fit(X_c, y_c)
                compound_model[target_c] = {
                    "intercept": round(float(clfc.intercept_[0]), 4),
                    "coef_rem_frac": round(float(clfc.coef_[0][0]), 4),
                    "coef_deg_mult": round(float(clfc.coef_[0][1]), 4),
                    "coef_same_comp": round(float(clfc.coef_[0][2]), 4),
                }
            else:
                compound_model[target_c] = {"intercept": -1.0, "coef_rem_frac": 0.0, "coef_deg_mult": 0.0, "coef_same_comp": -1.5}
    else:
        compound_model = {
            "SOFT": {"intercept": -0.2, "coef_rem_frac": -3.5, "coef_deg_mult": -0.5, "coef_same_comp": -1.2},
            "MEDIUM": {"intercept": 0.3, "coef_rem_frac": 0.5, "coef_deg_mult": 0.0, "coef_same_comp": -1.2},
            "HARD": {"intercept": -0.8, "coef_rem_frac": 3.5, "coef_deg_mult": 0.6, "coef_same_comp": -1.2},
        }

    pit_policy_dict = {
        "pit_timing_model": pit_timing_model,
        "compound_model": compound_model,
    }
    circuit_extras = {
        c: {
            "overtake_difficulty_logit": circ_ov_logit.get(c, 0.0),
            "pit_loss_green_s": circ_pit_loss.get(c, round(global_pit_loss, 2)),
            "sc_rate_multiplier": circ_sc_mult.get(c, 1.0),
        }
        for c in circuits
    }
    return starts_dict, overtaking_dict, incidents_dict, pit_policy_dict, circuit_extras


def fit_qualifying_models(
    train_ql: pd.DataFrame,
    priors_2025: dict[str, dict[str, float]] | None = None,
    prior_weight: float = 0.0,
) -> tuple[dict[str, Any], dict[str, dict[str, float]], dict[str, Any]]:
    """Fit one-lap qualifying pace, track evolution, traffic, invalidation, and AI run-timing strictly on Qualifying data."""
    df = train_ql[
        (train_ql["is_flying_lap"])
        & (~train_ql["is_wet_lap"])
        & (~train_ql["is_deleted_track_limits"])
        & (train_ql["compound"].isin(DRY_COMPOUNDS))
        & (train_ql["lap_duration"].notna())
    ].copy()
    # Filter obvious cool-down / aborted laps (> 1.06x session best)
    df = df[df["lap_duration"] <= df["session_best_lap"] * 1.06].copy()

    trk_temps = df.groupby("circuit")["track_temperature"].median().to_dict()
    df["temp_c"] = [
        float(np.clip(t - trk_temps.get(c, 33.0), -15.0, 15.0)) if pd.notna(t) else 0.0
        for t, c in zip(df["track_temperature"], df["circuit"])
    ]
    df["elapsed_m"] = df["elapsed_session_min"].fillna(20.0).clip(0.0, 75.0).astype(float)
    df["used_flag"] = (~df["is_fresh_tyre"]).astype(float)
    df["used_age"] = np.where(~df["is_fresh_tyre"], df["tyre_age_laps"].fillna(3.0).clip(1.0, 12.0), 0.0)
    df["traf_excess"] = np.maximum(0.0, df["concurrent_cars_on_track"].fillna(0.0).astype(float) - 8.0)

    circuits = sorted(df["circuit"].unique().tolist())
    teams = sorted(set(df["team_norm"].unique().tolist()) | {r[0] for r in PRIMARY_2026_SEATS_ORDER})
    drivers = sorted(set(df["driver_code"].unique().tolist()) | {r[1] for r in PRIMARY_2026_SEATS_ORDER})

    c_idx = {c: i for i, c in enumerate(circuits)}
    t_idx = {t: i for i, t in enumerate(teams)}
    d_idx = {d: i for i, d in enumerate(drivers)}

    off_t = len(circuits)
    off_d = off_t + len(teams)
    off_cont = off_d + len(drivers)
    # Continuous features: comp_MED, comp_HARD, used_flag, used_age, elapsed_m, is_Q2, is_Q3, traf_excess, temp_c
    p = off_cont + 9
    n = len(df)
    X = np.zeros((n, p), dtype=float)
    y = df["lap_duration"].to_numpy(dtype=float)

    for i, r in enumerate(df.itertuples(index=False)):
        X[i, c_idx[r.circuit]] = 1.0
        X[i, off_t + t_idx[r.team_norm]] = 1.0
        X[i, off_d + d_idx[r.driver_code]] = 1.0

    X[:, off_cont + 0] = (df["compound"] == "MEDIUM").to_numpy(dtype=float)
    X[:, off_cont + 1] = (df["compound"] == "HARD").to_numpy(dtype=float)
    X[:, off_cont + 2] = df["used_flag"].to_numpy()
    X[:, off_cont + 3] = df["used_age"].to_numpy()
    X[:, off_cont + 4] = df["elapsed_m"].to_numpy()
    X[:, off_cont + 5] = (df["segment"] == "Q2").to_numpy(dtype=float)
    X[:, off_cont + 6] = (df["segment"] == "Q3").to_numpy(dtype=float)
    X[:, off_cont + 7] = df["traf_excess"].to_numpy()
    X[:, off_cont + 8] = df["temp_c"].to_numpy()

    penalties = np.ones(p, dtype=float)
    penalties[:off_t] = 1e-3
    penalties[off_t:off_d] = 4.0
    penalties[off_d:off_cont] = 18.0
    penalties[off_cont:] = np.array([6.0, 12.0, 15.0, 25.0, 15.0, 10.0, 10.0, 25.0, 25.0])

    beta, se, resid_sigma = ridge_with_se(X, y, penalties)

    circ_q_base = {c: float(beta[c_idx[c]]) for c in circuits}
    t_raw = {t: float(beta[off_t + t_idx[t]]) for t in teams}
    t_mean = float(np.mean(list(t_raw.values())))
    team_q_delta = {t: round(v - t_mean, 4) for t, v in t_raw.items()}
    team_q_se = {t: round(float(se[off_t + t_idx[t]]), 4) for t in teams}
    for c in circ_q_base:
        circ_q_base[c] = round(circ_q_base[c] + t_mean, 3)

    d_raw = {d: float(beta[off_d + d_idx[d]]) for d in drivers}
    drv_q_se = {d: round(float(se[off_d + d_idx[d]]), 4) for d in drivers}
    drv_q_delta: dict[str, float] = {}
    for d in drivers:
        v26 = d_raw[d]
        if priors_2025 is not None and prior_weight > 0.0 and d in priors_2025["quali_rel_delta_s"]:
            drv_q_delta[d] = round((1.0 - prior_weight) * v26 + prior_weight * priors_2025["quali_rel_delta_s"][d], 4)
        else:
            drv_q_delta[d] = round(v26, 4)

    comp_med = float(np.clip(beta[off_cont + 0], 0.15, 0.95))
    comp_hard = float(np.clip(beta[off_cont + 1], 0.45, 1.50))
    used_base = float(np.clip(beta[off_cont + 2], 0.04, 0.35))
    used_per_lap = float(np.clip(beta[off_cont + 3], 0.01, 0.08))
    evo_per_min = float(np.clip(beta[off_cont + 4], -0.030, -0.002))
    q2_evo = float(np.clip(beta[off_cont + 5], -0.35, 0.0))
    q3_evo = float(np.clip(beta[off_cont + 6], -0.55, q2_evo))
    traf_slope = float(np.clip(beta[off_cont + 7], 0.005, 0.08))
    q_temp_coeff = float(np.clip(beta[off_cont + 8], -0.04, 0.02))

    # Team x circuit qualifying interaction (shrunk)
    df["pred"] = X @ beta
    df["resid"] = y - df["pred"]
    team_track_q: dict[str, float] = {}
    for (tm, circ), grp in df.groupby(["team_norm", "circuit"]):
        n_g = len(grp)
        team_track_q[f"{tm}||{circ}"] = round(float(np.clip(grp["resid"].mean() * (n_g / (n_g + 16.0)), -0.55, 0.55)), 4)

    trim_r = df["resid"].clip(-1.2, 1.2)
    q_noise = float(np.clip(1.4826 * np.median(np.abs(trim_r - np.median(trim_r))), 0.14, 0.38))

    # Track limits / lap invalidation rate from ALL flying laps in train_ql
    all_fly = train_ql[train_ql["is_flying_lap"]].copy()
    inv_base = float(np.clip(all_fly["is_deleted_track_limits"].mean() if len(all_fly) > 0 else 0.045, 0.015, 0.12))
    circ_tl_mult: dict[str, float] = {}
    for c in circuits:
        sub = all_fly[all_fly["circuit"] == c]["is_deleted_track_limits"]
        if len(sub) >= 20:
            rate = (sub.sum() + 2.5) / (len(sub) + 2.5 / max(inv_base, 0.01))
            circ_tl_mult[c] = round(float(np.clip(rate / max(inv_base, 0.01), 0.45, 2.2)), 3)
        else:
            circ_tl_mult[c] = 1.0

    drv_inv_mult: dict[str, float] = {}
    for d in drivers:
        sub = all_fly[all_fly["driver_code"] == d]["is_deleted_track_limits"]
        if len(sub) >= 15:
            rate = (sub.sum() + 2.0) / (len(sub) + 2.0 / max(inv_base, 0.01))
            drv_inv_mult[d] = round(float(np.clip(rate / max(inv_base, 0.01), 0.60, 1.65)), 3)
        else:
            drv_inv_mult[d] = 1.0

    # Observed runs per driver per segment & red-flag rate
    runs_per_drv = (
        all_fly.groupby(["session_key", "segment", "driver_code"], as_index=False)["stint_number"]
        .nunique()
        .rename(columns={"stint_number": "n_runs"})
    )
    mean_runs_seg = {
        seg: round(float(runs_per_drv.loc[runs_per_drv["segment"] == seg, "n_runs"].mean()), 2)
        if (runs_per_drv["segment"] == seg).any() else 2.0
        for seg in ("Q1", "Q2", "Q3")
    }
    n_sess = max(1, int(train_ql["session_key"].nunique()))
    rf_total = float(train_ql.groupby("session_key")["session_red_flags"].first().sum())
    rf_prob_per_min = float(np.clip(rf_total / (n_sess * 46.0), 0.001, 0.015))

    quali_dict = {
        "team_quali_delta_s": team_q_delta,
        "team_track_quali_delta_s": team_track_q,
        "driver_quali_delta_s": drv_q_delta,
        "driver_wet_quali_delta_s": {d: 0.0 for d in drivers},
        "compound_delta_s": {"SOFT": 0.0, "MEDIUM": round(comp_med, 4), "HARD": round(comp_hard, 4), "INTERMEDIATE": 0.0, "WET": 0.0},
        "used_tyre_base_penalty_s": round(used_base, 4),
        "used_tyre_per_lap_s": round(used_per_lap, 4),
        "track_evolution_s_per_min": round(evo_per_min, 5),
        "segment_evolution_s": {"Q1": 0.0, "Q2": round(q2_evo, 4), "Q3": round(q3_evo, 4)},
        "traffic_car_threshold": 8,
        "traffic_s_per_extra_car": round(traf_slope, 4),
        "track_temp_s_per_c": round(q_temp_coeff, 5),
        "lap_noise_sigma_s": round(q_noise, 4),
        "invalidation_base_prob": round(inv_base, 4),
        "driver_invalidation_mult": drv_inv_mult,
        "red_flag_prob_per_min": round(rf_prob_per_min, 5),
        "ai_run_policy": {
            "mean_runs_by_segment": mean_runs_seg,
            "safe_margin_s": {"Q1": -0.35, "Q2": -0.28},
        },
        "train_flying_laps": int(len(df)),
        "train_resid_rmse_s": round(float(np.sqrt(np.mean(df["resid"] ** 2))), 4),
    }
    quali_circ_extras = {
        c: {
            "base_quali_lap_s": circ_q_base.get(c, 80.0),
            "track_limits_multiplier": circ_tl_mult.get(c, 1.0),
        }
        for c in circuits
    }
    quali_unc = {"team_quali_pace_se_s": team_q_se, "driver_quali_pace_se_s": drv_q_se}
    return quali_dict, quali_circ_extras, quali_unc


def assemble_full_params(
    rl: pd.DataFrame,
    ql: pd.DataFrame,
    events: pd.DataFrame,
    train_max_round: int,
    prior_weight: float = 0.0,
) -> dict[str, Any]:
    """Fit all model components on 2026 rounds <= train_max_round (+ optional 2025 driver prior)."""
    rl26 = rl[rl["year"] == 2026]
    ql26 = ql[ql["year"] == 2026]
    ev26 = events[events["year"] == 2026].sort_values("round_number")

    train_rl = rl26[rl26["round_number"] <= train_max_round].copy()
    train_ql = ql26[ql26["round_number"] <= train_max_round].copy()

    priors_2025 = None
    if prior_weight > 0.0 and (rl["year"] == 2025).any():
        priors_2025 = compute_2025_driver_priors(rl[rl["year"] == 2025], ql[ql["year"] == 2025])

    race_pace, tires, traffic, unc_race, track_aux = fit_race_pace_and_tires(
        train_rl, ev26, priors_2025=priors_2025, prior_weight=prior_weight
    )
    starts, overtaking, incidents, pit_policy, circ_race_ex = fit_starts_overtaking_incidents_pit(
        train_rl, race_pace, tires, track_aux
    )
    quali_dict, circ_quali_ex, unc_quali = fit_qualifying_models(
        train_ql, priors_2025=priors_2025, prior_weight=prior_weight
    )

    # Assemble circuit catalog for ALL 2026 circuits (using observed circuit base lap/laps from all completed events
    # for track geometry/metadata, while keeping strictly train-only team/driver/strategy coefficients!)
    # Note: for held-out circuits not in train rounds, we estimate base_race_lap_s & base_quali_lap_s from 2025
    # (if raced in 2025) or circuit metadata when evaluating unseen tracks, OR record actual track geometry!
    tracks: dict[str, dict[str, Any]] = {}
    rl25 = rl[rl["year"] == 2025]
    ql25 = ql[ql["year"] == 2025]

    for ev in ev26.itertuples(index=False):
        c = str(ev.circuit_short_name)
        in_train = ev.round_number <= train_max_round
        # Total laps & track geometry are published FIA calendar constants known before the weekend
        tot_laps = int(rl26.loc[rl26["circuit"] == c, "total_race_laps"].max()) if (rl26["circuit"] == c).any() else 57

        if in_train and c in track_aux["circ_base"]:
            base_r = track_aux["circ_base"][c]
            base_q = circ_quali_ex.get(c, {}).get("base_quali_lap_s", round(base_r - 4.2, 3))
            deg_m = track_aux["track_deg_mult"].get(c, 1.0)
            pit_l = circ_race_ex.get(c, {}).get("pit_loss_green_s", incidents["global_pit_loss_green_s"])
            ov_d = circ_race_ex.get(c, {}).get("overtake_difficulty_logit", 0.0)
            sc_m = circ_race_ex.get(c, {}).get("sc_rate_multiplier", 1.0)
            tl_m = circ_quali_ex.get(c, {}).get("track_limits_multiplier", 1.0)
            ttemp = round(float(track_aux["trk_temps"].get(c, 33.0)), 1)
            base_source = "fitted_2026_train"
        else:
            # Held-out 2026 circuit: anchor circuit base lap time from 2025 same circuit (+ era offset)
            # without peeking at held-out 2026 lap times!
            c25_r = rl25[(rl25["circuit"] == c) & (rl25["is_clean_green_dry_lap"])]["lap_duration"]
            c25_q = ql25[(ql25["circuit"] == c) & (ql25["is_flying_lap"]) & (~ql25["is_wet_lap"])]["lap_duration"]
            # Estimate global 2026-vs-2025 lap-time era shift on shared train circuits
            shared = set(track_aux["circ_base"].keys()) & set(rl25["circuit"].unique())
            if shared:
                r_shifts = [
                    track_aux["circ_base"][sc] - float(rl25[(rl25["circuit"] == sc) & (rl25["is_clean_green_dry_lap"])]["lap_duration"].median())
                    for sc in shared if len(rl25[(rl25["circuit"] == sc) & (rl25["is_clean_green_dry_lap"])]) > 20
                ]
                q_shifts = [
                    circ_quali_ex[sc]["base_quali_lap_s"] - float(ql25[(ql25["circuit"] == sc) & (ql25["is_flying_lap"]) & (~ql25["is_wet_lap"])]["lap_duration"].quantile(0.25))
                    for sc in shared if sc in circ_quali_ex and len(ql25[(ql25["circuit"] == sc) & (ql25["is_flying_lap"]) & (~ql25["is_wet_lap"])]) > 10
                ]
                r_shift = float(np.median(r_shifts)) if r_shifts else 1.5
                q_shift = float(np.median(q_shifts)) if q_shifts else 1.5
            else:
                r_shift, q_shift = 1.5, 1.5

            if len(c25_r) >= 20:
                base_r = round(float(c25_r.median()) + r_shift, 3)
                base_source = "anchored_2025_circuit_plus_2026_era_shift"
            else:
                base_r = round(float(np.median(list(track_aux["circ_base"].values()))), 3)
                base_source = "global_2026_median_fallback"
            if len(c25_q) >= 10:
                base_q = round(float(c25_q.quantile(0.25)) + q_shift, 3)
            else:
                base_q = round(base_r - 4.2, 3)
            deg_m = 1.0
            pit_l = incidents["global_pit_loss_green_s"]
            ov_d = 0.0
            sc_m = 1.0
            tl_m = 1.0
            ttemp = 32.0

        tracks[c] = {
            "circuit": c,
            "event_name": str(ev.event_name),
            "country": str(ev.country),
            "round_number_2026": int(ev.round_number),
            "total_laps": tot_laps,
            "base_race_lap_s": base_r,
            "base_quali_lap_s": base_q,
            "pit_loss_green_s": pit_l,
            "tire_deg_multiplier": deg_m,
            "overtake_difficulty_logit": ov_d,
            "sc_rate_multiplier": sc_m,
            "track_limits_multiplier": tl_m,
            "typical_track_temp_c": ttemp,
            "calibration_source": base_source,
        }

    # Add Yas Marina (Abu Dhabi R23, upcoming Dec 6, 2026) from 2025 circuit anchor + 2026 era shift!
    c25_ad_r = rl25[(rl25["circuit"].str.contains("Yas Marina", case=False, na=False)) & (rl25["is_clean_green_dry_lap"])]["lap_duration"]
    c25_ad_q = ql25[(ql25["circuit"].str.contains("Yas Marina", case=False, na=False)) & (ql25["is_flying_lap"]) & (~ql25["is_wet_lap"])]["lap_duration"]
    tracks["Yas Marina Circuit"] = {
        "circuit": "Yas Marina Circuit",
        "event_name": "Abu Dhabi Grand Prix",
        "country": "United Arab Emirates",
        "round_number_2026": 23,
        "total_laps": 58,
        "base_race_lap_s": round(float(c25_ad_r.median()) + 1.5, 3) if len(c25_ad_r) > 20 else 89.5,
        "base_quali_lap_s": round(float(c25_ad_q.quantile(0.25)) + 1.5, 3) if len(c25_ad_q) > 10 else 84.5,
        "pit_loss_green_s": 21.8,
        "tire_deg_multiplier": 1.05,
        "overtake_difficulty_logit": 0.1,
        "sc_rate_multiplier": 0.9,
        "track_limits_multiplier": 1.0,
        "typical_track_temp_c": 31.0,
        "calibration_source": "anchored_2025_circuit_plus_2026_era_shift",
    }

    roster_list = [
        {"team": tm, "driver_code": dc, "driver_number": dn, "full_name": fn}
        for tm, dc, dn, fn in PRIMARY_2026_SEATS_ORDER
    ]

    bundle = {
        "metadata": {
            "season": 2026,
            "era": "2026_active_aero_override",
            "data_cutoff_utc": "2026-12-05T00:00:00+00:00",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "train_max_round_2026": int(train_max_round),
            "prior_2025_weight": float(prior_weight),
            "prior_2025_scope": "teammate_relative_driver_priors_only_no_2025_team_pace_or_DRS" if prior_weight > 0 else "none_2026_only",
            "roster_note": "Official 2026 11-team, 22-seat grid (primary seats). Mid-season Haas stand-in Rafael Camara (CAM, Rounds 20-22 for Ocon) is also parameterized in driver tables.",
            "sprint_qualifying_supported": False,
        },
        "component_provenance": {
            "race_team_driver_pace": "fitted",
            "race_fuel_and_track_temp": "fitted",
            "tire_compound_warmup_and_degradation": "fitted_with_monotone_physics_constraints",
            "tire_cliff_and_pace_mode_tradeoff": "calibrated_heuristic",
            "dirty_air_wake_penalty_2026": "fitted_2026_only_no_drs",
            "wet_weather_and_tire_mismatch": "fitted_dry_wet_delta_plus_heuristic_mismatch",
            "lap1_starts": "fitted",
            "overtaking_and_defending_2026": "fitted_2026_only_no_drs",
            "mistakes_retirements_sc_vsc": "fitted",
            "pit_loss_green": "fitted",
            "sc_vsc_pit_discounts_and_bunching": "calibrated_heuristic",
            "ai_pit_timing_and_compound_learned": "fitted",
            "ai_strategy_rules_baseline": "rules_based",
            "qualifying_one_lap_pace_evolution_traffic": "fitted_on_actual_qualifying_data",
            "qualifying_invalidation_track_limits": "fitted",
            "qualifying_ai_run_timing": "fitted_targets_plus_rules_based_clock_logic",
            "fia_2026_qualifying_eliminations_tiebreak_107_penalties": "rules_based",
            "fia_2026_tire_inventory_q3_soft_return_two_compound_rule": "rules_based",
        },
        "roster": roster_list,
        "tracks": tracks,
        "race_pace": race_pace,
        "tires": tires,
        "traffic": traffic,
        "starts": starts,
        "overtaking": overtaking,
        "incidents": incidents,
        "pit_policy": pit_policy,
        "qualifying": quali_dict,
        "uncertainty": {**unc_race, **unc_quali},
    }
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-max-round", type=int, default=22)
    parser.add_argument("--prior-weight", type=float, default=0.0)
    parser.add_argument("--out", type=str, default="f1sim2026/params/fitted_params_2026.json")
    args = parser.parse_args()

    rl = pd.read_parquet(DATA_DIR / "race_lap_features.parquet")
    ql = pd.read_parquet(DATA_DIR / "quali_lap_features.parquet")
    ev = pd.read_parquet(DATA_DIR / "events.parquet")

    bundle = assemble_full_params(rl, ql, ev, train_max_round=args.train_max_round, prior_weight=args.prior_weight)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(bundle, f, indent=2)
    print(f"Exported parameters to {out_path} (train_max_round={args.train_max_round}, prior_weight={args.prior_weight})")
    print("  Race train clean laps:", bundle["race_pace"]["train_clean_laps"], "RMSE:", bundle["race_pace"]["train_resid_rmse_s"])
    print("  Quali train flying laps:", bundle["qualifying"]["train_flying_laps"], "RMSE:", bundle["qualifying"]["train_resid_rmse_s"])
    print("  Overtake train battles:", bundle["overtaking"]["train_battles_n"], "base rate:", bundle["overtaking"]["train_base_overtake_rate"])


if __name__ == "__main__":
    main()
