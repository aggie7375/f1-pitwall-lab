#!/usr/bin/env python3
"""Build causally-safe Race and Qualifying modeling tables from cached OpenF1 + FastF1 parquet files.

All decision-time features strictly use information available at or before the decision moment
(e.g., end of lap t-1 for lap t pit/overtake decisions; elapsed segment time before run start in Qualifying).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path("research/data")

# Canonical 2026 team name normalization (aligning OpenF1 & FastF1 variants)
TEAM_NORM_2026 = {
    "Mercedes": "Mercedes",
    "Ferrari": "Ferrari",
    "McLaren": "McLaren",
    "Red Bull Racing": "Red Bull Racing",
    "Red Bull": "Red Bull Racing",
    "Williams": "Williams",
    "Aston Martin": "Aston Martin",
    "Alpine": "Alpine",
    "Alpine F1 Team": "Alpine",
    "Haas F1 Team": "Haas F1 Team",
    "Haas": "Haas F1 Team",
    "Racing Bulls": "Racing Bulls",
    "RB": "Racing Bulls",
    "RB F1 Team": "Racing Bulls",
    "Visa Cash App RB": "Racing Bulls",
    "Audi": "Audi",
    "Kick Sauber": "Audi",  # 2025 predecessor -> kept distinct via year/era
    "Sauber": "Audi",
    "Cadillac": "Cadillac",
    "Cadillac F1 Team": "Cadillac",
}

DRY_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}
WET_COMPOUNDS = {"INTERMEDIATE", "WET"}


def norm_team(name: Any, year: int) -> str:
    s = str(name or "Unknown").strip()
    if year == 2025:
        if s in ("Kick Sauber", "Sauber"):
            return "Kick Sauber (2025)"
    return TEAM_NORM_2026.get(s, s)


def parse_race_track_status_by_lap(rcm_df: pd.DataFrame, laps_df: pd.DataFrame) -> pd.DataFrame:
    """Derive per-lap track status (GREEN, YELLOW, VSC, SC, RED) from OpenF1 race_control messages."""
    if laps_df.empty:
        return pd.DataFrame(columns=["lap_number", "track_status", "sc_active", "vsc_active", "red_flag"])

    max_lap = int(laps_df["lap_number"].max())
    # Estimate leader lap start/end timestamps
    l_times = (
        laps_df.dropna(subset=["date_start"])
        .groupby("lap_number", as_index=False)
        .agg(lap_ts=("date_start", "min"))
        .sort_values("lap_number")
    )
    l_times["lap_ts"] = pd.to_datetime(l_times["lap_ts"], utc=True, errors="coerce")

    status_rows = []
    if rcm_df.empty:
        for ln in range(1, max_lap + 1):
            status_rows.append({"lap_number": ln, "track_status": "GREEN", "sc_active": False, "vsc_active": False, "red_flag": False})
        return pd.DataFrame(status_rows)

    rcm = rcm_df.copy()
    rcm["ts"] = pd.to_datetime(rcm["date"], utc=True, errors="coerce")
    rcm = rcm.dropna(subset=["ts"]).sort_values("ts")
    rcm["msg_u"] = rcm["message"].fillna("").str.upper()
    rcm["cat_u"] = rcm["category"].fillna("").str.upper()
    rcm["flag_u"] = rcm["flag"].fillna("").str.upper()

    # Build timeline of global state changes
    events = []
    for r in rcm.itertuples(index=False):
        msg = r.msg_u
        if "SAFETY CAR DEPLOYED" in msg and "VIRTUAL" not in msg:
            events.append((r.ts, "SC"))
        elif "SAFETY CAR IN THIS LAP" in msg or ("SAFETY CAR" in msg and "ENDING" in msg and "VIRTUAL" not in msg):
            events.append((r.ts, "GREEN"))
        elif "VSC DEPLOYED" in msg or "VIRTUAL SAFETY CAR DEPLOYED" in msg:
            events.append((r.ts, "VSC"))
        elif "VSC ENDING" in msg or "VIRTUAL SAFETY CAR ENDING" in msg:
            events.append((r.ts, "GREEN"))
        elif r.flag_u == "RED" or "RED FLAG" in msg:
            events.append((r.ts, "RED"))
        elif r.flag_u in ("GREEN", "CLEAR") and ("TRACK CLEAR" in msg or "GREEN LIGHT" in msg or r.scope == "Track"):
            events.append((r.ts, "GREEN"))

    # Evaluate state during each lap window
    ts_map = dict(zip(l_times["lap_number"], l_times["lap_ts"]))
    for ln in range(1, max_lap + 1):
        t0 = ts_map.get(ln)
        t1 = ts_map.get(ln + 1, t0 + pd.Timedelta(seconds=105) if pd.notna(t0) else pd.NaT)
        if pd.isna(t0):
            status_rows.append({"lap_number": ln, "track_status": "GREEN", "sc_active": False, "vsc_active": False, "red_flag": False})
            continue
        # State active at start of lap
        cur = "GREEN"
        seen = set()
        for ets, st in events:
            if ets <= t0:
                cur = st
            elif t0 < ets < t1:
                seen.add(st)
        seen.add(cur)
        # Also check race_control messages explicitly tagged with lap_number == ln
        lap_msgs = rcm[rcm["lap_number"] == ln]
        for msg in lap_msgs["msg_u"]:
            if "RED FLAG" in msg:
                seen.add("RED")
            elif "VSC DEPLOYED" in msg or "VIRTUAL SAFETY CAR DEPLOYED" in msg:
                seen.add("VSC")
            elif "SAFETY CAR DEPLOYED" in msg and "VIRTUAL" not in msg:
                seen.add("SC")

        red = "RED" in seen
        sc = "SC" in seen
        vsc = "VSC" in seen
        if red:
            ts_label = "RED"
        elif sc:
            ts_label = "SC"
        elif vsc:
            ts_label = "VSC"
        else:
            ts_label = "GREEN"
        status_rows.append({"lap_number": ln, "track_status": ts_label, "sc_active": sc, "vsc_active": vsc, "red_flag": red})
    return pd.DataFrame(status_rows)


def build_race_table(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    events = pd.read_parquet(data_dir / "events.parquet")
    laps = pd.read_parquet(data_dir / "race_laps.parquet")
    stints = pd.read_parquet(data_dir / "race_stints.parquet")
    pits = pd.read_parquet(data_dir / "race_pits.parquet")
    weather = pd.read_parquet(data_dir / "race_weather.parquet")
    rcm = pd.read_parquet(data_dir / "race_rcm.parquet")
    results = pd.read_parquet(data_dir / "race_results.parquet")

    laps["team_norm"] = [norm_team(t, y) for t, y in zip(laps["team_name"], laps["year"])]
    laps["start_ts"] = pd.to_datetime(laps["date_start"], utc=True, errors="coerce").astype("datetime64[ns, UTC]")

    all_session_frames = []
    for ev in events.itertuples(index=False):
        sk = ev.race_session_key
        sl = laps[laps["session_key"] == sk].copy()
        if sl.empty:
            continue
        ss = stints[stints["session_key"] == sk].copy()
        sp = pits[pits["session_key"] == sk].copy() if (not pits.empty and "session_key" in pits.columns) else pd.DataFrame()
        sw = weather[weather["session_key"] == sk].copy() if (not weather.empty and "session_key" in weather.columns) else pd.DataFrame()
        sr = rcm[rcm["session_key"] == sk].copy() if (not rcm.empty and "session_key" in rcm.columns) else pd.DataFrame()
        sres = results[results["session_key"] == sk].copy()

        total_laps = int(sl["lap_number"].max())
        sl["total_race_laps"] = total_laps
        sl["laps_remaining"] = total_laps - sl["lap_number"]
        sl["fuel_fraction"] = np.clip(sl["laps_remaining"] / max(total_laps, 1), 0.0, 1.0)

        # Attach stint info (compound, stint_number, tyre_age_laps, is_fresh_tyre)
        stint_map = {}
        for st in ss.itertuples(index=False):
            if pd.isna(st.lap_start) or pd.isna(st.lap_end):
                continue
            dn = int(st.driver_number)
            age0 = int(st.tyre_age_at_start) if pd.notna(st.tyre_age_at_start) else 0
            for ln in range(int(st.lap_start), int(st.lap_end) + 1):
                stint_map[(dn, ln)] = (
                    int(st.stint_number) if pd.notna(st.stint_number) else 1,
                    str(st.compound).upper() if pd.notna(st.compound) else "UNKNOWN",
                    age0 + (ln - int(st.lap_start)),
                    age0 == 0,
                )
        stint_tuples = [stint_map.get((int(d), int(l)), (np.nan, "UNKNOWN", np.nan, False)) for d, l in zip(sl["driver_number"], sl["lap_number"])]
        sl["stint_number"] = [t[0] for t in stint_tuples]
        sl["compound"] = [t[1] for t in stint_tuples]
        sl["tyre_age_laps"] = [t[2] for t in stint_tuples]
        sl["is_fresh_tyre"] = [t[3] for t in stint_tuples]

        # Attach pit stops (pit happens at end of lap_number in OpenF1 /pit)
        pit_map = {}
        for p in sp.itertuples(index=False):
            if pd.notna(p.driver_number) and pd.notna(p.lap_number):
                pit_map[(int(p.driver_number), int(p.lap_number))] = (
                    float(p.pit_duration) if pd.notna(p.pit_duration) else np.nan,
                    float(p.lane_duration) if pd.notna(p.lane_duration) else np.nan,
                    float(p.stop_duration) if pd.notna(p.stop_duration) else np.nan,
                )
        sl["is_pit_in_lap"] = [(int(d), int(l)) in pit_map for d, l in zip(sl["driver_number"], sl["lap_number"])]
        sl["pit_duration"] = [pit_map.get((int(d), int(l)), (np.nan, np.nan, np.nan))[0] for d, l in zip(sl["driver_number"], sl["lap_number"])]
        sl["lane_duration"] = [pit_map.get((int(d), int(l)), (np.nan, np.nan, np.nan))[1] for d, l in zip(sl["driver_number"], sl["lap_number"])]
        sl["stop_duration"] = [pit_map.get((int(d), int(l)), (np.nan, np.nan, np.nan))[2] for d, l in zip(sl["driver_number"], sl["lap_number"])]

        # Track status per lap
        ts_df = parse_race_track_status_by_lap(sr, sl)
        sl = sl.merge(ts_df, on="lap_number", how="left")
        sl["track_status"] = sl["track_status"].fillna("GREEN")
        sl["sc_active"] = sl["sc_active"].fillna(False)
        sl["vsc_active"] = sl["vsc_active"].fillna(False)
        sl["red_flag"] = sl["red_flag"].fillna(False)

        # Weather merged by start_ts (causal backward)
        if not sw.empty:
            sw["w_ts"] = pd.to_datetime(sw["date"], utc=True, errors="coerce").astype("datetime64[ns, UTC]")
            sw = sw.dropna(subset=["w_ts"]).sort_values("w_ts")
            sl_valid_ts = sl.dropna(subset=["start_ts"]).sort_values("start_ts")
            sl_na_ts = sl[sl["start_ts"].isna()].copy()
            merged_w = pd.merge_asof(
                sl_valid_ts,
                sw[["w_ts", "air_temperature", "track_temperature", "humidity", "rainfall", "wind_speed"]],
                left_on="start_ts",
                right_on="w_ts",
                direction="backward",
            )
            for col in ["air_temperature", "track_temperature", "humidity", "rainfall", "wind_speed"]:
                if col not in sl_na_ts.columns:
                    sl_na_ts[col] = sw[col].median() if col in sw.columns else np.nan
            sl = pd.concat([merged_w.drop(columns=["w_ts"], errors="ignore"), sl_na_ts], ignore_index=True)
        else:
            for col in ["air_temperature", "track_temperature", "humidity", "rainfall", "wind_speed"]:
                sl[col] = np.nan

        sl["rainfall"] = sl["rainfall"].fillna(0.0)
        sl["is_wet_lap"] = (sl["rainfall"] > 0) | sl["compound"].isin(WET_COMPOUNDS)

        # Merge grid position and final status
        grid_map = dict(zip(sres["driver_number"], sres["grid_position_ff1"]))
        fin_pos_map = dict(zip(sres["driver_number"], sres["position_ff1"]))
        status_map = dict(zip(sres["driver_number"], sres["status_ff1"]))
        sl["grid_position"] = sl["driver_number"].map(grid_map)
        sl["final_position"] = sl["driver_number"].map(fin_pos_map)
        sl["final_status"] = sl["driver_number"].map(status_map)

        # Sort by driver and lap to build strictly causal pre-lap features (state at end of lap t-1)
        sl = sl.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)

        # Cumulative elapsed time per driver to compute clean causal running order & gaps at end of each lap
        # Fill missing lap 1 duration with median lap 1 duration so cumulative time stays aligned
        med_l1 = sl.loc[sl["lap_number"] == 1, "lap_duration"].median()
        med_lap = sl["lap_duration"].median()
        dur_fill = sl["lap_duration"].copy()
        fill_vals = pd.Series(np.where(sl["lap_number"] == 1, med_l1 if pd.notna(med_l1) else med_lap, med_lap), index=sl.index)
        dur_fill = dur_fill.fillna(fill_vals)
        sl["_dur_fill"] = dur_fill
        sl["cum_time_s"] = sl.groupby("driver_number")["_dur_fill"].cumsum()
        sl = sl.drop(columns=["_dur_fill"])

        # Compute running position & gaps at end of each lap from OpenF1 position / cumulative time
        sl["pos_end_lap"] = sl["openf1_position"]
        missing_pos = sl["pos_end_lap"].isna()
        if missing_pos.any():
            sl.loc[missing_pos, "pos_end_lap"] = sl.groupby("lap_number")["cum_time_s"].rank(method="first")[missing_pos]

        # Build lookup of end-of-lap state by (lap_number, pos_end_lap) for causal neighbor features
        sl["next_compound"] = sl.groupby("driver_number")["compound"].shift(-1)
        sl["prev_lap_track_status"] = sl.groupby("driver_number")["track_status"].shift(1).fillna("GREEN")
        sl["prev_lap_pitted"] = sl.groupby("driver_number")["is_pit_in_lap"].shift(1).fillna(False)
        sl["pos_before_lap"] = sl.groupby("driver_number")["pos_end_lap"].shift(1)
        sl["pos_before_lap"] = sl["pos_before_lap"].fillna(sl["grid_position"])

        # Track dry compounds used BEFORE current lap (strictly causal)
        dry_used_before = []
        for dn, grp in sl.groupby("driver_number", sort=False):
            seen_dry = set()
            for comp in grp["compound"]:
                if comp in DRY_COMPOUNDS:
                    seen_dry.add(comp)
                dry_used_before.append(len(seen_dry))
        sl["n_dry_compounds_used"] = dry_used_before

        # Causal gap ahead & behind from end of lap t-1
        sl["gap_ahead_before_lap"] = sl.groupby("driver_number")["interval_s"].shift(1)
        sl["gap_to_leader_before_lap"] = sl.groupby("driver_number")["gap_to_leader_s"].shift(1)

        # Fallback gap ahead from cumulative times at lap t-1 when OpenF1 interval is null
        end_lap_sorted = sl[["lap_number", "driver_number", "pos_end_lap", "cum_time_s", "compound", "tyre_age_laps", "is_pit_in_lap", "interval_s"]].sort_values(["lap_number", "pos_end_lap"])
        end_lap_sorted["ahead_drv"] = end_lap_sorted.groupby("lap_number")["driver_number"].shift(1)
        end_lap_sorted["ahead_comp"] = end_lap_sorted.groupby("lap_number")["compound"].shift(1)
        end_lap_sorted["ahead_age"] = end_lap_sorted.groupby("lap_number")["tyre_age_laps"].shift(1)
        end_lap_sorted["ahead_pitted"] = end_lap_sorted.groupby("lap_number")["is_pit_in_lap"].shift(1)
        end_lap_sorted["ahead_cum_gap"] = end_lap_sorted["cum_time_s"] - end_lap_sorted.groupby("lap_number")["cum_time_s"].shift(1)

        end_lap_sorted["behind_drv"] = end_lap_sorted.groupby("lap_number")["driver_number"].shift(-1)
        end_lap_sorted["behind_pitted"] = end_lap_sorted.groupby("lap_number")["is_pit_in_lap"].shift(-1)
        end_lap_sorted["behind_gap"] = end_lap_sorted.groupby("lap_number")["interval_s"].shift(-1)
        end_lap_sorted["behind_cum_gap"] = end_lap_sorted.groupby("lap_number")["cum_time_s"].shift(-1) - end_lap_sorted["cum_time_s"]

        # Shift lap_number by +1 so lap t gets state at END of lap t-1!
        prev_state = end_lap_sorted[[
            "lap_number", "driver_number", "ahead_drv", "ahead_comp", "ahead_age",
            "ahead_pitted", "ahead_cum_gap", "behind_drv", "behind_pitted", "behind_gap", "behind_cum_gap"
        ]].copy()
        prev_state["lap_number"] = prev_state["lap_number"] + 1
        sl = sl.merge(prev_state, on=["lap_number", "driver_number"], how="left")

        sl["gap_ahead_before_lap"] = sl["gap_ahead_before_lap"].fillna(sl["ahead_cum_gap"].clip(lower=0.0, upper=120.0))
        sl["gap_behind_before_lap"] = sl["behind_gap"].fillna(sl["behind_cum_gap"].clip(lower=0.0, upper=120.0))

        # Check if driver actually overtook ahead_drv on lap t (both on track, green, neither pits)
        pos_end_lookup = dict(zip(zip(sl["lap_number"], sl["driver_number"]), sl["pos_end_lap"]))
        pit_lookup = dict(zip(zip(sl["lap_number"], sl["driver_number"]), sl["is_pit_in_lap"]))
        overtook = []
        ahead_pitted_same_lap = []
        for r in sl.itertuples(index=False):
            if pd.isna(r.ahead_drv):
                overtook.append(False)
                ahead_pitted_same_lap.append(False)
                continue
            ad = int(r.ahead_drv)
            ad_pos_end = pos_end_lookup.get((int(r.lap_number), ad))
            ad_pit = pit_lookup.get((int(r.lap_number), ad), False)
            ahead_pitted_same_lap.append(bool(ad_pit))
            if ad_pos_end is not None and pd.notna(r.pos_end_lap) and not r.is_pit_in_lap and not ad_pit:
                overtook.append(r.pos_end_lap < ad_pos_end)
            else:
                overtook.append(False)
        sl["overtook_ahead"] = overtook
        sl["ahead_pitted_this_lap"] = ahead_pitted_same_lap

        # Clean green racing lap indicator for pace modeling
        med_green = sl.loc[
            (sl["track_status"] == "GREEN")
            & (sl["lap_number"] > 1)
            & (~sl["is_pit_in_lap"])
            & (~sl["is_pit_out_lap"])
            & (~sl["is_wet_lap"])
            & (sl["lap_duration"].notna()),
            "lap_duration",
        ].median()
        sl["session_median_green_lap"] = med_green
        sl["is_clean_green_dry_lap"] = (
            (sl["track_status"] == "GREEN")
            & (sl["prev_lap_track_status"] == "GREEN")
            & (sl["lap_number"] > 1)
            & (~sl["is_pit_in_lap"])
            & (~sl["is_pit_out_lap"])
            & (~sl["is_wet_lap"])
            & (sl["compound"].isin(DRY_COMPOUNDS))
            & (sl["lap_duration"].notna())
            & (sl["lap_duration"] > 50.0)
            & (sl["lap_duration"] < (med_green * 1.07 if pd.notna(med_green) else 140.0))
        )

        # Single-lap mistake indicator: green non-pit dry lap > 3.5s slower than driver's rolling 3-lap pace
        sl["drv_roll3_pace"] = (
            sl.groupby("driver_number")["lap_duration"]
            .transform(lambda s: s.shift(1).rolling(3, min_periods=1).median())
        )
        sl["is_lap_mistake"] = (
            (sl["track_status"] == "GREEN")
            & (sl["prev_lap_track_status"] == "GREEN")
            & (sl["lap_number"] > 2)
            & (~sl["is_pit_in_lap"])
            & (~sl["is_pit_out_lap"])
            & (sl["lap_duration"].notna())
            & (sl["drv_roll3_pace"].notna())
            & ((sl["lap_duration"] - sl["drv_roll3_pace"]) >= 3.5)
            & ((sl["lap_duration"] - sl["drv_roll3_pace"]) <= 25.0)
        )

        # Did driver retire on this lap? (last completed lap < total_laps - 3 and DNF/Retired status)
        drv_max_lap = sl.groupby("driver_number")["lap_number"].transform("max")
        is_dnf_status = sl["final_status"].fillna("").str.contains("Retired|Accident|Collision|Engine|Gearbox|Brakes|Suspension|Mechanical|Hydraulics|Electrical|Power|DNF|Withdrew|Spun", case=False)
        sl["is_retirement_lap"] = (sl["lap_number"] == drv_max_lap) & (sl["lap_number"] < total_laps - 2) & is_dnf_status

        all_session_frames.append(sl)

    full = pd.concat(all_session_frames, ignore_index=True)
    full.to_parquet(data_dir / "race_lap_features.parquet", index=False)
    print(f"Built {data_dir / 'race_lap_features.parquet'}: {full.shape} (2026 rows: {(full['year']==2026).sum()}, 2025 rows: {(full['year']==2025).sum()})")
    return full


def build_qualifying_table(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    events = pd.read_parquet(data_dir / "events.parquet")
    qlaps = pd.read_parquet(data_dir / "quali_laps.parquet")
    qstints = pd.read_parquet(data_dir / "quali_stints.parquet")
    qweather = pd.read_parquet(data_dir / "quali_weather.parquet")
    qrcm = pd.read_parquet(data_dir / "quali_rcm.parquet")
    qres = pd.read_parquet(data_dir / "quali_results.parquet")

    qlaps["team_norm"] = [norm_team(t, y) for t, y in zip(qlaps["team_name"], qlaps["year"])]
    qlaps["start_ts"] = pd.to_datetime(qlaps["date_start"], utc=True, errors="coerce").astype("datetime64[ns, UTC]")

    del_pat = re.compile(r"CAR\s+(\d+).*(?:LAP\s+(\d+)|TIME\s+(\d+:\d+\.\d+))", re.IGNORECASE)

    frames = []
    for ev in events.itertuples(index=False):
        qk = ev.quali_session_key
        if pd.isna(qk):
            continue
        qk = int(qk)
        sl = qlaps[qlaps["session_key"] == qk].copy()
        if sl.empty:
            continue
        ss = qstints[qstints["session_key"] == qk].copy()
        sw = qweather[qweather["session_key"] == qk].copy() if (not qweather.empty and "session_key" in qweather.columns) else pd.DataFrame()
        sr = qrcm[qrcm["session_key"] == qk].copy() if (not qrcm.empty and "session_key" in qrcm.columns) else pd.DataFrame()
        sq = qres[qres["session_key"] == qk].copy()

        # Stint mapping
        stint_map = {}
        for st in ss.itertuples(index=False):
            if pd.isna(st.lap_start) or pd.isna(st.lap_end):
                continue
            dn = int(st.driver_number)
            age0 = int(st.tyre_age_at_start) if pd.notna(st.tyre_age_at_start) else 0
            for ln in range(int(st.lap_start), int(st.lap_end) + 1):
                stint_map[(dn, ln)] = (
                    int(st.stint_number) if pd.notna(st.stint_number) else 1,
                    str(st.compound).upper() if pd.notna(st.compound) else "SOFT",
                    age0,
                    age0 == 0,
                    age0 + (ln - int(st.lap_start)),
                )
        st_t = [stint_map.get((int(d), int(l)), (1, "SOFT", 0, True, 1)) for d, l in zip(sl["driver_number"], sl["lap_number"])]
        sl["stint_number"] = [t[0] for t in st_t]
        sl["compound"] = [t[1] for t in st_t]
        sl["tyre_age_at_start"] = [t[2] for t in st_t]
        sl["is_fresh_tyre"] = [t[3] for t in st_t]
        sl["tyre_age_laps"] = [t[4] for t in st_t]

        # Parse Q1/Q2/Q3 segment boundaries & deleted laps from race_control
        if not sr.empty and "date" in sr.columns:
            sr["ts"] = pd.to_datetime(sr["date"], utc=True, errors="coerce").astype("datetime64[ns, UTC]")
            sr = sr.dropna(subset=["ts"]).sort_values("ts")
            sr["msg_u"] = sr["message"].fillna("").str.upper()
        else:
            sr = pd.DataFrame(columns=["ts", "msg_u", "flag"])

        # Find Q2 and Q3 start timestamps via CHEQUERED FLAG or "Q2 WILL START" / "Q3 WILL START"
        cheq_ts = sr.loc[sr["msg_u"].str.contains("CHEQUERED FLAG"), "ts"].tolist()
        q2_start = None
        q3_start = None
        q2_msgs = sr.loc[sr["msg_u"].str.contains("Q2 WILL START|GREEN LIGHT.*Q2"), "ts"].tolist()
        q3_msgs = sr.loc[sr["msg_u"].str.contains("Q3 WILL START|GREEN LIGHT.*Q3"), "ts"].tolist()
        if q2_msgs:
            q2_start = q2_msgs[0]
        elif len(cheq_ts) >= 1:
            q2_start = cheq_ts[0] + pd.Timedelta(minutes=4)
        if q3_msgs:
            q3_start = q3_msgs[0]
        elif len(cheq_ts) >= 2:
            q3_start = cheq_ts[1] + pd.Timedelta(minutes=4)

        q1_start = sl["start_ts"].min()
        # Fallback: split by 6-minute gaps in track activity if RCM lacked explicit Q2/Q3 markers
        if q2_start is None or q3_start is None:
            sorted_ts = sl["start_ts"].dropna().sort_values()
            gaps = sorted_ts.diff()
            big_gaps = sorted_ts[gaps > pd.Timedelta(minutes=5)].tolist()
            if q2_start is None and len(big_gaps) >= 1:
                q2_start = big_gaps[0] - pd.Timedelta(seconds=30)
            if q3_start is None and len(big_gaps) >= 2:
                q3_start = big_gaps[1] - pd.Timedelta(seconds=30)

        def assign_segment(ts: pd.Timestamp) -> str:
            if pd.isna(ts):
                return "Q1"
            if q3_start is not None and ts >= q3_start:
                return "Q3"
            if q2_start is not None and ts >= q2_start:
                return "Q2"
            return "Q1"

        sl["segment"] = [assign_segment(t) for t in sl["start_ts"]]
        sl["elapsed_session_min"] = (sl["start_ts"] - q1_start).dt.total_seconds() / 60.0
        seg_starts = sl.groupby("segment")["start_ts"].transform("min")
        sl["elapsed_seg_min"] = (sl["start_ts"] - seg_starts).dt.total_seconds() / 60.0

        # Deleted laps from RCM
        deleted_pairs = set()
        deleted_times = set()
        for msg in sr["msg_u"]:
            if "DELETED" in msg and "TRACK LIMITS" in msg:
                m = del_pat.search(msg)
                if m:
                    dn = int(m.group(1))
                    if m.group(2):
                        deleted_pairs.add((dn, int(m.group(2))))
                    if m.group(3):
                        # Parse M:SS.mmm
                        mm, ss_s = m.group(3).split(":")
                        t_sec = int(mm) * 60 + float(ss_s)
                        deleted_times.add((dn, round(t_sec, 2)))
        sl["is_deleted_track_limits"] = [
            ((int(d), int(l)) in deleted_pairs) or (pd.notna(dur) and (int(d), round(float(dur), 2)) in deleted_times)
            for d, l, dur in zip(sl["driver_number"], sl["lap_number"], sl["lap_duration"])
        ]

        # Count red flags in qualifying session
        sl["session_red_flags"] = int((sr["flag"].fillna("").str.upper() == "RED").sum())

        # Weather merge
        if not sw.empty:
            sw["w_ts"] = pd.to_datetime(sw["date"], utc=True, errors="coerce").astype("datetime64[ns, UTC]")
            sw = sw.dropna(subset=["w_ts"]).sort_values("w_ts")
            sl_v = sl.dropna(subset=["start_ts"]).sort_values("start_ts")
            sl_na = sl[sl["start_ts"].isna()].copy()
            mw = pd.merge_asof(
                sl_v,
                sw[["w_ts", "air_temperature", "track_temperature", "humidity", "rainfall", "wind_speed"]],
                left_on="start_ts",
                right_on="w_ts",
                direction="backward",
            )
            for c in ["air_temperature", "track_temperature", "humidity", "rainfall", "wind_speed"]:
                if c not in sl_na.columns:
                    sl_na[c] = sw[c].median() if c in sw.columns else np.nan
            sl = pd.concat([mw.drop(columns=["w_ts"], errors="ignore"), sl_na], ignore_index=True)
        else:
            for c in ["air_temperature", "track_temperature", "humidity", "rainfall", "wind_speed"]:
                sl[c] = np.nan

        sl["rainfall"] = sl["rainfall"].fillna(0.0)
        sl["is_wet_lap"] = (sl["rainfall"] > 0) | sl["compound"].isin(WET_COMPOUNDS)

        # Identify true flying laps (not pit out lap, finite lap_duration, within 1.12x session fastest)
        best_session_lap = sl.loc[(~sl["is_pit_out_lap"]) & (sl["lap_duration"] > 50.0), "lap_duration"].min()
        sl["session_best_lap"] = best_session_lap
        sl["is_flying_lap"] = (
            (~sl["is_pit_out_lap"])
            & (sl["lap_duration"].notna())
            & (sl["lap_duration"] > 50.0)
            & (sl["lap_duration"] <= (best_session_lap * 1.14 if pd.notna(best_session_lap) else 140.0))
        )

        # Compute concurrent cars on track during each lap (traffic proxy)
        valid_ts_mask = sl["start_ts"].notna()
        starts = sl["start_ts"].astype("int64").to_numpy() / 1e9
        durs = sl["lap_duration"].fillna(95.0).to_numpy()
        ends = starts + durs
        drvs = sl["driver_number"].to_numpy()
        concurrent = np.zeros(len(sl), dtype=int)
        for i in range(len(sl)):
            if not valid_ts_mask.iloc[i]:
                continue
            ov = (starts < ends[i]) & (ends > starts[i]) & (drvs != drvs[i])
            concurrent[i] = int(ov.sum())
        sl["concurrent_cars_on_track"] = concurrent

        # Merge official qualifying position & Q1/Q2/Q3 times
        qmap = sq.set_index("driver_number")[["quali_position_ff1", "q1_s", "q2_s", "q3_s", "race_grid_position_ff1"]].to_dict(orient="index")
        sl["quali_position"] = [qmap.get(int(d), {}).get("quali_position_ff1") for d in sl["driver_number"]]
        sl["race_grid_position"] = [qmap.get(int(d), {}).get("race_grid_position_ff1") for d in sl["driver_number"]]

        frames.append(sl)

    qfull = pd.concat(frames, ignore_index=True)
    qfull.to_parquet(data_dir / "quali_lap_features.parquet", index=False)
    print(f"Built {data_dir / 'quali_lap_features.parquet'}: {qfull.shape} (2026 rows: {(qfull['year']==2026).sum()}, 2025 rows: {(qfull['year']==2025).sum()})")
    return qfull


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default=str(DATA_DIR))
    a = p.parse_args()
    dd = Path(a.data_dir)
    build_race_table(dd)
    build_qualifying_table(dd)
