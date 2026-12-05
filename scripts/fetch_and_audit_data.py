#!/usr/bin/env python3
"""Fetch, cache, and audit 2026 (and 2025 prior) F1 Race + Qualifying data from OpenF1 and FastF1.

Caches compact cleaned parquet/json tables under research/data/ and records
source attribution, missingness, official 2026 11-team/22-seat roster, and cutoff.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fastf1
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

# Silence verbose fastf1 info/warning noise during bulk Ergast/Jolpica fetches
logging.getLogger("fastf1").setLevel(logging.ERROR)

OPENF1_BASE = "https://api.openf1.org/v1"
DATA_CUTOFF_UTC = "2026-12-05T00:00:00+00:00"
CUTOFF_DT = datetime.fromisoformat(DATA_CUTOFF_UTC)

RAW_CACHE_DIR = Path("research/data/raw_sessions")
OUT_DIR = Path("research/data")
FASTF1_CACHE_DIR = Path("/home/user/.cache/fastf1")
FASTF1_CACHE_DIR.mkdir(parents=True, exist_ok=True)
fastf1.Cache.enable_cache(str(FASTF1_CACHE_DIR))


class OpenF1Client:
    def __init__(self, min_interval: float = 0.36):
        self.session = requests.Session()
        self.min_interval = min_interval
        self._last_ts = 0.0

    def get(self, endpoint: str, params: dict[str, Any], max_retries: int = 6) -> tuple[int, list[dict[str, Any]]]:
        url = f"{OPENF1_BASE}/{endpoint}"
        for attempt in range(max_retries):
            elapsed = time.monotonic() - self._last_ts
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_ts = time.monotonic()
            try:
                resp = self.session.get(url, params=params, timeout=30)
            except requests.RequestException:
                time.sleep(1.0 * (2 ** attempt))
                continue
            if resp.status_code == 200:
                data = resp.json()
                return 200, data if isinstance(data, list) else []
            if resp.status_code == 404:
                return 404, []
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else min(15.0, 1.0 * (2 ** attempt))
                time.sleep(wait_s)
                continue
            return resp.status_code, []
        return 500, []


def fetch_or_load_json(client: OpenF1Client, cache_path: Path, endpoint: str, params: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    if cache_path.exists():
        with cache_path.open("r") as f:
            payload = json.load(f)
        return payload["status"], payload["data"]
    status, data = client.get(endpoint, params)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w") as f:
        json.dump({"status": status, "data": data}, f)
    return status, data


def snap_intervals_to_laps(laps: list[dict], intervals: list[dict]) -> tuple[list[dict], dict[str, Any]]:
    """Snap high-frequency OpenF1 /intervals to each driver's lap end timestamp."""
    if not laps or not intervals:
        return [], {"raw_rows": len(intervals), "matched_laps": 0, "total_laps": len(laps), "non_null_gap": 0, "non_null_interval": 0}

    iv_df = pd.DataFrame(intervals)
    if "date" not in iv_df.columns or "driver_number" not in iv_df.columns:
        return [], {"raw_rows": len(intervals), "matched_laps": 0, "total_laps": len(laps), "non_null_gap": 0, "non_null_interval": 0}
    iv_df["ts"] = pd.to_datetime(iv_df["date"], utc=True, errors="coerce").astype("datetime64[ns, UTC]")
    iv_df = iv_df.dropna(subset=["ts", "driver_number"]).sort_values("ts")
    iv_df["driver_number"] = iv_df["driver_number"].astype(int)

    laps_df = pd.DataFrame(laps)
    laps_df["start_ts"] = pd.to_datetime(laps_df["date_start"], utc=True, errors="coerce").astype("datetime64[ns, UTC]")
    laps_df["dur_s"] = pd.to_numeric(laps_df["lap_duration"], errors="coerce")
    laps_df["end_ts"] = (laps_df["start_ts"] + pd.to_timedelta(laps_df["dur_s"].fillna(90.0), unit="s")).astype("datetime64[ns, UTC]")
    valid_laps = laps_df.dropna(subset=["end_ts", "driver_number"]).sort_values("end_ts")
    valid_laps["driver_number"] = valid_laps["driver_number"].astype(int)

    out_rows = []
    for drv, grp in valid_laps.groupby("driver_number"):
        iv_drv = iv_df[iv_df["driver_number"] == drv].sort_values("ts")
        if iv_drv.empty:
            continue
        merged = pd.merge_asof(
            grp[["driver_number", "lap_number", "end_ts"]].sort_values("end_ts"),
            iv_drv[["ts", "gap_to_leader", "interval"]],
            left_on="end_ts",
            right_on="ts",
            direction="nearest",
            tolerance=pd.Timedelta(seconds=15),
        )
        for r in merged.itertuples(index=False):
            out_rows.append({
                "driver_number": int(r.driver_number),
                "lap_number": int(r.lap_number),
                "gap_to_leader_raw": r.gap_to_leader,
                "interval_raw": r.interval,
                "matched": pd.notna(r.ts),
            })

    matched_laps = sum(1 for x in out_rows if x["matched"])
    non_null_gap = sum(1 for x in out_rows if x["gap_to_leader_raw"] is not None and pd.notna(x["gap_to_leader_raw"]))
    non_null_iv = sum(1 for x in out_rows if x["interval_raw"] is not None and pd.notna(x["interval_raw"]))
    stats = {
        "raw_rows": len(intervals),
        "matched_laps": matched_laps,
        "total_laps": len(laps),
        "non_null_gap": non_null_gap,
        "non_null_interval": non_null_iv,
    }
    return out_rows, stats


def snap_position_to_laps(laps: list[dict], positions: list[dict]) -> list[dict]:
    """Snap OpenF1 /position updates to each driver's lap end timestamp."""
    if not laps or not positions:
        return []
    pos_df = pd.DataFrame(positions)
    if "date" not in pos_df.columns or "driver_number" not in pos_df.columns:
        return []
    pos_df["ts"] = pd.to_datetime(pos_df["date"], utc=True, errors="coerce").astype("datetime64[ns, UTC]")
    pos_df = pos_df.dropna(subset=["ts", "driver_number", "position"]).sort_values("ts")
    pos_df["driver_number"] = pos_df["driver_number"].astype(int)

    laps_df = pd.DataFrame(laps)
    laps_df["start_ts"] = pd.to_datetime(laps_df["date_start"], utc=True, errors="coerce").astype("datetime64[ns, UTC]")
    laps_df["dur_s"] = pd.to_numeric(laps_df["lap_duration"], errors="coerce")
    laps_df["end_ts"] = (laps_df["start_ts"] + pd.to_timedelta(laps_df["dur_s"].fillna(90.0), unit="s")).astype("datetime64[ns, UTC]")
    valid_laps = laps_df.dropna(subset=["end_ts", "driver_number"]).sort_values("end_ts")
    valid_laps["driver_number"] = valid_laps["driver_number"].astype(int)

    out_rows = []
    for drv, grp in valid_laps.groupby("driver_number"):
        p_drv = pos_df[pos_df["driver_number"] == drv].sort_values("ts")
        if p_drv.empty:
            continue
        merged = pd.merge_asof(
            grp[["driver_number", "lap_number", "end_ts"]].sort_values("end_ts"),
            p_drv[["ts", "position"]],
            left_on="end_ts",
            right_on="ts",
            direction="backward",
        )
        for r in merged.itertuples(index=False):
            out_rows.append({
                "driver_number": int(r.driver_number),
                "lap_number": int(r.lap_number),
                "openf1_position": int(r.position) if pd.notna(r.position) else None,
            })
    return out_rows


def load_fastf1_results(year: int, round_num: int, session_code: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch official Jolpica/Ergast results via FastF1 without live-timing credentials."""
    meta = {"fastf1_results_ok": False, "fastf1_live_timing_ok": False, "error": None}
    try:
        sess = fastf1.get_session(year, round_num, session_code)
        sess.load(laps=False, telemetry=False, weather=False, messages=False)
        res = sess.results.copy()
        meta["fastf1_results_ok"] = len(res) > 0
        return res, meta
    except Exception as e:
        meta["error"] = str(e)
        return pd.DataFrame(), meta


def match_openf1_to_fastf1_schedule(year: int, openf1_sessions: list[dict], ff1_sched: pd.DataFrame) -> list[dict]:
    """Match OpenF1 Race and Qualifying sessions to FastF1 RoundNumbers by date proximity."""
    races = [s for s in openf1_sessions if s.get("session_name") == "Race"]
    qualis = [s for s in openf1_sessions if s.get("session_name") == "Qualifying"]
    q_by_meeting = {q["meeting_key"]: q for q in qualis}

    matched = []
    for row in ff1_sched.itertuples(index=False):
        rnum = int(row.RoundNumber)
        ev_date = pd.Timestamp(row.EventDate, tz="UTC") if pd.Timestamp(row.EventDate).tzinfo is None else pd.Timestamp(row.EventDate).tz_convert("UTC")
        if year == 2026 and ev_date.to_pydatetime() > CUTOFF_DT:
            continue  # Exclude Abu Dhabi R23 (Dec 6, 2026 > cutoff Dec 5, 2026)

        best_race = None
        best_diff = 999.0
        for r in races:
            r_dt = pd.Timestamp(r["date_start"])
            if r_dt.tzinfo is None:
                r_dt = r_dt.tz_localize("UTC")
            diff_days = abs((r_dt - ev_date).total_seconds()) / 86400.0
            if diff_days < best_diff:
                best_diff = diff_days
                best_race = r
        if best_race is not None and best_diff <= 3.0:
            mk = best_race["meeting_key"]
            q_sess = q_by_meeting.get(mk)
            matched.append({
                "year": year,
                "era": "2026_active_aero_override" if year == 2026 else "2025_ground_effect_drs",
                "round_number": rnum,
                "event_name": str(row.EventName),
                "country": str(row.Country),
                "location": str(row.Location),
                "event_format": str(row.EventFormat),
                "event_date": ev_date.strftime("%Y-%m-%d"),
                "meeting_key": int(mk),
                "race_session_key": int(best_race["session_key"]),
                "race_date_start": best_race["date_start"],
                "circuit_short_name": str(best_race.get("circuit_short_name", row.Location)),
                "quali_session_key": int(q_sess["session_key"]) if q_sess else None,
                "quali_date_start": q_sess["date_start"] if q_sess else None,
            })
    return sorted(matched, key=lambda x: x["round_number"])


def parse_gap_seconds(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s or "LAP" in s.upper():
        return None
    try:
        return float(s.replace("+", ""))
    except ValueError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fetch only 2026 Round 1 to verify pipeline")
    parser.add_argument("--years", nargs="+", type=int, default=[2026, 2025])
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    client = OpenF1Client(min_interval=0.35)

    # Probe FastF1 live-timing unavailability once explicitly for the audit record
    ff1_live_probe = {"year": 2026, "round": 1, "session": "R", "laps_loaded": False, "weather_loaded": False, "rcm_loaded": False, "reason": ""}
    try:
        s_probe = fastf1.get_session(2026, 1, "R")
        s_probe.load(laps=True, telemetry=False, weather=True, messages=True)
        try:
            _ = s_probe.laps
            ff1_live_probe["laps_loaded"] = True
        except Exception as e:
            ff1_live_probe["reason"] = f"Live timing requires F1_USERNAME/F1_PASSWORD authentication ({type(e).__name__})"
    except Exception as e:
        ff1_live_probe["reason"] = str(e)

    all_events = []
    race_laps_rows = []
    race_stints_rows = []
    race_pits_rows = []
    race_weather_rows = []
    race_rcm_rows = []
    race_results_rows = []
    race_overtakes_rows = []

    quali_laps_rows = []
    quali_stints_rows = []
    quali_weather_rows = []
    quali_rcm_rows = []
    quali_results_rows = []
    starting_grid_rows = []

    interval_audit_rows = []
    endpoint_status_counts: dict[str, dict[str, int]] = {}

    def record_status(key: str, status: int, rows: int) -> None:
        entry = endpoint_status_counts.setdefault(key, {"ok_nonempty": 0, "ok_empty": 0, "not_found": 0, "error": 0, "total_rows": 0})
        if status == 200 and rows > 0:
            entry["ok_nonempty"] += 1
            entry["total_rows"] += rows
        elif status == 200:
            entry["ok_empty"] += 1
        elif status == 404:
            entry["not_found"] += 1
        else:
            entry["error"] += 1

    for year in args.years:
        ff1_sched = fastf1.get_event_schedule(year, include_testing=False)
        _, of1_sessions = fetch_or_load_json(
            client, RAW_CACHE_DIR / f"sessions_{year}.json", "sessions", {"year": year}
        )
        events = match_openf1_to_fastf1_schedule(year, of1_sessions, ff1_sched)
        if args.smoke:
            events = events[:1]
        print(f"Year {year}: matched {len(events)} completed events up to cutoff {DATA_CUTOFF_UTC}", flush=True)

        for ev in tqdm(events, desc=f"Fetch {year} events"):
            all_events.append(ev)
            rk = ev["race_session_key"]
            qk = ev["quali_session_key"]
            rdir = RAW_CACHE_DIR / f"{year}_R{ev['round_number']:02d}"

            # --- RACE DATA (OpenF1) ---
            st_drv, r_drivers = fetch_or_load_json(client, rdir / "race_drivers.json", "drivers", {"session_key": rk})
            record_status(f"{year}_race_drivers", st_drv, len(r_drivers))
            drv_map = {int(d["driver_number"]): d for d in r_drivers if d.get("driver_number") is not None}

            st_lap, r_laps = fetch_or_load_json(client, rdir / "race_laps.json", "laps", {"session_key": rk})
            record_status(f"{year}_race_laps", st_lap, len(r_laps))

            st_stint, r_stints = fetch_or_load_json(client, rdir / "race_stints.json", "stints", {"session_key": rk})
            record_status(f"{year}_race_stints", st_stint, len(r_stints))

            lean_prior = year < 2026
            if lean_prior:
                r_pits, r_ov, r_pos, snapped_iv = [], [], [], []
                iv_stats = {"raw_rows": 0, "matched_laps": 0, "total_laps": len(r_laps), "non_null_gap": 0, "non_null_interval": 0}
            else:
                st_pit, r_pits = fetch_or_load_json(client, rdir / "race_pit.json", "pit", {"session_key": rk})
                record_status(f"{year}_race_pit", st_pit, len(r_pits))

                st_ov, r_ov = fetch_or_load_json(client, rdir / "race_overtakes.json", "overtakes", {"session_key": rk})
                record_status(f"{year}_race_overtakes", st_ov, len(r_ov))

                st_pos, r_pos = fetch_or_load_json(client, rdir / "race_position.json", "position", {"session_key": rk})
                record_status(f"{year}_race_position", st_pos, len(r_pos))

                # Intervals: snap to lap ends and cache only compact snapped output (not 22k raw rows)
                snapped_iv_cache = rdir / "race_intervals_snapped.json"
                if snapped_iv_cache.exists():
                    with snapped_iv_cache.open("r") as f:
                        iv_bundle = json.load(f)
                    snapped_iv = iv_bundle["rows"]
                    iv_stats = iv_bundle["stats"]
                    st_iv = iv_bundle["status"]
                else:
                    st_iv, raw_iv = client.get("intervals", {"session_key": rk})
                    snapped_iv, iv_stats = snap_intervals_to_laps(r_laps, raw_iv)
                    snapped_iv_cache.parent.mkdir(parents=True, exist_ok=True)
                    with snapped_iv_cache.open("w") as f:
                        json.dump({"status": st_iv, "stats": iv_stats, "rows": snapped_iv}, f)
                record_status(f"{year}_race_intervals", st_iv, iv_stats["raw_rows"])
                interval_audit_rows.append({"year": year, "round": ev["round_number"], **iv_stats})

            st_w, r_weather = fetch_or_load_json(client, rdir / "race_weather.json", "weather", {"session_key": rk})
            record_status(f"{year}_race_weather", st_w, len(r_weather))

            st_rcm, r_rcm = fetch_or_load_json(client, rdir / "race_rcm.json", "race_control", {"session_key": rk})
            record_status(f"{year}_race_rcm", st_rcm, len(r_rcm))

            st_res, r_res = fetch_or_load_json(client, rdir / "race_session_result.json", "session_result", {"session_key": rk})
            record_status(f"{year}_race_session_result", st_res, len(r_res))

            iv_lookup = {(x["driver_number"], x["lap_number"]): x for x in snapped_iv}
            snapped_pos = snap_position_to_laps(r_laps, r_pos)
            pos_lookup = {(x["driver_number"], x["lap_number"]): x["openf1_position"] for x in snapped_pos}

            # FastF1 official Race results (GridPosition, ClassifiedPosition, Status, Points)
            ff1_r_cache = rdir / "ff1_race_results.json"
            if ff1_r_cache.exists():
                with ff1_r_cache.open("r") as f:
                    ff1_r_records = json.load(f)
            else:
                ff1_r_df, _ = load_fastf1_results(year, ev["round_number"], "R")
                ff1_r_records = []
                for row in ff1_r_df.itertuples(index=False):
                    t_s = row.Time.total_seconds() if pd.notna(row.Time) else None
                    ff1_r_records.append({
                        "driver_number": int(row.DriverNumber) if str(row.DriverNumber).isdigit() else -1,
                        "abbreviation": str(row.Abbreviation),
                        "full_name": str(row.FullName),
                        "team_name_ff1": str(row.TeamName),
                        "grid_position": float(row.GridPosition) if pd.notna(row.GridPosition) else None,
                        "position_ff1": float(row.Position) if pd.notna(row.Position) else None,
                        "classified_position": str(row.ClassifiedPosition),
                        "status": str(row.Status),
                        "points": float(row.Points) if pd.notna(row.Points) else 0.0,
                        "laps_ff1": float(row.Laps) if pd.notna(row.Laps) else None,
                        "time_s_ff1": t_s,
                    })
                ff1_r_cache.parent.mkdir(parents=True, exist_ok=True)
                with ff1_r_cache.open("w") as f:
                    json.dump(ff1_r_records, f)
            ff1_r_map = {x["driver_number"]: x for x in ff1_r_records}

            # Assemble race laps
            for l in r_laps:
                dn = int(l["driver_number"])
                ln = int(l["lap_number"])
                dinfo = drv_map.get(dn, {})
                iv = iv_lookup.get((dn, ln), {})
                race_laps_rows.append({
                    "year": year,
                    "era": ev["era"],
                    "round_number": ev["round_number"],
                    "circuit": ev["circuit_short_name"],
                    "session_key": rk,
                    "driver_number": dn,
                    "driver_code": dinfo.get("name_acronym") or ff1_r_map.get(dn, {}).get("abbreviation", f"D{dn}"),
                    "team_name": dinfo.get("team_name") or ff1_r_map.get(dn, {}).get("team_name_ff1", "Unknown"),
                    "lap_number": ln,
                    "date_start": l.get("date_start"),
                    "lap_duration": l.get("lap_duration"),
                    "duration_sector_1": l.get("duration_sector_1"),
                    "duration_sector_2": l.get("duration_sector_2"),
                    "duration_sector_3": l.get("duration_sector_3"),
                    "is_pit_out_lap": bool(l.get("is_pit_out_lap", False)),
                    "i1_speed": l.get("i1_speed"),
                    "i2_speed": l.get("i2_speed"),
                    "st_speed": l.get("st_speed"),
                    "openf1_position": pos_lookup.get((dn, ln)),
                    "gap_to_leader_s": parse_gap_seconds(iv.get("gap_to_leader_raw")),
                    "gap_to_leader_raw": str(iv.get("gap_to_leader_raw")) if iv.get("gap_to_leader_raw") is not None else None,
                    "interval_s": parse_gap_seconds(iv.get("interval_raw")),
                    "interval_raw": str(iv.get("interval_raw")) if iv.get("interval_raw") is not None else None,
                })

            for s in r_stints:
                dn = int(s["driver_number"])
                dinfo = drv_map.get(dn, {})
                race_stints_rows.append({
                    "year": year, "era": ev["era"], "round_number": ev["round_number"],
                    "circuit": ev["circuit_short_name"], "session_key": rk,
                    "driver_number": dn,
                    "driver_code": dinfo.get("name_acronym") or ff1_r_map.get(dn, {}).get("abbreviation", f"D{dn}"),
                    "team_name": dinfo.get("team_name") or ff1_r_map.get(dn, {}).get("team_name_ff1", "Unknown"),
                    "stint_number": s.get("stint_number"),
                    "lap_start": s.get("lap_start"),
                    "lap_end": s.get("lap_end"),
                    "compound": s.get("compound"),
                    "tyre_age_at_start": s.get("tyre_age_at_start"),
                })

            for p in r_pits:
                dn = int(p["driver_number"])
                dinfo = drv_map.get(dn, {})
                race_pits_rows.append({
                    "year": year, "era": ev["era"], "round_number": ev["round_number"],
                    "circuit": ev["circuit_short_name"], "session_key": rk,
                    "driver_number": dn,
                    "driver_code": dinfo.get("name_acronym") or ff1_r_map.get(dn, {}).get("abbreviation", f"D{dn}"),
                    "team_name": dinfo.get("team_name") or ff1_r_map.get(dn, {}).get("team_name_ff1", "Unknown"),
                    "lap_number": p.get("lap_number"),
                    "date": p.get("date"),
                    "pit_duration": p.get("pit_duration"),
                    "lane_duration": p.get("lane_duration"),
                    "stop_duration": p.get("stop_duration"),
                })

            for w in r_weather:
                race_weather_rows.append({
                    "year": year, "era": ev["era"], "round_number": ev["round_number"],
                    "circuit": ev["circuit_short_name"], "session_key": rk,
                    "date": w.get("date"),
                    "air_temperature": w.get("air_temperature"),
                    "track_temperature": w.get("track_temperature"),
                    "humidity": w.get("humidity"),
                    "pressure": w.get("pressure"),
                    "rainfall": w.get("rainfall"),
                    "wind_speed": w.get("wind_speed"),
                    "wind_direction": w.get("wind_direction"),
                })

            for m in r_rcm:
                race_rcm_rows.append({
                    "year": year, "era": ev["era"], "round_number": ev["round_number"],
                    "circuit": ev["circuit_short_name"], "session_key": rk,
                    "date": m.get("date"),
                    "lap_number": m.get("lap_number"),
                    "category": m.get("category"),
                    "flag": m.get("flag"),
                    "scope": m.get("scope"),
                    "sector": m.get("sector"),
                    "driver_number": m.get("driver_number"),
                    "message": m.get("message"),
                })

            for ov in r_ov:
                race_overtakes_rows.append({
                    "year": year, "era": ev["era"], "round_number": ev["round_number"],
                    "circuit": ev["circuit_short_name"], "session_key": rk,
                    "date": ov.get("date"),
                    "overtaking_driver_number": ov.get("overtaking_driver_number"),
                    "overtaken_driver_number": ov.get("overtaken_driver_number"),
                    "position": ov.get("position"),
                })

            of1_res_map = {int(x["driver_number"]): x for x in r_res if x.get("driver_number") is not None}
            all_dns = sorted(set(drv_map.keys()) | set(ff1_r_map.keys()) | set(of1_res_map.keys()))
            for dn in all_dns:
                dinfo = drv_map.get(dn, {})
                finfo = ff1_r_map.get(dn, {})
                oinfo = of1_res_map.get(dn, {})
                race_results_rows.append({
                    "year": year, "era": ev["era"], "round_number": ev["round_number"],
                    "circuit": ev["circuit_short_name"], "session_key": rk,
                    "driver_number": dn,
                    "driver_code": dinfo.get("name_acronym") or finfo.get("abbreviation", f"D{dn}"),
                    "full_name": dinfo.get("full_name") or finfo.get("full_name", ""),
                    "team_name": dinfo.get("team_name") or finfo.get("team_name_ff1", "Unknown"),
                    "team_name_ff1": finfo.get("team_name_ff1"),
                    "grid_position_ff1": finfo.get("grid_position"),
                    "position_ff1": finfo.get("position_ff1"),
                    "position_of1": oinfo.get("position"),
                    "classified_position": finfo.get("classified_position"),
                    "status_ff1": finfo.get("status"),
                    "dnf_of1": oinfo.get("dnf"),
                    "dns_of1": oinfo.get("dns"),
                    "dsq_of1": oinfo.get("dsq"),
                    "number_of_laps_of1": oinfo.get("number_of_laps"),
                    "duration_of1": oinfo.get("duration"),
                    "gap_to_leader_of1": str(oinfo.get("gap_to_leader")) if oinfo.get("gap_to_leader") is not None else None,
                    "points": finfo.get("points", oinfo.get("points", 0.0)),
                })

            # --- QUALIFYING DATA (OpenF1 + FastF1) ---
            if qk is not None:
                st_qd, q_drivers = fetch_or_load_json(client, rdir / "quali_drivers.json", "drivers", {"session_key": qk})
                record_status(f"{year}_quali_drivers", st_qd, len(q_drivers))
                q_drv_map = {int(d["driver_number"]): d for d in q_drivers if d.get("driver_number") is not None}

                st_ql, q_laps = fetch_or_load_json(client, rdir / "quali_laps.json", "laps", {"session_key": qk})
                record_status(f"{year}_quali_laps", st_ql, len(q_laps))

                st_qs, q_stints = fetch_or_load_json(client, rdir / "quali_stints.json", "stints", {"session_key": qk})
                record_status(f"{year}_quali_stints", st_qs, len(q_stints))

                if lean_prior:
                    q_weather, q_rcm, q_res, q_sg = [], [], [], []
                else:
                    st_qw, q_weather = fetch_or_load_json(client, rdir / "quali_weather.json", "weather", {"session_key": qk})
                    record_status(f"{year}_quali_weather", st_qw, len(q_weather))

                    st_qr, q_rcm = fetch_or_load_json(client, rdir / "quali_rcm.json", "race_control", {"session_key": qk})
                    record_status(f"{year}_quali_rcm", st_qr, len(q_rcm))

                    st_qres, q_res = fetch_or_load_json(client, rdir / "quali_session_result.json", "session_result", {"session_key": qk})
                    record_status(f"{year}_quali_session_result", st_qres, len(q_res))

                    st_sg, q_sg = fetch_or_load_json(client, rdir / "starting_grid.json", "starting_grid", {"session_key": qk})
                    record_status(f"{year}_starting_grid", st_sg, len(q_sg))

                # FastF1 Qualifying results (Q1, Q2, Q3 official times & raw qualifying position)
                ff1_q_cache = rdir / "ff1_quali_results.json"
                if ff1_q_cache.exists():
                    with ff1_q_cache.open("r") as f:
                        ff1_q_records = json.load(f)
                else:
                    ff1_q_df, _ = load_fastf1_results(year, ev["round_number"], "Q")
                    ff1_q_records = []
                    for row in ff1_q_df.itertuples(index=False):
                        ff1_q_records.append({
                            "driver_number": int(row.DriverNumber) if str(row.DriverNumber).isdigit() else -1,
                            "abbreviation": str(row.Abbreviation),
                            "team_name_ff1": str(row.TeamName),
                            "quali_position_ff1": float(row.Position) if pd.notna(row.Position) else None,
                            "q1_s": row.Q1.total_seconds() if pd.notna(row.Q1) else None,
                            "q2_s": row.Q2.total_seconds() if pd.notna(row.Q2) else None,
                            "q3_s": row.Q3.total_seconds() if pd.notna(row.Q3) else None,
                        })
                    ff1_q_cache.parent.mkdir(parents=True, exist_ok=True)
                    with ff1_q_cache.open("w") as f:
                        json.dump(ff1_q_records, f)
                ff1_q_map = {x["driver_number"]: x for x in ff1_q_records}
                of1_qres_map = {int(x["driver_number"]): x for x in q_res if x.get("driver_number") is not None}

                for l in q_laps:
                    dn = int(l["driver_number"])
                    dinfo = q_drv_map.get(dn, drv_map.get(dn, {}))
                    quali_laps_rows.append({
                        "year": year, "era": ev["era"], "round_number": ev["round_number"],
                        "circuit": ev["circuit_short_name"], "session_key": qk,
                        "driver_number": dn,
                        "driver_code": dinfo.get("name_acronym") or ff1_q_map.get(dn, {}).get("abbreviation", f"D{dn}"),
                        "team_name": dinfo.get("team_name") or ff1_q_map.get(dn, {}).get("team_name_ff1", "Unknown"),
                        "lap_number": int(l["lap_number"]),
                        "date_start": l.get("date_start"),
                        "lap_duration": l.get("lap_duration"),
                        "duration_sector_1": l.get("duration_sector_1"),
                        "duration_sector_2": l.get("duration_sector_2"),
                        "duration_sector_3": l.get("duration_sector_3"),
                        "is_pit_out_lap": bool(l.get("is_pit_out_lap", False)),
                        "i1_speed": l.get("i1_speed"),
                        "i2_speed": l.get("i2_speed"),
                        "st_speed": l.get("st_speed"),
                    })

                for s in q_stints:
                    dn = int(s["driver_number"])
                    dinfo = q_drv_map.get(dn, drv_map.get(dn, {}))
                    quali_stints_rows.append({
                        "year": year, "era": ev["era"], "round_number": ev["round_number"],
                        "circuit": ev["circuit_short_name"], "session_key": qk,
                        "driver_number": dn,
                        "driver_code": dinfo.get("name_acronym") or ff1_q_map.get(dn, {}).get("abbreviation", f"D{dn}"),
                        "team_name": dinfo.get("team_name") or ff1_q_map.get(dn, {}).get("team_name_ff1", "Unknown"),
                        "stint_number": s.get("stint_number"),
                        "lap_start": s.get("lap_start"),
                        "lap_end": s.get("lap_end"),
                        "compound": s.get("compound"),
                        "tyre_age_at_start": s.get("tyre_age_at_start"),
                    })

                for w in q_weather:
                    quali_weather_rows.append({
                        "year": year, "era": ev["era"], "round_number": ev["round_number"],
                        "circuit": ev["circuit_short_name"], "session_key": qk,
                        "date": w.get("date"),
                        "air_temperature": w.get("air_temperature"),
                        "track_temperature": w.get("track_temperature"),
                        "humidity": w.get("humidity"),
                        "rainfall": w.get("rainfall"),
                        "wind_speed": w.get("wind_speed"),
                    })

                for m in q_rcm:
                    quali_rcm_rows.append({
                        "year": year, "era": ev["era"], "round_number": ev["round_number"],
                        "circuit": ev["circuit_short_name"], "session_key": qk,
                        "date": m.get("date"),
                        "lap_number": m.get("lap_number"),
                        "category": m.get("category"),
                        "flag": m.get("flag"),
                        "scope": m.get("scope"),
                        "sector": m.get("sector"),
                        "qualifying_phase": m.get("qualifying_phase"),
                        "driver_number": m.get("driver_number"),
                        "message": m.get("message"),
                    })

                for sg in q_sg:
                    starting_grid_rows.append({
                        "year": year, "era": ev["era"], "round_number": ev["round_number"],
                        "circuit": ev["circuit_short_name"], "session_key": qk,
                        "driver_number": int(sg["driver_number"]),
                        "grid_position_of1": sg.get("position"),
                        "lap_duration_of1": sg.get("lap_duration"),
                    })

                all_qdns = sorted(set(q_drv_map.keys()) | set(ff1_q_map.keys()) | set(of1_qres_map.keys()))
                for dn in all_qdns:
                    dinfo = q_drv_map.get(dn, drv_map.get(dn, {}))
                    fq = ff1_q_map.get(dn, {})
                    oq = of1_qres_map.get(dn, {})
                    fr = ff1_r_map.get(dn, {})
                    quali_results_rows.append({
                        "year": year, "era": ev["era"], "round_number": ev["round_number"],
                        "circuit": ev["circuit_short_name"], "session_key": qk,
                        "driver_number": dn,
                        "driver_code": dinfo.get("name_acronym") or fq.get("abbreviation", f"D{dn}"),
                        "full_name": dinfo.get("full_name", ""),
                        "team_name": dinfo.get("team_name") or fq.get("team_name_ff1", "Unknown"),
                        "quali_position_ff1": fq.get("quali_position_ff1"),
                        "quali_position_of1": oq.get("position"),
                        "q1_s": fq.get("q1_s"),
                        "q2_s": fq.get("q2_s"),
                        "q3_s": fq.get("q3_s"),
                        "race_grid_position_ff1": fr.get("grid_position"),
                    })

    # Save all compact parquet files
    tables = {
        "events": pd.DataFrame(all_events),
        "race_laps": pd.DataFrame(race_laps_rows),
        "race_stints": pd.DataFrame(race_stints_rows),
        "race_pits": pd.DataFrame(race_pits_rows),
        "race_weather": pd.DataFrame(race_weather_rows),
        "race_rcm": pd.DataFrame(race_rcm_rows),
        "race_results": pd.DataFrame(race_results_rows),
        "race_overtakes": pd.DataFrame(race_overtakes_rows),
        "quali_laps": pd.DataFrame(quali_laps_rows),
        "quali_stints": pd.DataFrame(quali_stints_rows),
        "quali_weather": pd.DataFrame(quali_weather_rows),
        "quali_rcm": pd.DataFrame(quali_rcm_rows),
        "quali_results": pd.DataFrame(quali_results_rows),
        "starting_grid": pd.DataFrame(starting_grid_rows),
    }

    suffix = "_smoke" if args.smoke else ""
    for name, df in tables.items():
        for col in df.columns:
            if df[col].dtype == object:
                # Check if column mixes numeric and non-numeric strings (e.g. 'RT' in position)
                non_null = df[col].dropna()
                if len(non_null) > 0:
                    types_present = {type(v) for v in non_null}
                    if len(types_present) > 1 or any(isinstance(v, (list, dict)) for v in non_null):
                        df[col] = df[col].map(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
        df.to_parquet(out_dir / f"{name}{suffix}.parquet", index=False)

    # Compute missingness & coverage audit specifically for 2026
    def filter_2026(df: pd.DataFrame) -> pd.DataFrame:
        return df[df["year"] == 2026] if (not df.empty and "year" in df.columns) else pd.DataFrame()

    rl26 = filter_2026(tables["race_laps"])
    rs26 = filter_2026(tables["race_stints"])
    rp26 = filter_2026(tables["race_pits"])
    rw26 = filter_2026(tables["race_weather"])
    rrcm26 = filter_2026(tables["race_rcm"])
    rres26 = filter_2026(tables["race_results"])
    rov26 = filter_2026(tables["race_overtakes"])
    ql26 = filter_2026(tables["quali_laps"])
    qres26 = filter_2026(tables["quali_results"])
    sg26 = filter_2026(tables["starting_grid"])

    def miss_pct(df: pd.DataFrame, col: str) -> float:
        if df.empty or col not in df.columns:
            return 100.0
        return round(float(df[col].isna().mean() * 100.0), 2)

    # Extract 2026 roster summary
    roster_2026 = (
        rres26.groupby(["team_name", "driver_code", "driver_number", "full_name"], as_index=False)
        .agg(starts=("round_number", "count"), first_round=("round_number", "min"), last_round=("round_number", "max"))
        .sort_values(["team_name", "starts"], ascending=[True, False])
        .to_dict(orient="records")
    )

    audit = {
        "data_cutoff_utc": DATA_CUTOFF_UTC,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "is_smoke": args.smoke,
        "completed_events_by_year": tables["events"].groupby("year").size().to_dict() if not tables["events"].empty else {},
        "fastf1_live_timing_probe": ff1_live_probe,
        "endpoint_status_counts": endpoint_status_counts,
        "table_row_counts": {k: int(len(v)) for k, v in tables.items()},
        "coverage_2026": {
            "timing_lap_duration_missing_pct": miss_pct(rl26, "lap_duration"),
            "timing_sector1_missing_pct": miss_pct(rl26, "duration_sector_1"),
            "gaps_gap_to_leader_s_missing_pct": miss_pct(rl26, "gap_to_leader_s"),
            "gaps_interval_s_missing_pct": miss_pct(rl26, "interval_s"),
            "positions_openf1_missing_pct": miss_pct(rl26, "openf1_position"),
            "grid_ff1_missing_pct": miss_pct(rres26, "grid_position_ff1"),
            "grid_of1_rows": int(len(sg26)),
            "stints_compound_missing_pct": miss_pct(rs26, "compound"),
            "stints_tyre_age_missing_pct": miss_pct(rs26, "tyre_age_at_start"),
            "pits_pit_duration_missing_pct": miss_pct(rp26, "pit_duration"),
            "pits_lane_duration_missing_pct": miss_pct(rp26, "lane_duration"),
            "pits_stop_duration_missing_pct": miss_pct(rp26, "stop_duration"),
            "weather_rainfall_missing_pct": miss_pct(rw26, "rainfall"),
            "weather_track_temp_missing_pct": miss_pct(rw26, "track_temperature"),
            "race_control_rows": int(len(rrcm26)),
            "overtakes_rows": int(len(rov26)),
            "quali_laps_duration_missing_pct": miss_pct(ql26, "lap_duration"),
            "quali_q1_missing_pct": miss_pct(qres26, "q1_s"),
        },
        "field_sources": {
            "timing_laps_and_sectors": {"primary": "openf1:/laps", "fallback": "none (fastf1 live timing requires F1 account auth)"},
            "gaps_and_intervals": {"primary": "openf1:/intervals (snapped to lap completion)", "secondary": "cumulative openf1:/laps durations"},
            "starting_grid": {"primary": "fastf1:results.GridPosition (Ergast/Jolpica)", "secondary": "openf1:/starting_grid (under qualifying session_key)"},
            "tire_stints": {"primary": "openf1:/stints", "fallback": "none"},
            "pit_stops": {"primary": "openf1:/pit (lane_duration, stop_duration, pit_duration)", "fallback": "openf1:/laps.is_pit_out_lap"},
            "positions": {"primary": "openf1:/position (snapped to lap end)", "secondary": "cumulative timing rank + fastf1:results.Position"},
            "weather": {"primary": "openf1:/weather", "fallback": "none"},
            "race_control": {"primary": "openf1:/race_control", "fallback": "none"},
            "overtakes": {"primary": "openf1:/overtakes", "secondary": "lap-end position transitions excluding pit laps"},
            "qualifying_official_segments": {"primary": "fastf1:Q.results (Q1/Q2/Q3, Position)", "secondary": "openf1:/laps + /stints + /race_control"},
            "classification_and_retirements": {"primary": "fastf1:R.results (ClassifiedPosition, Status)", "secondary": "openf1:/session_result (dnf, dns, dsq)"},
        },
        "roster_2026_observed": roster_2026,
        "interval_audit": interval_audit_rows,
    }

    with (out_dir / f"data_audit{suffix}.json").open("w") as f:
        json.dump(audit, f, indent=2)

    print("\n=== AUDIT SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in audit.items() if k not in ("roster_2026_observed", "interval_audit", "endpoint_status_counts")}, indent=2), flush=True)
    print(f"2026 distinct teams: {len(set(r['team_name'] for r in roster_2026))}, distinct drivers: {len(roster_2026)}", flush=True)


if __name__ == "__main__":
    main()
