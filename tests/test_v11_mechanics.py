"""Invariant tests for all 7 f1sim2026 v1.1 engine upgrades."""
from __future__ import annotations

from f1sim2026 import QualifyingConfig, QualifyingEngine, RaceConfig, RaceEngine, WeatherSegment


def test_continuous_wet_qualifying_stints():
    """Verify wet qualifying runs use multi-lap continuous_wet stints."""
    q = QualifyingEngine()
    q.reset(
        QualifyingConfig(
            circuit="Interlagos",
            player_team=None,
            weather_schedule=[WeatherSegment(start_step=0, wetness="WET", rain_intensity=0.65, track_temp_c=19.0, air_temp_c=17.0)],
        ),
        seed=101,
    )
    continuous_releases = 0
    continuous_flying = 0
    while not q.get_state()["finished"]:
        st = q.step({"advance_minutes": 1})
        for ev in st["events_last_step"]:
            if ev["type"] == "LEAVE_GARAGE" and ev.get("run_plan") == "continuous_wet":
                continuous_releases += 1
            if ev["type"] == "FLYING_LAP" and ev.get("run_plan") == "continuous_wet":
                continuous_flying += 1
    assert continuous_releases >= 20
    # Multi-lap stints must produce multiple timed flying laps per release on average
    assert continuous_flying > continuous_releases


def test_sprint_weekend_end_to_end_points_and_no_mandatory_stop():
    """Verify Sprint Qualifying -> 100km Sprint Race runs ~19 laps, scores 8..1, and needs no dry stop."""
    r = RaceEngine()
    st0 = r.reset(
        RaceConfig(circuit="Shanghai", session_format="sprint_race", grid_mode="auto_qualifying", player_team=None, enable_red_flags=False),
        seed=2026,
    )
    assert st0["session_type"] == "SPRINT_RACE"
    assert st0["total_laps"] == 19
    while not r.get_state()["finished"]:
        r.step({})
    fin = r.get_state()
    pts = [c["points"] for c in fin["cars"][:10]]
    assert pts == [8, 7, 6, 5, 4, 3, 2, 1, 0, 0]
    # Dry finishers with 0 pit stops remain 100% tire-legal in Sprint races
    zero_stop_finishers = [c for c in fin["cars"] if c["status"] == "FINISHED" and c["pit_stops"] == 0]
    assert len(zero_stop_finishers) >= 10
    assert all(c["tire_legality_ok"] for c in zero_stop_finishers)


def test_race_red_flag_free_tire_change_and_standing_restart():
    """Verify scripted Race Red Flag triggers free tire swap (pit_stops unchanged) and standing restart."""
    r = RaceEngine()
    r.reset(
        RaceConfig(
            circuit="Melbourne",
            player_team="McLaren",
            grid_mode="custom",
            red_flag_laps=[10],
            enable_safety_cars=False,
            enable_retirements=False,
        ),
        seed=42,
    )
    for _ in range(10):
        st = r.step({})
    assert st["lap"] == 10
    assert st["track_status"] == "RED_FLAG"
    assert st["red_flag_count"] == 1
    assert any(ev["type"] == "RED_FLAG" for ev in st["events_last_lap"])

    nor_before = next(c for c in st["cars"] if c["driver_code"] == "NOR")
    req_comp = "HARD" if nor_before["compound"] != "HARD" else "MEDIUM"
    st_restart = r.step({"driver_orders": {"NOR": {"red_flag_compound": req_comp, "pace_mode": "PUSH"}}})
    assert st_restart["track_status"] == "GREEN"
    assert any(ev["type"] == "STANDING_RESTART" for ev in st_restart["events_last_lap"])
    assert any(ev["type"] == "RED_FLAG_TIRE_CHANGE" and ev["driver_code"] == "NOR" for ev in st_restart["events_last_lap"])
    nor_after = next(c for c in st_restart["cars"] if c["driver_code"] == "NOR")
    assert nor_after["compound"] == req_comp
    assert nor_after["pit_stops"] == nor_before["pit_stops"]  # Free tire change under Red Flag!
    assert nor_after["red_flag_tire_changes"] == 1
    assert req_comp in nor_after["dry_compounds_used"]


def test_double_stack_queuing_delay_and_team_order_swap():
    """Verify same-lap teammate pitting incurs double-stack delay and swap_teammates yields cleanly."""
    r = RaceEngine()
    r.reset(
        RaceConfig(
            circuit="Melbourne",
            player_team="McLaren",
            grid_mode="custom",
            custom_grid=[
                "NOR", "PIA", "ANT", "RUS", "LEC", "HAM", "VER", "HAD", "SAI", "ALB",
                "LAW", "LIN", "BEA", "OCO", "HUL", "BOR", "GAS", "COL", "ALO", "STR",
                "PER", "BOT",
            ],
            enable_safety_cars=False,
            enable_red_flags=False,
            enable_retirements=False,
            enable_mistakes=False,
        ),
        seed=12,
    )
    r.step({})  # Lap 1
    # Place NOR immediately ahead of PIA by 0.6s to deterministically test team-order swap
    r._state["cars"]["PIA"]["cumulative_time_s"] = round(r._state["cars"]["NOR"]["cumulative_time_s"] + 0.6, 3)
    r._state["cars"]["NOR"]["position"] = 1
    r._state["cars"]["PIA"]["position"] = 2
    r._state["cars"]["PIA"]["interval_to_ahead_s"] = 0.6

    st_swap = r.step({"swap_teammates": True})
    assert any(ev["type"] == "TEAM_ORDER_SWAP" and ev["yielding_driver"] == "NOR" and ev["passing_driver"] == "PIA" for ev in st_swap["events_last_lap"])

    # Now pit BOTH teammates on Lap 3 while within <2s -> verify DOUBLE_STACK event and positive delay
    r._state["cars"]["NOR"]["cumulative_time_s"] = round(r._state["cars"]["PIA"]["cumulative_time_s"] + 1.2, 3)
    st_ds = r.step({
        "driver_orders": {
            "PIA": {"pit_this_lap": True, "next_compound": "HARD"},
            "NOR": {"pit_this_lap": True, "next_compound": "HARD"},
        }
    })
    ds_events = [ev for ev in st_ds["events_last_lap"] if ev["type"] == "DOUBLE_STACK"]
    assert len(ds_events) == 1
    assert ds_events[0]["team"] == "McLaren"
    assert ds_events[0]["delay_s"] > 0.5


def test_steward_penalties_pit_served_and_post_race_and_blue_flags():
    """Verify pending steward penalties are served in pit lane or applied post-race, and blue flags fire."""
    r = RaceEngine()
    r.reset(
        RaceConfig(
            circuit="Monza",
            total_laps=6,
            player_team="McLaren",
            grid_mode="custom",
            enable_safety_cars=False,
            enable_red_flags=False,
            enable_retirements=False,
            enable_mistakes=False,
        ),
        seed=55,
    )
    r.step({})  # Lap 1
    # Assign 5s pending penalty to NOR (served at pit) and 10s pending penalty to PIA (applied post-race)
    r._state["cars"]["NOR"]["pending_penalty_s"] = 5
    r._state["cars"]["NOR"]["total_penalty_s"] = 5
    r._state["cars"]["PIA"]["pending_penalty_s"] = 10
    r._state["cars"]["PIA"]["total_penalty_s"] = 10

    # Create a lapped backmarker (BOT) in overlapping track phase right ahead of leader to verify BLUE_FLAG_TRAFFIC
    leader_code = r._ordered_active_codes()[0]
    base_lap = r.params.get_track("Monza")["base_race_lap_s"]
    r._state["cars"]["BOT"]["laps_down"] = 1
    r._state["cars"]["BOT"]["cumulative_time_s"] = round(r._state["cars"][leader_code]["cumulative_time_s"] + base_lap + 0.9, 3)

    st2 = r.step({"driver_orders": {"NOR": {"pit_this_lap": True, "next_compound": "HARD"}}})
    assert any(ev["type"] == "PENALTY_SERVED" and ev["driver_code"] == "NOR" and ev["seconds"] == 5 for ev in st2["events_last_lap"])
    assert any(ev["type"] == "BLUE_FLAG_TRAFFIC" and ev["backmarker"] == "BOT" for ev in st2["events_last_lap"])

    # Run to chequered flag keeping PIA out (no pit) -> verify post-race 10s penalty applied!
    post_race_events = []
    while not r.get_state()["finished"]:
        st = r.step({"driver_orders": {"PIA": {"pit_this_lap": False}, "NOR": {"pit_this_lap": False}}})
        post_race_events.extend(st["events_last_lap"])
    assert any(ev["type"] == "PENALTY_APPLIED_POST_RACE" and ev["driver_code"] == "PIA" and ev["seconds"] == 10 for ev in post_race_events)


def test_native_reserve_drivers_and_c1_c5_pirelli_allocations():
    """Verify native reserve drivers (CAM, HIR, TSU) work directly in custom_grid and C1-C5 allocations expose properly."""
    r = RaceEngine()
    custom_with_reserves = [
        "VER", "RUS", "NOR", "HAD", "LIN", "ANT", "TSU", "GAS", "COL", "LEC",
        "HAM", "HUL", "BOR", "ALB", "CAM", "PER", "PIA", "ALO", "BOT", "SAI",
        "STR", "BEA",
    ]
    st0 = r.reset(
        RaceConfig(circuit="Lusail", total_laps=5, grid_mode="custom", custom_grid=custom_with_reserves, player_team=None),
        seed=99,
    )
    assert st0["pirelli_allocation"] == {"HARD": "C1", "MEDIUM": "C2", "SOFT": "C3"}
    codes = {c["driver_code"] for c in st0["cars"]}
    assert "CAM" in codes and "TSU" in codes
    assert "OCO" not in codes and "LAW" not in codes
    cam = next(c for c in st0["cars"] if c["driver_code"] == "CAM")
    assert cam["team"] == "Haas F1 Team" and cam["driver_number"] == 51
    assert cam["pirelli_c_compound"] in ("C1", "C2", "C3")

    # Also verify Las Vegas exposes C3-C4-C5 street allocation
    st_lv = r.reset(RaceConfig(circuit="Las Vegas", total_laps=3, grid_mode="custom", custom_grid=custom_with_reserves, player_team=None), seed=99)
    assert st_lv["pirelli_allocation"] == {"HARD": "C3", "MEDIUM": "C4", "SOFT": "C5"}
