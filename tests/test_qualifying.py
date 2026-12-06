"""Automated tests for 2026 Grand Prix Qualifying (Q1/Q2/Q3) rules and Race handoff."""
from __future__ import annotations

import pytest

from f1sim2026 import (
    GridPenalty,
    QualifyingConfig,
    QualifyingEngine,
    RaceConfig,
    RaceEngine,
    UnsupportedSessionFormatError,
    apply_grid_penalties,
    check_107_percent_rule,
)
from f1sim2026.rules import rank_segment_entries
from f1sim2026.schemas import QualifyingClassificationRow, WeatherSegment


def test_2026_22car_q1_q2_q3_eliminations_and_handoff():
    q = QualifyingEngine()
    q.reset(QualifyingConfig(circuit="Melbourne", player_team=None), seed=2026)
    handoff = q.run_auto()

    raw = handoff.raw_qualifying_classification
    assert len(raw) == 22
    assert len([r for r in raw if r.eliminated_in == "Q3"]) == 10
    assert len([r for r in raw if r.eliminated_in == "Q2"]) == 6
    assert len([r for r in raw if r.eliminated_in == "Q1"]) == 6

    # Pass handoff into RaceEngine and verify exact starting grid match
    r = RaceEngine()
    st0 = r.reset(RaceConfig(circuit="Melbourne", grid_mode="handoff", qualifying_handoff=handoff), seed=2026)
    assert [c["driver_code"] for c in st0["cars"]] == [g.driver_code for g in handoff.starting_grid]
    # Verify Q3 drivers returned their Q3 soft set
    q3_codes = {r.driver_code for r in raw[:10]}
    for code in q3_codes:
        q3_sets = [ts for ts in handoff.remaining_tire_inventories[code] if ts.set_id.endswith("_SOFT_Q3")]
        assert q3_sets[0].returned is True


def test_tie_break_chronological_first_setter_wins():
    entries = [
        {"driver_code": "VER", "best_time_s": 72.000, "best_time_ts": 54.2, "left_pit_lane": True},
        {"driver_code": "RUS", "best_time_s": 72.000, "best_time_ts": 51.8, "left_pit_lane": True},
        {"driver_code": "ANT", "best_time_s": 72.100, "best_time_ts": 50.1, "left_pit_lane": True},
        {"driver_code": "LEC", "best_time_s": None, "best_time_ts": None, "left_pit_lane": True},
        {"driver_code": "HAM", "best_time_s": None, "best_time_ts": None, "left_pit_lane": False},
    ]
    ranked = rank_segment_entries(entries)
    assert [r["driver_code"] for r in ranked] == ["RUS", "VER", "ANT", "LEC", "HAM"]


def test_107_percent_rule_dry_and_wet_waiver():
    q1 = {"RUS": 80.0, "BOT": 84.5, "PER": 86.2, "STR": None}
    dry = check_107_percent_rule(q1, track_declared_wet=False)
    assert dry["RUS"] is False
    assert dry["BOT"] is False  # 84.5 <= 85.6
    assert dry["PER"] is True   # 86.2 > 85.6
    assert dry["STR"] is True   # No time set

    wet = check_107_percent_rule(q1, track_declared_wet=True)
    assert all(v is False for v in wet.values())


def test_grid_penalties_separate_from_raw_qualifying():
    raw = [
        QualifyingClassificationRow(position=i + 1, driver_code=f"D{i+1:02d}", driver_number=i + 1, team="T", eliminated_in="Q3" if i < 10 else ("Q2" if i < 16 else "Q1"))
        for i in range(22)
    ]
    penalties = [
        GridPenalty(driver_code="D01", penalty_type="places", places=5, reason="Gearbox"),
        GridPenalty(driver_code="D03", penalty_type="back_of_grid", reason="New PU"),
        GridPenalty(driver_code="D10", penalty_type="pit_lane", reason="Parc ferme"),
    ]
    grid = apply_grid_penalties(raw, penalties)
    # Raw qualifying still has D01 on pole
    assert raw[0].driver_code == "D01"
    # On grid: D02 inherits P1, D01 drops to P6 (index 5), D03 goes to P21 (back of grid), D10 to P22 (pit lane)
    by_code = {g.driver_code: g for g in grid}
    assert by_code["D02"].grid_position == 1
    assert by_code["D01"].grid_position == 6
    assert by_code["D01"].raw_qualifying_position == 1
    assert by_code["D03"].grid_position == 21
    assert by_code["D10"].grid_position == 22
    assert by_code["D10"].pit_lane_start is True


def test_playable_qualifying_player_send_out_and_tire_choice():
    q = QualifyingEngine()
    st0 = q.reset(QualifyingConfig(circuit="Monza", player_team="Ferrari"), seed=77)
    assert st0["segment"] == "Q1"
    lec_info = next(d for d in st0["player_drivers"] if d["driver_code"] == "LEC")
    soft_id = next(t["set_id"] for t in lec_info["available_tire_sets"] if t["compound"] == "SOFT")

    st1 = q.step({
        "driver_orders": {
            "LEC": {"send_out": True, "tire_set_id": soft_id, "run_plan": "single_push"},
            "HAM": {"send_out": False},
        },
        "advance_minutes": 3,
    })
    lec_lb = next(r for r in st1["leaderboard"] if r["driver_code"] == "LEC")
    ham_lb = next(r for r in st1["leaderboard"] if r["driver_code"] == "HAM")
    assert lec_lb["runs_in_segment"] == 1
    assert ham_lb["runs_in_segment"] == 0


def test_sprint_qualifying_2026_rules_and_mandatory_compounds():
    q = QualifyingEngine()
    st0 = q.reset(QualifyingConfig(circuit="Shanghai", session_format="sprint_qualifying", player_team="McLaren"), seed=7)
    assert st0["session_type"] == "SPRINT_QUALIFYING"
    assert st0["segment"] == "SQ1"
    assert st0["minutes_remaining_in_segment"] == 12
    # Mandatory MEDIUM in dry SQ1
    p_nor = next(d for d in st0["player_drivers"] if d["driver_code"] == "NOR")
    assert p_nor["mandatory_compound"] == "MEDIUM"
    assert all(ts["compound"] == "MEDIUM" for ts in p_nor["available_tire_sets"])

    handoff = q.run_auto()
    assert handoff.session_format == "sprint_qualifying"
    assert len(handoff.raw_qualifying_classification) == 22
    assert sum(1 for r in handoff.raw_qualifying_classification if r.eliminated_in == "SQ1") == 6
    assert sum(1 for r in handoff.raw_qualifying_classification if r.eliminated_in == "SQ2") == 6
    assert sum(1 for r in handoff.raw_qualifying_classification if r.eliminated_in == "SQ3") == 10


def test_qualifying_passes_exact_remaining_tire_sets_into_race():
    """Verify Q1/Q2/Q3 tire usage, age_laps, fresh flags, and Q3 Soft returns persist into RaceEngine."""
    q = QualifyingEngine()
    q.reset(QualifyingConfig(circuit="Melbourne", player_team=None), seed=2026)
    handoff = q.run_auto()

    q3_driver = handoff.raw_qualifying_classification[0].driver_code
    q1_driver = handoff.raw_qualifying_classification[-1].driver_code

    r = RaceEngine()
    st0 = r.reset(
        RaceConfig(
            circuit="Melbourne",
            player_team=handoff.raw_qualifying_classification[0].team,
            grid_mode="handoff",
            qualifying_handoff=handoff,
        ),
        seed=2026,
    )

    # Confirm RaceEngine carries exact aged/returned sets from qualifying handoff
    for code in (q3_driver, q1_driver):
        h_inv = {ts.set_id: (ts.age_laps, ts.fresh, ts.returned) for ts in handoff.remaining_tire_inventories[code]}
        r_inv = {ts.set_id: (ts.age_laps, ts.fresh, ts.returned) for ts in r._state["cars"][code]["inventory"]}
        assert r_inv == h_inv

    # Confirm Q3 driver's returned Q3 Soft is excluded from available race tire sets
    q3_player_view = next(d for d in st0["player_drivers"] if d["driver_code"] == q3_driver)
    avail_ids = {t["set_id"] for t in q3_player_view["available_tire_sets"]}
    assert f"{q3_driver}_SOFT_Q3" not in avail_ids
    # Confirm at least one scrubbed Soft from Qualifying appears with age_laps >= 3
    scrubbed_softs = [t for t in q3_player_view["available_tire_sets"] if t["compound"] == "SOFT" and not t["fresh"] and t["age_laps"] >= 3]
    assert len(scrubbed_softs) >= 1

