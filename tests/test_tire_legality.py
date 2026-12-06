"""Automated tests for 2026 FIA tire legality and physical tire inventory tracking."""
from __future__ import annotations

from f1sim2026 import (
    QualifyingConfig,
    QualifyingEngine,
    RaceConfig,
    RaceEngine,
    check_race_tire_legality,
    default_pre_qualifying_inventory,
)
from f1sim2026.rules import apply_q3_soft_return_rule
from f1sim2026.schemas import WeatherSegment


def test_dry_two_compound_legality_rule():
    assert check_race_tire_legality({"MEDIUM", "HARD"}, wet_race_occurred=False) is True
    assert check_race_tire_legality({"SOFT", "MEDIUM"}, wet_race_occurred=False) is True
    assert check_race_tire_legality({"MEDIUM"}, wet_race_occurred=False) is False
    assert check_race_tire_legality({"HARD"}, wet_race_occurred=False) is False
    # Wet waiver
    assert check_race_tire_legality({"MEDIUM"}, wet_race_occurred=True) is True
    assert check_race_tire_legality({"MEDIUM", "INTERMEDIATE"}, wet_race_occurred=False) is True


def test_q3_soft_return_rule():
    invs = {
        "NOR": default_pre_qualifying_inventory("NOR"),
        "PER": default_pre_qualifying_inventory("PER"),
    }
    post = apply_q3_soft_return_rule(invs, q3_drivers={"NOR"})
    nor_q3 = [ts for ts in post["NOR"] if ts.set_id == "NOR_SOFT_Q3"][0]
    per_q3 = [ts for ts in post["PER"] if ts.set_id == "PER_SOFT_Q3"][0]
    assert nor_q3.returned is True
    assert per_q3.returned is False
    assert per_q3.q3_reserved is False


def test_all_ai_finishers_satisfy_2026_dry_tire_legality():
    eng = RaceEngine()
    eng.reset(RaceConfig(circuit="Melbourne", player_team=None, ai_policy="learned", grid_mode="custom"), seed=101)
    while not eng.get_state()["finished"]:
        eng.step({})
    final = eng.get_state()
    finishers = [c for c in final["cars"] if c["status"] == "FINISHED" or c["status"].startswith("+")]
    assert len(finishers) >= 15
    for c in finishers:
        assert c["tire_legality_ok"] is True, f"{c['driver_code']} violated dry 2-compound rule: {c['compounds_used']}"
        assert len(c["dry_compounds_used"]) >= 2


def test_player_single_compound_dry_race_flagged_illegal():
    """Forcing a player driver to never pit on a dry race must trigger DSQ_TIRE_LEGALITY."""
    eng = RaceEngine()
    eng.reset(
        RaceConfig(
            circuit="Melbourne",
            total_laps=25,
            player_team="McLaren",
            grid_mode="custom",
            starting_compounds={"NOR": "MEDIUM", "PIA": "MEDIUM"},
            enable_retirements=False,
            enable_safety_cars=False,
            enable_red_flags=False,
        ),
        seed=7,
    )
    while not eng.get_state()["finished"]:
        # Force NOR never to pit; let PIA run normally with a legal stop on lap 12
        lap = eng.get_state()["lap"] + 1
        pia_pit = lap == 12
        eng.step({
            "driver_orders": {
                "NOR": {"pit_this_lap": False, "pace_mode": "CONSERVE"},
                "PIA": {"pit_this_lap": pia_pit, "next_compound": "HARD" if pia_pit else None, "pace_mode": "BALANCED"},
            }
        })
    final = eng.get_state()
    nor = next(c for c in final["cars"] if c["driver_code"] == "NOR")
    pia = next(c for c in final["cars"] if c["driver_code"] == "PIA")
    assert nor["tire_legality_ok"] is False
    assert nor["status"] == "DSQ_TIRE_RULE"
    assert nor["points"] == 0
    assert pia["tire_legality_ok"] is True


def test_wet_race_switches_to_wet_compounds_and_waives_dry_rule():
    eng = RaceEngine()
    eng.reset(
        RaceConfig(
            circuit="Silverstone",
            total_laps=35,
            player_team=None,
            grid_mode="custom",
            weather_schedule=[
                WeatherSegment(start_step=1, wetness="DRY", rain_intensity=0.0, track_temp_c=28.0, air_temp_c=20.0),
                WeatherSegment(start_step=14, wetness="WET", rain_intensity=0.78, track_temp_c=20.0, air_temp_c=17.0),
                WeatherSegment(start_step=25, wetness="DAMP", rain_intensity=0.35, track_temp_c=21.0, air_temp_c=18.0),
            ],
        ),
        seed=42,
    )
    while not eng.get_state()["finished"]:
        eng.step({})
    final = eng.get_state()
    assert final["wet_race_occurred"] is True
    finishers = [c for c in final["cars"] if c["status"] != "DNF"]
    wet_users = [c for c in finishers if any(x in ("INTERMEDIATE", "WET") for x in c["compounds_used"])]
    assert len(wet_users) == len(finishers), "Every finisher must switch to wet/inter tires in heavy rain"
    assert all(c["tire_legality_ok"] for c in finishers)
