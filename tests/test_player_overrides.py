"""Automated tests for player strategy overrides and reactive rival AI propagation."""
from __future__ import annotations

from f1sim2026 import RaceConfig, RaceEngine


def test_player_pit_override_executes_and_propagates_to_rivals():
    """Paired same-seed counterfactual: only difference is a player pit call on lap 14."""
    eng_base = RaceEngine()
    eng_base.reset(
        RaceConfig(
            circuit="Barcelona",
            player_team="Mercedes",
            ai_policy="learned",
            grid_mode="custom",
            enable_safety_cars=False,
            enable_retirements=False,
        ),
        seed=88,
    )
    for _ in range(13):
        eng_base.step({})
    snap = eng_base.save_state()

    # Branch A: baseline (no forced pit on lap 14)
    eng_base.step({"driver_orders": {"RUS": {"pit_this_lap": False, "pace_mode": "BALANCED"}}})
    while not eng_base.get_state()["finished"]:
        eng_base.step({})
    base_final = eng_base.get_state()

    # Branch B: force RUS to pit early on lap 14 onto HARD tires
    eng_cf = RaceEngine()
    eng_cf.load_state(snap)
    cur_rus = next(c for c in eng_cf.get_state()["cars"] if c["driver_code"] == "RUS")
    nxt = "HARD" if cur_rus["compound"] != "HARD" else "MEDIUM"
    st14 = eng_cf.step({"driver_orders": {"RUS": {"pit_this_lap": True, "next_compound": nxt, "pace_mode": "PUSH"}}})
    rus14 = next(c for c in st14["cars"] if c["driver_code"] == "RUS")
    assert 14 in rus14["pit_laps"]
    assert rus14["compound"] == nxt

    while not eng_cf.get_state()["finished"]:
        eng_cf.step({})
    cf_final = eng_cf.get_state()

    # Confirm intervention propagated beyond RUS to other cars in the field
    diffs = 0
    for c_b in base_final["cars"]:
        if c_b["driver_code"] == "RUS":
            continue
        c_cf = next(c for c in cf_final["cars"] if c["driver_code"] == c_b["driver_code"])
        if abs((c_b["cumulative_time_s"] or 0.0) - (c_cf["cumulative_time_s"] or 0.0)) > 0.01 or c_b["pit_laps"] != c_cf["pit_laps"]:
            diffs += 1
    assert diffs >= 1, "Rivals must react / experience propagated traffic/strategy changes after player override"


def test_custom_grid_override_honored_exactly():
    custom = [
        "BOT", "PER", "HUL", "BOR", "ALO", "STR", "GAS", "COL", "OCO", "BEA",
        "LAW", "LIN", "ALB", "SAI", "VER", "HAD", "HAM", "LEC", "PIA", "NOR",
        "ANT", "RUS",
    ]
    eng = RaceEngine()
    st0 = eng.reset(RaceConfig(circuit="Monza", grid_mode="custom", custom_grid=custom), seed=12)
    assert [c["driver_code"] for c in st0["cars"]] == custom
    assert [c["grid_position"] for c in st0["cars"]] == list(range(1, 23))
