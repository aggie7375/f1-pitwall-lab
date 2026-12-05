"""Automated tests for deterministic seeded reproducibility and save/load state branching."""
from __future__ import annotations

from f1sim2026 import QualifyingConfig, QualifyingEngine, RaceConfig, RaceEngine


def test_qualifying_seed_reproducibility():
    q1 = QualifyingEngine()
    q1.reset(QualifyingConfig(circuit="Silverstone", player_team=None), seed=999)
    h1 = q1.run_auto().model_dump()

    q2 = QualifyingEngine()
    q2.reset(QualifyingConfig(circuit="Silverstone", player_team=None), seed=999)
    h2 = q2.run_auto().model_dump()

    assert h1 == h2


def test_race_seed_reproducibility_and_seed_variation():
    def run_race(seed: int) -> dict:
        eng = RaceEngine()
        eng.reset(RaceConfig(circuit="Lusail", player_team=None, grid_mode="auto_qualifying"), seed=seed)
        while not eng.get_state()["finished"]:
            eng.step({})
        return eng.get_state()

    r_a = run_race(2026)
    r_b = run_race(2026)
    r_c = run_race(2027)
    assert r_a == r_b
    # Different seed should produce distinct lap times
    assert r_a["cars"][0]["cumulative_time_s"] != r_c["cars"][0]["cumulative_time_s"]


def test_save_and_load_state_exact_continuation():
    eng1 = RaceEngine()
    eng1.reset(RaceConfig(circuit="Austin", player_team="Ferrari", grid_mode="custom"), seed=314)
    snap = None
    for _ in range(20):
        eng1.step({})
    snap = eng1.save_state()

    while not eng1.get_state()["finished"]:
        eng1.step({})
    final1 = eng1.get_state()

    eng2 = RaceEngine()
    eng2.load_state(snap)
    while not eng2.get_state()["finished"]:
        eng2.step({})
    final2 = eng2.get_state()

    assert final1 == final2
