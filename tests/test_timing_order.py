"""Automated tests for consistent lap timing, cumulative times, gaps, and running order."""
from __future__ import annotations

from f1sim2026 import RaceConfig, RaceEngine


def test_timing_order_and_gap_consistency_every_lap():
    eng = RaceEngine()
    eng.reset(RaceConfig(circuit="Monza", player_team=None, grid_mode="custom", ai_policy="learned"), seed=123)
    while not eng.get_state()["finished"]:
        st = eng.step({})
        cars = st["cars"]
        assert len(cars) == 22
        positions = [c["position"] for c in cars]
        assert positions == list(range(1, 23)), "Positions must be a strict permutation 1..22"

        running = [c for c in cars if c["status"] in ("RUNNING", "FINISHED") or c["status"].startswith("+")]
        if running:
            # Cumulative times must be non-decreasing across running order
            for i in range(1, len(running)):
                assert running[i]["cumulative_time_s"] >= running[i - 1]["cumulative_time_s"] - 1e-6
                expected_iv = round(running[i]["cumulative_time_s"] - running[i - 1]["cumulative_time_s"], 3)
                assert abs(running[i]["interval_to_ahead_s"] - expected_iv) <= 0.002
            leader_t = running[0]["cumulative_time_s"]
            assert running[0]["gap_to_leader_s"] == 0.0
            for c in running:
                expected_gap = round(c["cumulative_time_s"] - leader_t, 3)
                assert abs(c["gap_to_leader_s"] - expected_gap) <= 0.002
                assert c["last_lap_time_s"] is not None and c["last_lap_time_s"] > 45.0

        # DNFs must rank after all running/classified cars
        seen_dnf = False
        for c in cars:
            if c["status"] == "DNF":
                seen_dnf = True
            elif c["status"] != "DSQ_TIRE_RULE":
                assert not seen_dnf, "Running car ranked behind DNF"


def test_2026_points_distribution_no_fastest_lap_bonus():
    eng = RaceEngine()
    eng.reset(RaceConfig(circuit="Melbourne", player_team=None, grid_mode="custom", enable_retirements=False), seed=55)
    while not eng.get_state()["finished"]:
        eng.step({})
    final = eng.get_state()
    expected_pts = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1] + [0] * 12
    actual_pts = [c["points"] for c in final["cars"]]
    assert actual_pts == expected_pts
    assert sum(actual_pts) == 101
