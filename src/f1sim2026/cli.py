"""Offline CLI demo for f1sim2026: end-to-end Qualifying -> Race, custom weather, and branching."""
from __future__ import annotations

import argparse
import json
from typing import Any

from f1sim2026.qualifying_engine import QualifyingEngine
from f1sim2026.race_engine import RaceEngine
from f1sim2026.schemas import GridPenalty, QualifyingConfig, RaceConfig, WeatherSegment


def run_demo(
    circuit: str = "Melbourne",
    seed: int = 2026,
    player_team: str = "McLaren",
    wet_late: bool = False,
    sprint: bool = False,
    ai_policy: str = "learned",
    json_out: bool = False,
) -> dict[str, Any]:
    """Run a full offline 2026 Grand Prix or Sprint weekend (Qualifying -> Race + branched pit counterfactual)."""
    q_eng = QualifyingEngine()
    q_cfg = QualifyingConfig(
        session_format="sprint_qualifying" if sprint else "grand_prix_qualifying",
        circuit=circuit,
        player_team=player_team,
        grid_penalties=[GridPenalty(driver_code="VER", penalty_type="places", places=5, reason="PU component penalty (demo)")],
        ai_policy=ai_policy,  # type: ignore[arg-type]
    )
    q_eng.reset(q_cfg, seed=seed)
    handoff = q_eng.run_auto()

    weather_sched = [WeatherSegment(start_step=1, wetness="DRY", rain_intensity=0.0, track_temp_c=33.0, air_temp_c=24.0)]
    if wet_late and not sprint:
        weather_sched.extend([
            WeatherSegment(start_step=30, wetness="DAMP", rain_intensity=0.45, track_temp_c=25.0, air_temp_c=20.0),
            WeatherSegment(start_step=36, wetness="WET", rain_intensity=0.75, track_temp_c=22.0, air_temp_c=19.0),
            WeatherSegment(start_step=46, wetness="DRY", rain_intensity=0.0, track_temp_c=27.0, air_temp_c=21.0),
        ])

    r_eng = RaceEngine()
    r_cfg = RaceConfig(
        session_format="sprint_race" if sprint else "grand_prix",
        circuit=circuit,
        player_team=player_team,
        ai_policy=ai_policy,  # type: ignore[arg-type]
        grid_mode="handoff",
        qualifying_handoff=handoff,
        weather_schedule=weather_sched,
    )
    r_eng.reset(r_cfg, seed=seed)

    branch_lap = 8 if sprint else 15
    saved_snapshot = None
    while not r_eng.get_state()["finished"]:
        cur_lap = r_eng.get_state()["lap"]
        if cur_lap == branch_lap - 1:
            saved_snapshot = r_eng.save_state()
        r_eng.step({})
    baseline_final = r_eng.get_state()

    # Paired same-seed branch: player forces an early undercut pit call for lead player driver on lap 15!
    branch_final = None
    lead_player = None
    if saved_snapshot is not None:
        r_branch = RaceEngine()
        r_branch.load_state(saved_snapshot)
        p_drvs = r_branch.get_state()["player_drivers"]
        if p_drvs:
            lead_player = p_drvs[0]["driver_code"]
            cur_comp = p_drvs[0]["compound"]
            nxt_comp = "HARD" if cur_comp != "HARD" else "MEDIUM"
            r_branch.step({"driver_orders": {lead_player: {"pit_this_lap": True, "next_compound": nxt_comp, "pace_mode": "PUSH"}}})
            while not r_branch.get_state()["finished"]:
                r_branch.step({})
            branch_final = r_branch.get_state()

    summary = {
        "circuit": circuit,
        "seed": seed,
        "player_team": player_team,
        "ai_policy": ai_policy,
        "qualifying": {
            "pole_raw": handoff.raw_qualifying_classification[0].driver_code,
            "pole_time_s": handoff.pole_time_s,
            "grid_p1": handoff.starting_grid[0].driver_code,
            "q3_drivers": [r.driver_code for r in handoff.raw_qualifying_classification[:10]],
            "q2_eliminated": [r.driver_code for r in handoff.raw_qualifying_classification[10:16]],
            "q1_eliminated": [r.driver_code for r in handoff.raw_qualifying_classification[16:]],
        },
        "race_baseline_top10": [
            {
                "pos": c["position"],
                "driver": c["driver_code"],
                "team": c["team"],
                "grid": c["grid_position"],
                "gap_s": c["gap_to_leader_s"],
                "stops": c["pit_stops"],
                "compounds": c["compounds_used"],
                "legal": c["tire_legality_ok"],
            }
            for c in baseline_final["cars"][:10]
        ],
        "sc_count": baseline_final["sc_count"],
        "vsc_count": baseline_final["vsc_count"],
        "paired_branch_demo": {
            "branch_lap": branch_lap,
            "driver": lead_player,
            "baseline_pos": next((c["position"] for c in baseline_final["cars"] if c["driver_code"] == lead_player), None),
            "early_pit_pos": next((c["position"] for c in branch_final["cars"] if c["driver_code"] == lead_player), None) if branch_final else None,
        },
    }

    if json_out:
        print(json.dumps(summary, indent=2))
    else:
        print(f"=== f1sim2026 Offline Weekend Demo: {circuit} (seed={seed}, policy={ai_policy}) ===")
        print(f"Qualifying Pole (raw): {summary['qualifying']['pole_raw']} ({summary['qualifying']['pole_time_s']}s) | Grid P1 after penalties: {summary['qualifying']['grid_p1']}")
        print(f"Q3: {', '.join(summary['qualifying']['q3_drivers'])}")
        print(f"Race Finish (SC={summary['sc_count']}, VSC={summary['vsc_count']}):")
        for row in summary["race_baseline_top10"]:
            gap_str = "LEADER" if row["pos"] == 1 else f"+{row['gap_s']:.2f}s"
            print(f"  P{row['pos']:2d} {row['driver']} ({row['team']:<16s}) | Grid P{row['grid']:2d} | {gap_str:>8s} | Stops={row['stops']} | {'->'.join(row['compounds'])} | Legal={row['legal']}")
        if lead_player:
            print(f"Paired same-seed branch (Lap {branch_lap} early pit for {lead_player}): P{summary['paired_branch_demo']['baseline_pos']} -> P{summary['paired_branch_demo']['early_pit_pos']} (simulator estimate)")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an offline 2026 F1 Qualifying + Race simulation demo.")
    parser.add_argument("--circuit", default="Melbourne", help="2026 circuit name (e.g. Melbourne, Silverstone, Monza, Interlagos, Lusail)")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    parser.add_argument("--player-team", default="McLaren", help="Player-controlled team name")
    parser.add_argument("--wet-late", action="store_true", help="Simulate changing dry->wet->dry race weather")
    parser.add_argument("--sprint", action="store_true", help="Run a 2026 Sprint Weekend (SQ1/SQ2/SQ3 + 100 km Sprint Race)")
    parser.add_argument("--ai-policy", choices=["learned", "rules_baseline"], default="learned")
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    args = parser.parse_args()
    run_demo(
        circuit=args.circuit,
        seed=args.seed,
        player_team=args.player_team,
        wet_late=args.wet_late,
        sprint=args.sprint,
        ai_policy=args.ai_policy,
        json_out=args.json,
    )


if __name__ == "__main__":
    main()
