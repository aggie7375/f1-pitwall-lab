#!/usr/bin/env python3
"""Generate the F1 Pitwall Lab README hero visual from a real deterministic f1sim2026 simulation run.

Produces a self-contained dark pit-wall telemetry visual (legible in both GitHub light and dark mode)
using original graphics with no Formula 1 or team branding.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from f1sim2026 import RaceConfig, RaceEngine, WeatherSegment


def run_trace(engine: RaceEngine, orders_by_lap: dict[int, dict] | None = None) -> dict:
    """Run an already-reset or loaded RaceEngine to completion, recording per-lap positions, pits, and SC/VSC."""
    orders = orders_by_lap or {}
    st = engine.get_state()
    lap0 = st["lap"]
    pos_hist: dict[str, list[tuple[int, int]]] = {c["driver_code"]: [(lap0, c["position"])] for c in st["cars"]}
    pit_events: dict[str, list[tuple[int, str, int]]] = {c["driver_code"]: [] for c in st["cars"]}
    sc_laps: list[int] = []
    vsc_laps: list[int] = []

    while not st["finished"]:
        next_lap = st["lap"] + 1
        act = orders.get(next_lap, {})
        st = engine.step(act)
        lap = st["lap"]
        if st["track_status"] == "SC":
            sc_laps.append(lap)
        elif st["track_status"] == "VSC":
            vsc_laps.append(lap)
        for c in st["cars"]:
            pos_hist[c["driver_code"]].append((lap, c["position"]))
        for ev in st["events_last_lap"]:
            if ev["type"] == "PIT_STOP":
                drv = ev["driver_code"]
                pos_now = next(c["position"] for c in st["cars"] if c["driver_code"] == drv)
                pit_events[drv].append((lap, ev["new_compound"][0], pos_now))

    return {
        "final": st,
        "pos_hist": pos_hist,
        "pit_events": pit_events,
        "sc_laps": sc_laps,
        "vsc_laps": vsc_laps,
    }


def main() -> None:
    circuit = "Melbourne"
    seed = 2026
    branch_lap = 16
    target_driver = "NOR"
    player_team = "McLaren"

    # Run baseline to lap (branch_lap - 1), save snapshot, finish baseline, then branch same seed!
    eng_base = RaceEngine()
    eng_base.reset(
        RaceConfig(
            circuit=circuit,
            player_team=player_team,
            ai_policy="learned",
            grid_mode="auto_qualifying",
            enable_retirements=False,
        ),
        seed=seed,
    )

    # Record laps 0..branch_lap-1 shared prefix
    st = eng_base.get_state()
    prefix_pos: dict[str, list[tuple[int, int]]] = {c["driver_code"]: [(0, c["position"])] for c in st["cars"]}
    prefix_pits: dict[str, list[tuple[int, str, int]]] = {c["driver_code"]: [] for c in st["cars"]}
    prefix_sc: list[int] = []
    prefix_vsc: list[int] = []
    for _ in range(branch_lap - 1):
        st = eng_base.step({})
        lap = st["lap"]
        if st["track_status"] == "SC":
            prefix_sc.append(lap)
        elif st["track_status"] == "VSC":
            prefix_vsc.append(lap)
        for c in st["cars"]:
            prefix_pos[c["driver_code"]].append((lap, c["position"]))
        for ev in st["events_last_lap"]:
            if ev["type"] == "PIT_STOP":
                drv = ev["driver_code"]
                pnow = next(c["position"] for c in st["cars"] if c["driver_code"] == drv)
                prefix_pits[drv].append((lap, ev["new_compound"][0], pnow))

    snap = eng_base.save_state()

    # Branch A: Baseline (no forced pit on branch_lap)
    base_tail = run_trace(eng_base, orders_by_lap={branch_lap: {"driver_orders": {target_driver: {"pit_this_lap": False, "pace_mode": "BALANCED"}}}})

    # Branch B: Player overrides target_driver to pit early on branch_lap onto HARD & PUSH
    eng_cf = RaceEngine()
    eng_cf.load_state(snap)
    cur_comp = next(c["compound"] for c in eng_cf.get_state()["cars"] if c["driver_code"] == target_driver)
    nxt_comp = "HARD" if cur_comp != "HARD" else "MEDIUM"
    cf_tail = run_trace(
        eng_cf,
        orders_by_lap={branch_lap: {"driver_orders": {target_driver: {"pit_this_lap": True, "next_compound": nxt_comp, "pace_mode": "PUSH"}}}},
    )

    def combine(tail: dict) -> dict:
        ph = {d: prefix_pos[d] + tail["pos_hist"][d][1:] for d in prefix_pos}
        pe = {d: prefix_pits[d] + tail["pit_events"][d] for d in prefix_pits}
        return {
            "final": tail["final"],
            "pos_hist": ph,
            "pit_events": pe,
            "sc_laps": sorted(set(prefix_sc + tail["sc_laps"])),
            "vsc_laps": sorted(set(prefix_vsc + tail["vsc_laps"])),
        }

    base = combine(base_tail)
    cf = combine(cf_tail)

    # Pick top 5 baseline finishers + target_driver for clean Panel 1
    top_codes = [c["driver_code"] for c in base["final"]["cars"][:5]]
    if target_driver not in top_codes:
        top_codes.append(target_driver)

    # Pick a non-teammate rival near target_driver whose position and pit lap shift!
    base_fin_map = {c["driver_code"]: c for c in base["final"]["cars"]}
    cf_fin_map = {c["driver_code"]: c for c in cf["final"]["cars"]}
    rival_candidates = [
        c["driver_code"]
        for c in base["final"]["cars"][2:11]
        if c["driver_code"] != target_driver
        and c["team"] != player_team
        and base_fin_map[c["driver_code"]]["pit_laps"] != cf_fin_map[c["driver_code"]]["pit_laps"]
        and base_fin_map[c["driver_code"]]["position"] != cf_fin_map[c["driver_code"]]["position"]
    ]
    if not rival_candidates:
        rival_candidates = [
            c["driver_code"]
            for c in base["final"]["cars"][2:11]
            if c["driver_code"] != target_driver and c["team"] != player_team
            and base_fin_map[c["driver_code"]]["pit_laps"] != cf_fin_map[c["driver_code"]]["pit_laps"]
        ]
    rival_code = rival_candidates[0] if rival_candidates else top_codes[0]

    # Print verified stats from this exact run
    print(f"Hero run: {circuit} seed={seed}, total_laps={base['final']['total_laps']}")
    print(f"  {target_driver}: Baseline P{base_fin_map[target_driver]['position']} (pits {base_fin_map[target_driver]['pit_laps']}) vs Override P{cf_fin_map[target_driver]['position']} (pits {cf_fin_map[target_driver]['pit_laps']})")
    print(f"  Rival {rival_code}: Baseline P{base_fin_map[rival_code]['position']} (pits {base_fin_map[rival_code]['pit_laps']}) vs Override P{cf_fin_map[rival_code]['position']} (pits {cf_fin_map[rival_code]['pit_laps']})")
    n_riv_pit_chg = sum(1 for d in base_fin_map if d != target_driver and base_fin_map[d]["pit_laps"] != cf_fin_map[d]["pit_laps"])
    print(f"  Total rivals changing pit lap: {n_riv_pit_chg}/21")

    # --- BUILD SLEEK PIT-WALL TELEMETRY HERO GRAPHIC (LEGIBLE IN LIGHT & DARK MODE) ---
    BG_OUTER = "#0B1120"
    BG_PANEL = "#111A2E"
    GRID_COL = "#24324D"
    TEXT_PRI = "#F8FAFC"
    TEXT_SEC = "#CBD5E1"
    TEXT_MUT = "#94A3B8"

    palette = ["#38BDF8", "#F59E0B", "#34D399", "#FB7185", "#A78BFA", "#FACC15"]
    comp_colors = {"S": "#F43F5E", "M": "#F59E0B", "H": "#E2E8F0", "I": "#22C55E", "W": "#3B82F6"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2), facecolor=BG_OUTER)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.79, bottom=0.17, wspace=0.17)

    # Header bar
    fig.text(0.055, 0.935, "F1 PITWALL LAB  |  2026 RACE STRATEGY ENGINE", color=TEXT_PRI, fontsize=13.5, fontweight="bold", family="sans-serif")
    fig.text(
        0.055, 0.875,
        f"Real offline simulation trace ({circuit}, {int(base['final']['total_laps'])} laps, seed={seed}, learned reactive AI) — original telemetry graphic",
        color=TEXT_SEC, fontsize=9.2,
    )

    for ax in (ax1, ax2):
        ax.set_facecolor(BG_PANEL)
        ax.tick_params(colors=TEXT_SEC, labelsize=8.8)
        for sp in ax.spines.values():
            sp.set_color(GRID_COL)
            sp.set_linewidth(1.1)
        ax.grid(True, color=GRID_COL, linestyle="--", linewidth=0.65, alpha=0.75)

    total_laps = int(base["final"]["total_laps"])

    # Panel 1: Lap-by-Lap Running Order + Pit Markers (Baseline Run)
    for sc_l in base["sc_laps"]:
        ax1.axvspan(sc_l - 0.5, sc_l + 0.5, color="#F59E0B", alpha=0.14, zorder=1)
    for vsc_l in base["vsc_laps"]:
        ax1.axvspan(vsc_l - 0.5, vsc_l + 0.5, color="#FACC15", alpha=0.09, zorder=1)

    for idx, code in enumerate(top_codes):
        col = palette[idx % len(palette)]
        xs = [p[0] for p in base["pos_hist"][code]]
        ys = [p[1] for p in base["pos_hist"][code]]
        lw = 2.5 if code == target_driver else 1.85
        fin_p = base_fin_map[code]["position"]
        ax1.plot(xs, ys, color=col, linewidth=lw, label=f"{code} (P{fin_p})", zorder=3)
        for plap, c_let, ppos in base["pit_events"][code]:
            ax1.scatter([plap], [ppos], s=54, marker="D", facecolor=comp_colors.get(c_let, "#FFFFFF"), edgecolor=BG_OUTER, linewidth=1.0, zorder=5)

    ax1.set_xlim(0, total_laps + 1)
    ax1.set_ylim(18.5, 0.3)
    ax1.set_yticks([1, 4, 7, 10, 13, 16, 18])
    ax1.set_yticklabels(["P1", "P4", "P7", "P10", "P13", "P16", "P18"])
    ax1.set_xlabel("Race Lap", color=TEXT_SEC, fontsize=9.5)
    ax1.set_ylabel("Running Position", color=TEXT_SEC, fontsize=9.5)
    ax1.set_title("Baseline Run: Top Contenders & Pit Stops", color=TEXT_PRI, fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", ncol=2, fontsize=8.0, facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_PRI)

    # Panel 2: Same-Seed Strategy Override Comparison (Simulator Estimate)
    ax2.axvline(branch_lap, color="#F43F5E", linestyle=":", linewidth=1.7, zorder=2)
    ax2.text(
        branch_lap + 1.0, 0.9,
        f"Lap {branch_lap}: Player forces {target_driver} early pit ({nxt_comp})\n{n_riv_pit_chg}/21 rivals dynamically shift pit laps",
        color="#FDA4AF", fontsize=8.0, va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_OUTER, edgecolor="#F43F5E", alpha=0.94),
    )

    bx = [p[0] for p in base["pos_hist"][target_driver]]
    by = [p[1] for p in base["pos_hist"][target_driver]]
    cx = [p[0] for p in cf["pos_hist"][target_driver]]
    cy = [p[1] for p in cf["pos_hist"][target_driver]]
    ax2.plot(bx, by, color="#38BDF8", linestyle="--", linewidth=1.9, alpha=0.72, label=f"{target_driver} Baseline (P{base_fin_map[target_driver]['position']})", zorder=3)
    ax2.plot(cx, cy, color="#38BDF8", linestyle="-", linewidth=2.6, label=f"{target_driver} Early Pit L{branch_lap} (P{cf_fin_map[target_driver]['position']})", zorder=4)

    rbx = [p[0] for p in base["pos_hist"][rival_code]]
    rby = [p[1] for p in base["pos_hist"][rival_code]]
    rcx = [p[0] for p in cf["pos_hist"][rival_code]]
    rcy = [p[1] for p in cf["pos_hist"][rival_code]]
    ax2.plot(rbx, rby, color="#F59E0B", linestyle="--", linewidth=1.7, alpha=0.70, label=f"Rival {rival_code} Base (P{base_fin_map[rival_code]['position']})", zorder=3)
    ax2.plot(rcx, rcy, color="#F59E0B", linestyle="-", linewidth=2.3, label=f"Rival {rival_code} Reacts (P{cf_fin_map[rival_code]['position']})", zorder=4)

    for plap, c_let, ppos in cf["pit_events"][target_driver]:
        ax2.scatter([plap], [ppos], s=56, marker="D", facecolor=comp_colors.get(c_let, "#FFF"), edgecolor="#38BDF8", linewidth=1.2, zorder=5)
    for plap, c_let, ppos in cf["pit_events"][rival_code]:
        ax2.scatter([plap], [ppos], s=56, marker="s", facecolor=comp_colors.get(c_let, "#FFF"), edgecolor="#F59E0B", linewidth=1.2, zorder=5)

    ax2.set_xlim(0, total_laps + 1)
    ax2.set_ylim(18.5, 0.3)
    ax2.set_yticks([1, 4, 7, 10, 13, 16, 18])
    ax2.set_yticklabels(["P1", "P4", "P7", "P10", "P13", "P16", "P18"])
    ax2.set_xlabel("Race Lap", color=TEXT_SEC, fontsize=9.5)
    ax2.set_title("Same-Seed Pit Override (Simulator Estimate)", color=TEXT_PRI, fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=8.0, facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_PRI)

    # Clean footer bar below both axes (zero overlap with data!)
    fig.text(
        0.055, 0.035,
        "Markers: Diamonds/Squares = Pit stops (Red: Soft, Amber: Medium, White: Hard)   |   Amber band = Safety Car   |   Counterfactual branch is a simulator estimate, not verified history.",
        color=TEXT_MUT, fontsize=8.0,
    )

    out_path = Path("f1-pitwall-lab/docs/assets/pitwall-hero-strategy.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG_OUTER, edgecolor=GRID_COL)
    plt.close(fig)
    print("Saved hero visual to", out_path)


if __name__ == "__main__":
    main()
