"""2026 FIA Formula 1 Sporting Regulations implemented as explicit, testable rules.

Covers:
- 22-car Grand Prix Qualifying format (Q1 18m / 6 eliminated, Q2 15m / 6 eliminated, Q3 13m / 10 shootout)
- Exact tie-break ordering (earliest chronological lap time wins)
- 107% Q1 qualification check (dry sessions only)
- Separate post-qualifying grid penalty application (places, back_of_grid, pit_lane)
- Tire inventory allocation, Q3-reserved Soft return rule, and Race 2-compound dry legality
- 2026 Grand Prix points system (25-18-15-12-10-8-6-4-2-1, no fastest-lap bonus)
- Explicit rejection of Sprint Qualifying (marked unsupported)
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from f1sim2026.schemas import (
    Compound,
    GridPenalty,
    QualifyingClassificationRow,
    StartingGridSlot,
    TireSet,
    WetnessState,
)

DRY_COMPOUNDS: frozenset[str] = frozenset({"SOFT", "MEDIUM", "HARD"})
WET_COMPOUNDS: frozenset[str] = frozenset({"INTERMEDIATE", "WET"})

# 2026 FIA Sporting Regulations (22 cars, 11 teams)
QUALI_RULES_2026: dict[str, Any] = {
    "grid_size": 22,
    "teams_count": 11,
    "segments": {
        "Q1": {"duration_min": 18, "cars_entering": 22, "eliminated": 6},
        "Q2": {"duration_min": 15, "cars_entering": 16, "eliminated": 6},
        "Q3": {"duration_min": 13, "cars_entering": 10, "eliminated": 0},
    },
    "rule_107_pct": 1.07,
    "points_table": [25, 18, 15, 12, 10, 8, 6, 4, 2, 1],
    "fastest_lap_point": 0,
    "dry_race_min_distinct_compounds": 2,
    "sprint_qualifying_supported": False,
}


class UnsupportedSessionFormatError(NotImplementedError):
    """Raised when an unsupported FIA session format (such as Sprint Qualifying) is requested."""


def default_pre_qualifying_inventory(driver_code: str) -> list[TireSet]:
    """Standard 2026 tire sets remaining after FP1/FP2/FP3 returns entering Qualifying.

    Standard allocation starts with 13 dry sets (2H, 3M, 8S) + 5 Intermediate + 2 Full Wet;
    6 dry sets are returned during practice, leaving 7 dry sets (1H, 2M, 4S where 1S is Q3-reserved)
    or 2H/2M/4S depending on practice usage. We default to 2H, 2M, 4S (8 dry sets, 1 Soft Q3-reserved)
    + 4 Inter + 2 Wet, ensuring full strategic flexibility across Q1/Q2/Q3 and a 2-stop race.
    """
    sets: list[TireSet] = [
        TireSet(set_id=f"{driver_code}_HARD_1", compound="HARD", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_HARD_2", compound="HARD", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_MEDIUM_1", compound="MEDIUM", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_MEDIUM_2", compound="MEDIUM", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_SOFT_1", compound="SOFT", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_SOFT_2", compound="SOFT", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_SOFT_3", compound="SOFT", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_SOFT_Q3", compound="SOFT", age_laps=0, fresh=True, q3_reserved=True),
        TireSet(set_id=f"{driver_code}_INTER_1", compound="INTERMEDIATE", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_INTER_2", compound="INTERMEDIATE", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_INTER_3", compound="INTERMEDIATE", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_INTER_4", compound="INTERMEDIATE", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_WET_1", compound="WET", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_WET_2", compound="WET", age_laps=0, fresh=True),
    ]
    return sets


def default_race_only_inventory(driver_code: str) -> list[TireSet]:
    """Realistic post-qualifying tire inventory for custom-grid / standalone race starts."""
    return [
        TireSet(set_id=f"{driver_code}_HARD_1", compound="HARD", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_HARD_2", compound="HARD", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_MEDIUM_1", compound="MEDIUM", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_MEDIUM_2", compound="MEDIUM", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_SOFT_1", compound="SOFT", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_SOFT_2", compound="SOFT", age_laps=3, fresh=False),
        TireSet(set_id=f"{driver_code}_INTER_1", compound="INTERMEDIATE", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_INTER_2", compound="INTERMEDIATE", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_INTER_3", compound="INTERMEDIATE", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_WET_1", compound="WET", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_WET_2", compound="WET", age_laps=0, fresh=True),
    ]


def rank_segment_entries(
    entries: list[dict[str, Any]],
    prior_rank_map: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Rank drivers within a qualifying segment using 2026 FIA tie-break rules.

    Each entry expects:
      - driver_code: str
      - best_time_s: float | None (rounded to 0.001s FIA timing resolution)
      - best_time_ts: float | None (chronological minute timestamp when best_time_s was first set)
      - left_pit_lane: bool (whether driver attempted a run in this segment)
    Ordering:
      1. Drivers with a valid lap time come first, sorted by (round(best_time_s, 3), best_time_ts).
         Identical lap times to 0.001s are broken in favor of the driver who set it FIRST.
      2. Drivers with no valid lap time follow, ordered by:
         - left_pit_lane=True before left_pit_lane=False
         - prior segment rank (or driver_code fallback)
    """
    prior = prior_rank_map or {}

    def sort_key(e: dict[str, Any]) -> tuple:
        t = e.get("best_time_s")
        if t is not None:
            return (0, round(float(t), 3), float(e.get("best_time_ts", 1e9)), prior.get(e["driver_code"], 999), e["driver_code"])
        attempted = 0 if e.get("left_pit_lane", False) else 1
        return (1, attempted, prior.get(e["driver_code"], 999), 0.0, e["driver_code"])

    return sorted(entries, key=sort_key)


def apply_q3_soft_return_rule(
    inventories: dict[str, list[TireSet]],
    q3_drivers: set[str],
) -> dict[str, list[TireSet]]:
    """Apply FIA Q3 extra Soft set rule after qualifying concludes.

    - Drivers who reached Q3 must return their dedicated q3_reserved Soft set to Pirelli.
    - Drivers eliminated in Q1 or Q2 keep their unused q3_reserved Soft set available for the race.
    """
    out = deepcopy(inventories)
    for drv, sets in out.items():
        for ts in sets:
            ts.in_use = False
            if ts.q3_reserved:
                if drv in q3_drivers:
                    ts.returned = True
                else:
                    ts.q3_reserved = False  # Unlocked for race use
    return out


def check_107_percent_rule(
    q1_best_times: dict[str, float | None],
    track_declared_wet: bool,
) -> dict[str, bool]:
    """Return mapping driver_code -> exceeded_107_pct under FIA 2026 rules.

    Waived if track is declared wet during Q1.
    """
    if track_declared_wet:
        return {d: False for d in q1_best_times}
    valid = [t for t in q1_best_times.values() if t is not None]
    if not valid:
        return {d: False for d in q1_best_times}
    threshold = min(valid) * QUALI_RULES_2026["rule_107_pct"]
    return {
        d: (t is None or t > threshold)
        for d, t in q1_best_times.items()
    }


def apply_grid_penalties(
    raw_classification: list[QualifyingClassificationRow],
    penalties: list[GridPenalty],
) -> list[StartingGridSlot]:
    """Apply FIA grid penalties separately from raw qualifying classification.

    Rules implemented:
    1. Place penalties (+N places) move penalized drivers down N slots; unpenalized drivers move up to fill gaps.
    2. Multiple drivers targeting the same slot are ordered by their raw qualifying position.
    3. 'back_of_grid' penalties are placed behind all regular/place-penalized drivers (ordered by raw quali pos).
    4. 'pit_lane' starts are placed at the very back of the grid with pit_lane_start=True.
    """
    n = len(raw_classification)
    pen_map: dict[str, list[GridPenalty]] = {}
    for p in penalties:
        pen_map.setdefault(p.driver_code, []).append(p)

    regular: list[tuple[QualifyingClassificationRow, int, str | None]] = []
    back_of_grid: list[tuple[QualifyingClassificationRow, str]] = []
    pit_lane: list[tuple[QualifyingClassificationRow, str]] = []

    for row in sorted(raw_classification, key=lambda r: r.position):
        plist = pen_map.get(row.driver_code, [])
        if any(p.penalty_type == "pit_lane" for p in plist):
            reasons = "; ".join(p.reason for p in plist)
            pit_lane.append((row, reasons))
        elif any(p.penalty_type == "back_of_grid" for p in plist):
            reasons = "; ".join(p.reason for p in plist)
            back_of_grid.append((row, reasons))
        else:
            total_places = sum(p.places for p in plist if p.penalty_type == "places")
            reasons = "; ".join(p.reason for p in plist) if plist else None
            if total_places >= 15:
                back_of_grid.append((row, reasons or f"+{total_places} grid penalty"))
            else:
                regular.append((row, total_places, reasons))

    # Place unpenalized and place-penalized cars into slots 1..len(regular)
    m = len(regular)
    slots: list[tuple[QualifyingClassificationRow, int, str | None] | None] = [None] * m

    # First place penalized drivers at their target slot (clamped to m-1), bumping downwards if occupied
    penalized_reg = [(r, pl, rs) for (r, pl, rs) in regular if pl > 0]
    unpenalized_reg = [(r, pl, rs) for (r, pl, rs) in regular if pl == 0]

    # Sort penalized drivers by target slot then raw position
    penalized_reg.sort(key=lambda x: (min(m - 1, (x[0].position - 1) + x[1]), x[0].position))
    for item in penalized_reg:
        target = min(m - 1, (item[0].position - 1) + item[1])
        idx = target
        while idx < m and slots[idx] is not None:
            idx += 1
        if idx >= m:
            idx = target
            while idx >= 0 and slots[idx] is not None:
                idx -= 1
        slots[idx] = item

    # Fill remaining empty slots in order with unpenalized drivers
    u_iter = iter(unpenalized_reg)
    for i in range(m):
        if slots[i] is None:
            slots[i] = next(u_iter)

    final_grid: list[StartingGridSlot] = []
    pos_counter = 1
    for item in slots:
        assert item is not None
        row, pl, reason = item
        final_grid.append(
            StartingGridSlot(
                grid_position=pos_counter,
                driver_code=row.driver_code,
                driver_number=row.driver_number,
                team=row.team,
                raw_qualifying_position=row.position,
                penalty_places_applied=pl,
                pit_lane_start=False,
                penalty_reason=reason,
            )
        )
        pos_counter += 1

    for row, reason in back_of_grid:
        final_grid.append(
            StartingGridSlot(
                grid_position=pos_counter,
                driver_code=row.driver_code,
                driver_number=row.driver_number,
                team=row.team,
                raw_qualifying_position=row.position,
                penalty_places_applied=max(0, pos_counter - row.position),
                pit_lane_start=False,
                penalty_reason=reason,
            )
        )
        pos_counter += 1

    for row, reason in pit_lane:
        final_grid.append(
            StartingGridSlot(
                grid_position=pos_counter,
                driver_code=row.driver_code,
                driver_number=row.driver_number,
                team=row.team,
                raw_qualifying_position=row.position,
                penalty_places_applied=max(0, pos_counter - row.position),
                pit_lane_start=True,
                penalty_reason=reason,
            )
        )
        pos_counter += 1

    assert len(final_grid) == n
    return final_grid


def select_tire_set_from_inventory(
    inventory: list[TireSet],
    requested: str,
    allow_q3_reserved: bool = False,
    prefer_fresh: bool = True,
) -> TireSet | None:
    """Select an available tire set by exact set_id or by compound name."""
    available = [
        ts for ts in inventory
        if not ts.returned and not ts.in_use and (allow_q3_reserved or not ts.q3_reserved)
    ]
    # Exact set_id match first
    for ts in available:
        if ts.set_id == requested:
            return ts
    # Compound match
    req_u = requested.upper()
    matches = [ts for ts in available if ts.compound == req_u]
    if not matches:
        return None
    if prefer_fresh:
        matches.sort(key=lambda ts: (0 if ts.fresh else 1, ts.age_laps, 0 if not ts.q3_reserved else 1))
    else:
        matches.sort(key=lambda ts: (1 if ts.fresh else 0, ts.age_laps))
    return matches[0]


def check_race_tire_legality(compounds_used: set[str], wet_race_occurred: bool) -> bool:
    """Verify 2026 FIA two-compound dry tire rule for a classified finisher.

    If any wet/intermediate tire was used by the driver (or race declared wet / wet tires fitted),
    the two-dry-compound requirement is waived.
    """
    if wet_race_occurred or any(c in WET_COMPOUNDS for c in compounds_used):
        return True
    dry_used = compounds_used & DRY_COMPOUNDS
    return len(dry_used) >= QUALI_RULES_2026["dry_race_min_distinct_compounds"]


def race_points_for_position(position: int, classified: bool = True) -> int:
    """2026 F1 Grand Prix championship points (no fastest-lap bonus point)."""
    if not classified or position < 1 or position > len(QUALI_RULES_2026["points_table"]):
        return 0
    return int(QUALI_RULES_2026["points_table"][position - 1])
