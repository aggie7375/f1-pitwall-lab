"""2026 FIA Formula 1 Sporting Regulations implemented as explicit, testable rules (v1.1).

Covers:
- 22-car Grand Prix Qualifying (Q1 18m/6 elim, Q2 15m/6 elim, Q3 13m/10 shootout)
- 22-car Sprint Qualifying (SQ1 12m/6 elim/M, SQ2 10m/6 elim/M, SQ3 8m/10 shootout/S)
- Exact tie-break ordering (earliest chronological lap time wins)
- 107% Q1 qualification check (dry sessions only)
- Separate post-qualifying grid penalty application (places, back_of_grid, pit_lane)
- Tire inventory allocation, Q3-reserved Soft return rule, and Race 2-compound dry legality
- 2026 Grand Prix points (25..1) and Sprint Race points (8..1, no mandatory dry stop)
- Native 2026 mid-season reserve-driver seat substitution resolution (CAM, HIR, TSU)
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
)

DRY_COMPOUNDS: frozenset[str] = frozenset({"SOFT", "MEDIUM", "HARD"})
WET_COMPOUNDS: frozenset[str] = frozenset({"INTERMEDIATE", "WET"})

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
    "sprint_qualifying_supported": True,
}

SPRINT_RULES_2026: dict[str, Any] = {
    "grid_size": 22,
    "teams_count": 11,
    "segments": {
        "SQ1": {"duration_min": 12, "cars_entering": 22, "eliminated": 6, "mandatory_dry_compound": "MEDIUM"},
        "SQ2": {"duration_min": 10, "cars_entering": 16, "eliminated": 6, "mandatory_dry_compound": "MEDIUM"},
        "SQ3": {"duration_min": 8, "cars_entering": 10, "eliminated": 0, "mandatory_dry_compound": "SOFT"},
    },
    "points_table": [8, 7, 6, 5, 4, 3, 2, 1],
    "dry_race_min_distinct_compounds": 1,
    "target_distance_km": 100.0,
}


class UnsupportedSessionFormatError(NotImplementedError):
    """Raised when an unknown or unsupported FIA session format is requested."""


def default_pre_qualifying_inventory(driver_code: str) -> list[TireSet]:
    """Standard 2026 tire sets remaining after FP1/FP2/FP3 returns entering Grand Prix Qualifying."""
    return [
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


def default_sprint_qualifying_inventory(driver_code: str) -> list[TireSet]:
    """2026 FIA Sprint Qualifying tire allocation (mandatory fresh M in SQ1/SQ2, S in SQ3, plus Sprint race sets)."""
    return [
        TireSet(set_id=f"{driver_code}_MEDIUM_SQ1", compound="MEDIUM", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_MEDIUM_SQ2", compound="MEDIUM", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_MEDIUM_SPRINT", compound="MEDIUM", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_SOFT_SQ3", compound="SOFT", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_SOFT_SPRINT", compound="SOFT", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_HARD_SPRINT", compound="HARD", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_INTER_1", compound="INTERMEDIATE", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_INTER_2", compound="INTERMEDIATE", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_INTER_3", compound="INTERMEDIATE", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_WET_1", compound="WET", age_laps=0, fresh=True),
        TireSet(set_id=f"{driver_code}_WET_2", compound="WET", age_laps=0, fresh=True),
    ]


def sprint_mandatory_dry_compound(segment: str, wetness: str) -> Compound | None:
    """Return mandatory dry compound for 2026 Sprint Qualifying segments (waived if wet)."""
    if wetness != "DRY":
        return None
    seg_info = SPRINT_RULES_2026["segments"].get(segment)
    if seg_info is None:
        return None
    return seg_info.get("mandatory_dry_compound")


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


def resolve_roster_with_substitutions(
    primary_roster: list[dict[str, Any]],
    reserve_drivers: list[dict[str, Any]] | None = None,
    substitutions: dict[str, str] | None = None,
    custom_grid: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build active 22-seat roster supporting native reserve/substitute drivers (e.g. CAM, HIR, TSU).

    Supports both explicit `substitutions={'OCO': 'CAM'}` and passing reserve codes directly in `custom_grid`.
    """
    reserves = {str(r["driver_code"]): deepcopy(r) for r in (reserve_drivers or [])}
    out = deepcopy(primary_roster)
    subs = dict(substitutions or {})

    # Apply explicit seat substitutions
    for i, entry in enumerate(out):
        code = str(entry["driver_code"])
        if code in subs:
            rep_code = str(subs[code])
            if rep_code in reserves:
                rep = deepcopy(reserves[rep_code])
                rep["team"] = entry["team"]
                out[i] = rep
            else:
                out[i] = {
                    "team": entry["team"],
                    "driver_code": rep_code,
                    "driver_number": entry["driver_number"],
                    "full_name": rep_code,
                }

    # If custom_grid explicitly includes a reserve driver (e.g. CAM instead of OCO), swap them onto their team's open seat
    if custom_grid:
        active_codes = {str(e["driver_code"]) for e in out}
        grid_set = set(custom_grid)
        for cg_code in custom_grid:
            if cg_code not in active_codes and cg_code in reserves:
                rep = deepcopy(reserves[cg_code])
                # Replace the primary driver of the same team who is NOT in custom_grid
                replaced = False
                for i, entry in enumerate(out):
                    if entry["team"] == rep["team"] and str(entry["driver_code"]) not in grid_set:
                        out[i] = rep
                        replaced = True
                        break
                if not replaced:
                    out.append(rep)
                active_codes.add(cg_code)
    return out


def rank_segment_entries(
    entries: list[dict[str, Any]],
    prior_rank_map: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Rank drivers within a qualifying segment using 2026 FIA tie-break rules."""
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
    """Apply FIA Q3 extra Soft set rule after Grand Prix Qualifying concludes."""
    out = deepcopy(inventories)
    for drv, sets in out.items():
        for ts in sets:
            ts.in_use = False
            if ts.q3_reserved:
                if drv in q3_drivers:
                    ts.returned = True
                else:
                    ts.q3_reserved = False
    return out


def check_107_percent_rule(
    q1_best_times: dict[str, float | None],
    track_declared_wet: bool,
) -> dict[str, bool]:
    """Return mapping driver_code -> exceeded_107_pct under FIA 2026 rules (waived if wet)."""
    if track_declared_wet:
        return {d: False for d in q1_best_times}
    valid = [t for t in q1_best_times.values() if t is not None]
    if not valid:
        return {d: False for d in q1_best_times}
    threshold = min(valid) * QUALI_RULES_2026["rule_107_pct"]
    return {d: (t is None or t > threshold) for d, t in q1_best_times.items()}


def apply_grid_penalties(
    raw_classification: list[QualifyingClassificationRow],
    penalties: list[GridPenalty],
) -> list[StartingGridSlot]:
    """Apply FIA grid penalties separately from raw qualifying classification."""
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
            pit_lane.append((row, "; ".join(p.reason for p in plist)))
        elif any(p.penalty_type == "back_of_grid" for p in plist):
            back_of_grid.append((row, "; ".join(p.reason for p in plist)))
        else:
            total_places = sum(p.places for p in plist if p.penalty_type == "places")
            reasons = "; ".join(p.reason for p in plist) if plist else None
            if total_places >= 15:
                back_of_grid.append((row, reasons or f"+{total_places} grid penalty"))
            else:
                regular.append((row, total_places, reasons))

    m = len(regular)
    slots: list[tuple[QualifyingClassificationRow, int, str | None] | None] = [None] * m
    penalized_reg = [(r, pl, rs) for (r, pl, rs) in regular if pl > 0]
    unpenalized_reg = [(r, pl, rs) for (r, pl, rs) in regular if pl == 0]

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
    require_fresh: bool = False,
) -> TireSet | None:
    """Select an available tire set by exact set_id or by compound name."""
    available = [
        ts for ts in inventory
        if not ts.returned
        and not ts.in_use
        and (allow_q3_reserved or not ts.q3_reserved)
        and (not require_fresh or ts.fresh)
    ]
    for ts in available:
        if ts.set_id == requested:
            return ts
    req_u = requested.upper()
    matches = [ts for ts in available if ts.compound == req_u]
    if not matches:
        return None
    if prefer_fresh:
        matches.sort(key=lambda ts: (0 if ts.fresh else 1, ts.age_laps, 0 if not ts.q3_reserved else 1))
    else:
        matches.sort(key=lambda ts: (1 if ts.fresh else 0, ts.age_laps))
    return matches[0]


def check_race_tire_legality(
    compounds_used: set[str],
    wet_race_occurred: bool,
    is_sprint: bool = False,
) -> bool:
    """Verify 2026 FIA dry tire legality (2 distinct dry compounds in GP; waived if wet or Sprint Race)."""
    if is_sprint or wet_race_occurred or any(c in WET_COMPOUNDS for c in compounds_used):
        return True
    dry_used = compounds_used & DRY_COMPOUNDS
    return len(dry_used) >= QUALI_RULES_2026["dry_race_min_distinct_compounds"]


def race_points_for_position(position: int, classified: bool = True, is_sprint: bool = False) -> int:
    """2026 F1 Grand Prix (25..1) or Sprint Race (8..1) points (no fastest-lap bonus point)."""
    table = SPRINT_RULES_2026["points_table"] if is_sprint else QUALI_RULES_2026["points_table"]
    if not classified or position < 1 or position > len(table):
        return 0
    return int(table[position - 1])
