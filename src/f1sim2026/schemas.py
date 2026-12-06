"""Pydantic v2 schemas and JSON-contract definitions for f1sim2026 (v1.1)."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

Compound = Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
DryCompound = Literal["SOFT", "MEDIUM", "HARD"]
WetnessState = Literal["DRY", "DAMP", "WET"]
TrackStatus = Literal["GREEN", "VSC", "SC", "RED_FLAG", "RED"]
PaceMode = Literal["CONSERVE", "BALANCED", "PUSH"]
AIPolicyName = Literal["learned", "rules_baseline"]
GridMode = Literal["auto_qualifying", "custom", "handoff"]
PenaltyType = Literal["places", "back_of_grid", "pit_lane"]
QualiSessionFormat = Literal["grand_prix_qualifying", "sprint_qualifying"]
RaceSessionFormat = Literal["grand_prix", "sprint_race"]
QualiRunPlan = Literal["single_push", "double_push", "continuous_wet"]


class TireSet(BaseModel):
    """A single physical set of tires in a driver's allocation."""
    set_id: str
    compound: Compound
    age_laps: int = Field(default=0, ge=0)
    fresh: bool = True
    q3_reserved: bool = False
    returned: bool = False
    in_use: bool = False


class WeatherSegment(BaseModel):
    """Piecewise weather schedule segment by lap (for Race) or session minute (for Qualifying)."""
    start_step: int = Field(ge=0, description="Start lap (1-indexed for race) or session minute (0-indexed for qualifying)")
    wetness: WetnessState = "DRY"
    rain_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    track_temp_c: float = Field(default=32.0, ge=5.0, le=65.0)
    air_temp_c: float = Field(default=24.0, ge=0.0, le=50.0)


class GridPenalty(BaseModel):
    """Grid penalty applied separately after raw qualifying classification."""
    driver_code: str
    penalty_type: PenaltyType = "places"
    places: int = Field(default=0, ge=0, description="Grid places dropped when penalty_type='places'")
    reason: str = "Grid penalty"


class QualifyingConfig(BaseModel):
    """Configuration for a 2026 Grand Prix Qualifying (Q1/Q2/Q3) or Sprint Qualifying (SQ1/SQ2/SQ3) session."""
    session_format: QualiSessionFormat = "grand_prix_qualifying"
    circuit: str = "Melbourne"
    player_team: str | None = "McLaren"
    weather_schedule: list[WeatherSegment] = Field(
        default_factory=lambda: [WeatherSegment(start_step=0, wetness="DRY", rain_intensity=0.0, track_temp_c=32.0, air_temp_c=23.0)]
    )
    grid_penalties: list[GridPenalty] = Field(default_factory=list)
    driver_substitutions: dict[str, str] = Field(
        default_factory=dict,
        description="Optional primary->reserve seat swaps, e.g. {'OCO': 'CAM'} or {'LAW': 'TSU'}",
    )
    custom_tire_inventories: dict[str, list[TireSet]] | None = None
    roster_override: list[dict[str, Any]] | None = None
    params_path: str | None = None
    ai_policy: AIPolicyName = "learned"


class DriverQualiAction(BaseModel):
    """Player action for a single driver on the current qualifying minute tick."""
    send_out: bool = False
    tire_set_id: str | None = Field(default=None, description="Specific set_id or compound name ('SOFT', 'MEDIUM', 'INTERMEDIATE', 'WET')")
    run_plan: QualiRunPlan = "single_push"


class QualifyingPlayerActions(BaseModel):
    """Player actions passed to QualifyingEngine.step(player_actions)."""
    driver_orders: dict[str, DriverQualiAction] = Field(
        default_factory=dict,
        description="Mapping from driver_code (e.g. 'NOR', 'PIA') to DriverQualiAction",
    )
    advance_minutes: int = Field(default=1, ge=1, le=20, description="Number of 1-minute clock ticks to advance")


class QualifyingClassificationRow(BaseModel):
    position: int
    driver_code: str
    driver_number: int
    team: str
    eliminated_in: Literal["Q1", "Q2", "Q3", "SQ1", "SQ2", "SQ3"] | None = None
    q1_best_s: float | None = None
    q2_best_s: float | None = None
    q3_best_s: float | None = None
    best_time_timestamp_min: float | None = None
    runs_q1: int = 0
    runs_q2: int = 0
    runs_q3: int = 0
    invalidated_laps: int = 0
    exceeded_107_pct: bool = False


class StartingGridSlot(BaseModel):
    grid_position: int
    driver_code: str
    driver_number: int
    team: str
    raw_qualifying_position: int
    penalty_places_applied: int = 0
    pit_lane_start: bool = False
    penalty_reason: str | None = None


class QualifyingToRaceHandoff(BaseModel):
    """Structured output from QualifyingEngine passed directly into RaceEngine."""
    circuit: str
    session_format: QualiSessionFormat = "grand_prix_qualifying"
    raw_qualifying_classification: list[QualifyingClassificationRow]
    starting_grid: list[StartingGridSlot]
    remaining_tire_inventories: dict[str, list[TireSet]]
    qualifying_weather_peak_wetness: WetnessState = "DRY"
    pole_time_s: float | None = None
    red_flags_count: int = 0


class RaceConfig(BaseModel):
    """Configuration for a 2026 Grand Prix Race or 100 km Sprint Race simulation."""
    session_format: RaceSessionFormat = "grand_prix"
    circuit: str = "Melbourne"
    total_laps: int | None = None
    player_team: str | None = "McLaren"
    ai_policy: AIPolicyName = "learned"
    grid_mode: GridMode = "auto_qualifying"
    custom_grid: list[str] | None = Field(
        default=None,
        description="Ordered list of 22 driver_codes P1..P22 (supports native reserve drivers CAM, HIR, TSU) when grid_mode='custom'",
    )
    driver_substitutions: dict[str, str] = Field(
        default_factory=dict,
        description="Optional primary->reserve seat swaps, e.g. {'OCO': 'CAM'}",
    )
    starting_compounds: dict[str, Compound] | None = Field(
        default_factory=dict,
        description="Optional starting tire compound override per driver_code",
    )
    custom_tire_inventories: dict[str, list[TireSet]] | None = None
    qualifying_handoff: QualifyingToRaceHandoff | None = None
    qualifying_weather_schedule: list[WeatherSegment] | None = None
    grid_penalties: list[GridPenalty] = Field(default_factory=list)
    weather_schedule: list[WeatherSegment] = Field(
        default_factory=lambda: [WeatherSegment(start_step=1, wetness="DRY", rain_intensity=0.0, track_temp_c=33.0, air_temp_c=24.0)]
    )
    enable_safety_cars: bool = True
    enable_red_flags: bool = True
    red_flag_laps: list[int] = Field(
        default_factory=list,
        description="Optional deterministic lap numbers on which to trigger a Race Red Flag + standing restart",
    )
    enable_retirements: bool = True
    enable_mistakes: bool = True
    enable_steward_penalties: bool = True
    enable_blue_flags: bool = True
    enable_double_stack: bool = True
    roster_override: list[dict[str, Any]] | None = None
    params_path: str | None = None


class DriverRaceAction(BaseModel):
    """Player strategy decision for one driver on the upcoming lap."""
    pit_this_lap: bool = False
    next_compound: Compound | None = Field(default=None, description="Compound to fit if pit_this_lap=True")
    next_tire_set_id: str | None = None
    red_flag_compound: Compound | None = Field(default=None, description="Optional free tire swap compound during a RED_FLAG pause")
    pace_mode: PaceMode = "BALANCED"
    let_teammate_pass: bool = Field(default=False, description="Team order: yield cleanly to teammate when within 1.8s")
    hold_position: bool = Field(default=False, description="Team order: do not attempt overtakes on teammate")


class RacePlayerActions(BaseModel):
    """Player strategy overrides passed to RaceEngine.step(player_actions)."""
    driver_orders: dict[str, DriverRaceAction] = Field(
        default_factory=dict,
        description="Mapping from driver_code to DriverRaceAction for player-controlled drivers",
    )
    swap_teammates: bool = Field(
        default=False,
        description="Team order shortcut: instruct the lead player car to yield cleanly to their teammate when within 1.8s",
    )


def export_json_schemas() -> dict[str, dict[str, Any]]:
    """Return machine-readable JSON Schemas for all public inputs and handoffs."""
    return {
        "QualifyingConfig": QualifyingConfig.model_json_schema(),
        "QualifyingPlayerActions": QualifyingPlayerActions.model_json_schema(),
        "QualifyingToRaceHandoff": QualifyingToRaceHandoff.model_json_schema(),
        "RaceConfig": RaceConfig.model_json_schema(),
        "RacePlayerActions": RacePlayerActions.model_json_schema(),
    }
