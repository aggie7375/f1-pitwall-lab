"""f1sim2026: Standalone 2026 Formula 1 Grand Prix Qualifying & Race Simulation Engine."""
from __future__ import annotations

from f1sim2026.models import SimulationParams
from f1sim2026.qualifying_engine import QualifyingEngine
from f1sim2026.race_engine import RaceEngine
from f1sim2026.rules import (
    QUALI_RULES_2026,
    UnsupportedSessionFormatError,
    apply_grid_penalties,
    check_107_percent_rule,
    check_race_tire_legality,
    default_pre_qualifying_inventory,
    default_race_only_inventory,
)
from f1sim2026.schemas import (
    DriverQualiAction,
    DriverRaceAction,
    GridPenalty,
    QualifyingConfig,
    QualifyingPlayerActions,
    QualifyingToRaceHandoff,
    RaceConfig,
    RacePlayerActions,
    TireSet,
    WeatherSegment,
    export_json_schemas,
)

__all__ = [
    "QualifyingEngine",
    "RaceEngine",
    "SimulationParams",
    "QualifyingConfig",
    "QualifyingPlayerActions",
    "DriverQualiAction",
    "QualifyingToRaceHandoff",
    "RaceConfig",
    "RacePlayerActions",
    "DriverRaceAction",
    "GridPenalty",
    "TireSet",
    "WeatherSegment",
    "QUALI_RULES_2026",
    "UnsupportedSessionFormatError",
    "apply_grid_penalties",
    "check_107_percent_rule",
    "check_race_tire_legality",
    "default_pre_qualifying_inventory",
    "default_race_only_inventory",
    "export_json_schemas",
]
__version__ = "1.0.0"
