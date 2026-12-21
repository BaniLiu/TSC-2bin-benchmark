from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = ROOT / "data" / "tsc2bin" / "canonical_netgen_4x4"


@dataclass(frozen=True)
class ScenarioConfig:
    grid_width: int = 6
    grid_height: int = 6
    horizontal_block_m: int = 400
    vertical_block_m: int = 400
    center_block_m: int | None = None
    lanes_per_direction: int = 2
    lane_width_m: float = 3.5
    speed_mps: float = 30 / 3.6
    effective_green_cycle_s: int = 10
    clearance_per_transition_s: int = 0  # 2026-11-25: MacLight contract, no all-red
    physical_cycle_s: int = 10
    yellow_s: int = 0
    demand_vph: int = 4000
    duration_s: int = 3600
    seed: int = 42
    left_ratio: float = 0.2
    straight_ratio: float = 0.7
    right_ratio: float = 0.1


CONFIG = ScenarioConfig()
