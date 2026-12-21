"""Validate generated T1 and write the required audit tables."""
import json

from .scenario_config import SCENARIO_DIR, ROOT
from .validation import write_validation_report


if __name__ == '__main__':
    print(json.dumps(write_validation_report(
        SCENARIO_DIR / 'canonical_netgen_4x4.net.xml',
        SCENARIO_DIR / 'T1_M_B_Static.rou.xml',
        SCENARIO_DIR / 'turn_ratios.turns.xml',
        ROOT / 'artifacts' / 'netgen_integration'), indent=2))
