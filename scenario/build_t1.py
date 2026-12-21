"""Explicit CLI for generating the canonical T1_M_B_Static inputs."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from .scenario_config import CONFIG, SCENARIO_DIR
from .network_generator import generate_network
from .demand_generator import generate_flows
from .route_generator import generate_routes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=SCENARIO_DIR)
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    args = parser.parse_args()
    config = replace(CONFIG, seed=args.seed)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    net = generate_network(output, config)
    flows, demand = generate_flows(net, output / "scheduled_flows.rou.xml", config)
    routes, turns = generate_routes(net, flows, output / "T1_M_B_Static.rou.xml", config)
    demand["seed"] = config.seed
    (output / "demand_manifest.json").write_text(json.dumps(demand, indent=2), encoding="utf-8")
    print(json.dumps({"network": str(net), "routes": str(routes), "turns": str(turns),
                      "demand": demand}, indent=2))


if __name__ == "__main__":
    main()
