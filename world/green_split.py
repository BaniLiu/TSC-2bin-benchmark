"""Two-phase H/V green-split executor.

Contract (2026-11-25, MacLight-style):
* two physical green states per TLS; every movement of the served axis,
  including left turns, is protected ``G`` (MacLight ``build_two_phase_states``),
  every other movement ``r``;
* no all-red clearance by default (``clearance_s=0``): H green, then V green;
* action ``a`` in 0..10 is the H share in tenths of the green cycle:
  ``H = a * green_cycle_s / 10``, ``V = green_cycle_s - H``.
  Default 10 s cycle for every controller (H = a s; Fixed-Time a=5 gives 5/5 s),
  matching the 2bin training cycle (CycTm = 10). A 60 s cycle was the default
  2026-12-14 only (sensitivity run, artifacts/c60_*); other multiples of 10 remain
  available via ``green_cycle_s``.
A non-zero ``clearance_s`` (historical 10+1+1 = 12 s contract) is still
supported for regression, and then requires the appended all-red phase.
"""
import csv
from pathlib import Path


def protect_green_states(states):
    """MacLight protected-G: permissive ``g`` -> ``G``; checks H/V complementarity."""
    protected = [state.replace("g", "G") for state in states]
    if len(protected) != 2 or len(protected[0]) != len(protected[1]):
        raise ValueError(f"Expected two equal-length green states, got {states}")
    if set("".join(protected)) - {"G", "r"}:
        raise ValueError(f"Unexpected signal characters in {protected}")
    for index, (first, second) in enumerate(zip(*protected)):
        if first == second == "G":
            raise ValueError(f"Link {index} is green in both phases: {protected}")
    return protected


class GreenSplitExecutor:
    ACTION_COUNT = 11
    ACTION_UNITS = 10
    EFFECTIVE_GREEN_CYCLE = 10      # 2bin training cycle; 60 s on 2026-12-14 only
    CLEARANCE_PER_TRANSITION = 0    # no all-red (MacLight)
    PHYSICAL_CYCLE = 10
    FIXED_TIME_GREEN_CYCLE = 10     # Fixed-Time 5/5 -> 5 s H, 5 s V
    H_PHASE = 1
    V_PHASE = 0
    ALL_RED_PHASE = 2               # only installed/used when clearance_s > 0

    def __init__(self, engine, intersections, log_path=None,
                 green_cycle_s=None, clearance_s=None):
        self.engine = engine
        self.intersections = list(intersections)
        self.log_path = Path(log_path) if log_path else None
        self.green_cycle_s = int(green_cycle_s or self.EFFECTIVE_GREEN_CYCLE)
        self.clearance_s = int(self.CLEARANCE_PER_TRANSITION if clearance_s is None else clearance_s)
        if self.green_cycle_s <= 0 or self.green_cycle_s % self.ACTION_UNITS:
            raise ValueError("green_cycle_s must be a positive multiple of 10")
        if self.clearance_s < 0:
            raise ValueError("clearance_s must be nonnegative")
        self.seconds_per_unit = self.green_cycle_s // self.ACTION_UNITS
        self.physical_cycle_s = self.green_cycle_s + 2 * self.clearance_s
        self.log_rows = []
        self.reset()

    @staticmethod
    def decode(action):
        """Action -> split in action units (seconds of the 10 s RL cycle)."""
        if isinstance(action, bool) or int(action) != action or not 0 <= int(action) <= 10:
            raise ValueError(f"green-split action must be an integer in 0..10: {action}")
        horizontal = int(action)
        return {"H": horizontal, "V": GreenSplitExecutor.ACTION_UNITS - horizontal}

    def split_seconds(self, action):
        units = self.decode(action)
        return {axis: value * self.seconds_per_unit for axis, value in units.items()}

    def reset(self):
        self.timers = {inter.id: 0 for inter in self.intersections}
        self.actions = {inter.id: None for inter in self.intersections}
        self.phase_by_id = {inter.id: None for inter in self.intersections}
        self.log_rows.clear()

    def before_step(self, actions):
        if len(actions) != len(self.intersections):
            raise ValueError("One split action is required for each intersection")
        clearance = self.clearance_s
        for inter, raw in zip(self.intersections, actions):
            tid = inter.id
            elapsed = self.timers[tid]
            if elapsed == 0:
                self.decode(raw)
                self.actions[tid] = int(raw)
            split = self.split_seconds(self.actions[tid])
            if elapsed < split["H"]:
                phase, slot = self.H_PHASE, "H_green"
            elif elapsed < split["H"] + clearance:
                phase, slot = self.ALL_RED_PHASE, "clearance_after_H"
            elif elapsed < split["H"] + clearance + split["V"]:
                phase, slot = self.V_PHASE, "V_green"
            else:
                phase, slot = self.ALL_RED_PHASE, "clearance_after_V"
            if self.phase_by_id[tid] != phase:
                self.engine.trafficlight.setPhase(tid, phase)
                self.phase_by_id[tid] = phase
            # Explicitly extend the selected state past the next simulation
            # step; the executor alone owns every one-second transition.
            self.engine.trafficlight.setPhaseDuration(tid, 2)
            # LibSignal's phase observation remains a two-entry logical phase.
            inter.current_phase = self.H_PHASE if elapsed < split["H"] + clearance else self.V_PHASE
            inter.current_phase_time = elapsed + 1
            if self.log_path:
                self.log_rows.append({"tls": tid, "cycle_second": elapsed,
                                      "action": self.actions[tid], "H_requested": split["H"],
                                      "V_requested": split["V"], "slot": slot,
                                      "physical_phase": phase})
            self.timers[tid] = (elapsed + 1) % self.physical_cycle_s

    def save_log(self):
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["tls", "cycle_second", "action",
                                                      "H_requested", "V_requested", "slot", "physical_phase"])
            writer.writeheader()
            writer.writerows(self.log_rows)
