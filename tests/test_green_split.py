import random
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from world.green_split import GreenSplitExecutor, protect_green_states


ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "data" / "tsc2bin" / "canonical_netgen_4x4"
SUMO_SETTINGS = json.loads((ROOT / "configs/sim/sumo_netgen_t1.cfg").read_text(encoding="utf-8"))
H, V, RED = GreenSplitExecutor.H_PHASE, GreenSplitExecutor.V_PHASE, GreenSplitExecutor.ALL_RED_PHASE


class FakeTrafficLight:
    def __init__(self):
        self.phases = {}

    def setPhase(self, tid, phase):
        self.phases[tid] = phase

    def setPhaseDuration(self, tid, duration):
        assert duration == 2


def run_cycle(executor, trafficlight, actions, seconds):
    out = []
    for _ in range(seconds):
        executor.before_step(actions)
        out.append(trafficlight.phases["A"])
    return out


class GreenSplitUnitTest(unittest.TestCase):
    @staticmethod
    def expected(action, seconds_per_unit=1, clearance=0):
        return ([H] * action * seconds_per_unit + [RED] * clearance
                + [V] * (10 - action) * seconds_per_unit + [RED] * clearance)

    def make(self, ids=("A",), **kwargs):
        # Per-second pattern tests use a 10 s cycle unless a test sets another one.
        kwargs.setdefault("green_cycle_s", 10)
        trafficlight = FakeTrafficLight()
        executor = GreenSplitExecutor(SimpleNamespace(trafficlight=trafficlight),
                                      [SimpleNamespace(id=i) for i in ids], **kwargs)
        return trafficlight, executor

    def test_contract_defaults(self):
        self.assertEqual((GreenSplitExecutor.EFFECTIVE_GREEN_CYCLE, GreenSplitExecutor.CLEARANCE_PER_TRANSITION,
                          GreenSplitExecutor.PHYSICAL_CYCLE, GreenSplitExecutor.FIXED_TIME_GREEN_CYCLE),
                         (10, 0, 10, 10))
        self.assertEqual((SUMO_SETTINGS["effective_green_cycle_s"], SUMO_SETTINGS["clearance_per_transition_s"],
                          SUMO_SETTINGS["physical_cycle_s"], SUMO_SETTINGS["fixed_time_green_cycle_s"],
                          SUMO_SETTINGS["left_turn_signal"], SUMO_SETTINGS["collision_check_junctions"]),
                         (10, 0, 10, 10, "protected_G", True))

    def test_decode_and_independent_cycles_without_clearance(self):
        trafficlight, executor = self.make(("A", "B"))
        for a in (0, 1, 5, 9, 10):
            for second in range(10):
                executor.before_step([a, 10 - a])
                self.assertEqual(trafficlight.phases["A"], self.expected(a)[second])
                self.assertEqual(trafficlight.phases["B"], self.expected(10 - a)[second])
        executor.reset()
        self.assertEqual(executor.timers, {"A": 0, "B": 0})
        for bad in (11, 1.5, True):
            with self.assertRaises(ValueError):
                GreenSplitExecutor.decode(bad)

    def test_action_transitions_and_latching(self):
        trafficlight, executor = self.make()
        sequence = [0, 10, 5, 5] + [random.Random(42 + i).randrange(11) for i in range(20)]
        for action in sequence:
            self.assertEqual(run_cycle(executor, trafficlight, [action], 10), self.expected(action))
        observed = []
        for second in range(10):
            executor.before_step([5 if second == 0 else 10])
            observed.append(trafficlight.phases["A"])
        self.assertEqual(observed, self.expected(5))
        executor.before_step([10])
        self.assertEqual(trafficlight.phases["A"], H)

    def test_contract_60s_cycle(self):
        trafficlight, executor = self.make(green_cycle_s=60)
        self.assertEqual((executor.physical_cycle_s, executor.seconds_per_unit), (60, 6))
        self.assertEqual(executor.split_seconds(5), {"H": 30, "V": 30})   # Fixed-Time
        self.assertEqual(executor.split_seconds(3), {"H": 18, "V": 42})   # RL action 3
        for action in (0, 3, 5, 10):
            self.assertEqual(run_cycle(executor, trafficlight, [action], 60),
                             self.expected(action, seconds_per_unit=6))
        # Default executor (no green_cycle_s) follows the current 10 s contract.
        self.assertEqual(GreenSplitExecutor(None, []).physical_cycle_s, 10)

    def test_fixed_time_80s_cycle(self):
        trafficlight, executor = self.make(green_cycle_s=80)
        self.assertEqual(executor.physical_cycle_s, 80)
        self.assertEqual(executor.split_seconds(5), {"H": 40, "V": 40})
        for _ in range(3):  # three consecutive cycles: 40 s H then 40 s V
            self.assertEqual(run_cycle(executor, trafficlight, [5], 80), [H] * 40 + [V] * 40)
        with self.assertRaises(ValueError):
            GreenSplitExecutor(None, [], green_cycle_s=85)

    def test_historical_clearance_mode_regression(self):
        trafficlight, executor = self.make(clearance_s=1)
        self.assertEqual(executor.physical_cycle_s, 12)
        for action in (0, 3, 10):
            self.assertEqual(run_cycle(executor, trafficlight, [action], 12),
                             self.expected(action, clearance=1))

    def test_protect_green_states(self):
        self.assertEqual(protect_green_states(["GGGgrrrrGGGgrrrr", "rrrrGGGgrrrrGGGg"]),
                         ["GGGGrrrrGGGGrrrr", "rrrrGGGGrrrrGGGG"])
        with self.assertRaises(ValueError):
            protect_green_states(["GGrr", "Grrr"])

    def test_actual_sumo_phases(self):
        try:
            import libsumo
        except ImportError:
            self.skipTest("libsumo unavailable")
        from scenario.network_generator import find_sumo_binary

        libsumo.start([find_sumo_binary("sumo"), "-n", str(SCENARIO / "canonical_netgen_4x4.net.xml"),
                       "-r", str(SCENARIO / "T1_M_B_Static.rou.xml"), "--no-warnings", "true",
                       "--no-step-log", "true",
                       "--max-num-teleports", str(SUMO_SETTINGS["max_num_teleports"]),
                       "--time-to-teleport", str(SUMO_SETTINGS["jam_time_to_teleport_s"])])
        connection = libsumo
        try:
            tls = list(connection.trafficlight.getIDList())
            self.assertEqual(len(tls), 16)
            states = {}
            for tid in tls:
                greens = list(connection.trafficlight.getAllProgramLogics(tid)[0].phases)
                self.assertEqual(len(greens), 2)
                protected = protect_green_states([p.state for p in greens])
                states[tid] = protected
                connection.trafficlight.setProgramLogic(tid, connection.trafficlight.Logic(
                    "test_protected", 0, 0,
                    [connection.trafficlight.Phase(p.duration, s) for p, s in zip(greens, protected)]))
                connection.trafficlight.setProgram(tid, "test_protected")
            executor = GreenSplitExecutor(connection, [SimpleNamespace(id=tid) for tid in tls], green_cycle_s=10)
            sequence = [0, 1, 5, 9, 10, 0, 10, 5, 5] + [random.Random(i).randrange(11) for i in range(5)]
            for action in sequence:
                for second in range(10):
                    executor.before_step([action] * len(tls))
                    connection.simulationStep()
                    for tid in tls:
                        phase = self.expected(action)[second]
                        self.assertEqual(connection.trafficlight.getPhase(tid), phase)
                        state = connection.trafficlight.getRedYellowGreenState(tid)
                        self.assertNotIn("g", state)
                        self.assertEqual(state, states[tid][phase])
        finally:
            libsumo.close()


if __name__ == "__main__":
    unittest.main()
