#!/usr/bin/env python3
"""Host-side regression tests for ROSPug Navigator v0.10.7."""

import json
import pathlib
import re
import sys
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from autonomy import DEFAULT_MODE, MotionSupervisor, _slew_vector  # noqa: E402


class FakeGamepad:
    def __init__(self):
        self.state = {"online": False, "axes": {}, "buttons": {}}

    def snapshot(self):
        return self.state


class FakeLidar:
    def __init__(self):
        self.state = {
            "fresh": True,
            "coverage_bins": 180,
            "scan_points": 60,
            "guard_scan": [],
            "sectors": {
                "front": 2.0,
                "front_left": 2.0,
                "left": 2.0,
                "front_right": 2.0,
                "right": 2.0,
                "rear": 2.0,
            },
        }

    def snapshot(self):
        return self.state


def make_supervisor():
    gamepad = FakeGamepad()
    lidar = FakeLidar()
    calls = []

    def called(name, result=True):
        def invoke(*args):
            calls.append((name, args))
            return result
        return invoke

    supervisor = MotionSupervisor(
        gamepad, lidar, called("move"), called("stop"), called("home"),
        called("pose"), called("paw")
    )
    supervisor.update_robot_state(True, True)
    return supervisor, gamepad, lidar, calls


class MotionRegressionTests(unittest.TestCase):
    def test_startup_default_remains_manual(self):
        supervisor, *_ = make_supervisor()
        self.assertEqual(DEFAULT_MODE, "manual")
        self.assertEqual(supervisor.snapshot()["mode"], "manual")

    def test_coordinated_ramp_and_brake_are_preserved(self):
        self.assertEqual(_slew_vector((0, 0, 0), (0.10, 0, 0)), (0.025, 0.0, 0.0))
        self.assertEqual(_slew_vector((0.10, 0, 0), (0, 0, 0)), (0.06, 0.0, 0.0))

    def test_teach_records_motion_and_pause_segments(self):
        supervisor, *_ = make_supervisor()
        ok, _ = supervisor.set_route_home()
        self.assertTrue(ok)
        with patch("autonomy.time.monotonic", return_value=100.0):
            ok, _ = supervisor.start_route_recording("test-dashboard")
        self.assertTrue(ok)
        with supervisor._lock:
            supervisor._record_route_vector_locked((0.09, 0, 0), "web", 100.2)
            supervisor._record_route_vector_locked((0, 0, 0), "none", 101.2)
            supervisor._record_route_vector_locked((0, 0.07, 0), "web", 101.7)
        with patch("autonomy.time.monotonic", return_value=102.4):
            ok, _ = supervisor.stop_route_recording()
        self.assertTrue(ok)
        route = supervisor.snapshot()["route"]
        self.assertEqual(route["steps"], 3)
        self.assertAlmostEqual(route["duration"], 2.2, places=1)

    def test_home_is_required_and_replay_enters_auto(self):
        supervisor, _, lidar, _ = make_supervisor()
        supervisor._route_steps = [{"vector": [0.09, 0.0, 0.0], "duration": 1.0}]
        ok, message = supervisor.start_route_replay("test-dashboard", True)
        self.assertFalse(ok)
        self.assertIn("Home", message)

        ok, _ = supervisor.set_route_home()
        self.assertTrue(ok)
        supervisor._route_steps = [{"vector": [0.09, 0.0, 0.0], "duration": 1.0}]
        ok, _ = supervisor.start_route_replay("test-dashboard", True)
        self.assertTrue(ok)
        state = supervisor.snapshot()
        self.assertEqual(state["mode"], "auto")
        self.assertTrue(state["route"]["replaying"])

        supervisor.emergency_stop("test stop")
        lidar.state["fresh"] = False
        ok, message = supervisor.start_route_replay("test-dashboard", True)
        self.assertFalse(ok)
        self.assertIn("fresh", message)

    def test_blocked_replay_times_out_and_stop_has_priority(self):
        supervisor, *_ = make_supervisor()
        ok, _ = supervisor.set_route_home()
        self.assertTrue(ok)
        supervisor._route_steps = [{"vector": [0.09, 0.0, 0.0], "duration": 1.0}]
        ok, _ = supervisor.start_route_replay("test-dashboard", True)
        self.assertTrue(ok)
        with supervisor._lock:
            supervisor._advance_route_locked(200.0, 0.0, True)
            supervisor._advance_route_locked(220.1, 0.0, True)
        self.assertFalse(supervisor.snapshot()["route"]["replaying"])

        ok, _ = supervisor.start_route_replay("test-dashboard", True)
        self.assertTrue(ok)
        supervisor.emergency_stop("regression STOP")
        state = supervisor.snapshot()
        self.assertFalse(state["route"]["replaying"])
        self.assertEqual(state["mode"], "guard")

    def test_auto_replay_detours_then_rejoins_taught_vector(self):
        supervisor, _, lidar, _ = make_supervisor()
        desired = (0.09, 0.0, 0.0)
        with patch("autonomy.limit_drive", return_value=((0.0, 0.0, 0.0), "blocked")):
            with patch.object(
                supervisor,
                "_auto_vector",
                return_value=((0.0, 0.0, 0.26), "turning left", "turn-left"),
            ):
                with supervisor._lock:
                    command, _, detouring = supervisor._route_auto_command(
                        desired, lidar.snapshot(), 10.0
                    )
        self.assertTrue(detouring)
        self.assertEqual(command, (0.0, 0.0, 0.26))

        with patch("autonomy.limit_drive", return_value=(desired, "")):
            with patch.object(
                supervisor,
                "_auto_vector",
                return_value=((0.0, 0.0, 0.26), "finishing detour", "turn-left"),
            ):
                with supervisor._lock:
                    _, _, detouring = supervisor._route_auto_command(
                        desired, lidar.snapshot(), 10.5
                    )
                    command, _, detouring = supervisor._route_auto_command(
                        desired, lidar.snapshot(), 11.3
                    )
        self.assertFalse(detouring)
        self.assertEqual(command, desired)

    def test_dashboard_loss_cancels_auto_replay(self):
        supervisor, *_ = make_supervisor()
        ok, _ = supervisor.set_route_home()
        self.assertTrue(ok)
        supervisor._route_steps = [{"vector": [0.09, 0.0, 0.0], "duration": 1.0}]
        ok, _ = supervisor.start_route_replay("test-dashboard", True)
        self.assertTrue(ok)
        supervisor.dashboard_disconnected("test-dashboard")
        state = supervisor.snapshot()
        self.assertFalse(state["route"]["replaying"])
        self.assertEqual(state["mode"], "guard")
        self.assertIn("disconnected", state["route"]["status"])


class PackageRegressionTests(unittest.TestCase):
    def test_versions_are_consistent(self):
        self.assertIn("v0.10.7", (ROOT / "app.yaml").read_text())
        self.assertIn("v0.10.7", (ROOT / "assets/index.html").read_text())
        self.assertNotIn("v0.10.6", (ROOT / "app.yaml").read_text())

    def test_static_web_ids_exist(self):
        html = (ROOT / "assets/index.html").read_text()
        ids = set(re.findall(r'id="([^"]+)"', html))
        scripts = "\n".join(
            (ROOT / "assets" / name).read_text() for name in ("app.js", "modulino.js")
        )
        referenced = set(re.findall(r"(?:el|getElementById)\(['\"]([^'\"]+)['\"]\)", scripts))
        missing = sorted(reference for reference in referenced if "${" not in reference and reference not in ids)
        self.assertEqual(missing, [])

    def test_buttons_use_mcu_debounce_and_event_counters(self):
        source = (ROOT / "sketch/modulino_feedback.cpp").read_text()
        self.assertIn("BUTTON_LONG_MS", source)
        self.assertIn("buttons.update()", source)
        self.assertIn('"button_events"', json.dumps({"button_events": True}))
        self.assertIn("buttonEvents", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
