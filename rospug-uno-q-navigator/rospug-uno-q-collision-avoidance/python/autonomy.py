"""Motion arbitration and obstacle avoidance for the ROSPug UNO Q app."""

from __future__ import annotations

import threading
import time
from typing import Callable

from lidar_guard import MIN_COVERAGE_BINS, limit_drive


MODES = ("manual", "guard", "auto")
DEFAULT_MODE = "manual"
AUTO_DASHBOARD_TIMEOUT = 2.0

AUTO_MIN_SCAN_POINTS = 18
AUTO_OPEN_DISTANCE = 12.0
AUTO_TRAPPED_DISTANCE = 0.22
AUTO_TURN_DISTANCE = 0.36
AUTO_CAUTION_DISTANCE = 0.70
AUTO_TURN_RELEASE_DISTANCE = 0.50
AUTO_SIDE_ROUTE_DISTANCE = 0.38
AUTO_REAR_ESCAPE_DISTANCE = 0.46
AUTO_REVERSE_STOP_DISTANCE = 0.30
AUTO_OVERRIDE_AXIS = 0.32
ROUTE_MAX_SECONDS = 90.0
ROUTE_MAX_STEPS = 200
ROUTE_DETOUR_TIMEOUT = 20.0
ROUTE_REJOIN_CLEAR_SECONDS = 0.75
ROUTE_MIN_SEGMENT = 0.12
TRICK_STEPS = {
    "paw": ((0, 0.65), (1, 0.52), (2, 0.52), (3, 0.52), (4, 0.65)),
    # Raise the front-right paw and wave it twice before returning home.
    "hello": ((1, 0.44), (2, 0.30), (3, 0.30),
              (2, 0.30), (3, 0.30), (4, 0.62)),
    "bow": (((-0.115, 0.0, -0.14, 0.65), 1.1),),
    "wiggle": (((-0.13, 0.09, 0.0, 0.26), 0.30),
               ((-0.13, -0.09, 0.0, 0.26), 0.30),
               ((-0.13, 0.09, 0.0, 0.26), 0.30)),
}

# Commands are refreshed about every 220 ms.  ROSPug's reverse command is a
# useful reference because it is a single, coordinated gait vector.  Apply the
# same fractional envelope to every axis so strafe, rotation, diagonals, and
# Auto Avoid do not ask different parts of the gait generator to change at
# different rates.  Safety stops still bypass this envelope and remain
# immediate.
COMMAND_LIMITS = (0.10, 0.08, 0.35)
COORDINATED_ACCEL_FRACTION = 0.25
COORDINATED_BRAKE_FRACTION = 0.40
SHARP_DIRECTION_COSINE = 0.35
AUTO_CRUISE_FORWARD = COMMAND_LIMITS[0]


def _deadzone(value: float, threshold: float = 0.18) -> float:
    if abs(value) <= threshold:
        return 0.0
    magnitude = (abs(value) - threshold) / (1.0 - threshold)
    return magnitude if value > 0 else -magnitude


def _nonzero(vector: tuple[float, float, float]) -> bool:
    return any(abs(value) > 0.001 for value in vector)


def _vector_size(vector: tuple[float, float, float]) -> float:
    return sum(value * value for value in vector) ** 0.5


def _dot(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _slew_vector(
    current: tuple[float, float, float],
    target: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Blend one coordinated motion vector toward another.

    Components are normalized by their verified ROSPug limits before the
    common step is applied.  This makes a 25% strafe or rotation transition
    take the same time as a 25% reverse transition.  For a sharp change (for
    example forward directly to strafe), brake the old vector first instead
    of twisting the legs through both commands at once.
    """
    current_n = tuple(value / limit for value, limit in zip(current, COMMAND_LIMITS))
    target_n = tuple(value / limit for value, limit in zip(target, COMMAND_LIMITS))
    current_size = _vector_size(current_n)
    target_size = _vector_size(target_n)

    if current_size > 0.01 and target_size > 0.01:
        cosine = _dot(current_n, target_n) / (current_size * target_size)
        if cosine < SHARP_DIRECTION_COSINE:
            target_n = (0.0, 0.0, 0.0)
            target_size = 0.0

    delta = tuple(wanted - value for value, wanted in zip(current_n, target_n))
    largest_delta = max(abs(value) for value in delta)
    if largest_delta < 0.0001:
        return target

    slowing = target_size < current_size or _dot(current_n, target_n) < 0.0
    fraction = COORDINATED_BRAKE_FRACTION if slowing else COORDINATED_ACCEL_FRACTION
    scale = min(1.0, fraction / largest_delta)
    next_n = tuple(value + change * scale for value, change in zip(current_n, delta))
    result = tuple(value * limit for value, limit in zip(next_n, COMMAND_LIMITS))
    return tuple(0.0 if abs(value) < 0.001 else value for value in result)


class MotionSupervisor:
    """Combine browser, gamepad, and LiDAR inputs into one watchdog-fed command."""

    def __init__(
        self,
        gamepad,
        lidar,
        move_fn: Callable[[float, float, float], bool],
        stop_fn: Callable[[], bool],
        home_fn: Callable[[], bool],
        pose_fn: Callable[[float, float, float, float, float, float, float], bool],
        paw_fn: Callable[[int], bool],
    ) -> None:
        self.gamepad = gamepad
        self.lidar = lidar
        self._move_fn = move_fn
        self._stop_fn = stop_fn
        self._home_fn = home_fn
        self._pose_fn = pose_fn
        self._paw_fn = paw_fn
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="rospug-motion", daemon=True)

        self._mode = DEFAULT_MODE
        self._robot_connected = False
        self._robot_armed = False
        self._web_vector = (0.0, 0.0, 0.0)
        self._web_expires = 0.0
        self._desired = (0.0, 0.0, 0.0)
        self._commanded = (0.0, 0.0, 0.0)
        self._input_source = "none"
        self._blocked_reason = "Robot is not initialized"
        self._last_send = 0.0
        self._was_moving = False
        self._stop_requested = False
        self._stop_reason = ""
        self._previous_buttons = {}
        self._auto_turn = 0
        self._auto_turn_until = 0.0
        self._auto_reverse_until = 0.0
        self._auto_state = "idle"
        self._auto_client: str | None = None
        self._auto_dashboard_expires = 0.0
        self._last_pose_send = 0.0
        self._trick = ""
        self._trick_client = None
        self._trick_index = 0
        self._trick_next = 0.0
        self._trick_settles_until = 0.0
        self._trick_status = ""
        self._route_steps: list[dict] = []
        self._route_recording = False
        self._route_record_started = 0.0
        self._route_record_vector = (0.0, 0.0, 0.0)
        self._route_record_vector_started = 0.0
        self._route_replaying = False
        self._route_client: str | None = None
        self._route_index = 0
        self._route_remaining = 0.0
        self._route_last_tick = 0.0
        self._route_blocked_since = 0.0
        self._route_status = "No route taught"
        self._home_set = False
        self._home_set_at = 0.0
        self._route_avoiding = False
        self._route_detour_started = 0.0
        self._route_clear_since = 0.0
        self._pose = {
            "x": 0.0,
            "y": 0.0,
            "z": -0.13,
            "x_shift": 0.01,
            "roll": 0.0,
            "pitch": 0.0,
        }

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def update_robot_state(self, connected: bool, armed: bool) -> None:
        with self._lock:
            self._robot_connected = bool(connected)
            self._robot_armed = bool(armed)
            if not connected or not armed:
                self._auto_turn = 0
                self._auto_reverse_until = 0.0
                self._cancel_trick_locked("Trick interrupted: controller unavailable")
                self._cancel_route_locked("Route interrupted: controller unavailable")
                self._stop_recording_locked("Recording stopped: controller unavailable")
                self._web_vector = (0.0, 0.0, 0.0)
                self._web_expires = 0.0

    def set_web_intent(self, vector: tuple[float, float, float]) -> None:
        now = time.monotonic()
        with self._lock:
            if self._trick or now < self._trick_settles_until:
                return
            if self._route_replaying and _nonzero(vector):
                self._cancel_route_locked("Route cancelled by Web drive input")
            if self._mode == "auto" and _nonzero(vector):
                self._mode = "guard"
                self._auto_turn = 0
                self._auto_reverse_until = 0.0
                self._auto_state = "operator-override"
                self._auto_client = None
                self._auto_dashboard_expires = 0.0
            self._web_vector = vector
            self._web_expires = now + 0.60

    def clear_web_intent(self) -> None:
        with self._lock:
            self._web_vector = (0.0, 0.0, 0.0)
            self._web_expires = 0.0

    def release_web_drive(self) -> None:
        with self._lock:
            web_active = self._input_source == "web" or _nonzero(self._web_vector)
            self._web_vector = (0.0, 0.0, 0.0)
            self._web_expires = 0.0
            if web_active and self._mode != "auto":
                self._stop_requested = True
                self._stop_reason = "Web drive released"

    def keep_auto_alive(self, client: str) -> None:
        gamepad_online = self.gamepad.snapshot()["online"]
        with self._lock:
            now = time.monotonic()
            if (
                self._mode == "auto"
                and self._auto_client == client
                and (now < self._auto_dashboard_expires or gamepad_online)
            ):
                self._auto_dashboard_expires = now + AUTO_DASHBOARD_TIMEOUT

    def dashboard_disconnected(self, client: str) -> None:
        with self._lock:
            if self._auto_client == client:
                self._auto_client = None
                self._auto_dashboard_expires = 0.0
            if self._trick_client == client:
                self._cancel_trick_locked("Trick interrupted: dashboard disconnected")
            if self._route_client == client:
                self._cancel_route_locked("Route interrupted: dashboard disconnected")
                self._stop_recording_locked("Recording stopped: dashboard disconnected")

    @staticmethod
    def _route_vector(vector: tuple[float, float, float]) -> tuple[float, float, float]:
        """Quantize noisy stick input without changing verified command limits."""
        values = (
            round(vector[0] / 0.01) * 0.01,
            round(vector[1] / 0.01) * 0.01,
            round(vector[2] / 0.05) * 0.05,
        )
        return tuple(0.0 if abs(value) < 0.001 else value for value in values)

    def _append_route_segment_locked(
        self, vector: tuple[float, float, float], duration: float
    ) -> None:
        duration = round(max(0.0, duration), 2)
        if duration < ROUTE_MIN_SEGMENT:
            return
        vector = self._route_vector(vector)
        if not self._route_steps and not _nonzero(vector):
            return
        if self._route_steps and self._route_steps[-1]["vector"] == list(vector):
            self._route_steps[-1]["duration"] = round(
                self._route_steps[-1]["duration"] + duration, 2
            )
        elif len(self._route_steps) < ROUTE_MAX_STEPS:
            self._route_steps.append({"vector": list(vector), "duration": duration})

    def _record_route_vector_locked(
        self, vector: tuple[float, float, float], source: str, now: float
    ) -> None:
        if not self._route_recording:
            return
        if now - self._route_record_started >= ROUTE_MAX_SECONDS:
            self._stop_recording_locked("Route saved at the 90 second limit")
            return
        if source not in ("gamepad", "web", "none"):
            vector = (0.0, 0.0, 0.0)
        vector = self._route_vector(vector)
        if vector != self._route_record_vector:
            self._append_route_segment_locked(
                self._route_record_vector, now - self._route_record_vector_started
            )
            self._route_record_vector = vector
            self._route_record_vector_started = now
        self._route_status = f"Teaching route · {now - self._route_record_started:.1f} s"

    def _stop_recording_locked(self, message: str = "Route saved") -> None:
        if not self._route_recording:
            return
        now = time.monotonic()
        self._append_route_segment_locked(
            self._route_record_vector, now - self._route_record_vector_started
        )
        while self._route_steps and not _nonzero(tuple(self._route_steps[-1]["vector"])):
            self._route_steps.pop()
        self._route_recording = False
        if not self._route_replaying:
            self._route_client = None
        self._route_record_vector = (0.0, 0.0, 0.0)
        self._route_record_vector_started = 0.0
        duration = sum(step["duration"] for step in self._route_steps)
        if self._route_steps:
            self._route_status = f"{message} · {len(self._route_steps)} steps / {duration:.1f} s"
        else:
            self._route_status = "No movement recorded"

    def _cancel_route_locked(self, reason: str) -> None:
        if self._route_replaying:
            self._route_replaying = False
            self._route_client = None
            self._route_index = 0
            self._route_remaining = 0.0
            self._route_blocked_since = 0.0
            self._route_avoiding = False
            self._route_detour_started = 0.0
            self._route_clear_since = 0.0
            self._route_status = reason
            if self._mode == "auto":
                self._mode = "guard"
                self._auto_turn = 0
                self._auto_reverse_until = 0.0
                self._auto_client = None
                self._auto_dashboard_expires = 0.0
                self._auto_state = "route-cancelled"
            self._stop_requested = True
            self._stop_reason = reason

    def set_route_home(self) -> tuple[bool, str]:
        remote = self._remote_vector(self.gamepad.snapshot())
        with self._lock:
            if not (self._robot_connected and self._robot_armed):
                return False, "Initialize the online robot before setting Home"
            if self._trick or self._route_recording or self._route_replaying or self._mode == "auto":
                return False, "Exit Auto/Teach/Replay and wait for any trick before setting Home"
            if self._was_moving or any(
                _nonzero(vector) for vector in (self._commanded, self._desired, self._web_vector, remote)
            ):
                return False, "Stop the robot completely before setting Home"
            self._home_set = True
            self._home_set_at = time.monotonic()
            self._route_steps = []
            self._route_status = "Home set · teach a route from this marked pose"
        return True, "Home set. Mark this exact position and heading, then press Teach Route."

    def start_route_recording(self, client: str) -> tuple[bool, str]:
        remote = self._remote_vector(self.gamepad.snapshot())
        now = time.monotonic()
        with self._lock:
            if not (self._robot_connected and self._robot_armed):
                return False, "Initialize the online robot before teaching a route"
            if not self._home_set:
                return False, "Press Set Home before teaching the route"
            if self._trick or self._route_replaying or self._mode == "auto":
                return False, "Exit Auto/Replay and wait for any trick before teaching"
            if self._was_moving or any(
                _nonzero(vector) for vector in (self._commanded, self._desired, self._web_vector, remote)
            ):
                return False, "Stop the robot before starting route teaching"
            self._route_steps = []
            self._route_recording = True
            self._route_client = client
            self._route_record_started = now
            self._route_record_vector = (0.0, 0.0, 0.0)
            self._route_record_vector_started = now
            self._route_status = "Teaching route · drive with the remote or dashboard"
        return True, "Route teaching started. Drive the route, then press Save Route."

    def stop_route_recording(self) -> tuple[bool, str]:
        with self._lock:
            if not self._route_recording:
                return False, "Route teaching is not active"
            self._stop_recording_locked()
            ok = bool(self._route_steps)
            message = self._route_status
        return ok, message

    def start_route_replay(self, client: str, confirmed: bool) -> tuple[bool, str]:
        lidar = self.lidar.snapshot()
        remote = self._remote_vector(self.gamepad.snapshot())
        now = time.monotonic()
        with self._lock:
            if not confirmed or not client:
                return False, "Confirm Auto-Replay from a connected dashboard"
            if not (self._robot_connected and self._robot_armed):
                return False, "Initialize the online robot before replay"
            if self._route_recording or self._route_replaying or self._trick or self._mode == "auto":
                return False, "Stop teaching, Auto Avoid, replay, or tricks first"
            if not self._home_set:
                return False, "Set Home and teach the route first"
            if not self._route_steps:
                return False, "Teach and save a route first"
            if not lidar.get("fresh") or lidar.get("coverage_bins", 0) < MIN_COVERAGE_BINS:
                return False, "Replay requires a fresh, complete LD19 sweep"
            if self._was_moving or any(
                _nonzero(vector) for vector in (self._commanded, self._desired, self._web_vector, remote)
            ):
                return False, "Release the controls and wait for the robot to stop"
            self._mode = "auto"
            self._route_replaying = True
            self._route_client = client
            self._route_index = 0
            self._route_remaining = float(self._route_steps[0]["duration"])
            self._route_last_tick = now
            self._route_blocked_since = 0.0
            self._route_avoiding = False
            self._route_detour_started = 0.0
            self._route_clear_since = 0.0
            self._auto_client = client
            self._auto_dashboard_expires = now + AUTO_DASHBOARD_TIMEOUT
            self._auto_state = "route-following"
            self._route_status = f"Auto-Replay step 1 of {len(self._route_steps)}"
            self._stop_requested = True
            self._stop_reason = "Auto-Replay starting"
        return True, "Auto-Replay started. Auto Avoid detours around blocked taught segments."

    def clear_route(self) -> tuple[bool, str]:
        with self._lock:
            if self._route_recording or self._route_replaying:
                return False, "Stop teaching or replay before clearing the route"
            self._route_steps = []
            self._route_status = "No route taught"
        return True, "Taught route cleared"

    def _route_vector_locked(self) -> tuple[float, float, float]:
        if not self._route_replaying or self._route_index >= len(self._route_steps):
            return (0.0, 0.0, 0.0)
        return tuple(self._route_steps[self._route_index]["vector"])

    def _route_auto_command(
        self, desired: tuple[float, float, float], lidar: dict, now: float
    ) -> tuple[tuple[float, float, float], str, bool]:
        """Follow a taught vector, temporarily using Auto Avoid for a detour."""
        if not lidar.get("fresh"):
            return (0.0, 0.0, 0.0), "Auto-Replay cancelled: LD19 data is stale", False
        safe_direct, guard_reason = limit_drive(desired, lidar)
        desired_size = _vector_size(desired)
        direct_ratio = 1.0 if desired_size < 0.001 else _vector_size(safe_direct) / desired_size
        direct_clear = desired_size < 0.001 or direct_ratio >= 0.80

        if self._route_avoiding:
            if direct_clear:
                if self._route_clear_since == 0.0:
                    self._route_clear_since = now
                if now - self._route_clear_since >= ROUTE_REJOIN_CLEAR_SECONDS:
                    self._route_avoiding = False
                    self._route_detour_started = 0.0
                    self._route_clear_since = 0.0
                    self._auto_turn = 0
                    self._auto_reverse_until = 0.0
            else:
                self._route_clear_since = 0.0

        if not self._route_avoiding and not direct_clear:
            self._route_avoiding = True
            self._route_detour_started = now
            self._route_clear_since = 0.0

        if self._route_avoiding:
            command, reason, auto_state = self._auto_vector(lidar, now)
            self._auto_state = f"route-{auto_state}"
            return command, f"Auto-Replay detour · {reason}", True

        self._auto_state = "route-following"
        reason = "Auto-Replay following taught segment"
        if guard_reason and direct_ratio < 1.0:
            reason += f" · {guard_reason}"
        return safe_direct, reason, False

    def _advance_route_locked(self, now: float, progress: float, detouring: bool) -> None:
        if not self._route_replaying:
            return
        elapsed = min(0.20, max(0.0, now - self._route_last_tick))
        self._route_last_tick = now
        if detouring:
            if self._route_detour_started == 0.0:
                self._route_detour_started = now
            if now - self._route_detour_started >= ROUTE_DETOUR_TIMEOUT:
                self._cancel_route_locked("Auto-Replay cancelled: detour exceeded 20 seconds")
            else:
                self._route_status = (
                    f"Auto detour · route step {self._route_index + 1}/{len(self._route_steps)} paused"
                )
            return
        self._route_blocked_since = 0.0
        self._route_remaining -= elapsed * max(0.0, min(1.0, progress))
        if self._route_remaining > 0.0:
            self._route_status = f"Auto-Replay step {self._route_index + 1} of {len(self._route_steps)}"
            return
        self._route_index += 1
        if self._route_index >= len(self._route_steps):
            self._route_replaying = False
            self._route_client = None
            self._route_avoiding = False
            self._route_status = "Auto-Replay complete"
            self._mode = "guard"
            self._auto_client = None
            self._auto_dashboard_expires = 0.0
            self._auto_state = "route-complete"
            self._stop_requested = True
            self._stop_reason = "Auto-Replay complete"
            return
        self._route_remaining = float(self._route_steps[self._route_index]["duration"])
        self._route_status = f"Auto-Replay step {self._route_index + 1} of {len(self._route_steps)}"

    def _cancel_trick_locked(self, reason: str) -> None:
        if self._trick:
            self._trick = ""
            self._trick_client = None
            self._trick_status = reason
            self._trick_settles_until = time.monotonic() + 0.70
            self._stop_requested = True
            self._stop_reason = reason

    def start_trick(self, name: str, client: str, confirmed: bool) -> tuple[bool, str]:
        if name not in TRICK_STEPS or not client or not confirmed:
            return False, "Select and confirm a trick from the dashboard"
        remote = self._remote_vector(self.gamepad.snapshot())
        with self._lock:
            if not (self._robot_connected and self._robot_armed):
                return False, "Initialize the online robot first"
            if (self._trick or time.monotonic() < self._trick_settles_until
                    or self._mode == "auto" or self._route_recording or self._route_replaying):
                return False, "Exit Auto Avoid and wait for any active trick"
            if self._was_moving or any(
                _nonzero(vector) for vector in (self._commanded, self._desired, self._web_vector, remote)
            ):
                return False, "Release the drive controls and wait for the robot to stop"
            self._trick = name
            self._trick_client = client
            self._trick_index = 0
            self._trick_next = 0.0
            self._trick_status = "Moving to neutral"
        return True, "Trick started"

    def _advance_trick(self, started: float) -> bool:
        with self._lock:
            if not self._trick:
                return False
            if started < self._trick_next:
                return True
            steps = TRICK_STEPS[self._trick]
            index = self._trick_index
            try:
                if index == 0 or index == len(steps) + 1:
                    ok, wait = self._home_fn(), 0.60
                    self._pose.update({"z": -0.13, "pitch": 0.0, "roll": 0.0})
                    self._trick_status = "Moving to neutral"
                elif index <= len(steps):
                    target, wait = steps[index - 1]
                    if self._trick in ("paw", "hello"):
                        ok = self._paw_fn(target)
                    else:
                        z, roll, pitch, duration = target
                        ok = self._pose_fn(0.0, 0.0, z, 0.01, roll, pitch, duration)
                    self._trick_status = f"Step {index} of {len(steps)}"
                else:
                    self._trick = ""
                    self._trick_client = None
                    self._trick_status = "Trick complete"
                    return True
            except Exception as exc:
                name = {
                    "paw": "Give Paw",
                    "hello": "Hello",
                    "bow": "Bow",
                    "wiggle": "Wiggle",
                }[self._trick]
                phase = f"step {index}" if 1 <= index <= len(steps) else "neutral pose"
                self._cancel_trick_locked(f"{name} interrupted at {phase}: {exc}")
                return True
            if not ok:
                self._cancel_trick_locked("Trick interrupted: controller did not accept the step")
            else:
                self._trick_index += 1
                self._trick_next = time.monotonic() + wait
            return True

    def set_mode(
        self, mode: str, confirmed: bool = False, client: str | None = None
    ) -> tuple[bool, str]:
        if mode not in MODES:
            return False, "Unknown control mode"
        lidar = self.lidar.snapshot() if mode == "auto" else None
        with self._lock:
            if self._trick or time.monotonic() < self._trick_settles_until:
                return False, "Wait for the trick to finish or use STOP"
            if self._route_recording or self._route_replaying:
                return False, "Stop Teach/Replay before changing control mode"
            if mode == "auto":
                if not confirmed or not client:
                    return False, "Start Auto Avoid from a connected dashboard and confirm"
                if not (self._robot_connected and self._robot_armed):
                    return False, "Initialize the online robot before Auto Avoid"
                if not lidar["fresh"]:
                    return False, "Auto Avoid requires fresh LD19 data"
                if int(lidar.get("scan_points", 0) or 0) < AUTO_MIN_SCAN_POINTS:
                    return False, f"Auto Avoid requires at least {AUTO_MIN_SCAN_POINTS} recent scan points"
            self._mode = mode
            self._web_vector = (0.0, 0.0, 0.0)
            self._web_expires = 0.0
            self._auto_turn = 0
            self._auto_reverse_until = 0.0
            self._auto_state = "starting" if mode == "auto" else "idle"
            self._auto_client = client if mode == "auto" else None
            self._auto_dashboard_expires = (
                time.monotonic() + AUTO_DASHBOARD_TIMEOUT if mode == "auto" else 0.0
            )
            self._stop_requested = True
            self._stop_reason = f"Changed to {mode} mode"
        labels = {"manual": "Manual", "guard": "LiDAR Guard", "auto": "Auto Avoid"}
        return True, f"{labels[mode]} mode selected"

    def emergency_stop(self, reason: str) -> None:
        with self._lock:
            self._cancel_trick_locked("Trick stopped")
            self._cancel_route_locked(reason)
            self._stop_recording_locked("Recording stopped by STOP")
            self._mode = "guard"
            self._web_vector = (0.0, 0.0, 0.0)
            self._web_expires = 0.0
            self._auto_turn = 0
            self._auto_reverse_until = 0.0
            self._auto_state = "idle"
            self._auto_client = None
            self._auto_dashboard_expires = 0.0
            self._stop_requested = True
            self._stop_reason = reason

    def snapshot(self) -> dict:
        gamepad = self.gamepad.snapshot()
        lidar = self.lidar.snapshot()
        with self._lock:
            return {
                "mode": self._mode,
                "input_source": self._input_source,
                "blocked_reason": self._blocked_reason,
                "desired": list(self._desired),
                "commanded": list(self._commanded),
                "auto_turn": self._auto_turn,
                "auto_state": self._auto_state,
                "auto_cruise_forward": AUTO_CRUISE_FORWARD,
                "auto_min_scan_points": AUTO_MIN_SCAN_POINTS,
                "pose": dict(self._pose),
                "trick": self._trick or ("settling" if time.monotonic() < self._trick_settles_until else ""),
                "trick_status": self._trick_status,
                "route": {
                    "home_set": self._home_set,
                    "recording": self._route_recording,
                    "replaying": self._route_replaying,
                    "avoiding": self._route_avoiding,
                    "steps": len(self._route_steps),
                    "duration": round(sum(step["duration"] for step in self._route_steps), 2),
                    "index": self._route_index + 1 if self._route_replaying else 0,
                    "status": self._route_status,
                },
                "gamepad": gamepad,
                "lidar": lidar,
            }

    @staticmethod
    def _remote_vector(gamepad: dict) -> tuple[float, float, float]:
        if not gamepad["online"]:
            return 0.0, 0.0, 0.0
        axes = gamepad["axes"]
        buttons = gamepad["buttons"]
        # Linux joystick values are negative for up/left. ROSPug uses positive
        # X for forward, positive Y for left, and positive yaw for left turn.
        x = -_deadzone(axes.get("ly", 0.0)) * 0.10
        y = -_deadzone(axes.get("lx", 0.0)) * 0.08
        yaw = -_deadzone(axes.get("rx", 0.0)) * 0.35

        if axes.get("hat_y", 0.0) < -0.5:
            x = 0.10
        elif axes.get("hat_y", 0.0) > 0.5:
            x = -0.10
        if axes.get("hat_x", 0.0) < -0.5:
            yaw = 0.35
        elif axes.get("hat_x", 0.0) > 0.5:
            yaw = -0.35
        if buttons.get("square"):
            y = 0.08
        elif buttons.get("circle"):
            y = -0.08
        return x, y, yaw

    @staticmethod
    def _auto_override_active(gamepad: dict) -> bool:
        """Require an intentional remote movement before cancelling Auto.

        The normal 0.18 deadzone is appropriate while driving, but some
        wireless controllers idle just outside it.  Auto therefore uses a
        larger takeover threshold while D-pad and strafe buttons remain
        immediate overrides.
        """
        if not gamepad.get("online"):
            return False
        axes = gamepad.get("axes", {})
        buttons = gamepad.get("buttons", {})
        stick_override = any(
            abs(float(axes.get(name, 0.0))) >= AUTO_OVERRIDE_AXIS
            for name in ("lx", "ly", "rx")
        )
        dpad_override = (
            abs(float(axes.get("hat_x", 0.0))) > 0.5
            or abs(float(axes.get("hat_y", 0.0))) > 0.5
        )
        return bool(stick_override or dpad_override or buttons.get("square") or buttons.get("circle"))

    @staticmethod
    def _clearance(sectors: dict, name: str) -> float:
        value = sectors.get(name)
        return float(value) if value is not None else AUTO_OPEN_DISTANCE

    def _auto_vector(
        self, lidar: dict, now: float
    ) -> tuple[tuple[float, float, float], str, str]:
        if not lidar["fresh"]:
            return (0.0, 0.0, 0.0), "Auto waiting: LiDAR data is stale", "waiting"
        scan_points = int(lidar.get("scan_points", 0) or 0)
        if scan_points < AUTO_MIN_SCAN_POINTS:
            return (
                (0.0, 0.0, 0.0),
                f"Auto waiting: only {scan_points}/{AUTO_MIN_SCAN_POINTS} recent scan points",
                "waiting",
            )
        sectors = lidar["sectors"]
        front = sectors.get("front")
        front_clearance = self._clearance(sectors, "front")
        front_left_clearance = self._clearance(sectors, "front_left")
        front_right_clearance = self._clearance(sectors, "front_right")
        left_clearance = self._clearance(sectors, "left")
        right_clearance = self._clearance(sectors, "right")
        rear_clearance = self._clearance(sectors, "rear")

        # Turning needs both the diagonal and side arc to be clear.  A close
        # return on the opposite side has no authority over this maneuver.
        left_route = min(front_left_clearance, left_clearance)
        right_route = min(front_right_clearance, right_clearance)

        if self._auto_reverse_until > now:
            if rear_clearance > AUTO_REVERSE_STOP_DISTANCE:
                return (
                    (-0.040, 0.0, 0.0),
                    f"Auto rear escape; rear {rear_clearance:.2f} m",
                    "reverse-escape",
                )
            self._auto_reverse_until = 0.0

        if (
            self._auto_turn
            and now < self._auto_turn_until
            and front_clearance < AUTO_TURN_RELEASE_DISTANCE
        ):
            direction = "left" if self._auto_turn > 0 else "right"
            route_clearance = left_route if self._auto_turn > 0 else right_route
            if route_clearance > AUTO_TRAPPED_DISTANCE:
                return (
                    (0.0, 0.0, 0.26 * self._auto_turn),
                    f"Auto turning {direction}; route {route_clearance:.2f} m",
                    f"turn-{direction}",
                )
            self._auto_turn = 0

        if front_clearance <= AUTO_TURN_DISTANCE:
            best_side = max(left_route, right_route)
            if best_side >= AUTO_SIDE_ROUTE_DISTANCE:
                self._auto_turn = 1 if left_route >= right_route else -1
                self._auto_turn_until = now + 0.70
                direction = "left" if self._auto_turn > 0 else "right"
                return (
                    (0.0, 0.0, 0.26 * self._auto_turn),
                    f"Front blocked; Auto selected {direction} route ({best_side:.2f} m)",
                    f"turn-{direction}",
                )
            if rear_clearance >= AUTO_REAR_ESCAPE_DISTANCE:
                self._auto_turn = 0
                self._auto_reverse_until = now + 0.90
                return (
                    (-0.040, 0.0, 0.0),
                    f"Front and sides blocked; Auto selected rear ({rear_clearance:.2f} m)",
                    "reverse-escape",
                )
            self._auto_turn = 0
            return (
                (0.0, 0.0, 0.0),
                "Auto stopped: front, turn paths, and rear are blocked",
                "trapped",
            )

        if front_clearance < AUTO_CAUTION_DISTANCE:
            preferred = 1 if left_route >= right_route else -1
            ratio = (front_clearance - AUTO_TURN_DISTANCE) / (
                AUTO_CAUTION_DISTANCE - AUTO_TURN_DISTANCE
            )
            speed = 0.025 + 0.075 * max(0.0, min(1.0, ratio))
            direction = "left" if preferred > 0 else "right"
            route_clearance = left_route if preferred > 0 else right_route
            yaw = 0.12 * preferred if route_clearance > AUTO_TRAPPED_DISTANCE else 0.0
            return (
                (speed, 0.0, yaw),
                (
                    f"Auto curving {direction}; front {front_clearance:.2f} m"
                    if yaw
                    else f"Auto moving straight cautiously; front {front_clearance:.2f} m"
                ),
                "cautious",
            )

        self._auto_turn = 0
        self._auto_reverse_until = 0.0
        description = "open" if front is None else f"{front_clearance:.2f} m"
        return (AUTO_CRUISE_FORWARD, 0.0, 0.0), f"Auto forward at full speed; front {description}", "forward"

    def _rising(self, buttons: dict, name: str) -> bool:
        return bool(buttons.get(name)) and not bool(self._previous_buttons.get(name))

    def _handle_gamepad_buttons(self, gamepad: dict, now: float) -> None:
        buttons = gamepad["buttons"] if gamepad["online"] else {}
        if self._rising(buttons, "l3"):
            self.emergency_stop("Remote L3 emergency stop")
        with self._lock:
            route_replaying = self._route_replaying
        if route_replaying:
            self._previous_buttons = dict(buttons)
            return
        if self._rising(buttons, "select"):
            with self._lock:
                new_mode = "manual" if self._mode == "guard" else "guard"
            self.set_mode(new_mode)
        if self._rising(buttons, "start"):
            with self._lock:
                ready = self._robot_connected and self._robot_armed
            if ready:
                try:
                    self._home_fn()
                except Exception:
                    pass

        pose_changed = False
        with self._lock:
            if now - self._last_pose_send >= 0.10:
                if buttons.get("cross") and self._pose["z"] < -0.10:
                    self._pose["z"] = min(-0.10, self._pose["z"] + 0.002)
                    pose_changed = True
                if buttons.get("triangle") and self._pose["z"] > -0.15:
                    self._pose["z"] = max(-0.15, self._pose["z"] - 0.002)
                    pose_changed = True
                if buttons.get("l1") and self._pose["pitch"] < 0.35:
                    self._pose["pitch"] = min(0.35, self._pose["pitch"] + 0.02)
                    pose_changed = True
                if buttons.get("l2") and self._pose["pitch"] > -0.35:
                    self._pose["pitch"] = max(-0.35, self._pose["pitch"] - 0.02)
                    pose_changed = True
                if buttons.get("r1") and self._pose["roll"] > -0.17:
                    self._pose["roll"] = max(-0.17, self._pose["roll"] - 0.02)
                    pose_changed = True
                if buttons.get("r2") and self._pose["roll"] < 0.17:
                    self._pose["roll"] = min(0.17, self._pose["roll"] + 0.02)
                    pose_changed = True
                pose = dict(self._pose)
                ready = self._robot_connected and self._robot_armed
                if pose_changed:
                    self._last_pose_send = now
            else:
                pose = dict(self._pose)
                ready = False
        if pose_changed and ready:
            try:
                self._pose_fn(
                    pose["x"], pose["y"], pose["z"], pose["x_shift"],
                    pose["roll"], pose["pitch"], 0.10,
                )
            except Exception:
                pass
        self._previous_buttons = dict(buttons)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            started = time.monotonic()
            gamepad = self.gamepad.snapshot()
            lidar = self.lidar.snapshot()
            remote = self._remote_vector(gamepad)
            with self._lock:
                trick_active = bool(self._trick)
            if trick_active:
                if _nonzero(remote) or (gamepad["online"] and gamepad["buttons"].get("l3")):
                    self.emergency_stop("Gamepad cancelled the trick")
                elif self._advance_trick(started):
                    self._stop_event.wait(0.05)
                    continue
            with self._lock:
                trick_settling = started < self._trick_settles_until
            if trick_settling:
                remote = (0.0, 0.0, 0.0)
            else:
                self._handle_gamepad_buttons(gamepad, started)

            with self._lock:
                connected = self._robot_connected
                armed = self._robot_armed
                mode = self._mode
                override_lost = (
                    mode == "auto"
                    and not gamepad["online"]
                    and started >= self._auto_dashboard_expires
                )
                if override_lost:
                    self._mode = mode = "guard"
                    self._auto_turn = 0
                    self._auto_reverse_until = 0.0
                    self._auto_client = None
                    self._auto_dashboard_expires = 0.0
                    if self._route_replaying:
                        self._route_replaying = False
                        self._route_client = None
                        self._route_index = 0
                        self._route_remaining = 0.0
                        self._route_avoiding = False
                        self._route_detour_started = 0.0
                        self._route_clear_since = 0.0
                        self._route_status = (
                            "Auto-Replay cancelled: dashboard and gamepad are unavailable"
                        )
                        self._stop_requested = True
                        self._stop_reason = self._route_status
                web = self._web_vector if started <= self._web_expires else (0.0, 0.0, 0.0)
                previous_command = self._commanded
                previous_source = self._input_source
                stop_requested = self._stop_requested
                stop_reason = self._stop_reason
                self._stop_requested = False
                route_replaying = self._route_replaying
                route_vector = self._route_vector_locked()

            if stop_requested:
                try:
                    self._stop_fn()
                except Exception:
                    pass
                with self._lock:
                    self._was_moving = False
                    self._commanded = (0.0, 0.0, 0.0)
                    self._blocked_reason = stop_reason
                previous_command = (0.0, 0.0, 0.0)

            remote_override = self._auto_override_active(gamepad) if mode == "auto" else _nonzero(remote)
            auto_overridden = mode == "auto" and (remote_override or _nonzero(web))

            if route_replaying and (remote_override or _nonzero(web)):
                with self._lock:
                    self._cancel_route_locked(
                        "Route cancelled by gamepad input" if remote_override
                        else "Route cancelled by Web drive input"
                    )
                route_replaying = False

            if remote_override:
                source = "gamepad"
                desired = remote
                if mode == "auto":
                    with self._lock:
                        self._mode = "guard"
                        mode = "guard"
                        self._auto_turn = 0
                        self._auto_reverse_until = 0.0
            elif _nonzero(web):
                source = "web"
                desired = web
                if mode == "auto":
                    with self._lock:
                        self._mode = "guard"
                        mode = "guard"
                        self._auto_turn = 0
                        self._auto_reverse_until = 0.0
            elif route_replaying:
                source = "route"
                desired = route_vector
            elif mode == "auto":
                source = "auto"
                desired = (0.0, 0.0, 0.0)
            else:
                source = "none"
                desired = (0.0, 0.0, 0.0)

            reason = ""
            if override_lost:
                command = (0.0, 0.0, 0.0)
                reason = "Auto stopped: dashboard and gamepad are unavailable"
                with self._lock:
                    self._auto_state = "override-lost"
            elif not connected or not armed:
                command = (0.0, 0.0, 0.0)
                reason = "Robot is offline or software-locked"
                with self._lock:
                    self._auto_state = "offline" if mode == "auto" else "idle"
            elif route_replaying:
                with self._lock:
                    command, reason, route_detouring = self._route_auto_command(
                        desired, lidar, started
                    )
                if not lidar.get("fresh"):
                    with self._lock:
                        self._cancel_route_locked("Auto-Replay cancelled: LD19 data became stale")
            elif mode == "auto":
                with self._lock:
                    if self._mode == "auto" and self._robot_connected and self._robot_armed:
                        command, reason, self._auto_state = self._auto_vector(lidar, started)
                    else:
                        command = (0.0, 0.0, 0.0)
                        reason = "Auto Avoid interrupted"
            elif mode == "guard":
                command, reason = limit_drive(desired, lidar)
                if auto_overridden:
                    reason = f"Auto exited to Guard: {source} drive input" + (f" · {reason}" if reason else "")
                if not reason and not _nonzero(desired):
                    if not lidar.get("fresh"):
                        reason = "Guard waiting for fresh LD19 packets"
                    elif lidar.get("coverage_bins", 0) < MIN_COVERAGE_BINS or "guard_scan" not in lidar:
                        reason = "Guard waiting for a complete LD19 sweep"
                    else:
                        reason = "Guard ready: hold a drive control"
                with self._lock:
                    if auto_overridden:
                        self._auto_state = "operator-override"
                    elif self._auto_state == "override-lost" and not _nonzero(desired):
                        reason = "Auto stopped: dashboard and gamepad are unavailable"
                    elif self._auto_state == "operator-override":
                        reason = "Auto exited to Guard after operator drive input" + (f" · {reason}" if reason else "")
                    else:
                        self._auto_state = "idle"
            else:
                command = desired
                reason = "Manual mode bypasses LiDAR" if _nonzero(command) else ""
                with self._lock:
                    self._auto_state = "idle"

            with self._lock:
                self._record_route_vector_locked(desired, source, started)

            target = command
            target_moving = _nonzero(target)
            if mode == "guard":
                safe_previous, _ = limit_drive(previous_command, lidar, hard_only=True)
                if safe_previous != previous_command:
                    try:
                        self._stop_fn()
                    except Exception:
                        pass
                    self._was_moving = False
                    previous_command = (0.0, 0.0, 0.0)
                    if not reason:
                        reason = "Guard cleared the previous movement before changing direction"
            send_due = started - self._last_send >= 0.22
            gamepad_lost = previous_source == "gamepad" and not gamepad["online"]
            smooth_release = (
                not target_moving
                and _nonzero(previous_command)
                and connected
                and armed
                and not reason
                and mode in ("manual", "guard")
                and not gamepad_lost
            )
            actual = previous_command
            try:
                if send_due and (target_moving or smooth_release):
                    next_command = _slew_vector(previous_command, target)
                    if mode == "guard" and target_moving:
                        next_command = tuple(
                            min(abs(value), abs(limit)) * (1 if limit > 0 else -1)
                            if value * limit > 0 else 0.0
                            for value, limit in zip(next_command, target)
                        )
                        next_command, _ = limit_drive(next_command, lidar, hard_only=True)
                    sent = False
                    if _nonzero(next_command):
                        with self._lock:
                            if (self._mode == mode and not self._trick and not self._stop_requested
                                    and self._robot_connected and self._robot_armed):
                                sent = self._move_fn(*next_command)
                                if sent:
                                    self._was_moving = True
                    if sent:
                        self._last_send = started
                        actual = next_command
                    elif not _nonzero(next_command):
                        if self._was_moving:
                            self._stop_fn()
                        self._was_moving = False
                        actual = (0.0, 0.0, 0.0)
                    else:
                        actual = (0.0, 0.0, 0.0)
                        reason = "Controller rejected movement"
                        self._was_moving = False
                elif not target_moving and not smooth_release and self._was_moving:
                    self._stop_fn()
                    self._was_moving = False
                    actual = (0.0, 0.0, 0.0)
            except Exception as exc:
                actual = (0.0, 0.0, 0.0)
                reason = f"Motion bridge error: {exc}"
                self._was_moving = False

            if route_replaying:
                desired_size = _vector_size(desired)
                actual_size = _vector_size(actual)
                progress = 1.0 if desired_size < 0.001 else actual_size / desired_size
                with self._lock:
                    self._advance_route_locked(started, progress, route_detouring)

            with self._lock:
                self._input_source = source
                self._desired = desired
                self._commanded = actual
                self._blocked_reason = reason

            elapsed = time.monotonic() - started
            self._stop_event.wait(max(0.01, 0.05 - elapsed))
