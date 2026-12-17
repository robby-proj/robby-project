"""ROSPug backend with guarded navigation, Teach/Replay, and Modulino controls."""

import json
import threading
import time

import cv2

from arduino.app_peripherals.camera import Camera
from arduino.app_utils.image import PipeableFunction
from arduino.app_utils import App, Bridge
from arduino.app_bricks.video_objectdetection import VideoObjectDetection
from arduino.app_bricks.web_ui import WebUI

from autonomy import DEFAULT_MODE, MotionSupervisor
from remote_io import GamepadReader, LD19Reader
from vision import DetectionState


ui = WebUI()
bridge_lock = threading.Lock()
last_state = {
    "connected": False,
    "armed": False,
    "bridge_error": "Waiting for the sketch...",
}

MOVE_VECTORS = {
    "forward": (0.09, 0.0, 0.0),
    "backward": (-0.09, 0.0, 0.0),
    "left": (0.0, 0.07, 0.0),
    "right": (0.0, -0.07, 0.0),
    "rotate_left": (0.0, 0.0, 0.30),
    "rotate_right": (0.0, 0.0, -0.30),
}

GAIT_NAMES = {
    1: "Trot",
    2: "Amble",
    3: "Walk",
    4: "Fast Trot",
    5: "Smooth Fast Trot",
}


def call_sketch(method, *args, timeout=2.0):
    """Serialize RPC calls so telemetry and motion cannot collide."""
    with bridge_lock:
        return Bridge.call(method, *args, timeout=timeout)


def bridge_move(x, y, yaw):
    return bool(call_sketch("rospug_move", x, y, yaw, timeout=1.0))


def bridge_stop():
    return bool(call_sketch("rospug_stop", timeout=1.0))


def bridge_home():
    return bool(call_sketch("rospug_home", timeout=1.0))


def bridge_pose(x, y, z, x_shift, roll, pitch, duration):
    return bool(
        call_sketch(
            "rospug_set_pose", x, y, z, x_shift, roll, pitch, duration, timeout=1.0
        )
    )


def bridge_paw(step):
    result = call_sketch("rospug_paw_step", step, timeout=1.0)
    if result is True or result == "ok":
        return True
    if result is False:
        raise RuntimeError("Controller rejected the step. Check that the v0.10.7 sketch was uploaded.")
    raise RuntimeError(str(result or "No response from the UNO Q sketch"))


gamepad = GamepadReader()
lidar = LD19Reader()
detection_state = DetectionState()
supervisor = MotionSupervisor(
    gamepad=gamepad,
    lidar=lidar,
    move_fn=bridge_move,
    stop_fn=bridge_stop,
    home_fn=bridge_home,
    pose_fn=bridge_pose,
    paw_fn=bridge_paw,
)
gamepad.start()
lidar.start()
supervisor.start()

_button_counters = None
_button_uptime = None


def _announce_button(ok, message):
    ui.send_message("action_result", {"ok": bool(ok), "message": f"Modulino: {message}"})


def _process_modulino_buttons(state):
    """Consume MCU-debounced button event counters exactly once."""
    global _button_counters, _button_uptime
    modulino = state.get("modulino") or {}
    events = modulino.get("button_events") or {}
    uptime = int(state.get("uptime_ms") or 0)
    if not modulino.get("buttons") or not events:
        return
    counters = {name: int(events.get(name, 0) or 0) for name in (
        "a_short", "a_long", "b_short", "b_long", "c_short", "c_long"
    )}
    if _button_counters is None or (_button_uptime is not None and uptime < _button_uptime):
        _button_counters = counters
        _button_uptime = uptime
        return
    changed = [name for name, value in counters.items() if value != _button_counters.get(name)]
    _button_counters = counters
    _button_uptime = uptime
    for event in changed:
        try:
            if event == "a_short":
                supervisor.emergency_stop("Modulino A STOP")
                _announce_button(bridge_stop(), "STOP")
            elif event == "a_long":
                supervisor.emergency_stop("Modulino A long-press Software Lock")
                result = call_sketch("rospug_set_armed", False, timeout=2.0)
                supervisor.update_robot_state(bool(state.get("connected")), bool(result))
                _announce_button(True, "Software Lock enabled")
            elif event == "b_short":
                current = supervisor.snapshot()["mode"]
                target = "guard" if current in ("manual", "auto") else "manual"
                ok, message = supervisor.set_mode(target)
                _announce_button(ok, message)
            elif event == "b_long":
                ok, message = supervisor.set_mode("auto", True, "modulino-buttons")
                _announce_button(ok, message)
            elif event == "c_short":
                ok, message = supervisor.start_trick("hello", "modulino-buttons", True)
                _announce_button(ok, message)
            elif event == "c_long":
                motion = supervisor.snapshot()
                if state.get("moving") or motion.get("trick") or motion.get("route", {}).get("recording") or motion.get("route", {}).get("replaying"):
                    _announce_button(False, "Stop walking, Teach/Replay, and tricks before changing gait")
                    continue
                current = int(state.get("gait") or 0)
                preset = current % len(GAIT_NAMES) + 1
                ok = bool(call_sketch("rospug_set_gait", preset, timeout=1.0))
                _announce_button(ok, f"{GAIT_NAMES[preset]} gait loaded" if ok else "Gait change blocked")
        except Exception as exc:
            _announce_button(False, f"button action failed: {exc}")

    if supervisor.snapshot()["mode"] == "auto":
        supervisor.keep_auto_alive("modulino-buttons")


def _object_camera_adjustment():
    """Correct the mounted camera and reduce the frame before inference.

    The Arducam OV9782 used on this ROSPug reports 1280x720 when 640x480 is
    requested. Capturing its supported MJPEG mode avoids the fallback, while
    reducing to 640x360 here cuts the model/preview payload to one quarter.
    Rotation happens before object detection so bounding boxes and object
    coordinates remain aligned with the displayed image.
    """

    def apply(frame):
        rotated = cv2.rotate(frame, cv2.ROTATE_180)
        return cv2.resize(rotated, (640, 360), interpolation=cv2.INTER_AREA)

    return PipeableFunction(apply)


# The Video Object Detection Brick runs the stock YOLOX Nano COCO model
# selected in app.yaml/App Lab. Use the camera's supported 720p MJPEG
# capture mode at a modest frame rate, then orient/downscale before inference.
object_camera = Camera(
    "usb:0",
    resolution=(1280, 720),
    fps=15,
    codec="MJPG",
    adjustments=_object_camera_adjustment(),
)
detection_stream = VideoObjectDetection(
    camera=object_camera,
    confidence=0.50,
    debounce_sec=0.0,
)


def _handle_object_detections(detections):
    state = detection_state.observe_detections(detections)
    ui.send_message("detection_event", state)


detection_stream.on_detect_all(_handle_object_detections)


def read_state():
    global last_state
    try:
        raw = call_sketch("rospug_status", timeout=1.0)
        state = json.loads(raw)
        state["bridge_error"] = ""
        supervisor.update_robot_state(state.get("connected", False), state.get("armed", False))
        _process_modulino_buttons(state)
        state.update(supervisor.snapshot())
        state["detection"] = detection_state.snapshot()
        last_state = state
    except Exception as exc:
        supervisor.update_robot_state(False, False)
        last_state = {
            **last_state,
            "connected": False,
            "armed": False,
            "bridge_error": f"Bridge error: {exc}",
            "modulino": {},
            **supervisor.snapshot(),
            "detection": detection_state.snapshot(),
        }
    return last_state


def send_state(client=None):
    state = read_state()
    if client is None:
        ui.send_message("rospug_state", state)
    else:
        ui.send_message("rospug_state", state, client)


def on_get_state(client, data):
    send_state(client)


def on_set_armed(client, data):
    enabled = bool((data or {}).get("enabled", False))
    confirmed = bool((data or {}).get("confirmed", False))
    if enabled and not confirmed:
        ui.send_message(
            "action_result",
            {"ok": False, "message": "Safety confirmation is required before initialization."},
            client,
        )
        return
    try:
        if not enabled:
            supervisor.emergency_stop("Software command lock enabled")
        result = call_sketch("rospug_set_armed", enabled, timeout=2.0)
        supervisor.update_robot_state(bool(last_state.get("connected")), bool(result))
        if enabled and not result:
            response = {"ok": False, "message": "Initialization blocked: no valid ROSPug frames."}
        else:
            response = {
                "ok": True,
                "message": (
                    "Initialization frame sent. The robot may stand now."
                    if result
                    else "Software command lock enabled. Servo power is still live."
                ),
            }
        ui.send_message("action_result", response, client)
    except Exception as exc:
        ui.send_message(
            "action_result",
            {"ok": False, "message": f"Arm command failed: {exc}"},
            client,
        )
    send_state(client)


def on_read_servo(client, data):
    try:
        servo_id = int((data or {}).get("id", 1))
        raw = call_sketch("rospug_read_servo", servo_id, timeout=2.0)
        ui.send_message("servo_result", json.loads(raw), client)
    except Exception as exc:
        ui.send_message(
            "servo_result",
            {"ok": False, "error": f"Servo read failed: {exc}"},
            client,
        )


def on_stop(client, data):
    supervisor.emergency_stop("Web STOP")
    try:
        result = bridge_stop()
        ui.send_message(
            "action_result",
            {
                "ok": result,
                "message": "Stop frame sent; mode returned to LiDAR Guard."
                if result
                else "Stop failed: ROSPug link is offline.",
            },
            client,
        )
    except Exception as exc:
        ui.send_message(
            "action_result",
            {"ok": False, "message": f"Stop command failed: {exc}"},
            client,
        )


def on_set_gait(client, data):
    try:
        if supervisor.snapshot()["trick"]:
            raise ValueError("Use STOP to end the active trick first")
        preset = int((data or {}).get("preset", 1))
        if preset not in GAIT_NAMES:
            raise ValueError("Unknown gait preset")
        result = bool(call_sketch("rospug_set_gait", preset, timeout=1.0))
        ui.send_message(
            "action_result",
            {
                "ok": result,
                "action": "set_gait",
                "preset": preset,
                "message": f"{GAIT_NAMES[preset]} gait loaded."
                if result
                else "Gait blocked: initialize the online robot first.",
            },
            client,
        )
    except Exception as exc:
        ui.send_message(
            "action_result",
            {
                "ok": False,
                "action": "set_gait",
                "preset": (data or {}).get("preset"),
                "message": f"Gait command failed: {exc}",
            },
            client,
        )
    send_state(client)


def on_home(client, data):
    if supervisor.snapshot()["trick"]:
        ui.send_message("action_result", {"ok": False, "message": "Use STOP to end the active trick first"}, client)
        return
    supervisor.clear_web_intent()
    try:
        result = bridge_home()
        ui.send_message(
            "action_result",
            {
                "ok": result,
                "message": "Hiwonder neutral pose sent."
                if result
                else "Home pose blocked: initialize the online robot first.",
            },
            client,
        )
    except Exception as exc:
        ui.send_message(
            "action_result",
            {"ok": False, "message": f"Home command failed: {exc}"},
            client,
        )


def on_motion(client, data):
    direction = str((data or {}).get("direction", ""))
    vector = MOVE_VECTORS.get(direction)
    if vector is None:
        ui.send_message(
            "motion_result",
            {"ok": False, "message": "Unknown movement direction."},
            client,
        )
        return
    if not last_state.get("connected") or not last_state.get("armed"):
        ui.send_message(
            "motion_result",
            {"ok": False, "message": "Movement blocked: robot is offline or software-locked."},
            client,
        )
        return
    supervisor.set_web_intent(vector)


def on_set_mode(client, data):
    mode = str((data or {}).get("mode", DEFAULT_MODE))
    confirmed = (data or {}).get("confirmed") is True
    ok, message = supervisor.set_mode(mode, confirmed, client)
    ui.send_message("action_result", {"ok": ok, "message": message}, client)
    send_state(client)


def on_auto_keepalive(client, data):
    supervisor.keep_auto_alive(client)


def on_release_motion(client, data):
    supervisor.release_web_drive()


def on_trick(client, data):
    args = data or {}
    ok, message = supervisor.start_trick(str(args.get("name", "")), client, args.get("confirmed") is True)
    ui.send_message("action_result", {"ok": ok, "message": message}, client)


def on_route(client, data):
    args = data or {}
    action = str(args.get("action", ""))
    if action == "home":
        ok, message = supervisor.set_route_home()
    elif action == "record":
        ok, message = supervisor.start_route_recording(client)
    elif action == "save":
        ok, message = supervisor.stop_route_recording()
    elif action == "replay":
        ok, message = supervisor.start_route_replay(client, args.get("confirmed") is True)
    elif action == "clear":
        ok, message = supervisor.clear_route()
    else:
        ok, message = False, "Unknown route action"
    ui.send_message("action_result", {"ok": ok, "action": "route", "message": message}, client)
    send_state(client)


ui.on_message("get_state", on_get_state)
ui.on_message("set_armed", on_set_armed)
ui.on_message("read_servo", on_read_servo)
ui.on_message("stop", on_stop)
ui.on_message("set_gait", on_set_gait)
ui.on_message("home", on_home)
ui.on_message("motion", on_motion)
ui.on_message("release_motion", on_release_motion)
ui.on_message("set_mode", on_set_mode)
ui.on_message("auto_keepalive", on_auto_keepalive)
ui.on_message("trick", on_trick)
ui.on_message("route", on_route)
ui.on_disconnect(supervisor.dashboard_disconnected)


def loop():
    send_state()
    time.sleep(0.25)


App.run(user_loop=loop)
