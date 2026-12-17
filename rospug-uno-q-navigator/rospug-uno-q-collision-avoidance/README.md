# ROSPug UNO Q Navigator v0.10.7

[System diagram](SYSTEM-DIAGRAM.md) · [App Lab ZIP](https://github.com/robby-proj/robby-project/blob/main/rospug-uno-q-navigator/rospug-uno-q-collision-avoidance/releases/ROSPug-UNO-Q-Navigator-v0.10.7.zip) · [Hardware validation checklist](VALIDATION.md)

Download the App Lab ZIP above with GitHub’s **Download raw file** button. In Arduino App Lab, import the ZIP with `app.yaml` at its root. The repository archive contains an extra folder and is intended for source browsing.

An Arduino App Lab project that replaces the original Jetson-to-controller UART link and adds the factory USB remote, direct LD19 decoding, LiDAR-guarded driving, autonomous obstacle avoidance, and display-only YOLOX Nano object detection from a USB camera.

This is **v0.10.7**. It adds a visible **Set Home → Teach → Save → Auto-Replay** workflow on top of the validated v0.10.6 controls. During replay, the v0.9.0 Auto Avoid planner can detour around a temporary obstacle, pause the taught segment, and rejoin it after the original direction remains clear. The robot starts software-locked in Manual mode. The USB gamepad and LD19 Bricks run locally, and the optional `ROSPug-Pro` Wi-Fi access point supports an offline showcase dashboard. Arduino's `video_object_detection` Brick runs the stock **General Purpose Object Detection - YOLOX Nano** model for display-only COCO labels and confidence subtitles. Camera frames are rotated 180 degrees and reduced to 640x360 before inference.

The UNO Q 7.0 kernel image used during validation enumerated the factory CH340 adapter but did not include `ch341.ko`, so no `/dev/ttyUSB0` was created. The app retains the proven direct USB transport that configures `1a86:7523` at 230400 baud through Linux usbfs. It automatically prefers `/dev/ttyUSB*` when the kernel driver exists and otherwise uses direct USB; no kernel-module installation is required. The isolated LiDAR Brick joins supplementary group `0` so it can open the UNO Q's `0664 root:root` usbfs node read/write without elevating the main application.

## What this release does

- Opens UNO Q `Serial1` on D0/D1 at **500000 baud**.
- Validates ROSPug frames using the controller's CRC-8 algorithm.
- Shows link state, raw six-float IMU reports, CRC errors, and battery reports when available.
- Sends the verified ROSPug initialization command: `AA 55 0B 02 15 01 96`.
- Reads the position of bus servos 1–12 without commanding movement.
- Uses the original Hiwonder SDK's exact kinematics payloads for Stop, Gait, Pose, and Move.
- Includes Hiwonder's documented Trot, Amble, Walk, and neutral-pose values, plus Fast Trot and a lower-lift Smooth Fast Trot.
- Uses one coordinated, reverse-referenced envelope for forward, reverse, strafe, rotation, mixed commands, and Auto Avoid; sharp direction changes brake before the new gait vector is applied. Emergency and LiDAR hard stops remain immediate.
- Starts software-locked and rejects movement until valid controller frames are arriving.
- Refreshes movement while a direction button is held and automatically sends Stop after **650 ms** without a refresh.
- Reads the `2563:0526` wireless controller through an isolated `gamepad_input` Brick with explicit read-only `/dev/input` access.
- Reads LD19 packets through an isolated `lidar_input` Brick at **230400 baud**, validates LDROBOT CRC-8, and converts its clockwise angles to counterclockwise navigation angles.
- Displays a responsive top-down 360° LiDAR view with scan returns, selectable 1.5/3/6/12 m range, distance rings, front/rear orientation, safety zones, and commanded motion.
- Runs Arduino's Video Object Detection Brick from a UVC USB camera with the stock **YOLOX Nano** COCO model.
- Displays the annotated bounding-box stream, strongest class, confidence, object count, and live COCO label subtitles in the WebUI.
- Keeps vision display-only; camera detections have no path into the motion supervisor and cannot start, stop, or pose the robot.
- Pins `arduino:zephyr:unoq` core **0.90.0**, RouterBridge **0.4.3**, RPClite **0.3.0**, and MsgPack **0.4.2** so RouterBridge and the D0/D1 `Serial1` ROSPug link can operate together.
- Provides Manual, LiDAR Guard, and Auto Avoid modes without requiring ROS on the UNO Q.
- Records up to 90 seconds of operator drive vectors and pauses from a marked Home pose, then Auto-Replays the relative route with temporary Auto Avoid detours.
- Adds debounced Modulino A/B/C actions without moving Qwiic work into the UART/watchdog loop.
- Stops Auto movement if LiDAR data becomes stale, the UART controller goes offline, or the path is trapped. If both the initiating dashboard and gamepad become unavailable, Auto exits to LiDAR Guard and requires explicit reactivation.
- Cancels Auto when the operator deliberately moves a joystick beyond 32% or presses a directional control; ordinary stick-center drift is ignored.
- Includes host-side setup helpers that create a WPA-protected `ROSPug-Pro` access point at `10.42.0.1` while preserving the existing router profile for later use.

## Offline Wi-Fi access point

The Web UI already runs through the App Lab Web UI Brick. This project includes a one-time UNO Q host configuration so a phone, tablet, or laptop can open the dashboard without a router.

Run the setup from a local UNO Q terminal, USB/ADB shell, or wired Ethernet session. Do not start it from Wi-Fi SSH unless you are prepared for that session to disconnect when `wlan0` changes from the current router network to access-point mode.

```bash
cd ~/ArduinoApps/rospug-uno-q-navigator-v0.10.7
bash scripts/setup_rospug_ap.sh
```

Defaults:

| Setting | Value |
|---|---|
| SSID | `ROSPug-Pro` |
| Password | Choose a unique password at the setup prompt |
| UNO Q address | `10.42.0.1` |
| Dashboard | `http://10.42.0.1:7000` |
| Band | 2.4 GHz by default; selectable 5 GHz |

For 5 GHz, use an empty second argument to enter the password privately when prompted. Choose a password of 8–63 characters.

```bash
bash scripts/setup_rospug_ap.sh ROSPug-Pro '' 5
```

To switch the same profile back to the more widely compatible 2.4 GHz band, rerun it with `2.4`. The UNO Q's single `wlan0` radio exposes one selected band at a time; this configuration does not create simultaneous 2.4 GHz and 5 GHz SSIDs. Availability of 5 GHz access-point mode depends on the installed Wi-Fi hardware, driver, and regulatory domain. NetworkManager will report an activation error instead of silently falling back if 5 GHz AP mode is unavailable.

The setup script preserves your Wi-Fi profile. To reconnect, replace the example profile name with the one on your board.

```bash
bash scripts/switch_to_wifi.sh 'Your Wi-Fi profile'
```

To return to the access point later:

```bash
sudo nmcli connection modify ROSPug-AP connection.autoconnect yes
sudo nmcli connection up ROSPug-AP
```

For a standalone demonstration, also enable **Run at startup** for this App in App Lab. Wi-Fi access-point mode normally replaces the UNO Q's router Wi-Fi connection. AWS/TPS connectivity therefore requires wired Ethernet through the USB-C hub or a second compatible network adapter.

## USB connections

The USB gamepad receiver and LD19 USB-to-serial adapter were used on the Jetson only to identify their behavior. For this App Lab release, move both devices to the **UNO Q Linux side**, normally through a powered USB hub:

| USB device | Preferred path | Fallback |
|---|---|---|
| `2563:0526` wireless gamepad | `/dev/input/by-id/usb-2563_USB_WirelessGamepad-joystick` | `/dev/input/js0` |
| LD19 / CH340 `1a86:7523` | `/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0` | Direct USB (`/dev/bus/usb`) when `ch341.ko` is absent |
| UVC USB camera | `/dev/video*` selected by Arduino Camera | Use an externally powered hub on UNO Q |

Do not leave the LD19 serial adapter open on the Jetson and UNO Q simultaneously. A USB device can be attached to only one host.

The Web UI reports the resolved device paths, LD19 packet count, CRC errors, scan age, rotation speed, nearest distance in four sectors, and up to 180 current scan points. The view shows the latest obstacles relative to the robot.

## App Lab input Bricks

The main App Lab Python container intentionally does not open arbitrary host input or serial devices. This project deploys two local sidecars and one official vision Brick automatically:

| Brick service | Host access | Internal output |
|---|---|---|
| `gamepad-reader` | `/dev/input` read-only, character major 13 | Linux joystick events on TCP 8765 |
| `lidar-reader` | Host serial major 188 or direct USB major 189 for CH340 only | CRC-validated sector JSON on TCP 8766 |
| `arduino:video_object_detection` | Owns the UVC camera and runs `/models/ootb/ei/yolo-x-nano.eim` | COCO detection callbacks plus annotated bounding-box video on port 4912 |

The sidecars cannot command the ROSPug. All arming, motion arbitration, watchdogs, and obstacle decisions remain in the main application and MCU sketch.

## Camera and object detection

Connect the USB camera to the UNO Q through an **externally powered USB hub**. The camera, LD19 CH340 adapter, and wireless remote can otherwise exceed the power available during startup. The Video Object Detection Brick owns camera capture and model inference.

Before the first run, open **Video Object Detection → AI Models** in App Lab and verify **General Purpose Object Detection - YOLOX Nano** is selected. The package points the Brick at its stock model path: `/models/ootb/ei/yolo-x-nano.eim`.

The WebUI shows the Brick's annotated stream, bounding boxes, strongest detected class, confidence, objects currently in frame, event count, and a subtitle list of recent COCO detections. The camera is captured in its supported 1280x720 MJPEG mode at 15 FPS, rotated 180 degrees, and reduced to 640x360 before inference. The correction therefore applies to the detector and bounding boxes as well as the browser preview.

YOLOX Nano is trained on the COCO dataset and can detect 80 common object classes such as person, chair, bottle, cup, backpack, bicycle, car, dog, and sports ball. The application does not interpret any class as a robot command. Robot movement remains exclusively under WebUI, USB gamepad, and LiDAR Auto Avoid arbitration.

If v0.3.1's temporary host service was previously installed, disable it once before starting this release so it cannot compete for the LD19 serial stream:

```bash
sudo systemctl disable --now rospug-host-io 2>/dev/null || true
```

## Navigation modes

| Mode | Behavior |
|---|---|
| Manual | Startup default. Direct WebUI/gamepad commands bypass LiDAR obstacle protection. |
| LiDAR Guard | Hold a direction. LD19 returns inside the swept travel path reduce the command as clearance shrinks. A blocked path reduces that command to zero. A clear direction remains available. |
| Auto Avoid | The v0.9.0 planner uses directional sectors to choose forward travel, a turn, or a short reverse escape. Nearby side and rear returns can coexist with forward travel when the front sector is clear. |

LiDAR Guard checks the swept footprint for each manual drive command:

- Estimated footprint from the LiDAR origin: **0.32 m front, 0.30 m rear, and 0.20 m to either side**.
- Translation slows over the last **0.43 m** of free travel before this envelope intersects a return.
- Turning checks the footprint through the first **30°** of the requested rotation and slows near returns.
- Minimum scan coverage is **162 of 180 angle bins** over the recent scan window. Bins with no reflection count toward sweep coverage when the sensor sampled their angles.
- LiDAR stale timeout: **500 ms**
- Controller motion watchdog: **650 ms**

Start Auto Avoid from the connected WebUI after initialization and explicit confirmation. It requires fresh LD19 data with at least 18 recent returns. With the gamepad offline, keep the initiating dashboard connected and use **STOP** to exit Auto Avoid. Auto exits to LiDAR Guard when that dashboard disconnects or misses its two-second heartbeat deadline and no gamepad is online. Starting Auto again requires confirmation.

If **Auto state** reads `trapped`, check the front, turn, and rear sectors. A switch to Guard with `operator-override` indicates drive input took over.

For the first Guard test, check that a box directly in front appears under FRONT on the dashboard. Hold Forward with the robot supported and move the box into the path. Watch the reported clearance and commanded-motion arrow. Reverse should remain available when the rear is clear. The LD19 only sees obstacles intersecting its scan plane. The corner planner uses the latest local sweep and has no mapped destination.

If the physical LiDAR zero-degree direction is not facing the robot's front, set `ROSPUG_LIDAR_FRONT_OFFSET_DEG` for the `lidar-reader` service. Start at `180` if the reported front and rear sectors appear swapped. The default is `0` in `bricks/lidar_input/brick_compose.yaml`.

The gamepad requires one real control event and then 0.45 seconds with all movement controls centered before it reports **Gamepad online**. This prevents an off-center stick from moving the robot when the app starts.

## Tricks

Use **Motion control → Tricks** after initializing the robot and releasing the drive controls. **Give Paw** shifts weight and lifts the front-right paw. **Bow** pitches the body down and **Wiggle** rolls it side to side at 0.30-second intervals, with a 0.26-second pose duration. Each completed routine returns to neutral. **STOP** cancels the remaining steps. On the first test, support the robot with its legs clear and watch without touching the paw. The status below the trick buttons identifies the step that failed if the controller times out or returns invalid inverse-kinematics targets.

## Teach / Replay Route

Teach/Replay records timed commands relative to a physical starting point. Stop the robot at a repeatable start pose, physically mark the feet and front direction, and press **Set Home**. Set Home stores a logical marker for this app run and clears the previous taught route; it does not measure the robot's position. Press **Teach Route**, drive with the factory remote or dashboard, then press **Save Route**. It records quantized forward, strafe, turn, and pause segments for up to 90 seconds and 200 segments. Gait changes, body poses, and tricks are deliberately not recorded.

Return the robot to the physical Home marks with the same heading before pressing **Auto-Replay**. The taught vector is checked by LiDAR Guard; if it is substantially blocked, Auto Avoid temporarily chooses a turn or rear escape. The taught segment clock is paused during that detour and resumes only after its original direction remains clear for 0.75 seconds. Auto-Replay cancels on STOP, deliberate remote/Web drive, stale LiDAR, controller loss, dashboard loss, or a detour that cannot rejoin within 20 seconds. The route and Home marker are held in memory for the current app run and are cleared when the app restarts.

Because the ROSPug has no wheel odometry or localization in this release, foot slip, heading error, and an avoidance detour can shift the rest of the route. Auto-Replay does not navigate back to a map coordinate called Home. Use short supervised showcase routes with wide clearance.

## Factory remote mapping

| Control | Function |
|---|---|
| Left stick Y / D-pad up-down | Forward / backward |
| Left stick X | Strafe left / right |
| Right stick X / D-pad left-right | Rotate left / right |
| Square / Circle | Strafe left / right |
| Cross / Triangle | Raise / lower body |
| L1 / L2 | Pitch up / down |
| R1 / R2 | Roll left / right |
| START | Stop and return to neutral pose |
| SELECT | Toggle Manual / LiDAR Guard; it never starts Auto |
| L3 | Immediate protocol-level Stop and return to Guard |

## Verified motion mapping

All kinematics commands use controller function `0x0B`.

| Operation | Subcommand | Payload |
|---|---:|---|
| Set pose | `0x09` | `x, y, z, x_shift, pitch, roll, duration` as 7 little-endian floats |
| Set gait | `0x0B` | `overlap, swing, clearance, z_clearance` as 4 little-endian floats |
| Move | `0x0D` | `x, y, yaw` as 3 little-endian floats |
| Stop | `0x0F` | `duration` as 1 little-endian float |
| Set ROSPug type | `0x15` | `0x01` |

The UI uses conservative movement values within the limits enforced by Hiwonder's ROS node:

- Web forward/backward: `x = ±0.09`
- Web left/right: `y = ±0.07`
- Web rotate: `yaw = ±0.30`
- Remote full-stick forward/backward: `x = ±0.10`
- Auto open-path forward: `x = 0.10` (controller maximum) when front clearance reaches 0.70 m. The dashboard's **Auto forward command** percentage shows the command sent during the ramp.
- MCU hard limits: `x/y = ±0.10`, `yaw = ±0.40`

Factory example presets:

| Preset | overlap | swing | clearance | step height |
|---|---:|---:|---:|---:|
| Trot | 0.20 | 0.18 | 0.02 | 0.04 |
| Amble | 0.20 | 0.15 | 0.05 | 0.04 |
| Walk | 0.24 | 0.12 | 0.05 | 0.04 |
| Fast Trot | 0.14 | 0.14 | 0.00 | 0.04 |
| Smooth Fast Trot | 0.14 | 0.13 | 0.00 | 0.03 |

Smooth Fast Trot uses a slightly shorter swing and a lower 0.03 m foot lift to reduce the vertical landing impact while retaining the full verified movement range. The supervisor normalizes forward/reverse, strafe, and yaw before applying a common 25% acceleration and 40% ordinary-braking envelope. Combined commands therefore stay synchronized instead of allowing each axis to reach its target at a different time. A sharp direction change brakes the current vector before applying the next one. Emergency, stale-sensor, controller-loss, and LiDAR hard stops bypass the envelope. Test it with the robot supported before floor operation; revert to factory Trot if feet slip, the body bounces, or servos sound strained.

The neutral pose is `x=0`, `y=0`, `z=-0.13 m`, `x_shift=0.01 m`, `roll=0`, `pitch=0`, and `duration=0.5 s`.

## Modulino accessories

v0.10.7 retains the v0.10.6 Modulino implementation. Connect the **Modulino LED Matrix**, **Modulino Movement**, **Modulino Buzzer**, and **Modulino Buttons** in a Qwiic chain using the UNO Q's 3.3 V Qwiic connector. The sketch uses `Wire1` (I2C4), so the original UART wiring on D0/D1 is unchanged. Turn off both power supplies before connecting the accessories.

| Modulino | Factory 7-bit I2C address | Behavior |
|---|---|---|
| LED Matrix (12 × 8) | 0x39 | Happy with open eyes while walking, happy with a brief blink every 3 seconds while stopped, sad while the low-battery alert is active |
| Movement (LSM6DSOX) | 0x6A or 0x6B | Live X, Y, Z acceleration in g; approximately 20 Hz samples, with a 20-second scrolling chart in the WebUI |
| Buzzer | 0x1E | One 200 ms ready beep following successful Initialize & Stand; three 150 ms beeps per 10-second low-battery alert cycle |
| Buttons | 0x3E | MCU-debounced A/B/C short and long presses with press-state LEDs and event counters |

Button mapping:

| Input | Short press | Hold for 1 second |
|---|---|---|
| A | Immediate protocol STOP and return to Guard | STOP plus Software Lock |
| B | Toggle Manual / LiDAR Guard | Three-beep countdown, then start Auto Avoid if all safety prerequisites pass |
| C | Run Hello paw-wave | Load the next gait preset |

The low-battery warning uses the original ROSPug controller's battery telemetry in millivolts. Hiwonder specifies 9.6 V as its recharge point for the original 11.1 V battery. The low warning starts at or below 9.6 V and clears at or above 10.0 V. The app reports battery status as unknown if the link is offline or no valid positive battery report has arrived in 15 seconds. The warning is informational; use the robot's recommended charging and operating procedures.

A separate, lower-priority MCU thread handles the Qwiic devices and finite-duration tones. Missing modules are independently reported as offline, with periodic detection attempts. Movement modules at either hardware address are detected. The main MCU loop continues to service ROSPug UART and its existing motion watchdog. The WebUI displays the reported expression, device status, battery alert, and acceleration history. No additional App Lab Bricks or Linux packages are required for these accessories. The sketch profile includes Arduino_Modulino 0.10.0 and its library dependencies.

After **Initialize & Stand**, the gait selector and tricks unlock. **Hello** raises the front-right paw and waves it twice before returning to the neutral pose. As with the other tricks, support the robot and keep all legs clear.

- [UNO Q Qwiic connector](https://docs.arduino.cc/tutorials/uno-q/user-manual/)
- [Arduino Modulino library](https://github.com/arduino-libraries/Arduino_Modulino/tree/0.10.0)
- [ROSPug battery guidance](https://wiki.hiwonder.com/projects/ROSPug/en/latest/docs/1.Getting_ready.html)

## Wiring

The Jetson Nano must be completely disconnected while the UNO Q supplies the adapter's 3.3 V logic rail.

| Hiwonder adapter | Arduino UNO Q |
|---|---|
| Pin 1 — 3.3 V | 3.3 V |
| Pin 6 — GND | GND |
| Pin 8 — TX | D0 / RX |
| Pin 10 — RX | D1 / TX |
| Pin 2 — 5 V | **Disconnected** |

SDA and SCL are not required for ROSPug control. The previously detected I2C address `0x3C` is the OLED, not the motion controller.

## Safety

1. Support the robot so its feet cannot catch the table.
2. Keep hands, loose wires, and tools clear of all 12 joints.
3. Power the ROSPug and wait for the controller to boot.
4. Start this App Lab project and confirm that **ROSPug online** appears.
5. Check the safety box before pressing **Initialize & Stand**.
6. Press **Neutral pose** before the first walking test.
7. Verify **Gamepad online** and **LD19 live**, and confirm the front distance changes when an object is placed in front of the LiDAR.
8. Start with Trot and briefly press-and-hold Forward in **LiDAR Guard** while the robot is supported.
9. Release the button and verify that it stops immediately.
10. Test Auto Avoid while the robot is still supported before placing it on the floor.

The red **STOP** button sends the ROSPug protocol-level Stop command. **Software Lock** sends Stop and then blocks future movement commands. Neither action turns off servo torque or removes power. Use the robot's physical power switch as the emergency stop.

Recommended shutdown order:

1. Switch off robot power.
2. Stop or power off the UNO Q.
3. Disconnect wiring.

Never reinstall the Jetson while the UNO Q 3.3 V wire is connected to adapter pin 1.

## Install in App Lab

1. In Arduino App Lab, import `ROSPug-UNO-Q-Navigator-v0.10.7.zip` manually.
2. Select the **Video Object Detection** Brick, download **General Purpose Object Detection - YOLOX Nano** in **AI Models** if needed, and mark it **Model in use**.
3. If v0.3.1 was previously tested, disable its old `rospug-host-io` service using the command above.
4. Connect the camera, gamepad receiver, and LD19 USB adapter to the UNO Q through a powered hub.
5. With power off, connect the four Modulinos to the UNO Q Qwiic port (optional). Press **Run**. App Lab builds and flashes the pinned MCU sketch, deploys both input Bricks, and starts the Web UI.
6. If using the gamepad, move a control once, return all sticks/D-pad to neutral, and wait approximately one second for **Gamepad online**.
7. Confirm **ROSPug online**, **LD19 live**, and a live annotated camera view before initialization or movement.

If the UI reports a Bridge timeout, inspect the App Lab build console and verify that Zephyr 0.90.0 and RouterBridge 0.4.3 compiled and the sketch upload completed. Also ensure no second App Lab app is running against the MCU.

## Motion safety design

Movement is a dead-man control: the browser intent expires after 600 ms, the Linux supervisor refreshes accepted motion every 220 ms, and the MCU independently sends Stop after 650 ms without a refresh. Releasing the browser button, centering the gamepad, losing the controller UART, or violating the active mode's safety condition produces a Stop.

The LD19 parser accepts only the official 47-byte `0x54 0x2C` frame structure with a valid CRC-8. It uses the second-nearest valid reflection in each sector to reject a single isolated noise return without ignoring narrow two-sample obstacles.
