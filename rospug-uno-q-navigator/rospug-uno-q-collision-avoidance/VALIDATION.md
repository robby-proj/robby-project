# ROSPug Navigator v0.10.7 Validation Checklist

Use a stand that keeps all four feet clear for the first pass. Record the app version, UNO Q image,
power source, connected USB/Qwiic devices, and pass/fail evidence. Do not floor-test until every
STOP and watchdog test passes.

## 1. Package and startup

- [ ] Import `ROSPug-UNO-Q-Navigator-v0.10.7.zip`; the sketch compiles and flashes without warnings that stop the build.
- [ ] The app, gamepad reader, LiDAR reader, and YOLOX runner start. A temporarily absent optional device does not crash the app.
- [ ] With the robot off, the WebUI loads and remains responsive; motion is locked.
- [ ] Power the robot, observe valid UART frames, check the safety confirmation, then Initialize & Stand once.
- [ ] Default mode after startup is **Manual**, not Guard or Auto.
- [ ] The MCU ready beep sounds once; Matrix, Movement, Buzzer, and Buttons independently show Online when fitted.

## 2. Existing motion regression

- [ ] Web forward, reverse, left/right strafe, and both rotations work only while held.
- [ ] Releasing a Web drive control stops; losing Web intent for 600 ms stops; losing MCU refresh for 650 ms stops.
- [ ] Gamepad sticks, D-pad, Square/Circle, body height, pitch, roll, START, SELECT, and L3 retain their v0.10.5 behavior.
- [ ] Direction reversals brake before accelerating in the new direction; no added gait jerk is observed.
- [ ] Trot, Amble, Walk, Fast Trot, and Smooth Fast Trot load and report the selected preset.
- [ ] Give Paw, Hello, Bow, and Wiggle complete and return to neutral. STOP interrupts each trick.
- [ ] Software Lock stops motion and blocks later movement while leaving servo power live.

## 3. LiDAR and autonomy regression

- [ ] LD19 is fresh, coverage reaches at least 162/180 bins, and FRONT on the map matches a real object placed in front.
- [ ] In Guard, an obstacle slows/blocks only travel toward it; a clear reverse/side direction remains usable.
- [ ] Auto Avoid can start with or without the gamepad when its dashboard/keepalive prerequisite is present.
- [ ] Auto accelerates in open space, slows near an obstacle, chooses a viable turn/reverse escape, and never ignores stale LiDAR.
- [ ] Intentional gamepad/Web drive exits Auto to Guard; ordinary centered-stick drift does not.
- [ ] Dashboard loss with no gamepad exits Auto to Guard; L3 and Web STOP remain immediate.

## 4. Camera and dashboard regression

- [ ] Camera view is upright, annotated, and substantially live at 640x360 inference output.
- [ ] YOLOX Nano reports COCO label, confidence, count, and subtitles; detections never command motion.
- [ ] LiDAR canvas, IMU values, battery, CRC counters, servo read, gait/trick controls, and acceleration chart continue updating.
- [ ] Disconnecting/reconnecting camera, LD19, gamepad, or one Modulino does not disable unrelated controls.

## 5. Modulino Buttons regression

- [ ] A short press sends STOP and returns to Guard; A hold sends STOP then Software Lock. A hold does not also fire A-short on release.
- [ ] B short toggles Manual/Guard while stationary. Manual selection is clearly shown as bypassing LiDAR.
- [ ] B hold gives three countdown beeps and starts Auto only when robot, LD19, and scan prerequisites pass.
- [ ] C short runs Hello only while stationary; C hold advances exactly one gait preset.
- [ ] Button LEDs track physical press state; WebUI A/B/C indicators follow without repeated phantom events.
- [ ] Removing Buttons reports Offline while UART motion, watchdog, LiDAR, Matrix, Movement, and Buzzer remain functional.

## 6. Home / Teach / Auto-Replay Route v0.10.7

- [ ] The WebUI gives three visible instructions: Set and mark Home; Teach and Save; return Home and Auto-Replay.
- [ ] Set Home is blocked while offline, locked, moving, running Auto, teaching/replaying, or executing a trick.
- [ ] Set Home reports **Home set**, clears an older route, and identifies the start as a physical reference only.
- [ ] Teach remains disabled until Home is set and is blocked while offline, locked, moving, running Auto, replaying, or executing a trick.
- [ ] A short route records remote drive, Web drive, direction changes, and pauses; Save reports nonzero steps and duration.
- [ ] Route recording is capped at 90 seconds/200 segments and does not record gait, pose, or trick changes.
- [ ] Auto-Replay is blocked without Home, a saved route, fresh LiDAR, complete sweep, physical Home-pose confirmation, or an initialized robot.
- [ ] After manually returning the robot to the marked Home pose and heading, Auto-Replay displays Auto mode and approximately reproduces a short clear route.
- [ ] A temporary obstacle switches the badge to **Auto detour**, pauses the active taught step, selects a safe turn/rear escape, and resumes after the taught direction remains clear for about 0.75 seconds.
- [ ] An unresolved 20-second detour, stale LiDAR, controller loss, dashboard loss, STOP, or deliberate operator drive cancels Auto-Replay and leaves the robot stopped in Guard.
- [ ] Disconnect the initiating dashboard with the gamepad offline during Auto-Replay; replay cancels rather than continuing without an operator override.
- [ ] Clear Route removes the in-memory route; app restart also starts with no route.

## 7. Power and endurance

- [ ] Use the new regulated supply/powered hub; cold-start with camera, LD19, gamepad receiver, and four Modulinos attached.
- [ ] Run 20 minutes with camera inference, LiDAR, gamepad, acceleration graph, and Matrix active: no UNO Q reboot or USB reset.
- [ ] Run 10 minutes of mixed Guard/Auto/route operation: no UART starvation, watchdog surprise, or rising CRC error trend.
- [ ] Verify the low-battery threshold shows Sad and produces three beeps every 10 seconds, then clears only at the recovery threshold.

## Host-side checks

From the extracted app folder:

```bash
python3 -m unittest -v tests/test_regression.py
python3 -m py_compile python/*.py
node --check assets/app.js
node --check assets/modulino.js
```

The host checks do not replace an App Lab sketch compile or supported-robot hardware test.
