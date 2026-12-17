# ROSPug UNO Q Navigator • v0.10.7

The Arduino UNO Q runs the dashboard, reads the USB devices and decides how to move. The Hiwonder controller handles leg kinematics and drives the 12 servos. This version runs locally in Arduino App Lab without ROS.

## System diagram

The LD19, wireless gamepad receiver and USB camera share a powered USB hub. Each device has a separate data path on the Linux side of the UNO Q.

```mermaid
flowchart TD
    L["LD19 LiDAR + CH340"] -->|USB| R["lidar_input"]
    G["Gamepad receiver"] -->|USB| J["gamepad_input"]
    C["USB camera"] -->|USB| V["Video Object Detection"]
    V -->|YOLOX Nano results| W["WebUI on port 7000"]
    R -->|Scan and sectors| P["Python app and motion supervisor"]
    J -->|Sticks and buttons| P
    W <-->|Controls and telemetry| P
    P <-->|Arduino Bridge RPC| M["UNO Q STM32 sketch"]
    M <-->|Qwiic| Q["Modulino accessories"]
    M <-->|Serial1 at 500000 baud| H["Hiwonder controller"]
    H --> S["12 leg servos"]
    classDef device fill:#e7f6f5,stroke:#087979,color:#103b3c
    classDef linux fill:#eaf2ff,stroke:#3666a3,color:#15385b
    classDef motor fill:#fff1dc,stroke:#b5620a,color:#593510
    class L,G,C,Q device
    class R,J,V,W,P linux
    class M,H,S motor
```

**Teal** marks peripherals. **Blue** shows the App Lab components on Linux. **Orange** follows motion commands from the UNO Q microcontroller to the legs.

## How the robot chooses a direction

The app starts **software-locked in Manual mode**. Support the robot, clear the legs and confirm the controller is online before using **Initialize & Stand**.

| Mode | Who chooses the direction? | How the LD19 affects motion |
| --- | --- | --- |
| Manual | The operator uses the remote or dashboard. | The scan is visible. Obstacle protection is off. |
| LiDAR Guard | The operator holds a direction. | The app slows or blocks movement along that path as clearance shrinks. |
| Auto Avoid | The app compares nearby sectors. | It can go forward, turn, reverse briefly or stop if trapped. Stale scans stop automatic travel. |

**Teach / Replay** records timed movement commands and pauses. **Set Home** marks the starting point for the session. Place the robot back on the same physical marks facing the same way before replay. Foot slip and detours can shift the route.

## Connections and feedback

| Component | Connection | Role |
| --- | --- | --- |
| LD19 | CH340 at 230400 baud, then TCP 8766 inside the app | The reader checks packet CRCs and publishes a robot-centered scan. It can use direct USB when the serial device is unavailable. |
| Wireless gamepad | USB receiver, then TCP 8765 inside the app | The reader sends joystick and button events to Python. |
| Arducam OV9782 | USB video | YOLOX Nano supplies boxes, labels and confidence scores for display only. Detections cannot command movement. |
| Modulino Buttons and Movement | UNO Q Qwiic bus | The sketch reports button events and acceleration to the app. |
| Modulino Matrix and Buzzer | UNO Q Qwiic bus | The sketch displays expressions and plays ready and low-battery alerts. |
| Hiwonder controller | Adapter TX pin 8 to UNO Q D0/RX, RX pin 10 to D1/TX, GND pin 6 to GND | The sketch sends motion commands and receives controller telemetry. |

The robot battery powers the controller and servos separately from the USB supply. In this build the Jetson is disconnected, UNO Q 3.3 V supplies adapter pin 1, and adapter pin 2 (5 V) stays disconnected. Power down both systems before changing wiring.

**Stopping the robot** — The MCU sends Stop if active walking commands go unrefreshed for 650 ms. Dashboard STOP and Software Lock leave servo power on. Keep the physical robot power switch accessible. The LD19 only detects obstacles that intersect its scan plane.
