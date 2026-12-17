#pragma once

#include <Arduino.h>
#include <zephyr/kernel.h>

// All Qwiic transactions run on a separate, lower-priority MCU thread.
void startModulinoFeedback();
void updateModulinoRobotState(bool connected, bool armed, bool moving, int32_t batteryMv);
void signalModulinoReady();
void appendModulinoStatus(String &json);
