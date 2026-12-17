#include "modulino_feedback.h"
#include <Arduino_Modulino.h>
#include <Modulino_LED_Matrix.h>
#include <math.h>

namespace {
constexpr uint8_t MATRIX_ADDRESS = 0x39;
constexpr uint8_t MOVEMENT_ADDRESS = 0x6A;
constexpr uint8_t MOVEMENT_ALT_ADDRESS = 0x6B;
constexpr uint8_t BUZZER_ADDRESS = 0x1E;
constexpr uint8_t BUTTONS_ADDRESS = 0x3E;
constexpr int32_t LOW_BATTERY_MV = 9600;
constexpr int32_t BATTERY_RECOVERY_MV = 10000;
constexpr uint32_t ALARM_INTERVAL_MS = 10000;
constexpr uint32_t BEEP_DURATION_MS = 150;
constexpr uint32_t BEEP_SPACING_MS = 300;
constexpr uint32_t BLINK_INTERVAL_MS = 3000;
constexpr uint32_t BLINK_DURATION_MS = 180;
constexpr uint32_t SAMPLE_INTERVAL_MS = 50;
constexpr uint32_t BUTTON_INTERVAL_MS = 20;
constexpr uint32_t BUTTON_LONG_MS = 1000;
constexpr uint32_t BUTTON_DEBOUNCE_MS = 35;
constexpr uint32_t AUTO_COUNTDOWN_MS = 900;
constexpr uint32_t PROBE_INTERVAL_MS = 3000;
constexpr uint8_t SAMPLE_COUNT = 8;

enum class Face : uint8_t { Happy, Blink, Sad };

const char HAPPY_FACE[8][13] = {
  "............",
  "..##....##..",
  "..##....##..",
  "..##....##..",
  "............",
  ".#........#.",
  "..#......#..",
  "...######..."
};
const char BLINK_FACE[8][13] = {
  "............",
  "............",
  ".####..####.",
  "............",
  "............",
  ".#........#.",
  "..#......#..",
  "...######..."
};
const char SAD_FACE[8][13] = {
  "............",
  "..##....##..",
  "..##....##..",
  "..##....##..",
  "............",
  "...######...",
  "..#......#..",
  ".#........#."
};

ModulinoLEDMatrix matrix(Wire1, MATRIX_ADDRESS, DisplayMode::MonochromaticHorizontal);
ModulinoMovement movementPrimary(MOVEMENT_ADDRESS);
ModulinoMovement movementAlternate(MOVEMENT_ALT_ADDRESS);
ModulinoMovement *activeMovement = nullptr;
ModulinoBuzzer buzzer(BUZZER_ADDRESS);
ModulinoButtons buttons(BUTTONS_ADDRESS);

struct RobotState {
  bool connected = false;
  bool armed = false;
  bool moving = false;
  int32_t batteryMv = -1;
  bool readyRequested = false;
};

struct Sample {
  uint32_t timeMs;
  float x, y, z;
};

struct FeedbackState {
  bool matrixOnline = false;
  bool movementOnline = false;
  bool buzzerOnline = false;
  bool buttonsOnline = false;
  bool buttonPressed[3] = {false, false, false};
  uint32_t buttonEvents[6] = {};
  bool batteryKnown = false;
  bool batteryLow = false;
  bool alarmActive = false;
  Face face = Face::Happy;
  uint32_t updatedMs = 0;
  Sample samples[SAMPLE_COUNT] = {};
  uint8_t count = 0;
  uint8_t next = 0;
  uint8_t movementAddress = 0;
  uint32_t heartbeat = 0;
};

struct k_mutex stateMutex;
struct k_thread feedbackThread;
k_thread_stack_t *feedbackStack = nullptr;
RobotState robotState;
FeedbackState sharedFeedback;

bool due(uint32_t now, uint32_t deadline) {
  return (int32_t)(now - deadline) >= 0;
}

bool present(uint8_t address) {
  Wire1.beginTransmission(address);
  return Wire1.endTransmission() == 0;
}

void renderFace(Face face) {
  const char (*rows)[13] = face == Face::Sad ? SAD_FACE :
                          face == Face::Blink ? BLINK_FACE : HAPPY_FACE;
  uint8_t frame[12] = {};
  for (uint8_t row = 0; row < 8; ++row) {
    for (uint8_t column = 0; column < 12; ++column) {
      if (rows[row][column] == '#') {
        const uint8_t index = row * 12 + column;
        frame[index / 8] |= (uint8_t)(0x80 >> (index % 8));
      }
    }
  }
  matrix.setFrame(frame);
}

const char *faceName(Face face) {
  switch (face) {
    case Face::Sad: return "sad";
    case Face::Blink: return "blink";
    default: return "happy";
  }
}

void feedbackWorker(void *, void *, void *) {
  Modulino.begin(Wire1);
  FeedbackState state;
  uint32_t now = millis();
  uint32_t nextProbe = now;
  uint32_t nextSample = now;
  uint32_t lastSample = now;
  uint32_t lastBlink = now - BLINK_DURATION_MS;
  uint32_t nextBeep = now;
  uint32_t nextAlarm = now;
  uint32_t nextButton = now;
  uint32_t buttonPressedAt[3] = {};
  bool buttonLongSent[3] = {false, false, false};
  bool autoCountdownPending = false;
  uint32_t autoCountdownAt = 0;
  uint32_t nextCountdownBeep = 0;
  uint8_t countdownBeeps = 0;
  uint32_t toneEnds = now;
  uint32_t readyAt = now;
  uint8_t remainingBeeps = 0;
  bool wasMoving = false;
  bool readyPending = false;
  bool faceDrawn = false;

  for (;;) {
    now = millis();
    k_mutex_lock(&stateMutex, K_FOREVER);
    RobotState robot = robotState;
    robotState.readyRequested = false;
    k_mutex_unlock(&stateMutex);

    if (robot.readyRequested) {
      readyPending = true;
      readyAt = now + 500;
    }
    if (!robot.armed || !robot.connected) readyPending = false;

    // Probe each module independently. An absent accessory never gates motion.
    if (due(now, nextProbe)) {
      const bool matrixPresent = present(MATRIX_ADDRESS);
      if (matrixPresent && !state.matrixOnline) {
        state.matrixOnline = matrix.begin();
        if (state.matrixOnline) {
          matrix.setMode(DisplayMode::MonochromaticHorizontal);
          faceDrawn = false;
        } else {
          // The library may end the shared bus after failed initialization.
          Modulino.begin(Wire1);
        }
      } else if (!matrixPresent) {
        state.matrixOnline = false;
      }

      const uint8_t detectedMovementAddress = present(MOVEMENT_ADDRESS)
        ? MOVEMENT_ADDRESS
        : (present(MOVEMENT_ALT_ADDRESS) ? MOVEMENT_ALT_ADDRESS : 0);
      if (detectedMovementAddress == 0) {
        state.movementOnline = false;
        state.movementAddress = 0;
        activeMovement = nullptr;
      } else if (!state.movementOnline || state.movementAddress != detectedMovementAddress) {
        activeMovement = detectedMovementAddress == MOVEMENT_ADDRESS
          ? &movementPrimary : &movementAlternate;
        state.movementOnline = activeMovement->begin();
        state.movementAddress = state.movementOnline ? detectedMovementAddress : 0;
        lastSample = millis();
        if (!state.movementOnline) Modulino.begin(Wire1);
      }
      if (!state.movementOnline) state.count = 0;

      const bool buzzerPresent = present(BUZZER_ADDRESS);
      if (buzzerPresent && !state.buzzerOnline) {
        state.buzzerOnline = buzzer.begin();
      } else if (!buzzerPresent) {
        state.buzzerOnline = false;
      }

      const bool buttonsPresent = present(BUTTONS_ADDRESS);
      if (buttonsPresent && !state.buttonsOnline) {
        state.buttonsOnline = buttons.begin();
        if (state.buttonsOnline) {
          buttons.setLeds(false, false, false);
        } else {
          Modulino.begin(Wire1);
        }
      } else if (!buttonsPresent) {
        state.buttonsOnline = false;
        for (uint8_t i = 0; i < 3; ++i) state.buttonPressed[i] = false;
      }
      nextProbe = millis() + PROBE_INTERVAL_MS;
    }

    now = millis();
    state.batteryKnown = robot.connected && robot.batteryMv > 0;
    const bool wasLow = state.batteryLow;
    state.batteryLow = state.batteryKnown &&
      (state.batteryLow ? robot.batteryMv < BATTERY_RECOVERY_MV :
                          robot.batteryMv <= LOW_BATTERY_MV);

    if (state.batteryLow && !wasLow) nextAlarm = now;
    if (!state.batteryLow || !state.buzzerOnline) {
      remainingBeeps = 0;
      if (!state.batteryLow && wasLow && state.buzzerOnline) {
        buzzer.noTone();
        toneEnds = now;
      }
    }

    // Walking displays open happy eyes; idle blinks once every three seconds.
    Face target = Face::Happy;
    if (state.batteryLow) {
      target = Face::Sad;
      lastBlink = now;
    } else if (robot.moving || wasMoving || wasLow) {
      lastBlink = now - BLINK_DURATION_MS;
    } else {
      if ((uint32_t)(now - lastBlink) >= BLINK_INTERVAL_MS) lastBlink = now;
      if ((uint32_t)(now - lastBlink) < BLINK_DURATION_MS) target = Face::Blink;
    }
    if (state.matrixOnline && (!faceDrawn || target != state.face)) {
      renderFace(target);
      faceDrawn = true;
    }
    state.face = target;
    wasMoving = robot.moving;

    // The buzzer plays each finite tone itself. No delay-based beep sequence.
    if (state.buzzerOnline && due(now, toneEnds)) {
      if (countdownBeeps > 0 && due(now, nextCountdownBeep)) {
        buzzer.tone(1320, 120);
        --countdownBeeps;
        nextCountdownBeep = now + 300;
        toneEnds = now + 120;
      } else if (remainingBeeps > 0 && due(now, nextBeep)) {
        buzzer.tone(880, BEEP_DURATION_MS);
        --remainingBeeps;
        nextBeep = now + BEEP_SPACING_MS;
        toneEnds = now + BEEP_DURATION_MS;
      } else if (remainingBeeps == 0 && readyPending && due(now, readyAt)) {
        buzzer.tone(1600, 200);
        toneEnds = now + 200;
        readyPending = false;
      } else if (remainingBeeps == 0 && state.batteryLow && due(now, nextAlarm)) {
        buzzer.tone(880, BEEP_DURATION_MS);
        remainingBeeps = 2;
        nextBeep = now + BEEP_SPACING_MS;
        toneEnds = now + BEEP_DURATION_MS;
        nextAlarm = now + ALARM_INTERVAL_MS;
      }
    }
    state.alarmActive = state.batteryLow && state.buzzerOnline;

    if (state.buttonsOnline && due(now, nextButton)) {
      nextButton = now + BUTTON_INTERVAL_MS;
      buttons.update();
      bool pressed[3] = {
        buttons.isPressed('A') == HIGH,
        buttons.isPressed('B') == HIGH,
        buttons.isPressed('C') == HIGH,
      };
      buttons.setLeds(pressed[0], pressed[1], pressed[2]);
      for (uint8_t i = 0; i < 3; ++i) {
        if (pressed[i] && !state.buttonPressed[i]) {
          buttonPressedAt[i] = now;
          buttonLongSent[i] = false;
        } else if (pressed[i] && !buttonLongSent[i] &&
                   (uint32_t)(now - buttonPressedAt[i]) >= BUTTON_LONG_MS) {
          buttonLongSent[i] = true;
          if (i == 1) {
            // B-long starts Auto only after a clear three-beep countdown.
            autoCountdownPending = true;
            autoCountdownAt = now + AUTO_COUNTDOWN_MS;
            countdownBeeps = state.buzzerOnline ? 3 : 0;
            nextCountdownBeep = now;
          } else {
            ++state.buttonEvents[i * 2 + 1];
          }
        } else if (!pressed[i] && state.buttonPressed[i]) {
          const uint32_t held = now - buttonPressedAt[i];
          if (!buttonLongSent[i] && held >= BUTTON_DEBOUNCE_MS) {
            ++state.buttonEvents[i * 2];
          }
        }
        state.buttonPressed[i] = pressed[i];
      }
    }
    if (autoCountdownPending && due(now, autoCountdownAt)) {
      ++state.buttonEvents[3];  // B long
      autoCountdownPending = false;
    }

    if (state.movementOnline && activeMovement != nullptr && due(now, nextSample)) {
      nextSample = now + SAMPLE_INTERVAL_MS;
      if (activeMovement->update() == 1) {
        const float x = activeMovement->getX();
        const float y = activeMovement->getY();
        const float z = activeMovement->getZ();
        if (isfinite(x) && isfinite(y) && isfinite(z)) {
          lastSample = millis();
          state.samples[state.next] = {lastSample, x, y, z};
          state.next = (state.next + 1) % SAMPLE_COUNT;
          if (state.count < SAMPLE_COUNT) ++state.count;
        }
      }
      // A quiet sensor or temporarily non-simultaneous accel/gyro sample is
      // not an I2C disconnect. Presence is rechecked by the periodic probe.
    }

    state.updatedMs = millis();
    ++state.heartbeat;
    k_mutex_lock(&stateMutex, K_FOREVER);
    sharedFeedback = state;
    k_mutex_unlock(&stateMutex);
    k_msleep(10);
  }
}
}  // namespace

void startModulinoFeedback() {
  k_mutex_init(&stateMutex);
  feedbackStack = k_thread_stack_alloc(4096, 0);
  if (feedbackStack == nullptr) return;
  // Keep accessory I2C work below robot UART and RouterBridge priorities.
  // The task sleeps after every short pass and publishes a heartbeat so the
  // dashboard can distinguish a live worker from stale telemetry.
  k_thread_create(&feedbackThread, feedbackStack, 4096, feedbackWorker,
                  nullptr, nullptr, nullptr, K_PRIO_PREEMPT(6), 0, K_NO_WAIT);
}

void updateModulinoRobotState(bool connected, bool armed, bool moving, int32_t batteryMv) {
  k_mutex_lock(&stateMutex, K_FOREVER);
  robotState.connected = connected;
  robotState.armed = armed;
  robotState.moving = moving;
  robotState.batteryMv = batteryMv;
  k_mutex_unlock(&stateMutex);
}

void signalModulinoReady() {
  k_mutex_lock(&stateMutex, K_FOREVER);
  robotState.readyRequested = true;
  k_mutex_unlock(&stateMutex);
}

void appendModulinoStatus(String &json) {
  k_mutex_lock(&stateMutex, K_FOREVER);
  const FeedbackState state = sharedFeedback;
  k_mutex_unlock(&stateMutex);
  const bool fresh = state.updatedMs != 0 && (uint32_t)(millis() - state.updatedMs) < 2000;

  json += F(",\"modulino\":{\"matrix\":");
  json += fresh && state.matrixOnline ? F("true") : F("false");
  json += F(",\"movement\":");
  json += fresh && state.movementOnline ? F("true") : F("false");
  json += F(",\"movement_address\":");
  json += (int)(fresh ? state.movementAddress : 0);
  json += F(",\"buzzer\":");
  json += fresh && state.buzzerOnline ? F("true") : F("false");
  json += F(",\"buttons\":");
  json += fresh && state.buttonsOnline ? F("true") : F("false");
  json += F(",\"button_pressed\":[");
  for (uint8_t i = 0; i < 3; ++i) {
    if (i) json += ',';
    json += fresh && state.buttonsOnline && state.buttonPressed[i] ? F("true") : F("false");
  }
  json += F("],\"button_events\":{\"a_short\":");
  json += state.buttonEvents[0];
  json += F(",\"a_long\":");
  json += state.buttonEvents[1];
  json += F(",\"b_short\":");
  json += state.buttonEvents[2];
  json += F(",\"b_long\":");
  json += state.buttonEvents[3];
  json += F(",\"c_short\":");
  json += state.buttonEvents[4];
  json += F(",\"c_long\":");
  json += state.buttonEvents[5];
  json += '}';
  json += F(",\"face\":\"");
  json += fresh && state.matrixOnline ? faceName(state.face) : "offline";
  json += F("\",\"battery_known\":");
  json += fresh && state.batteryKnown ? F("true") : F("false");
  json += F(",\"battery_low\":");
  json += fresh && state.batteryLow ? F("true") : F("false");
  json += F(",\"alarm\":");
  json += fresh && state.alarmActive ? F("true") : F("false");
  json += F(",\"heartbeat\":");
  json += fresh ? state.heartbeat : 0;
  json += F(",\"samples\":[");
  if (fresh && state.movementOnline) {
    for (uint8_t i = 0; i < state.count; ++i) {
      const Sample &sample = state.samples[(state.next + SAMPLE_COUNT - state.count + i) % SAMPLE_COUNT];
      if (i) json += ',';
      json += '[';
      json += sample.timeMs;
      json += ',';
      json += String(sample.x, 3);
      json += ',';
      json += String(sample.y, 3);
      json += ',';
      json += String(sample.z, 3);
      json += ']';
    }
  }
  json += F("]}");
}
