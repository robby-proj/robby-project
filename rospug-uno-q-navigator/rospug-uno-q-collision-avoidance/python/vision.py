"""Thread-safe, display-only COCO object-detection state for ROSPug."""

from __future__ import annotations

import threading
import time
from typing import Any


def _number_from(meta: dict, *keys: str) -> float:
    for key in keys:
        value = meta.get(key)
        try:
            if value is not None:
                return float(value)
        except (TypeError, ValueError):
            pass
    return 0.0


def _box_from(meta: dict) -> list[float]:
    value = meta.get("bounding_box_xyxy") or meta.get("bounding_box") or []
    if not isinstance(value, (list, tuple)):
        return []
    result = []
    for item in list(value)[:4]:
        try:
            result.append(float(item))
        except (TypeError, ValueError):
            return []
    return result if len(result) == 4 else []


class DetectionState:
    """Store compact YOLOX/COCO results for WebUI subtitles only.

    This class deliberately exposes no motion methods. Object detections can
    be displayed in the dashboard but cannot command the ROSPug.
    """

    EVENT_TIMEOUT = 1.50

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._detections: list[dict] = []
        self._last_seen = 0.0
        self._events = 0
        self._error = "Waiting for General Purpose Object Detection / YOLOX Nano"

    def observe_detections(self, detections: Any) -> dict:
        if not isinstance(detections, dict):
            self.set_error("Unexpected Video Object Detection callback payload")
            return self.snapshot()

        compact: list[dict] = []
        for raw_label, raw_items in detections.items():
            label = str(raw_label or "object").strip() or "object"
            items = raw_items if isinstance(raw_items, list) else [raw_items]
            for item in items:
                metadata = item if isinstance(item, dict) else {"confidence": item}
                compact.append(
                    {
                        "label": label,
                        "confidence": _number_from(
                            metadata, "confidence", "score", "probability"
                        ),
                        "box": _box_from(metadata),
                    }
                )

        compact.sort(key=lambda item: item["confidence"], reverse=True)
        now = time.monotonic()
        with self._lock:
            self._detections = compact[:16]
            self._last_seen = now
            self._events += 1
            self._error = ""
        return self.snapshot()

    def set_error(self, message: str) -> None:
        with self._lock:
            self._error = str(message)

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            age = now - self._last_seen if self._last_seen else 999.0
            fresh = age <= self.EVENT_TIMEOUT
            detections = [dict(item) for item in self._detections] if fresh else []
            top = detections[0] if detections else {}
            return {
                "online": bool(self._last_seen and age <= 3.0),
                "fresh": fresh,
                "label": top.get("label", ""),
                "confidence": top.get("confidence", 0.0),
                "count": len(detections),
                "detections": detections,
                "last_event_age_ms": int(age * 1000) if self._last_seen else -1,
                "events": self._events,
                "error": self._error,
            }
