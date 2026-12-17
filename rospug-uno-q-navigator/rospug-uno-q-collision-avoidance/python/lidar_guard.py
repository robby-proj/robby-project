"""Directional clearance for the LD19 in robot coordinates."""

import math


# Approximate envelope from the LiDAR origin in meters, including room for
# stepping legs. Validate this envelope on the assembled robot.
FRONT_REACH = 0.32
REAR_REACH = 0.30
SIDE_REACH = 0.20
SLOW_AHEAD = 0.43
TURN_SLOW = 0.53
MIN_COVERAGE_BINS = 162


def nearest_footprint_return(lidar):
    """Report the closest return inside the navigation footprint."""
    nearest = None
    for angle, distance, _intensity in lidar.get("guard_scan", ()):
        radians = math.radians(angle)
        x = distance * math.cos(radians)
        y = distance * math.sin(radians)
        if -REAR_REACH <= x <= FRONT_REACH and abs(y) <= SIDE_REACH:
            if nearest is None or distance < nearest[1]:
                nearest = (angle, distance)
    return nearest


def _travel_clearance(px, py, ux, uy):
    entry, exit = 0.0, math.inf
    for point, direction, lower, upper in (
        (px, ux, -REAR_REACH, FRONT_REACH),
        (py, uy, -SIDE_REACH, SIDE_REACH),
    ):
        if abs(direction) < 1e-6:
            if not lower <= point <= upper:
                return math.inf
            continue
        first, last = sorted(((point - lower) / direction, (point - upper) / direction))
        entry, exit = max(entry, first), min(exit, last)
        if exit < entry:
            return math.inf

    if entry == 0.0 and exit >= 0.0:
        # Permit escape away from the closest face when clearance is already tight.
        depth, toward = min(
            (FRONT_REACH - px, ux), (px + REAR_REACH, -ux),
            (SIDE_REACH - py, uy), (py + SIDE_REACH, -uy),
            key=lambda face: face[0],
        )
        if toward < -1e-6 or (abs(toward) < 1e-6 and depth <= 0.05):
            return math.inf
    return entry


def limit_drive(vector, lidar, *, hard_only=False):
    """Scale translation along its requested heading and check the turn sweep."""
    x, y, yaw = vector
    speed = math.hypot(x, y)
    if not (speed > 0.001 or abs(yaw) > 0.001):
        return (0.0, 0.0, 0.0), ""
    if not lidar.get("fresh"):
        return (0.0, 0.0, 0.0), "Guard blocked: waiting for fresh LD19 packets"

    # A complete sweep can include directions with zero reflective returns.
    coverage = lidar.get("coverage_bins", 0)
    if coverage < MIN_COVERAGE_BINS or "guard_scan" not in lidar:
        return (0.0, 0.0, 0.0), f"Guard blocked: scan coverage {coverage}/180 bins"

    clearance = math.inf
    turn_distance = math.inf
    turn_blocked = False
    rotate = abs(yaw) > 0.001
    nearby = False
    if rotate:
        sign = 1 if yaw > 0 else -1
        transform = [(math.cos(math.radians(deg)), sign * math.sin(math.radians(deg)))
                     for deg in range(0, 31, 3)]
    if speed > 0.001:
        ux, uy = x / speed, y / speed

    for angle, distance, _intensity in lidar["guard_scan"]:
        radians = math.radians(angle)
        px, py = distance * math.cos(radians), distance * math.sin(radians)
        nearby |= distance <= 0.75
        if speed > 0.001:
            clearance = min(clearance, _travel_clearance(px, py, ux, uy))
        if rotate and distance <= TURN_SLOW:
            turn_distance = min(turn_distance, distance)
            for cos_angle, sin_angle in transform:
                local_x = cos_angle * px + sin_angle * py
                local_y = -sin_angle * px + cos_angle * py
                if -REAR_REACH <= local_x <= FRONT_REACH and abs(local_y) <= SIDE_REACH:
                    turn_blocked = True
                    break

    reasons = []
    if speed > 0.001:
        scale = min(1.0, clearance / SLOW_AHEAD)
        if hard_only and scale > 0:
            scale = 1.0
        if scale < 1.0:
            status = "blocked" if scale == 0 else "slowing"
            reasons.append(f"Guard {status}: {clearance:.2f} m of travel clearance")
        x, y = x * scale, y * scale
    if rotate:
        scale = 0.0 if turn_blocked else (0.50 if turn_distance <= TURN_SLOW and not hard_only else 1.0)
        if nearby and math.hypot(x, y) > 0.001:
            scale = 0.0
            reasons.append("Guard: release translation to turn near obstacles")
        if scale < 1.0:
            status = "blocked" if scale == 0 else "slowing"
            if math.isfinite(turn_distance):
                reasons.append(f"Guard {status}: turn clearance {turn_distance:.2f} m")
        yaw *= scale
    return (x, y, yaw), " · ".join(reasons)
