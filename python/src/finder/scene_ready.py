"""Fresh hall environments, scene read-back, and simulation checks.

Never logs scene IDs. The editor link is for the terminal only.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

from finder.hall_build import (
    READBACK_TOL_M,
    _primitive_xy_size,
    compare_readback,
    hall_primitives,
)
from finder.scene_admin import stop_simulation

WEB_BASE_URL = "https://cyberwave.com"
POSE_WAIT_S = 90.0
START_TOL_M = 0.05
HEADING_TOL_DEG = 8.0


def demo_environment_name(when: datetime | None = None) -> str:
    stamp = (when or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    return f"DEMO nested {stamp}"


def series_environment_name(run_id: str, when: datetime | None = None) -> str:
    stamp = (when or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    return f"SERIES {run_id} {stamp}"


def editor_link(cw: Any, environment_id: str) -> str:
    env = cw.environments.get(environment_id)
    slug = str(getattr(env, "slug", "") or "")
    if slug:
        return f"{WEB_BASE_URL}/{slug}"
    return f"{WEB_BASE_URL}/environments/{environment_id}"


def simulation_running(cw: Any, environment_id: str) -> bool:
    env = cw.environments.get(environment_id)
    if bool(getattr(env, "has_running_simulation", False)):
        return True
    return cw.environments.simulations.get_active(environment_id) is not None


def require_simulation_running(cw: Any, environment_id: str) -> None:
    if not simulation_running(cw, environment_id):
        raise RuntimeError("Cyberwave does not report a running simulation in this environment")


def stop_and_confirm(cw: Any, environment_id: str) -> None:
    if not environment_id:
        raise RuntimeError("no environment to stop")
    if not stop_simulation(cw, environment_id):
        raise RuntimeError("simulation did not stop")
    if simulation_running(cw, environment_id):
        raise RuntimeError("simulation is still running after stop")


def _yaw_deg(rotation_w: float, rotation_z: float) -> float:
    return math.degrees(2.0 * math.atan2(rotation_z, rotation_w))


def _heading_error_deg(actual: float, expected: float) -> float:
    return abs((actual - expected + 180.0) % 360.0 - 180.0)


def robot_start_errors(
    twin: Any,
    hall: dict[str, Any],
    *,
    tolerance_m: float = START_TOL_M,
) -> list[str]:
    start = hall.get("start") or [0.0, 0.0, 0.0]
    errors: list[str] = []
    x = float(getattr(twin, "position_x", 0.0) or 0.0)
    y = float(getattr(twin, "position_y", 0.0) or 0.0)
    if math.hypot(x - float(start[0]), y - float(start[1])) > tolerance_m:
        errors.append("robot start differs from the hall start")
    heading = _yaw_deg(
        float(getattr(twin, "rotation_w", 1.0) or 1.0),
        float(getattr(twin, "rotation_z", 0.0) or 0.0),
    )
    if _heading_error_deg(heading, float(start[2])) > HEADING_TOL_DEG:
        errors.append("robot heading differs from the hall start")
    return errors


def scene_errors(
    hall: dict[str, Any],
    objects: list[dict[str, Any]],
    primitives: list[dict[str, Any]],
    twin: Any | None = None,
    *,
    tolerance_m: float = READBACK_TOL_M,
) -> list[str]:
    comparison = compare_readback(hall, objects, primitives, tolerance_m=tolerance_m)
    errors = list(comparison["errors"])
    expected = hall_primitives(hall, objects)
    by_name = {str(item.get("name")): item for item in primitives}
    for item in expected:
        name = str(item.get("name") or "")
        got = by_name.get(name)
        if got is None:
            if f"missing {name}" not in errors:
                errors.append(f"missing {name}")
            continue
        ex, ey, _esx, _esy = _primitive_xy_size(item)
        gx, gy, _gsx, _gsy = _primitive_xy_size(got)
        if math.hypot(ex - gx, ey - gy) > tolerance_m:
            errors.append(f"{name} differs by more than {tolerance_m} m")
    if twin is not None:
        errors.extend(robot_start_errors(twin, hall))
    # Keep the first occurrence of each message.
    unique: list[str] = []
    for error in errors:
        if error not in unique:
            unique.append(error)
    return unique


def read_scene_from_server(
    cw: Any,
    environment_id: str,
    robot_twin_id: str,
    hall: dict[str, Any],
    objects: list[dict[str, Any]],
) -> dict[str, Any]:
    env = cw.environments.get(environment_id)
    primitives = (env.settings or {}).get("procedural_primitives") or []
    twin = cw.twins.get_raw(robot_twin_id)
    errors = scene_errors(hall, objects, primitives, twin)
    return {
        "ok": not errors,
        "name": str(getattr(env, "name", "") or ""),
        "errors": errors,
        "primitive_count": len(primitives),
    }


def require_scene_match(
    cw: Any,
    environment_id: str,
    robot_twin_id: str,
    hall: dict[str, Any],
    objects: list[dict[str, Any]],
) -> dict[str, Any]:
    result = read_scene_from_server(cw, environment_id, robot_twin_id, hall, objects)
    if not result["ok"]:
        detail = "; ".join(result["errors"][:8])
        raise RuntimeError("scene check failed: " + detail)
    return result
