"""Clone, camera twins, and simulation stop helpers. Never logs scene IDs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cyberwave import Cyberwave
from cyberwave.rest.models.environment_clone_schema import EnvironmentCloneSchema
from cyberwave.rest.models.environment_create_schema import EnvironmentCreateSchema

ROOT = Path(__file__).resolve().parents[2]
IDS_DIR = ROOT / "runs" / "generated_halls"
CAMERA_ASSET = "cyberwave/standard-cam"
CAMERA_SENSOR = "color_camera"


def client() -> Cyberwave:
    return Cyberwave()


def workspace_of(cw: Cyberwave, environment_id: str) -> str:
    env = cw.environments.get(environment_id)
    workspace = (env.settings or {}).get("_workspace_uuid") or getattr(env, "workspace_uuid", None)
    if not workspace:
        raise RuntimeError("environment has no workspace")
    return str(workspace)


def clone_environment(cw: Cyberwave, environment_id: str, name: str) -> Any:
    workspace = workspace_of(cw, environment_id)
    cloned = cw.api.src_app_api_environments_clone_environment(
        environment_id, EnvironmentCloneSchema(workspace_uuid=workspace)
    )
    cw.api.src_app_api_environments_update_environment(
        cloned.uuid,
        EnvironmentCreateSchema(name=name, description=name),
    )
    return cw.environments.get(cloned.uuid)


def stop_simulation(cw: Cyberwave, environment_id: str) -> bool:
    sim = cw.environments.simulations.get_active(environment_id)
    if sim is not None:
        sim.stop()
    remaining = cw.environments.simulations.get_active(environment_id)
    if remaining is not None:
        remaining.stop()
        remaining = cw.environments.simulations.get_active(environment_id)
    return remaining is None


def camera_twins(cw: Cyberwave, environment_id: str) -> list[Any]:
    found = []
    for twin in cw.environments.get_twins(environment_id):
        name = str(getattr(twin, "name", "") or "")
        if name.startswith("overhead"):
            found.append(twin)
    return found


def look_down_quaternion(long_axis: str) -> dict[str, float]:
    """Look straight down, with the hall long side along the image long side.

    The catalog sensor mount looks along +X when the twin is identity. A +90 deg
    pitch about Y looks down. A further yaw puts world +X or +Y on image right.
    """
    if long_axis == "x":
        # right = world +X, up = world +Y
        return {"w": 0.5, "x": -0.5, "y": 0.5, "z": 0.5}
    # right = world +Y, up = world -X
    return {"w": 0.7071067811865476, "x": 0.0, "y": 0.7071067811865476, "z": 0.0}


def add_overhead_camera(cw: Cyberwave, environment_id: str, placement: dict[str, Any]) -> Any:
    existing = camera_twins(cw, environment_id)
    asset = cw.assets.get_by_registry_id(CAMERA_ASSET)
    if asset is None:
        raise RuntimeError("catalog camera cyberwave/standard-cam is missing")
    quat = look_down_quaternion(str(placement["long_axis"]))
    if existing:
        twin = existing[0]
    else:
        twin = cw.twins.create(
            asset.uuid,
            environment_id,
            name="overhead-cam",
            fixed_base=True,
            position_x=float(placement["x"]),
            position_y=float(placement["y"]),
            position_z=float(placement["z"]),
            rotation_w=quat["w"],
            rotation_x=quat["x"],
            rotation_y=quat["y"],
            rotation_z=quat["z"],
        )
    cw.twins.update_state(
        twin.uuid,
        {
            "position_x": float(placement["x"]),
            "position_y": float(placement["y"]),
            "position_z": float(placement["z"]),
            "rotation_w": quat["w"],
            "rotation_x": quat["x"],
            "rotation_y": quat["y"],
            "rotation_z": quat["z"],
        },
    )
    try:
        cw.twins.update(
            twin.uuid,
            name="overhead-cam",
            fixed_base=True,
            metadata={
                "disable_collision": True,
                "role": "overhead-video",
                "physics": {"disable_collision": True},
            },
        )
    except Exception:
        cw.twins.update(twin.uuid, name="overhead-cam", fixed_base=True)
    try:
        cw.twins.update_sensor(
            twin.uuid,
            CAMERA_SENSOR,
            {
                "parameters": {
                    "width": int(placement["width"]),
                    "height": int(placement["height"]),
                    "vfov_rad": float(placement["vfov_rad"]),
                }
            },
        )
    except Exception:
        pass
    return cw.twins.get_raw(twin.uuid)


def save_ids(name: str, payload: dict[str, Any]) -> Path:
    IDS_DIR.mkdir(parents=True, exist_ok=True)
    path = IDS_DIR / name
    path.write_text(json.dumps(payload))
    return path


def load_ids(name: str) -> dict[str, Any]:
    return json.loads((IDS_DIR / name).read_text())
