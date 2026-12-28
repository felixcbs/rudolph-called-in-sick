"""Open a Cyberwave twin after the runtime mode is set.

``cw.affect(...)`` disconnects MQTT when the runtime mode changes. Pose listeners
attached before that call are not subscribed again, so ``get_pose()`` stays
empty. Create the client and twin, change mode once, attach the controller, and
only then read pose. A later mode change needs a new client and twin.
"""

from __future__ import annotations

from typing import Any

from cyberwave import Cyberwave

SIMULATION_MODE = "simulation"
PLAYGROUND_MODE = "playground"


def open_twin_session(
    environment_id: str,
    twin_id: str,
    *,
    mode: str,
    duration: float | None = None,
) -> tuple[Any, Any]:
    """Create a client and twin, set mode, then attach the controller."""
    cw = Cyberwave(environment_id=environment_id)
    dog = cw.twin(twin_id=twin_id, environment_id=environment_id)
    if mode == SIMULATION_MODE:
        if duration is None:
            raise ValueError("simulation mode requires duration")
        cw.affect(SIMULATION_MODE, environment_id=environment_id, duration=duration)
    elif mode == PLAYGROUND_MODE:
        cw.affect(PLAYGROUND_MODE, environment_id=environment_id)
    else:
        raise ValueError(f"unsupported mode: {mode}")
    dog.policy.ensure_attached()
    return cw, dog
