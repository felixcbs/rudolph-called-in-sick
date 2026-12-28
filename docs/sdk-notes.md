# SDK notes

Installed package: `cyberwave==0.7.8` in a Python 3.12.14 virtual environment.

These notes separate source inspection from live measurements.

## Inspected in the installed SDK

- `Cyberwave(environment_id=ENV)` reads `CYBERWAVE_API_KEY` from the environment.
- `cw.twin(twin_id=DOG, environment_id=ENV)` fetches an existing twin. Passing
  `twin_id` skips creation. Calling `cw.twin("unitree/go2")` can create a twin.
- `cw.affect("simulation", environment_id=ENV, duration=600)` starts or reuses a
  MuJoCo run and waits until status is `running`.
- `cw.environments.simulations.get_active(ENV)` returns a `Simulation` or `None`.
  `sim.stop()` stops that run.
- `dog.policy.ensure_attached()` attaches a teleop controller policy. Motion
  commands call this internally as well.
- `dog.get_pose()` returns `{"position": {x,y,z}, "rotation": {x,y,z,w}}` or
  `None`. Rotation is a quaternion, not Euler angles. Default pose read is v0
  (`/position`, `/rotation`, `/state/kinematics`).
- The Go2 catalog listen specs for pose are `position`, `rotation`, and
  `state/kinematics`.
- `dog.get_frame("numpy", sensor_id="front_camera")` returns a BGR `numpy` array
  decoded with OpenCV, or `None`. In simulation only `source="cloud"` is allowed.
- `dog.move_forward(distance, duration=...)`: `distance` is linear speed in m/s.
- `dog.turn_left(angle, duration=...)` / `turn_right`: `angle` is yaw rate in
  rad/s.
- `dog.locomotion.stop()` publishes a stop command.
- `cw.disconnect()` closes MQTT and data connections. It does not stop the
  simulation.

## Live lookup (no simulation)

- Workspace `your-workspace` contains environment `present-finder`.
- The only twin is `jarvis`.
- Twin class: `LocomoteJointCameraTwin`.
- Sensors: `front_camera` (rgb), `lidar_4d`, `go2_mic`.

## Live smoke test, run 1

Status: failed. Simulation started with
`duration=600`, then stopped in `finally`. `get_active()` afterwards returned
`None`.

- Twin class `LocomoteJointCameraTwin`, name `jarvis`.
- Sensor IDs: `front_camera`, `lidar_4d`, `go2_mic`.
- Controller policy attached. MQTT connected.
- `get_pose()` stayed `None` for 60 s.
- No frames, turn, or forward move.

The smoke test was then changed to call `dog.listen(filters=["pose"])` before
waiting for a pose, and to keep waiting up to 60 s.

## Live smoke test, run 2

Status: passed. Simulation started with
`duration=600`, then stopped in `finally`. Detail status afterwards: `stopped`.
`get_active()` returned `None`.

Pose after attach:

- position: x=0.500, y=-1.804, z=0.294
- rotation keys: `w`, `x`, `y`, `z`
- yaw: 1.5708 rad

MQTT pose messages used `source_type=sim`. `get_pose()` returned a v0 pose after
the listen session started. First pose arrived after more than 10 s.

Frames from `front_camera`:

- `runs/smoke/frame_01.jpg`: 640 x 360, BGR `uint8`, 40177 bytes
- `runs/smoke/frame_02.jpg`: 640 x 360, BGR `uint8`, 30806 bytes
- The two files differ. The catalog size 1280 x 720 was not observed.

Turn: `turn_left(0.5, duration=1.571)` commanded 45 deg. Measured yaw changed
from 1.5708 rad to 2.1938 rad, about 35.7 deg.

Forward move: `move_forward(0.3, duration=1.667)` commanded 0.5 m. Measured XY
displacement: 0.381 m.

The saved frames show the room, a green tree, a red present, a grey sofa, and a
yellow present. The floor has a dense scan-line pattern.

## Used since then

- `dog.navigation.goto(...)` works for this Go2 in simulation. The demo hall uses it for
  every walk, with a map generated before the crates and barrels are placed.

## Still untested

- Whether pose arrives within 60 s without `listen(filters=["pose"])`.
- Camera frames at 1280 x 720.
