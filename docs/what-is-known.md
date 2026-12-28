# What the robot knows

## Known to the agent (Jarvis)

- The area names, how they are connected and the path lengths
- The stock record, only when he reads it with his tool
- What the user wrote
- What he saw in his own photos and in the live camera picture

"Not seen yet" never means that a thing does not exist.

## Used by the walking code, never given to the agent

- The hall map with walls, furniture and walkways, for path planning and the door rule
- Positions and coordinates

## Shown on the map, never given to the agent as coordinates

Every object on the map comes from the robot's own photos. The direction follows from
the robot pose, the photo heading and the position in the image. The distance is
estimated from the lowest visible point of the object and stays inside the area. Things
seen through a doorway or above a wall are not recorded as being in the area.

## Not known to the robot

- The place of any object: crates, standing and fallen barrels, Santa, the Christmas tree, furniture
- Internal object names from the scene

## Simplifications

The robot follows waypoints calculated from the hall map by one rule for every hall. In simulation it reads its exact position from the simulator and has no obstacle detection, so walkways are kept clear. On a real Go2, position must come from onboard localisation with some error, a standard path follower should replace stop-and-turn, and obstacle detection is required.
