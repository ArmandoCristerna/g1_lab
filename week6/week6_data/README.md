# Week 6 dataset: a Unitree G1 walking and pushing

Four runs recorded on a real Unitree G1 (29 joints) on two days, by a learned walking controller
running at 50 Hz. Each file is JSON Lines: one JSON object per control step.

| File | Day | What the robot did |
|---|---|---|
| day1_walk.jsonl | 1 | Stood, then walked and turned on joystick commands |
| day1_push.jsonl | 1 | Walked to an object and pushed it, steered by a camera that tracks an AprilTag on the object |
| day2_stand.jsonl | 2 | Stood still |
| day2_walk.jsonl | 2 | Walked forward |

Fields in every row:

| Field | Meaning | Units |
|---|---|---|
| t | time since the start of the run | s |
| cmd | velocity command [forward, sideways, turn] | m/s, m/s, rad/s |
| tilt_deg | how far the torso leans from upright | degrees |
| gyro | IMU angular velocity [x, y, z] in the body frame | rad/s |
| grav | gravity direction in the body frame (unit vector; [0, 0, -1] when upright) | - |
| q | the 29 joint angles, motor index order (Week 2's table) | rad |
| dq | the 29 joint velocities | rad/s |
| q_target | the 29 angles the controller asked for; each motor's PD loop tracks it | rad |

day1_push.jsonl also has `tag_seen`: true when the camera saw the object's AprilTag in that step.

Some of what you find is how the robot normally behaves. Some of it is a fault: three were hidden in
the data on purpose, and the recordings contain real problems too.
