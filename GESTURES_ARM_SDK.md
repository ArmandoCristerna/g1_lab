# G1 gestures with arm_sdk (real-robot ready)

`gestures_arm_sdk.py` does the same gestures as `gestures.py` (bow, thumbs_up, dance, six_seven, salute, shrug, try), but the safe way for a real G1: it only moves the **waist and arms** through `rt/arm_sdk`, and the robot's own balance controller keeps the legs working.

Based on Unitree's official example `unitree_sdk2_python/example/g1/high_level/g1_arm7_sdk_dds_example.py`.

## How arm_sdk works
- Messages go to `rt/arm_sdk` (not `rt/lowcmd`), only for joints 12-28.
- `motor_cmd[29].q` is the **weight**: 0 = robot controls the arms, 1 = my script does. The script fades it 0 → 1 at the start and 1 → 0 at the end (1.5 s each), so nothing jumps.
- 50 Hz, arm stiffness KP 60 / KD 1.5 like Unitree's example. Waist KP 200 / KD 3 (with 200 the bow reached 0.25 of 0.30 rad in the sim).

## Safety features
| Feature | What it does |
|---|---|
| Joints 12-28 only | The legs are never commanded |
| Joint limits | Every angle is clamped to the model's limits minus 0.05 rad |
| Smaller bow | Waist roll/pitch capped at 0.3 rad (gestures.py used 0.5) |
| Speed limit | No joint command moves faster than 3 rad/s (slows the salute raise a little) |
| Ctrl+C | Finishes safely: arms back to the start pose, then weight fades to 0 |
| `--real` | Real robot needs `--real INTERFACE` and typing `go`. Without it, the script can only reach the sim (domain 1, `lo`) |

## Testing in the simulator
The MuJoCo simulator only listens to `rt/lowcmd`, not `rt/arm_sdk`. `sim_arm_sdk_bridge.py` stands in for the robot's own controller: it holds the legs, mixes my arm_sdk commands in with the weight, and takes the arms back by itself if my script stops sending (crash test passed).

Terminal 1 (simulator), Terminal 2 (`python sim_arm_sdk_bridge.py`), Terminal 3 (`python gestures_arm_sdk.py bow`).

Tested 2026-12-14: all 6 gestures + try mode + Ctrl+C + killed script, in unitree_mujoco with g1_29dof.

## Before the real robot (ask the TA)
1. Is the campus G1 a 29-DoF with an **unlocked waist**? If the waist is locked, joints 13 and 14 do nothing (the bow won't work, the arm gestures still do).
2. Which mode should the robot be in for arm_sdk (standing with balance on)?
3. What happens if arm_sdk messages stop? (The sim bridge fades back, the real robot may differ.)
4. Network interface name on the laptop (e.g. `enp3s0`) and robot on the hanger for the first try.
5. Start with `try` and one small joint, e.g. `python gestures_arm_sdk.py try 24=0.3 --real enp3s0`.
Emergency stop: L2 + B.
