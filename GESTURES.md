# G1 gestures in simulation

My first own project after the IST5930 labs: the Unitree G1 humanoid does a **bow**, a **thumbs up** and a short **dance** in Unitree's MuJoCo simulator.

## How it works
`gestures.py` is a small keyframe player. Each gesture is a list of `(seconds, {joint: angle})` poses, and the script moves smoothly between them (smoothstep easing) at 500 Hz using low-level `rt/lowcmd` commands, then ends in damping mode. Adding a gesture means adding a few lines to the `GESTURES` dictionary.

| Gesture | Joints used | Notes |
|---|---|---|
| `bow` | waist pitch (joint 14) | about 30° target, the waist joint's limit is ±0.52 rad |
| `thumbs_up` | right shoulder + elbow | raise, small pump, hold |
| `dance` | waist yaw + both arms | sway left/right, arms take turns, 0.4 s per beat |
| `six_seven` | both shoulders, elbows + wrist roll | the 6-7 meme: palms up, hands take turns going up and down |
| `salute` | right shoulder, elbow + wrist | military salute; pose found with an optimizer on the robot model |
| `shrug` | both shoulders, elbows + wrist roll | I don't know: forearms out to the sides, palms up |

## What I learned
- **Stiffness vs. gravity:** with waist KP 200 the bow stopped 0.075 rad short of its target. Doubling KP to 400 cut the error to 0.027 rad. A pure P controller needs some error to make the torque that holds the upper body up (torque ≈ KP × error). Gravity compensation through the `tau` field would remove the rest.
- **Checking joint limits** in the robot model (`g1_29dof.xml`) before choosing angles.
- **Sim vs. real:** this script controls all 29 motors and turns off the robot's balance, which is fine in the sim (an elastic band holds the robot) but unsafe on a real G1. A real-robot version should use `rt/arm_sdk`, so the robot keeps balancing while only the arms and waist move.

## Run it
Terminal 1:
```
cd ~/labready/src/unitree_mujoco/simulate_python
python unitree_mujoco.py
```
Terminal 2:
```
cd ~/labready/g1_lab
python gestures.py bow        # or thumbs_up, dance
```
Simulator only: DDS domain 1 on interface `lo`.
