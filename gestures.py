"""Make the G1 do gestures in Unitree's simulator. Simulator only.

Run the simulator first (with the elastic band on), then:  python gestures.py bow
Each gesture is a list of keyframes. The script moves smoothly from one keyframe to the next.
"""
import sys
import time

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

NUM_MOTORS = 29
DT = 0.002                  # 500 Hz, like wave.py

# Joint numbers of the 29-motor G1 (same numbering as wave.py: right shoulder pitch is 22)
WAIST_YAW, WAIST_ROLL, WAIST_PITCH = 12, 13, 14
L_SHOULDER_PITCH, L_SHOULDER_ROLL, L_SHOULDER_YAW, L_ELBOW = 15, 16, 17, 18
R_SHOULDER_PITCH, R_SHOULDER_ROLL, R_SHOULDER_YAW, R_ELBOW = 22, 23, 24, 25

# Stiffness per joint. The waist carries the whole upper body, so it needs much more than an arm.
KP = np.full(NUM_MOTORS, 40.0)
KP[0:12] = 100.0            # legs
KP[12:15] = 400.0           # waist
KD = np.full(NUM_MOTORS, 1.0)
KD[0:15] = 3.0

# A keyframe is (seconds to get there, {joint: angle in radians}).
# Joints not named stay where they were at the start. {} means "back to the start pose".
# Right arm: upper arm a bit forward and out, forearm bent up, like holding up a thumb.
THUMB = {R_SHOULDER_PITCH: -0.5, R_SHOULDER_ROLL: -0.2, R_ELBOW: 1.0}
THUMB_PUMP = {**THUMB, R_SHOULDER_PITCH: -0.3}   # same pose with the arm a little lower

# Dance: sway the waist left and right while the arms take turns going up, elbows bent.
DANCE_A = {WAIST_YAW: 0.35, R_SHOULDER_PITCH: -0.8, R_SHOULDER_ROLL: -0.2, R_ELBOW: 1.0,
           L_SHOULDER_PITCH: -0.1, L_SHOULDER_ROLL: 0.2, L_ELBOW: 1.0}
DANCE_B = {WAIST_YAW: -0.35, R_SHOULDER_PITCH: -0.1, R_SHOULDER_ROLL: -0.2, R_ELBOW: 1.0,
           L_SHOULDER_PITCH: -0.8, L_SHOULDER_ROLL: 0.2, L_ELBOW: 1.0}
BEAT = 0.4                  # seconds per move

# 6-7: both forearms forward like holding two trays, hands take turns going up and down.
SIX = {L_SHOULDER_PITCH: -0.3, L_SHOULDER_ROLL: 0.15, L_ELBOW: 0.3,
       R_SHOULDER_PITCH: -0.3, R_SHOULDER_ROLL: -0.15, R_ELBOW: 0.9}
SEVEN = {**SIX, L_ELBOW: 0.9, R_ELBOW: 0.3}
# Turn both forearms so the palms face up. Left and right are mirror images, so the signs are opposite.
L_WRIST_ROLL, R_WRIST_ROLL = 19, 26
PALM_UP = 1.57              # 90 degrees
SIX[L_WRIST_ROLL], SIX[R_WRIST_ROLL] = -PALM_UP, PALM_UP
SEVEN[L_WRIST_ROLL], SEVEN[R_WRIST_ROLL] = -PALM_UP, PALM_UP
SIX_SEVEN_BEAT = 0.45       # a relaxed bounce

# Military salute: right fingertips at the right brow, elbow out to the side.
# Angles found with an optimizer on the G1 model (g1_29dof.xml), like IK in Week 5.
R_WRIST_PITCH = 27
SALUTE = {R_SHOULDER_PITCH: -0.89, R_SHOULDER_ROLL: -1.0, R_SHOULDER_YAW: -0.17, R_ELBOW: -0.5,
          R_WRIST_PITCH: -0.74}

# Shrug ("I don't know"): elbows by the sides, forearms swing out to the sides, palms up.
SHRUG = {L_SHOULDER_PITCH: -0.2, L_SHOULDER_ROLL: 0.25, L_SHOULDER_YAW: 0.6, L_ELBOW: -0.2, L_WRIST_ROLL: -PALM_UP,
         R_SHOULDER_PITCH: -0.2, R_SHOULDER_ROLL: -0.25, R_SHOULDER_YAW: -0.6, R_ELBOW: -0.2, R_WRIST_ROLL: PALM_UP}

GESTURES = {
    "bow": [
        (1.5, {WAIST_PITCH: 0.5}),     # lean forward (positive waist pitch = forward)
        (1.0, {WAIST_PITCH: 0.5}),     # hold the bow
        (1.5, {}),                      # stand back up
    ],
    "thumbs_up": [
        (1.0, THUMB),                   # raise the arm
        (0.3, THUMB_PUMP),              # small pump down ...
        (0.3, THUMB),                   # ... and back up
        (1.5, THUMB),                   # hold it
        (1.0, {}),                      # arm back down
    ],
    "dance": [(1.0, DANCE_A)] + [(BEAT, DANCE_B), (BEAT, DANCE_A)] * 4 + [(1.0, {})],
    "six_seven": [(1.0, SIX)] + [(SIX_SEVEN_BEAT, SEVEN), (SIX_SEVEN_BEAT, SIX)] * 6 + [(1.0, {})],
    "salute": [
        (0.6, SALUTE),                  # sharp raise
        (2.0, SALUTE),                  # hold
        (0.8, {}),                      # arm back down
    ],
    "shrug": [
        (0.8, SHRUG),                   # open the arms, palms up
        (1.2, SHRUG),                   # hold
        (0.8, {}),                      # arms back down
    ],
}

state = None


def on_state(msg: LowState_):
    global state
    state = msg


def smooth(s):
    """0 -> 1 with a gentle start and stop, so the robot doesn't jerk."""
    return s * s * (3 - 2 * s)


def pose(q0, joints):
    q = q0.copy()
    for j, angle in joints.items():
        q[j] = angle
    return q


def send(pub, cmd, crc, q, kp):
    for i in range(NUM_MOTORS):
        m = cmd.motor_cmd[i]
        m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 1, float(q[i]), 0.0, 0.0, float(kp[i]), float(KD[i])
    cmd.crc = crc.Crc(cmd)                   # the real robot drops commands with a wrong checksum
    pub.Write(cmd)


def measured(joints):
    return {j: round(state.motor_state[j].q, 3) for j in joints}


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "bow"
    if name == "try":       # test a pose from the command line, e.g.  python gestures.py try 22=-0.8 25=1.6
        test = {int(a.split("=")[0]): float(a.split("=")[1]) for a in sys.argv[2:]}
        GESTURES["try"] = [(1.0, test), (3.0, test), (1.0, {})]     # move there, hold 3 s, go back
    if name not in GESTURES:
        print("unknown gesture", name, "- choose one of:", ", ".join(GESTURES))
        sys.exit(1)

    # Domain 1 on "lo" reaches only the simulator on this computer. Never point this at a real robot.
    ChannelFactoryInitialize(1, "lo")
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)
    while state is None:
        print("waiting for rt/lowstate ... is the simulator running?")
        time.sleep(1.0)

    q0 = np.array([state.motor_state[i].q for i in range(NUM_MOTORS)])   # start pose
    cmd, crc = unitree_hg_msg_dds__LowCmd_(), CRC()
    print("doing:", name)
    q_from = q0
    for k, (seconds, joints) in enumerate(GESTURES[name]):
        q_to = pose(q0, joints)
        t0 = time.perf_counter()
        while (t := time.perf_counter() - t0) < seconds:
            send(pub, cmd, crc, q_from + smooth(t / seconds) * (q_to - q_from), KP)
            time.sleep(DT)
        print(f"keyframe {k + 1}: wanted {joints or 'start pose'}  measured {measured(joints or {WAIST_PITCH: 0})}")
        q_from = q_to

    for _ in range(50):                      # damping mode at the end, as in wave.py
        send(pub, cmd, crc, np.zeros(NUM_MOTORS), np.zeros(NUM_MOTORS))
        time.sleep(DT)
    print("done: motors are in damping mode")
