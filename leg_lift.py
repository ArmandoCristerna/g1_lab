"""Lift the G1's left foot to a target point with inverse kinematics. Unitree's simulator only (Week 5 Step 3).

Run the simulator with the elastic band on, then:  python leg_lift.py 0.15 -0.60
The two numbers are the foot's target x (forward) and z (down) in the pelvis frame, in meters.
"""
import sys
import time

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

from kinematics import fk, ik

NUM_MOTORS = 29
KP, KD = 120.0, 3.0
DT = 0.002
MOVE_S, HOLD_S = 2.0, 3.0
state = None


def on_state(msg: LowState_):
    global state
    state = msg


def send(pub, cmd, crc, q, kp):
    for i in range(NUM_MOTORS):
        m = cmd.motor_cmd[i]
        m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 1, float(q[i]), 0.0, 0.0, kp, KD
    cmd.crc = crc.Crc(cmd)
    pub.Write(cmd)


if __name__ == "__main__":
    x, z = (float(v) for v in sys.argv[1:3]) if len(sys.argv) >= 3 else (0.15, -0.60)
    ChannelFactoryInitialize(1, "lo")
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)
    while state is None:
        print("waiting for rt/lowstate ... is the simulator running?")
        time.sleep(1.0)

    q0 = np.array([state.motor_state[i].q for i in range(NUM_MOTORS)])
    target = np.array([x, fk(q0[:6])[1, 3], z])               # keep the foot's current sideways position
    leg = ik(target, np.array([-0.3, 0, 0, 0.6, -0.3, 0]))
    print("target foot:", target.round(3), " IK leg angles:", leg.round(3))
    q_goal = q0.copy()
    q_goal[:6] = leg

    cmd, crc = unitree_hg_msg_dds__LowCmd_(), CRC()
    t0, measured = time.perf_counter(), False
    while (t := time.perf_counter() - t0) < 2 * MOVE_S + HOLD_S:
        s = min(t / MOVE_S, 1.0, (2 * MOVE_S + HOLD_S - t) / MOVE_S)   # move there, hold, move back
        send(pub, cmd, crc, q0 + s * (q_goal - q0), KP)
        if not measured and t > MOVE_S + HOLD_S - 0.5:                   # near the end of the hold
            measured = True
            q_now = np.array([state.motor_state[i].q for i in range(6)])
            reached = fk(q_now)[:3, 3]
            print("measured foot:", reached.round(3), f" error {1000 * np.linalg.norm(reached - target):.0f} mm")
        time.sleep(DT)
    for _ in range(50):                                                  # damping mode, as in wave.py
        send(pub, cmd, crc, np.zeros(NUM_MOTORS), 0.0)
        time.sleep(DT)
    print("done")
