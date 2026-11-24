"""Hold the G1's pose and wave the right arm. Unitree's simulator only.

Run the simulator first (with the elastic band on), then:  python wave.py
"""
import math
import time

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

NUM_MOTORS = 29
R_SHOULDER_PITCH, R_SHOULDER_ROLL, R_ELBOW = 22, 23, 25

KP, KD = 40.0, 1.0      # joint stiffness (N·m/rad) and damping (N·m·s/rad)
DT = 0.002              # 500 Hz, like the real robot's control loop
RAMP_S = 2.0            # seconds to raise the arm, and to lower it at the end
WAVE_S = 6.0            # seconds of waving
WAVE_HZ = 1.0           # waves per second
WAVE_AMP = 0.3          # radians each side

state = None


def on_state(msg: LowState_):
    global state
    state = msg


def target(q0, t):
    """Joint targets at time t: raise the arm smoothly, wave, then lower it again."""
    q = q0.copy()
    end = RAMP_S + WAVE_S
    up = min(t / RAMP_S, 1.0, (end + RAMP_S - t) / RAMP_S)   # 0 -> 1, stays 1 while waving, 1 -> 0
    up = max(up, 0.0)
    q[R_SHOULDER_PITCH] = q0[R_SHOULDER_PITCH] + up * (-1.2 - q0[R_SHOULDER_PITCH])
    q[R_ELBOW] = q0[R_ELBOW] + up * (0.3 - q0[R_ELBOW])
    q[R_SHOULDER_ROLL] = q0[R_SHOULDER_ROLL] - 0.4 * up
    if RAMP_S < t < end:
        q[R_SHOULDER_ROLL] -= WAVE_AMP * math.sin(2 * math.pi * WAVE_HZ * (t - RAMP_S))
    return q


if __name__ == "__main__":
    # Domain 1 on "lo" reaches only the simulator on this computer. Never point this script at a real robot:
    # it skips the steps a real G1 needs first (Week 2 Step 7).
    ChannelFactoryInitialize(1, "lo")
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)

    while state is None:
        print("waiting for rt/lowstate ... is the simulator running?")
        time.sleep(1.0)
    q0 = np.array([state.motor_state[i].q for i in range(NUM_MOTORS)])   # hold every joint where it is now

    cmd, crc = unitree_hg_msg_dds__LowCmd_(), CRC()
    t0 = time.perf_counter()
    while (t := time.perf_counter() - t0) < RAMP_S + WAVE_S + RAMP_S:
        q = target(q0, t)
        for i in range(NUM_MOTORS):
            m = cmd.motor_cmd[i]
            m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 1, float(q[i]), 0.0, 0.0, KP, KD
        cmd.crc = crc.Crc(cmd)                   # the real robot drops commands with a wrong checksum
        pub.Write(cmd)
        time.sleep(DT)

    # Finish in damping mode: no stiffness, only damping, like the remote's damping stop.
    # Without this the simulator keeps applying the last command's torque forever.
    for i in range(NUM_MOTORS):
        m = cmd.motor_cmd[i]
        m.q, m.dq, m.tau, m.kp, m.kd = 0.0, 0.0, 0.0, 0.0, KD
    cmd.crc = crc.Crc(cmd)
    for _ in range(50):
        pub.Write(cmd)
        time.sleep(DT)
    print("done: the arm is down and the motors are in damping mode")
