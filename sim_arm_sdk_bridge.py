"""SIMULATOR ONLY. Pretends to be the real G1's own controller, so gestures_arm_sdk.py can be tested.

On the real robot, the robot's balance controller reads rt/arm_sdk and mixes it into its own commands.
Unitree's MuJoCo simulator only listens to rt/lowcmd, so this script does that mixing:
  - legs: held at their start pose (the elastic band holds the robot up, there is no real balancing here)
  - waist + arms: weight * (arm_sdk command) + (1 - weight) * (start pose)
  - if arm_sdk messages stop for 0.5 s, it slowly takes the arms back (weight goes to 0).
Never run this on a real robot: it is hard-coded to domain 1 on lo.

Terminal 1: simulator.  Terminal 2: python sim_arm_sdk_bridge.py.  Terminal 3: python gestures_arm_sdk.py bow
"""
import time

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

NUM_MOTORS = 29
DT = 0.002                  # 500 Hz, like gestures.py
WEIGHT_JOINT = 29
TIMEOUT = 0.5               # seconds without arm_sdk messages before we take the arms back

# The "robot's own" stiffness, same values as gestures.py
KP = np.full(NUM_MOTORS, 40.0)
KP[0:12] = 100.0
KP[12:15] = 400.0
KD = np.full(NUM_MOTORS, 1.0)
KD[0:15] = 3.0

state = None
sdk = None
sdk_time = 0.0


def on_state(msg):
    global state
    state = msg


def on_sdk(msg):
    global sdk, sdk_time
    sdk, sdk_time = msg, time.perf_counter()


if __name__ == "__main__":
    ChannelFactoryInitialize(1, "lo")
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()
    ChannelSubscriber("rt/lowstate", LowState_).Init(on_state, 10)
    ChannelSubscriber("rt/arm_sdk", LowCmd_).Init(on_sdk, 10)
    while state is None:
        print("waiting for rt/lowstate ... is the simulator running?")
        time.sleep(1.0)

    q_hold = np.array([state.motor_state[i].q for i in range(NUM_MOTORS)])
    cmd, crc = unitree_hg_msg_dds__LowCmd_(), CRC()
    weight, last_print = 0.0, 0.0
    print("bridge running: rt/arm_sdk -> rt/lowcmd (Ctrl+C to stop)")
    while True:
        if sdk is not None and time.perf_counter() - sdk_time < TIMEOUT:
            weight = float(np.clip(sdk.motor_cmd[WEIGHT_JOINT].q, 0.0, 1.0))
        else:
            weight = max(0.0, weight - DT / 1.5)       # no messages: fade back over 1.5 s
        for i in range(NUM_MOTORS):
            m = cmd.motor_cmd[i]
            q, kp, kd = q_hold[i], KP[i], KD[i]
            if i >= 12 and sdk is not None:
                s = sdk.motor_cmd[i]
                q = weight * s.q + (1 - weight) * q
                kp = weight * s.kp + (1 - weight) * kp
                kd = weight * s.kd + (1 - weight) * kd
            m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 1, float(q), 0.0, 0.0, float(kp), float(kd)
        cmd.crc = crc.Crc(cmd)
        pub.Write(cmd)
        if time.perf_counter() - last_print > 1.0 and weight > 0:
            print(f"arm_sdk weight {weight:.2f}")
            last_print = time.perf_counter()
        time.sleep(DT)
