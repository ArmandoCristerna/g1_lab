"""Read the G1's state from Unitree's simulator with unitree_sdk2_python.

Run the simulator first, then:  python read_state.py
"""
import math
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

LEFT_KNEE = 3       # motor index, see the joint table in the Week 2 guide
latest = None       # the newest message; on_state replaces it about 500 times a second


def on_state(msg: LowState_):
    global latest
    latest = msg


def quat_to_rpy(w, x, y, z):
    """Roll, pitch and yaw in radians from a unit quaternion (w, x, y, z).

    TODO (Week 2 Step 4): replace the zeros with the formulas from the guide.
    """
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


if __name__ == "__main__":
    ChannelFactoryInitialize(1, "lo")       # simulator: DDS domain 1 on this computer only
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)

    try:
        while True:
            time.sleep(0.5)
            if latest is None:
                print("waiting for rt/lowstate ... is the simulator running?")
                continue
            imu = latest.imu_state
            r, p, y = quat_to_rpy(*imu.quaternion)
            print(f"rpy from robot {imu.rpy[0]:+.2f} {imu.rpy[1]:+.2f} {imu.rpy[2]:+.2f} | "
                  f"rpy from quaternion {math.degrees(r):+6.1f} {math.degrees(p):+6.1f} {math.degrees(y):+6.1f} deg | "
                  f"left knee {latest.motor_state[LEFT_KNEE].q:+.2f} rad")
    except KeyboardInterrupt:
        print("stopped")
