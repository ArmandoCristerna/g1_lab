"""G1 gestures through rt/arm_sdk: only the arms and waist move, the robot keeps its own balance.

Based on Unitree's official example: unitree_sdk2_python/example/g1/high_level/g1_arm7_sdk_dds_example.py
The gestures themselves come from gestures.py, so both scripts always do the same moves.

How arm_sdk works:
  - We send LowCmd messages on "rt/arm_sdk" (not "rt/lowcmd"), only for joints 12-28 (waist + arms).
  - motor_cmd[29].q is the "weight": 0 = the robot's own controller moves the arms,
    1 = our commands move them. Anything in between mixes the two. We ramp it slowly from 0 to 1
    at the start and from 1 to 0 at the end, so nothing jumps.
  - The legs are never touched. On the real robot its balance controller keeps running.

Simulator:  python sim_arm_sdk_bridge.py  (in its own terminal), then  python gestures_arm_sdk.py bow
Real robot: python gestures_arm_sdk.py bow --real enp3s0   ONLY with the TA there, robot on the hanger first.
"""
import signal
import sys
import time

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

from gestures import GESTURES, WAIST_ROLL, WAIST_PITCH, smooth

DT = 0.02                   # 50 Hz, same as Unitree's arm_sdk example
WEIGHT_JOINT = 29           # motor_cmd[29].q carries the weight (Unitree calls it kNotUsedJoint)
WEIGHT_TIME = 1.5           # seconds to fade our control in, and out again at the end
SDK_JOINTS = list(range(12, 29))    # waist 12-14, left arm 15-21, right arm 22-28. Never the legs.

# Stiffness: arms use Unitree's example values. The waist carries the upper body, so it needs more
# (with 60 the bow sagged a lot in the sim, see GESTURES_ARM_SDK.md).
KP = {j: 60.0 for j in SDK_JOINTS}
KD = {j: 1.5 for j in SDK_JOINTS}
for j in (12, 13, 14):
    KP[j], KD[j] = 200.0, 3.0

# Safety limits for this script (stricter than gestures.py):
MAX_SPEED = 3.0             # rad/s. A joint's command never changes faster than this.
MAX_WAIST_TILT = 0.3        # rad (about 17 degrees). A smaller bow, so the balance controller copes.
# Joint limits from g1_29dof.xml (joints 12-28), minus a 0.05 rad margin.
LIMITS = {12: (-2.618, 2.618), 13: (-0.52, 0.52), 14: (-0.52, 0.52),
          15: (-3.089, 2.67), 16: (-1.588, 2.252), 17: (-2.618, 2.618), 18: (-1.047, 2.094),
          19: (-1.972, 1.972), 20: (-1.614, 1.614), 21: (-1.614, 1.614),
          22: (-3.089, 2.67), 23: (-2.252, 1.588), 24: (-2.618, 2.618), 25: (-1.047, 2.094),
          26: (-1.972, 1.972), 27: (-1.614, 1.614), 28: (-1.614, 1.614)}
MARGIN = 0.05

state = None
stop_requested = False


def on_state(msg: LowState_):
    global state
    state = msg


def on_ctrl_c(signum, frame):
    """Ctrl+C does not stop the script at once: it finishes safely (arms back, weight fades to 0)."""
    global stop_requested
    if stop_requested:
        print("\nalready stopping, please wait (emergency stop on the controller: L2 + B)")
    stop_requested = True


def now_q():
    return {j: state.motor_state[j].q for j in SDK_JOINTS}


def safe(j, angle):
    lo, hi = LIMITS[j]
    angle = min(max(angle, lo + MARGIN), hi - MARGIN)
    if j in (WAIST_ROLL, WAIST_PITCH):
        angle = min(max(angle, -MAX_WAIST_TILT), MAX_WAIST_TILT)
    return angle


class ArmSdk:
    def __init__(self):
        self.pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self.pub.Init()
        self.cmd, self.crc = unitree_hg_msg_dds__LowCmd_(), CRC()
        self.q_sent = now_q()           # what we commanded last, starts at where the arms are now

    def send(self, q_target, weight):
        """Send one message. Each joint moves at most MAX_SPEED * DT toward its safe target."""
        step = MAX_SPEED * DT
        for j in SDK_JOINTS:
            goal = safe(j, q_target[j])
            self.q_sent[j] += float(np.clip(goal - self.q_sent[j], -step, step))
            m = self.cmd.motor_cmd[j]
            m.q, m.dq, m.tau, m.kp, m.kd = self.q_sent[j], 0.0, 0.0, KP[j], KD[j]
        self.cmd.motor_cmd[WEIGHT_JOINT].q = float(np.clip(weight, 0.0, 1.0))
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)
        time.sleep(DT)

    def move(self, q_from, q_to, seconds, weight=1.0):
        """Smoothly go from q_from to q_to. Returns False if Ctrl+C was pressed."""
        n = max(1, round(seconds / DT))
        for i in range(1, n + 1):
            if stop_requested:
                return False
            s = smooth(i / n)
            self.send({j: q_from[j] + s * (q_to[j] - q_from[j]) for j in SDK_JOINTS}, weight)
        return True

    def fade(self, q_hold, start, end):
        """Hold a pose while the weight goes from start to end."""
        n = round(WEIGHT_TIME / DT)
        for i in range(1, n + 1):
            self.send(q_hold, start + (end - start) * i / n)


def main():
    args = sys.argv[1:]
    real = "--real" in args
    if real:
        k = args.index("--real")
        if k + 1 >= len(args):
            print("usage: python gestures_arm_sdk.py GESTURE --real NETWORK_INTERFACE   (e.g. enp3s0)")
            sys.exit(1)
        interface = args[k + 1]
        del args[k:k + 2]
    name = args[0] if args else "bow"
    if name == "try":       # python gestures_arm_sdk.py try 22=-0.8 25=1.6
        test = {int(a.split("=")[0]): float(a.split("=")[1]) for a in args[1:]}
        if any(j not in SDK_JOINTS for j in test):
            print("try: only joints 12-28 (waist and arms) can be used with arm_sdk")
            sys.exit(1)
        GESTURES["try"] = [(1.0, test), (3.0, test), (1.0, {})]
    if name not in GESTURES:
        print("unknown gesture", name, "- choose one of:", ", ".join(GESTURES))
        sys.exit(1)

    if real:
        print("REAL ROBOT on interface", interface)
        print("Check: TA is here, robot on the hanger (or standing with its balance on), area clear,")
        print("       someone holds the controller ready for the emergency stop (L2 + B).")
        if input('Type "go" and press Enter to start: ').strip() != "go":
            print("cancelled")
            sys.exit(0)
        ChannelFactoryInitialize(0, interface)      # domain 0 = real robot
    else:
        ChannelFactoryInitialize(1, "lo")           # domain 1 on lo = only the simulator on this computer

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)
    for _ in range(10):
        if state is not None:
            break
        print("waiting for rt/lowstate ...", "is the robot on?" if real else "is the simulator running?")
        time.sleep(1.0)
    if state is None:
        print("no robot state, stopping")
        sys.exit(1)

    signal.signal(signal.SIGINT, on_ctrl_c)
    q0 = now_q()                                    # start pose of the waist and arms
    arm = ArmSdk()
    print("taking control of arms and waist (weight 0 -> 1) ...")
    arm.fade(q0, 0.0, 1.0)

    print("doing:", name)
    q_from = q0
    for k, (seconds, joints) in enumerate(GESTURES[name]):
        q_to = {j: joints.get(j, q0[j]) for j in SDK_JOINTS}
        if not arm.move(q_from, q_to, seconds):
            print("\nCtrl+C: stopping the gesture")
            break
        got = now_q()
        if joints:
            wanted = ", ".join(f"{j}: {safe(j, a):.2f}" for j, a in joints.items())
            meas = ", ".join(f"{j}: {got[j]:.2f}" for j in joints)
            print(f"keyframe {k + 1}: wanted {{{wanted}}}  measured {{{meas}}}")
        else:
            print(f"keyframe {k + 1}: back to the start pose")
        q_from = q_to

    print("back to the start pose ...")
    for _ in range(round(1.5 / DT)):                # back to start, without the Ctrl+C check
        arm.send(q0, 1.0)
    print("giving control back to the robot (weight 1 -> 0) ...")
    arm.fade(q0, 1.0, 0.0)
    print("done: the robot controls its arms again")


if __name__ == "__main__":
    main()
