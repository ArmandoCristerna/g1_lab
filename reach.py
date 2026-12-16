"""Move the G1's right hand to a point you choose, using inverse kinematics (IK). Simulator only.

Run the simulator first (with the elastic band on), then:
    python reach.py 0.30 -0.20 0.10      # x forward, y left, z up, in meters, measured from the pelvis
    python reach.py where                 # print where the right hand is now

How it works: the G1 model (g1_29dof.xml) knows every link length. scipy tries arm angles until the
model's hand lands on your point (the same trick that found the salute), while keeping the arm 2 cm away
from the body. Then we move the sim arm there, adding gravity compensation so the arm doesn't sag.
"""
import os
import sys
import time

import mujoco
import numpy as np
from scipy.optimize import minimize

MODEL = os.path.expanduser("~/labready/src/unitree_mujoco/unitree_robots/g1/g1_29dof.xml")
NUM_MOTORS = 29
DT = 0.002

# The right arm joints we let IK use (motor numbers, same as gestures.py) and their names in the model.
ARM = {22: "right_shoulder_pitch_joint", 23: "right_shoulder_roll_joint",
       24: "right_shoulder_yaw_joint", 25: "right_elbow_joint", 27: "right_wrist_pitch_joint"}
HAND = "right_wrist_yaw_link"       # the last link of the arm: we call its center "the hand"

model = mujoco.MjModel.from_xml_path(MODEL)
data = mujoco.MjData(model)
qadr = {m: model.jnt_qposadr[model.joint(n).id] for m, n in ARM.items()}
limits = [tuple(model.jnt_range[model.joint(n).id]) for n in ARM.values()]
hand_id = model.body(HAND).id

# Collision check: the arm parts (upper arm, forearm, wrist) must stay away from the body (pelvis, torso).
ARM_BODIES = ["right_shoulder_yaw_link", "right_elbow_link", "right_wrist_roll_link",
              "right_wrist_pitch_link", "right_wrist_yaw_link"]
BODY_PARTS = ["pelvis", "torso_link"]
def _solid_geoms(bodies):
    return [g for g in range(model.ngeom)
            if model.body(model.geom_bodyid[g]).name in bodies and model.geom_contype[g]]
PAIRS = [(a, b) for a in _solid_geoms(ARM_BODIES) for b in _solid_geoms(BODY_PARTS)]
GAP = 0.02                          # keep at least 2 cm between the arm and the body


def hand_position(arm_angles, other=None):
    """Forward kinematics: arm angles in, hand position (from the pelvis) out."""
    data.qpos[:] = 0
    data.qpos[3] = 1.0                  # pelvis upright at the origin, so positions are "from the pelvis"
    if other is not None:               # the other joints (e.g. the waist) as the robot has them now
        for m in range(NUM_MOTORS):
            jid = model.actuator_trnid[m, 0]
            data.qpos[model.jnt_qposadr[jid]] = other[m]
    for (m, a) in zip(ARM, arm_angles):
        data.qpos[qadr[m]] = a
    mujoco.mj_kinematics(model, data)
    return data.xpos[hand_id].copy()


def gravity_torque(q_cmd):
    """How much torque each motor needs just to hold the arm up against gravity at pose q_cmd."""
    data.qpos[:] = 0
    data.qpos[3] = 1.0
    data.qvel[:] = 0
    for m in range(NUM_MOTORS):
        data.qpos[model.jnt_qposadr[model.actuator_trnid[m, 0]]] = q_cmd[m]
    mujoco.mj_forward(model, data)          # qfrc_bias = gravity torques when nothing is moving
    tau = np.zeros(NUM_MOTORS)
    for m in ARM:
        tau[m] = data.qfrc_bias[model.jnt_dofadr[model.actuator_trnid[m, 0]]]
    return tau


def send_with_tau(pub, cmd, crc, q, tau):
    """Like send() in gestures.py, but adds a feed-forward torque (tau) on top of the spring."""
    for i in range(NUM_MOTORS):
        m = cmd.motor_cmd[i]
        m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 1, float(q[i]), 0.0, float(tau[i]), float(KP[i]), float(KD[i])
    cmd.crc = crc.Crc(cmd)
    pub.Write(cmd)


def closest_gap():
    """Smallest distance (m) between the arm and the body, for the pose last set by hand_position()."""
    return min(mujoco.mj_geomDistance(model, data, a, b, GAP + 0.05, None) for a, b in PAIRS)


def solve_ik(target, start, other=None):
    """Find arm angles that put the hand at target. Returns (angles, miss distance in meters)."""
    def cost(a):
        miss = hand_position(a, other) - target
        too_close = max(0.0, GAP - closest_gap())                  # 0 when the arm is clear of the body
        return (miss @ miss + 100 * too_close ** 2                 # big penalty for touching the body
                + 0.00001 * np.sum((a - start) ** 2))              # small extra: don't move more than needed
    best = None
    for guess in [start, np.zeros(len(ARM)), np.array([-0.8, -0.3, 0, 0.8, 0])]:   # a few starting guesses
        r = minimize(cost, np.clip(guess, *zip(*limits)), bounds=limits, method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    miss = np.linalg.norm(hand_position(best.x, other) - target)
    return best.x, miss, closest_gap()


if __name__ == "__main__":
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC
    from gestures import KP, KD, smooth, send

    state = None

    def on_state(msg):
        global state
        state = msg

    ChannelFactoryInitialize(1, "lo")       # domain 1 on "lo" = only the local simulator. Never a real robot.
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)
    while state is None:
        print("waiting for rt/lowstate ... is the simulator running?")
        time.sleep(1.0)

    q0 = np.array([state.motor_state[i].q for i in range(NUM_MOTORS)])
    arm0 = np.array([q0[m] for m in ARM])
    print("hand now at (x, y, z):", np.round(hand_position(arm0, q0), 3))
    if len([a for a in sys.argv[1:] if a != "--nograv"]) < 3:
        sys.exit(0)                         # "where" (or no point given): just print and stop

    use_gravity = "--nograv" not in sys.argv     # add --nograv to see the arm sag without help
    nums = [a for a in sys.argv[1:] if a != "--nograv"]
    target = np.array([float(v) for v in nums[:3]])
    angles, miss, gap = solve_ik(target, arm0, q0)
    print("gravity help:", "ON" if use_gravity else "OFF")
    print("IK answer:", {m: round(float(a), 2) for m, a in zip(ARM, angles)},
          f" miss = {miss * 100:.1f} cm, arm-to-body gap = {gap * 100:.1f} cm")
    if gap < 0.005:
        print("Blocked: the arm would hit the body to get there. Try a point further out.")
        sys.exit(1)
    if miss > 0.02:
        print("Too far: the hand can't get within 2 cm of that point without hitting the body. Try another one.")
        sys.exit(1)

    q_goal = q0.copy()
    for m, a in zip(ARM, angles):
        q_goal[m] = a
    cmd, crc = unitree_hg_msg_dds__LowCmd_(), CRC()
    for q_from, q_to, seconds in [(q0, q_goal, 1.5), (q_goal, q_goal, 2.0), (q_goal, q0, 1.5)]:
        t0 = time.perf_counter()
        while (t := time.perf_counter() - t0) < seconds:
            q = q_from + smooth(t / seconds) * (q_to - q_from)
            tau = gravity_torque(q) if use_gravity else np.zeros(NUM_MOTORS)
            send_with_tau(pub, cmd, crc, q, tau)
            time.sleep(DT)
        if q_to is q_goal and q_from is q_goal:   # end of the hold: where did the hand really go?
            arm_now = np.array([state.motor_state[m].q for m in ARM])
            q_now = np.array([state.motor_state[i].q for i in range(NUM_MOTORS)])
            got = hand_position(arm_now, q_now)
            print("hand really at:", np.round(got, 3), f" off by {np.linalg.norm(got - target) * 100:.1f} cm")

    for _ in range(50):                     # damping mode at the end, like gestures.py
        send(pub, cmd, crc, np.zeros(NUM_MOTORS), np.zeros(NUM_MOTORS))
        time.sleep(DT)
    print("done")
