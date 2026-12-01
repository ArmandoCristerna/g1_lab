"""Forward and inverse kinematics of the G1's left leg, built from the URDF (Robotics Foundations, Week 5).

    python kinematics.py          # checks fk() against known values, then solves one IK problem
Other scripts import fk() and ik() from here.
"""
import os
import xml.etree.ElementTree as ET

import numpy as np

URDF = os.path.expanduser("~/labready/ros_ws/src/g1_description/urdf/g1_29dof.urdf")
LEG = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
       "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint"]   # motor indices 0-5


def rpy_to_matrix(roll, pitch, yaw):
    """Rotation matrix from roll, pitch, yaw (radians), URDF convention: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def axis_angle_to_matrix(axis, angle):
    """Rotation by `angle` radians about a unit `axis` (Rodrigues' formula)."""
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def transform(R, p):
    """4x4 homogeneous transform from a 3x3 rotation and a position."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def load_leg(urdf=URDF):
    """For each leg joint: the fixed transform from its parent link (URDF <origin>), its rotation axis
    and its limits (radians)."""
    joints = {j.get("name"): j for j in ET.parse(urdf).getroot().iter("joint")}
    chain, limits = [], []
    for name in LEG:
        j = joints[name]
        o = j.find("origin")
        xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
        rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
        axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
        chain.append((transform(rpy_to_matrix(*rpy), xyz), axis))
        lim = j.find("limit")
        limits.append((float(lim.get("lower")), float(lim.get("upper"))))
    return chain, np.array(limits)


CHAIN, LIMITS = load_leg()


def fk(q):
    """Pose of left_ankle_roll_link in the pelvis frame (4x4) for the 6 leg angles q (radians).

    Walk down the chain: at every joint, first the fixed offset from the URDF, then the joint's rotation.
    """
    T = np.eye(4)
    for (T_origin, axis), angle in zip(CHAIN, q):
        # TODO (Week 5 Step 2): replace this line with the two multiplications described in the guide.
        T = T @ T_origin @ transform(axis_angle_to_matrix(axis, angle), np.zeros(3))
    return T


def ik(target, q_start, joints=(0, 3, 4), iters=100, damping=0.01):
    """Leg angles that put the foot at `target` (x, y, z in the pelvis frame), moving only `joints`.

    Damped least squares: estimate how the foot moves when each joint moves a little (the Jacobian),
    then step the joints toward the target, staying inside the joint limits.
    Default joints: hip pitch, knee, ankle pitch.
    """
    q = np.array(q_start, dtype=float)
    for _ in range(iters):
        err = target - fk(q)[:3, 3]
        if np.linalg.norm(err) < 1e-4:
            break
        J = np.zeros((3, len(joints)))
        for k, i in enumerate(joints):
            dq = np.zeros(6)
            dq[i] = 1e-6
            J[:, k] = (fk(q + dq)[:3, 3] - fk(q)[:3, 3]) / 1e-6
        step = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), err)
        q[list(joints)] += step
        q = np.clip(q, LIMITS[:, 0], LIMITS[:, 1])   # a real knee can't bend backwards
    return q


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    p0 = fk(np.zeros(6))[:3, 3]
    print("foot at zero angles:", p0, " expected about [0. 0.1185 -0.7569]")
    p1 = fk(np.array([-0.5, 0, 0, 1.0, -0.5, 0]))[:3, 3]
    print("foot with the knee bent:", p1, " expected about [0.0175 0.1185 -0.6789]")

    target = np.array([0.15, 0.1185, -0.60])
    q = ik(target, np.array([-0.3, 0, 0, 0.6, -0.3, 0]))   # start slightly bent, like a real leg
    print("IK angles (hip pitch, knee, ankle pitch):", q[[0, 3, 4]], " foot ends at", fk(q)[:3, 3])
