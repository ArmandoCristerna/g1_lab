#!/usr/bin/env python3
"""Can the G1 push the REAL chair?

The robot policy (chair-push-v10) was trained on a simple stand-in chair.
This script swaps in the measured Steelcase Shortcut chair and runs the same policy.

  python chair_test.py --live                      watch it (Shortcut chair)
  python chair_test.py --live --chair training     watch it with the training chair
  python chair_test.py --seeds 10                  score 10 different start positions
  python chair_test.py --video push.mp4            save a video

  python chair_test.py --live --fix                the robot checks the table before it says DONE
  python chair_test.py --live --fix --lift 5 --speed 0.3    also lift the hands 5 cm, and walk slower
                                                   (best for the Shortcut chair, not the training chair)

Try your own experiment:
  --mass 15        chair weight in kg
  --friction 0.2   stiffer casters
  --no-wings       remove the two side wings (elbow rests) from the Shortcut chair

"robot says" is the robot's own opinion. "really" is measured from the simulator:
the chair must be within 8 cm of the goal, 40 cm sideways and 23 degrees (the repo's limits).
Simulation only: this script never talks to a real robot.
"""
import argparse
import contextlib
import io
import math
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CHAIR_REPO = os.environ.get("CHAIR_REPO", os.path.join(HERE, "ist5930-g1-chair-push"))
sys.path.insert(0, os.path.join(CHAIR_REPO, "deploy"))
import g1_chair_deploy as deploy  # noqa: E402

TRAINING_SCENE = deploy.SCENE_XML
SHORTCUT_XML = os.path.join(CHAIR_REPO, "hardware", "chair", "shortcut_chair.xml")


# --fix: two extra AprilTags lying on the table, 16 cm in from the front edge, 40 cm left and right.
TABLE_TAGS = {15: (-0.10, 0.40), 16: (-0.10, -0.40)}   # id: (x, y) from the table center, meters
TABLE_TOP = 0.72
DONE_GAP = 0.07      # only say DONE when the measured gap is under 7 cm
PUSH_PAST = 0.20     # aim 20 cm past the goal so the last push is firm (the table stops the chair)


def build_scene(chair, mass, friction, no_wings=False, fix=False):
    """Copy the training scene, swap the chair if asked, return the new file's path."""
    tree = ET.parse(TRAINING_SCENE)
    root = tree.getroot()
    root.find("compiler").set("meshdir", os.path.join(os.path.dirname(TRAINING_SCENE), "assets"))
    body = next(b for b in root.iter("body") if b.get("name") == "chair/chair")

    if chair == "shortcut":
        for g in body.findall("geom"):
            body.remove(g)
        # Shortcut: backrest is toward +Y. Training scene: toward -X. So turn it 90 degrees.
        # The turn is applied to each part, so the chair's own "forward" stays +X for the planner.
        spec = mujoco.MjModel.from_xml_path(SHORTCUT_XML)
        turn = np.array([math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)])
        kind = {mujoco.mjtGeom.mjGEOM_SPHERE: "sphere", mujoco.mjtGeom.mjGEOM_BOX: "box",
                mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule", mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder"}
        chair_id = spec.body("chair").id
        parts = ET.parse(SHORTCUT_XML).getroot()
        masses = {g.get("name"): g.get("mass") for g in parts.iter("geom")}
        nums = lambda v: " ".join(f"{x:.6g}" for x in v)  # noqa: E731
        for i in range(spec.ngeom):
            if spec.geom_bodyid[i] != chair_id:
                continue
            name = spec.geom(i).name
            if no_wings and name.startswith("elbow"):
                continue
            pos, quat = np.zeros(3), np.zeros(4)
            mujoco.mju_rotVecQuat(pos, spec.geom_pos[i], turn)
            mujoco.mju_mulQuat(quat, turn, spec.geom_quat[i])
            ET.SubElement(body, "geom", {
                "name": f"chair/{name}", "type": kind[mujoco.mjtGeom(spec.geom_type[i])],
                "size": nums(spec.geom_size[i]), "pos": nums(pos), "quat": nums(quat),
                "friction": nums(spec.geom_friction[i]), "priority": str(spec.geom_priority[i]),
                "mass": masses.get(name) or "0.15", "rgba": "0.30 0.42 0.62 1"})

    if fix:  # white squares, only so you can see where the tags are
        table = next(b for b in root.iter("body") if b.get("name") == "table/table")
        for i, (x, y) in TABLE_TAGS.items():
            ET.SubElement(table, "geom", {
                "name": f"table/tag{i}", "type": "box", "size": "0.075 0.075 0.001", "rgba": "1 1 1 1",
                "pos": f"{x} {y} {TABLE_TOP + 0.001}", "contype": "0", "conaffinity": "0", "group": "2"})

    geoms = body.findall("geom")
    if mass:
        scale = mass / sum(float(g.get("mass")) for g in geoms)
        for g in geoms:
            g.set("mass", str(float(g.get("mass")) * scale))
    if friction is not None:
        for g in geoms:
            if "caster" in g.get("name"):
                g.set("friction", f"{friction} 0.005 0.0001")

    f = tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False)
    f.write(ET.tostring(root, encoding="unicode"))
    f.close()
    return f.name


class Sim(deploy.SimBackend):
    """The repo's simulator, plus a live window and true measurements."""
    live = False
    last = None

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        Sim.last = self
        self.max_tilt = 0.0
        self.window = None
        self.start = self.d.qpos[self.chair_q:self.chair_q + 2].copy()
        if Sim.live:
            self.window = mujoco.viewer.launch_passive(self.m, self.d, show_left_ui=False, show_right_ui=False)
            self.window.cam.lookat[:] = [*self.start, 0.6]
            self.window.cam.distance, self.window.cam.azimuth, self.window.cam.elevation = 4.5, 135, -25

    def write(self, q_target, kp, kd):
        t0 = time.time()
        super().write(q_target, kp, kd)
        up = self.d.xmat[self.pelvis].reshape(3, 3)[2, 2]
        self.max_tilt = max(self.max_tilt, math.degrees(math.acos(max(-1, min(1, up)))))
        if self.window is not None:
            if not self.window.is_running():
                raise KeyboardInterrupt
            self.window.sync()
            time.sleep(max(0, deploy.POLICY_DT - (time.time() - t0)))

    def measure(self):
        """Where the chair REALLY is (not what the robot believes), in the table's frame."""
        chair, table, _ = self.truth()
        rel = deploy.pose2_of_T(deploy.T_inv(deploy.T_of_pose2(table)) @ deploy.T_of_pose2(chair))
        moved = np.linalg.norm(self.d.qpos[self.chair_q:self.chair_q + 2] - self.start)
        return deploy.P.GOAL_X - rel.x, rel.y, math.degrees(rel.yaw), moved


# ---------------------------------------------------------------------------- the fix
#
# Why the robot was fooled: near the table it can no longer see the floor tags. It then guesses
# where it is from the speed it was TOLD to walk. When the chair is stuck, the robot is stuck too,
# but its guess keeps moving, so it thinks it has arrived.
#
#   1. LegKinematics + CarefulWorld: guess from how the feet really move, not from the command.
#   2. Table tags: see the table itself during the last meter.
#   3. CarefulPlanner: say DONE only after half a second of seeing the table tags AND the chair tag
#      with the gap under 7 cm. Otherwise keep pushing.


class LegKinematics(deploy.Kinematics):
    last = None

    def __init__(self, *a):
        super().__init__(*a)
        LegKinematics.last = self

    def foot_points(self):
        """Toe and heel of both feet, seen from the robot (x forward, y left, z up)."""
        out = []
        for i in self.feet:
            R = self.d.site_xmat[i].reshape(3, 3)
            out += [self.d.site_xpos[i] + R @ np.array([dx, 0, 0]) for dx in (0.09, -0.09)]
        return out


class CarefulWorld(deploy.WorldModel):
    last = None

    def __init__(self, cfg):
        super().__init__(cfg)
        CarefulWorld.last = self
        self.before = None
        self.sees_both = False
        for i, (x, y) in TABLE_TAGS.items():
            self.floor[i] = deploy.T_from(deploy.R_TABLE_FLOORTAG, [x, y, TABLE_TOP])

    def predict(self, v_body, wz, dt):
        """The lowest foot point stays still on the floor, so if it slides back, the body went forward."""
        now = LegKinematics.last.foot_points()
        before, self.before = self.before, now
        if self.robot_in_table is None or before is None:
            return
        i = min(range(4), key=lambda k: now[k][2])
        r = self.robot_in_table
        yaw = deploy.P.wrap(r.yaw + wz * dt)
        x, y = r.p + deploy.P.rot(r.yaw, before[i][:2]) - deploy.P.rot(yaw, now[i][:2])
        self.robot_in_table = deploy.P.Pose2(x, y, yaw)

    def observe(self, detections, *a):
        super().observe(detections, *a)
        ids = {tid for tid, _ in detections}
        self.sees_both = bool(ids & set(TABLE_TAGS)) and bool(ids & set(self.chair_tags))


class CarefulPlanner(deploy.P.ChairPlanner):
    last = None

    def reset(self):
        super().reset()
        CarefulPlanner.last = self
        self.recent = []
        self.passed_waypoint = False

    def at_table(self):
        if len(self.recent) < 25:       # 25 steps = half a second
            return False
        gap, side, yaw = np.mean(self.recent, axis=0)
        return gap < DONE_GAP and abs(side) < 0.40 and abs(yaw) < 0.35

    def step(self, chair, table, *a, **k):
        P = deploy.P
        rel = P.rot(-table.yaw, chair.p - table.p)
        seen = (P.GOAL_X - rel[0], rel[1], P.wrap(chair.yaw - table.yaw))
        self.recent = (self.recent + [seen])[-25:] if CarefulWorld.last.sees_both else []
        if self.phase == P.PUSH and self.at_table():
            self.success = True
        self.wp_reached = self.passed_waypoint
        P.GOAL_X += PUSH_PAST
        P.WAYPOINT_BACK += PUSH_PAST
        try:
            out = super().step(chair, table, *a, **k)
        finally:
            P.GOAL_X -= PUSH_PAST
            P.WAYPOINT_BACK -= PUSH_PAST
        # The repo's main loop has its own "chair stopped, so DONE" rule that needs wp_reached.
        # Hide it, so only at_table() can finish the task.
        self.passed_waypoint, self.wp_reached = self.wp_reached, False
        return out


class CarefulSim(Sim):
    # --lift: the trained policy rests its hands on the chair's side wings. We can't retrain it here,
    # so we add a small arm correction (IK, like reach.py) that raises both palms while it grips and
    # pushes. read() hides the correction from the policy, so it still sees the arm pose it expects.
    lift = 0.0      # meters

    def __init__(self, policy, *a, **k):
        super().__init__(policy, *a, **k)
        self.extra = np.zeros(policy.n)     # joint angles added to the arms
        self.fade = 0.0                     # 0 = off, 1 = full lift
        joints = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
        self.arms = [[policy.joint_names.index(f"{side}_{j}_joint") for j in joints] for side in ("left", "right")]

    def read(self):
        s = super().read()
        s.q = s.q - self.extra
        return s

    def lift_angles(self, q_target):
        """Which arm angles raise each palm straight up by `lift`?"""
        kin = LegKinematics.last
        m, data = kin.m, kin.d
        saved = data.qpos.copy()
        data.qpos[kin.qadr] = q_target
        mujoco.mj_kinematics(m, data)
        mujoco.mj_comPos(m, data)
        angles = np.zeros(len(q_target))
        for palm, arm in zip(kin.palms, self.arms):
            J = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, data, J, None, palm)       # how the palm moves when each joint moves
            J = J[:, self.dadr[arm]]
            up = np.array([0, 0, self.fade * self.lift])
            angles[arm] = np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), up), -0.8, 0.8)
        data.qpos[:] = saved
        mujoco.mj_kinematics(m, data)
        return angles

    def write(self, q_target, kp, kd):
        busy = not self.gantry and CarefulPlanner.last.phase in (deploy.P.GRIP, deploy.P.PUSH)
        self.fade = float(np.clip(self.fade + (1 if busy else -1) * deploy.POLICY_DT / 0.6, 0, 1))
        goal = self.lift_angles(q_target) if self.lift and self.fade else np.zeros(len(q_target))
        self.extra = 0.8 * self.extra + 0.2 * goal          # smooth, no jumps
        kin = LegKinematics.last
        super().write(np.clip(q_target + self.extra, kin.q_lo, kin.q_hi), kp, kd)

    def detections(self, kin, world, rng):
        """Drop table tags that are hidden behind the chair, the hands or the arms."""
        T_cam = self.truth()[2] @ kin.T_yaw_cam()
        T_table = deploy.T_from(deploy.quat_to_R(self.d.mocap_quat[self.table_mocap]),
                                self.d.mocap_pos[self.table_mocap])
        groups = np.array([1, 0, 0, 1, 0, 0], np.uint8)   # chair + table, and the robot's collision shapes
        torso, hit = self.m.body("robot/torso_link").id, np.array([-1], np.int32)
        out = []
        for tid, T in super().detections(kin, world, rng):
            hidden = False
            if tid in TABLE_TAGS:
                for dx in (-0.075, 0.075):
                    for dy in (-0.075, 0.075):
                        ray = (T_table @ world.floor[tid] @ [dx, dy, 0, 1])[:3] - T_cam[:3, 3]
                        dist = np.linalg.norm(ray)
                        d = mujoco.mj_ray(self.m, self.d, T_cam[:3, 3], ray / dist, groups, 1, torso, hit)
                        hidden |= 0 <= d < dist - 0.02
            if not hidden:
                out.append((tid, T))
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chair", choices=["shortcut", "training"], default="shortcut")
    ap.add_argument("--live", action="store_true", help="open a window and watch")
    ap.add_argument("--seed", type=int, default=0, help="which start position")
    ap.add_argument("--seeds", type=int, default=1, help="how many start positions to try")
    ap.add_argument("--level", type=float, default=0.0, help="0 = easy start, 1 = hardest")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--mass", type=float, help="total chair mass in kg")
    ap.add_argument("--friction", type=float, help="caster friction")
    ap.add_argument("--no-wings", action="store_true", help="remove the Shortcut's side wings")
    ap.add_argument("--fix", action="store_true", help="check the table before saying DONE")
    ap.add_argument("--lift", type=float, default=0.0, help="raise the hands this many cm (needs --fix)")
    ap.add_argument("--speed", type=float, default=0.0, help="top walking speed in m/s (0 = normal)")
    ap.add_argument("--video", help="save an mp4 (one seed)")
    ap.add_argument("--talk", action="store_true", help="print the phase every second")
    a = ap.parse_args()
    if a.lift and not a.fix:
        ap.error("--lift needs --fix")
    if not 0 <= a.lift <= 15:
        ap.error("--lift must be between 0 and 15 cm")

    deploy.SCENE_XML = build_scene(a.chair, a.mass, a.friction, a.no_wings, a.fix)
    deploy.SimBackend = CarefulSim if a.fix else Sim
    if a.fix:
        deploy.Kinematics, deploy.WorldModel = LegKinematics, CarefulWorld
        deploy.P.ChairPlanner = CarefulPlanner
        CarefulSim.lift = a.lift / 100
    Sim.live = a.live
    claimed = wins = falls = 0
    print(f"chair: {a.chair}   level: {a.level}   fix: {'ON' if a.fix else 'off'}   lift: {a.lift:g} cm   top speed: {a.speed or 'normal'}")
    try:
        for seed in range(a.seed, a.seed + a.seeds):
            args = argparse.Namespace(
                policy=os.path.join(CHAIR_REPO, "policies", "chair-push-v10.onnx"),
                tags=os.path.join(CHAIR_REPO, "deploy", "tags_sim_planned.yaml"),
                sim=True, net=None, command="planner", udp_port=9870, seed=seed, level=a.level,
                duration=a.duration, max_speed=a.speed, video=a.video, log=None)
            quiet = contextlib.nullcontext() if (a.live or a.talk) else contextlib.redirect_stdout(io.StringIO())
            with quiet:
                ok, reason = deploy.run(args)
            gap, side, yaw, moved = Sim.last.measure()
            really = gap < 0.08 and abs(side) < 0.40 and abs(yaw) < 23 and Sim.last.max_tilt < 45
            claimed += bool(ok)
            wins += really
            falls += Sim.last.max_tilt > 45
            print(f"seed {seed}: robot says {'DONE' if ok else 'not done':8s} "
                  f"really {'DONE' if really else 'NOT DONE':8s} | "
                  f"chair moved {moved:.2f} m, {gap * 100:+.0f} cm from goal, {side * 100:+.0f} cm sideways, "
                  f"turned {yaw:+.0f} deg, max robot lean {Sim.last.max_tilt:.0f} deg", flush=True)
            if Sim.last.window is not None:
                time.sleep(2)
                Sim.last.window.close()
                time.sleep(1)  # let the window finish closing
    except KeyboardInterrupt:
        print("stopped")
    finally:
        os.unlink(deploy.SCENE_XML)
    if a.seeds > 1:
        print(f"TOTAL: robot says {claimed}/{a.seeds}, really {wins}/{a.seeds}, falls {falls}")


if __name__ == "__main__":
    main()
