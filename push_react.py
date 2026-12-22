"""React to a push using the IMU (the G1's balance sensor in the pelvis). Simulator only.

Run the simulator first (with the elastic band on), then:
    python push_react.py watch     # just print what the IMU feels: lean forward / right and spin speed. Moves nothing
    python push_react.py           # react: lean the waist against the push and throw the arms out, like a person
Push the robot with the mouse in MuJoCo: double-click the pelvis, hold Ctrl, drag with the RIGHT mouse button.
Ctrl+C to stop: the arms go back home, then damping mode.

The IMU gives a quaternion (which way the pelvis points) and a gyroscope (how fast it is turning).
From the quaternion we get two angles: pitch (+ = leaning forward) and roll (+ = leaning to the right).
"""
import sys
import time

import numpy as np

NUM_MOTORS = 29
DT = 0.002
WAIST_ROLL, WAIST_PITCH = 13, 14
L_SH_PITCH, L_SH_ROLL, L_ELBOW = 15, 16, 18
R_SH_PITCH, R_SH_ROLL, R_ELBOW = 22, 23, 25

TRIGGER = np.radians(6)        # a lean bigger than this (from the start lean) counts as a push
CALM_LEAN = np.radians(3)      # leans smaller than this count as "upright" when printing
CALM_SPIN = 0.4                # ready for the next push when the IMU spins slower than this (rad/s) ...
CALM_TIME = 1.5                # ... for this many seconds in a row
MAX_WAIT = 6.0                 # never wait longer than this: then take the current pose as "upright" anyway
WAIST_BACK = 0.3               # how far (rad) the waist leans against the push
# The reflex is a short fixed move: (seconds, how much of the reaction pose). Fast out, hold, slow back.
REFLEX = [(0.25, 1.0), (0.8, 1.0), (0.8, 0.0)]

# Arm poses (found with the model, g1_29dof.xml): arms straight forward, and arms straight out to the sides.
ARMS_FORWARD = {L_SH_PITCH: -1.4, L_ELBOW: 1.4, R_SH_PITCH: -1.4, R_ELBOW: 1.4}
ARMS_OUT = {L_SH_ROLL: 1.4, L_ELBOW: 1.5, R_SH_ROLL: -1.4, R_ELBOW: 1.5}


def lean_angles(quat):
    """IMU quaternion (w, x, y, z) -> (pitch, roll) in radians. pitch + = forward, roll + = to the right."""
    w, x, y, z = quat
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    return pitch, roll


def reaction_pose(q_rest, direction):
    """Joint targets for a push in this direction: FORWARD, BACKWARD, LEFT or RIGHT (= which way it leans)."""
    q = q_rest.copy()
    if direction in ("FORWARD", "BACKWARD"):
        arms = ARMS_FORWARD                                     # arms forward, like catching yourself
        q[WAIST_PITCH] += -WAIST_BACK if direction == "FORWARD" else WAIST_BACK   # lean against it
    else:
        arms = ARMS_OUT                                         # arms out, like a tightrope walker
        q[WAIST_ROLL] += -WAIST_BACK if direction == "RIGHT" else WAIST_BACK
    for j, angle in arms.items():
        q[j] = angle
    return q


def biggest(pitch, roll):
    """Which way is the robot leaning the most?"""
    if abs(pitch) >= abs(roll):
        return "FORWARD" if pitch > 0 else "BACKWARD"
    return "RIGHT" if roll > 0 else "LEFT"


def smooth(s):
    """0 -> 1 with a gentle start and stop (same as gestures.py)."""
    return s * s * (3 - 2 * s)


class Reflex:
    """Watches the IMU. On a push it plays one short reaction, then waits until the robot is calm again."""

    def __init__(self, q_rest, quat0):
        self.q_rest = q_rest.copy()
        self.pitch0, self.roll0 = lean_angles(quat0)    # the start lean counts as "upright"
        self.mode = "READY"                             # READY -> REACTING -> SETTLING -> READY
        self.t_start = 0.0
        self.q_push = q_rest.copy()
        self.direction = None

    def step(self, quat, gyro, t):
        """Give it the IMU reading and the time (s). Returns joint targets, lean forward, lean right."""
        pitch, roll = lean_angles(quat)
        pitch, roll = pitch - self.pitch0, roll - self.roll0
        q = self.q_rest
        if self.mode == "READY" and max(abs(pitch), abs(roll)) > TRIGGER:
            self.mode, self.t_start = "REACTING", t
            self.direction = biggest(pitch, roll)
            self.q_push = reaction_pose(self.q_rest, self.direction)
        if self.mode == "REACTING":
            k, level, tk = t - self.t_start, 0.0, 0.0
            for seconds, goal in REFLEX:                # where are we in the fixed reflex move?
                if k < tk + seconds:
                    s = smooth((k - tk) / seconds)
                    level = level + s * (goal - level)
                    break
                tk, level = tk + seconds, goal
            else:
                self.mode, self.t_start, self.t_wait = "SETTLING", t, t
            q = self.q_rest + level * (self.q_push - self.q_rest)
        elif self.mode == "SETTLING":
            if t - self.t_wait > MAX_WAIT:
                self.t_start = t - CALM_TIME - 1        # waited long enough: count as calm
            elif np.linalg.norm(gyro[:2]) > CALM_SPIN:  # gyro x, y = tipping; z = turning in place (ignored)
                self.t_start = t                        # still swinging: start the calm clock again
            if t - self.t_start > CALM_TIME:
                self.mode = "READY"
                self.pitch0, self.roll0 = lean_angles(quat)   # wherever it hangs now is the new "upright"
        return q.copy(), pitch, roll


def describe(pitch, roll):
    words = []
    if abs(pitch) > CALM_LEAN:
        words.append("FORWARD" if pitch > 0 else "BACKWARD")
    if abs(roll) > CALM_LEAN:
        words.append("RIGHT" if roll > 0 else "LEFT")
    return " + ".join(words) or "upright"


if __name__ == "__main__":
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC
    from gestures import KP, KD
    from record_replay import gravity_torque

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

    def quat():
        return np.array(state.imu_state.quaternion)

    if len(sys.argv) > 1 and sys.argv[1] == "watch":
        p0, r0 = lean_angles(quat())
        print("watching the IMU (Ctrl+C to stop). Push the robot with the mouse.")
        try:
            while True:
                p, r = lean_angles(quat())
                g = np.array(state.imu_state.gyroscope)
                p, r = p - p0, r - r0
                print(f"lean forward {np.degrees(p):6.1f} deg   lean right {np.degrees(r):6.1f} deg   "
                      f"spin {np.linalg.norm(g):5.2f} rad/s   -> {describe(p, r)}")
                time.sleep(0.2)
        except KeyboardInterrupt:
            print("stopped")
        sys.exit(0)

    cmd, crc = unitree_hg_msg_dds__LowCmd_(), CRC()

    def send(q, kp, kd, tau):
        for i in range(NUM_MOTORS):
            m = cmd.motor_cmd[i]
            m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 1, float(q[i]), 0.0, float(tau[i]), float(kp[i]), float(kd[i])
        cmd.crc = crc.Crc(cmd)
        pub.Write(cmd)

    q_start = np.array([state.motor_state[i].q for i in range(NUM_MOTORS)])
    q0 = q_start.copy()
    q0[12:29] = 0.0                     # home: waist straight, upper arms down, forearms forward (legs stay)
    print("moving to the home pose, then holding still for 3 s ...")
    t1 = time.perf_counter()
    while (t := time.perf_counter() - t1) < 5.0:
        q = q_start + smooth(min(t / 2.0, 1.0)) * (q0 - q_start)     # 2 s move, then 3 s hold
        send(q, KP, KD, gravity_torque(q))
        time.sleep(DT)
    reflex = Reflex(q0, quat())
    print("ready: push the robot with the mouse (Ctrl+C to stop)")
    t0, was, q, last_print = time.perf_counter(), "READY", q0, 0.0
    try:
        while True:
            gyro = np.array(state.imu_state.gyroscope)
            q, pitch, roll = reflex.step(quat(), gyro, time.perf_counter() - t0)
            if reflex.mode == "SETTLING" and time.perf_counter() - last_print > 1.0:
                print(f"    still swinging: tipping {np.linalg.norm(gyro[:2]):.2f} rad/s (needs < {CALM_SPIN}), "
                      f"turning {gyro[2]:.2f} rad/s")
                last_print = time.perf_counter()
            send(q, KP, KD, gravity_torque(q))
            if reflex.mode != was:                      # print only when something changes
                if reflex.mode == "REACTING":
                    print(f"PUSH! leaning {reflex.direction}: forward {np.degrees(pitch):.1f} deg, "
                          f"right {np.degrees(roll):.1f} deg")
                elif reflex.mode == "SETTLING":
                    print("  reflex done. Waiting for the swinging to stop (or press Backspace in MuJoCo) ...")
                else:
                    print("  ready for the next push")
                was = reflex.mode
            time.sleep(DT)
    except KeyboardInterrupt:
        pass
    print("going back home")
    q_from, t1 = q.copy(), time.perf_counter()
    while (t := time.perf_counter() - t1) < 1.5:
        q = q_from + smooth(t / 1.5) * (q0 - q_from)
        send(q, KP, KD, gravity_torque(q))
        time.sleep(DT)
    zero = np.zeros(NUM_MOTORS)
    for _ in range(50):
        send(zero, zero, zero, zero)
        time.sleep(DT)
    print("done: motors are in damping mode")
