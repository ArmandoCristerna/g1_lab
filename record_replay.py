"""Record an arm motion, save it to a file, and play it back. Simulator only.

Run the simulator first (with the elastic band on), then one of:
    python record_replay.py teach my_move.csv    # arms go soft for 10 s: pull a hand around with the mouse
    python record_replay.py record my_move.csv   # only listens for 10 s: run a gesture in another terminal
    python record_replay.py play my_move.csv     # play it back
    python record_replay.py play my_move.csv --speed 2 --mirror   # twice as fast, left and right swapped

The file is a plain CSV: one row every 0.02 s (50 per second), with the time and the angles of
joints 12-28 (waist + both arms). You can open it in any spreadsheet.
"""
import os
import sys
import time

import mujoco
import numpy as np

MODEL = os.path.expanduser("~/labready/src/unitree_mujoco/unitree_robots/g1/g1_29dof.xml")
NUM_MOTORS = 29
DT = 0.002                      # 500 Hz control loop, like gestures.py
RATE = 50                       # rows saved per second
SECONDS = 10                    # how long teach / record listen
JOINTS = list(range(12, 29))    # what we record: waist 12-14, left arm 15-21, right arm 22-28
ARMS = list(range(15, 29))      # the joints that go soft in teach mode

model = mujoco.MjModel.from_xml_path(MODEL)
data = mujoco.MjData(model)
jnt = [model.actuator_trnid[m, 0] for m in range(NUM_MOTORS)]          # motor number -> model joint
LOW = np.array([model.jnt_range[j][0] for j in jnt])
HIGH = np.array([model.jnt_range[j][1] for j in jnt])


def gravity_torque(q):
    """Torque each arm motor needs just to hold the arms up at pose q (same idea as reach.py)."""
    data.qpos[:] = 0
    data.qpos[3] = 1.0                  # pelvis upright
    data.qvel[:] = 0
    for m in range(NUM_MOTORS):
        data.qpos[model.jnt_qposadr[jnt[m]]] = q[m]
    mujoco.mj_forward(model, data)
    tau = np.zeros(NUM_MOTORS)
    for m in ARMS:
        tau[m] = data.qfrc_bias[model.jnt_dofadr[jnt[m]]]
    return tau


def mirror(Q):
    """Swap left and right arms. Pitch and elbow keep their sign; roll and yaw flip (mirror image)."""
    col = {m: i for i, m in enumerate(JOINTS)}
    out = Q.copy()
    flip = {1, 2, 4, 6}                 # inside an arm: 0 sh pitch, 1 sh roll, 2 sh yaw, 3 elbow, 4 wr roll, 5 wr pitch, 6 wr yaw
    for k in range(7):
        s = -1.0 if k in flip else 1.0
        out[:, col[15 + k]] = s * Q[:, col[22 + k]]
        out[:, col[22 + k]] = s * Q[:, col[15 + k]]
    out[:, col[12]] = -Q[:, col[12]]    # waist yaw and roll flip too, waist pitch stays
    out[:, col[13]] = -Q[:, col[13]]
    return out


def trim(T, Q, still=0.01):
    """Cut the boring part at the start and end where nothing moved (keeps 0.2 s around the motion)."""
    moving = np.where(np.max(np.abs(Q - Q[0]), axis=1) > still)[0]
    moving_end = np.where(np.max(np.abs(Q - Q[-1]), axis=1) > still)[0]
    if len(moving) == 0:
        return T, Q
    a = max(0, moving[0] - RATE // 5)
    b = min(len(T), moving_end[-1] + RATE // 5 + 1)
    return T[a:b] - T[a], Q[a:b]


def target_at(T, Q, t, q_rest):
    """Full 29-motor target at time t: recorded joints from the file, legs stay as they are now."""
    q = q_rest.copy()
    for i, m in enumerate(JOINTS):
        q[m] = np.interp(t, T, Q[:, i])
    return np.clip(q, LOW, HIGH)        # never ask for more than the joint limits


def save(path, rows):
    rows = np.array(rows)
    T, Q = trim(rows[:, 0] - rows[0, 0], rows[:, 1:])
    header = "t," + ",".join(f"q{m}" for m in JOINTS)
    np.savetxt(path, np.column_stack([T, Q]), delimiter=",", header=header, comments="", fmt="%.4f")
    print(f"saved {len(T)} rows ({T[-1]:.1f} s of motion) to {path}")


def load(path):
    rows = np.loadtxt(path, delimiter=",", skiprows=1)
    return rows[:, 0], rows[:, 1:]


if __name__ == "__main__":
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC
    from gestures import KP, KD, smooth

    if len(sys.argv) < 3 or sys.argv[1] not in ("teach", "record", "play"):
        print(__doc__)
        sys.exit(1)
    mode, path = sys.argv[1], sys.argv[2]
    speed = float(sys.argv[sys.argv.index("--speed") + 1]) if "--speed" in sys.argv else 1.0
    if not 0.2 <= speed <= 3.0:
        print("speed must be between 0.2 and 3")
        sys.exit(1)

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
    cmd, crc = unitree_hg_msg_dds__LowCmd_(), CRC()

    def now():
        return np.array([state.motor_state[i].q for i in range(NUM_MOTORS)])

    def send(q, kp, kd, tau, dq=np.zeros(NUM_MOTORS)):
        for i in range(NUM_MOTORS):
            m = cmd.motor_cmd[i]
            m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 1, float(q[i]), float(dq[i]), float(tau[i]), float(kp[i]), float(kd[i])
        cmd.crc = crc.Crc(cmd)
        pub.Write(cmd)

    def move(q_from, q_to, seconds):
        """Smooth move with gravity help, like reach.py."""
        t0 = time.perf_counter()
        while (t := time.perf_counter() - t0) < seconds:
            q = q_from + smooth(t / seconds) * (q_to - q_from)
            send(q, KP, KD, gravity_torque(q))
            time.sleep(DT)

    def damping():
        zero = np.zeros(NUM_MOTORS)
        for _ in range(50):
            send(zero, zero, zero, zero)
            time.sleep(DT)
        print("done: motors are in damping mode")

    q0 = now()
    if mode == "record":
        # Publishes nothing: another program (e.g. gestures.py) moves the robot, we just write it down.
        # We also listen to its commands, so we can stop when it switches to damping mode (its last step).
        stopped = False

        def on_cmd(msg):
            global stopped
            if all(msg.motor_cmd[i].kp == 0 for i in range(NUM_MOTORS)):
                stopped = True

        cmd_sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
        cmd_sub.Init(on_cmd, 10)
        print(f"RECORDING for up to {SECONDS} s: start your gesture in the other terminal now (Ctrl+C stops early)")
        rows, t0 = [], time.perf_counter()
        try:
            while (t := time.perf_counter() - t0) < SECONDS and not stopped:
                q = now()
                rows.append([t] + [q[m] for m in JOINTS])
                time.sleep(1.0 / RATE)
        except KeyboardInterrupt:
            pass
        if stopped:
            print("the other program finished (damping mode), recording stopped")
        save(path, rows)

    elif mode == "teach":
        # Arms: no spring (kp 0), only gravity help and a little damping, so they float and you can push them.
        # Legs and waist stay stiff at the start pose.
        kp, kd = KP.copy(), KD.copy()
        kp[ARMS] = 0.0
        kd[ARMS] = 0.5
        for k in (3, 2, 1):
            print(f"arms go soft in {k} ...")
            time.sleep(1.0)
        print(f"TEACH for {SECONDS} s: in MuJoCo double-click a hand, then hold Ctrl and drag with the RIGHT mouse button")
        rows, t0, n = [], time.perf_counter(), 0
        try:
            while (t := time.perf_counter() - t0) < SECONDS:
                q = now()
                send(q0, kp, kd, gravity_torque(q))
                if n % (500 // RATE) == 0:              # every 10th loop = 50 rows per second
                    rows.append([t] + [q[m] for m in JOINTS])
                    if n % 500 == 0:
                        print(f"  {SECONDS - t:.0f} s left")
                n += 1
                time.sleep(DT)
        except KeyboardInterrupt:
            pass
        save(path, rows)
        print("arms going back to the start pose")
        move(now(), q0, 1.5)
        damping()

    else:  # play
        T, Q = load(path)
        if "--mirror" in sys.argv:
            Q = mirror(Q)
        T = T / speed
        print(f"playing {path}: {T[-1]:.1f} s, speed x{speed}" + (", mirrored" if "--mirror" in sys.argv else ""))
        move(q0, target_at(T, Q, 0.0, q0), 1.5)      # go gently to the first pose
        errors, t0 = [], time.perf_counter()
        while (t := time.perf_counter() - t0) < T[-1]:
            q = target_at(T, Q, t, q0)
            dq = (target_at(T, Q, t + 0.01, q0) - target_at(T, Q, t - 0.01, q0)) / 0.02   # how fast it should move
            send(q, KP, KD, gravity_torque(q), dq)
            errors.append(np.max(np.abs(now()[JOINTS] - q[JOINTS])))
            time.sleep(DT)
        print(f"tracking error: average {np.degrees(np.mean(errors)):.1f} deg, worst {np.degrees(np.max(errors)):.1f} deg")
        move(target_at(T, Q, T[-1], q0), q0, 1.5)    # back to where we started
        damping()
