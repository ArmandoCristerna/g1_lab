"""Tune a PID controller on the G1's right elbow and plot its step response. Simulator only (Week 5 Step 4).

Run the simulator with the elastic band on, then:  python pid_elbow.py 20 0 1
The three numbers are KP, KI and KD. The script saves step_KP_KI_KD.png and prints rise time, overshoot
and steady-state error.
"""
import sys
import time

import matplotlib
matplotlib.use("Agg")                    # draw to a file; no window needed
import matplotlib.pyplot as plt
import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

NUM_MOTORS = 29
ELBOW = 25                               # right elbow
DT = 0.002                               # 500 Hz
TAU_MAX = 20.0                           # N·m, below the elbow motor's limit
START, STEP = 0.2, 1.2                   # radians: hold START for 1 s, then jump to STEP
DURATION = 4.0
state = None


def on_state(msg: LowState_):
    global state
    state = msg


class PID:
    def __init__(self, kp, ki, kd):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral = 0.0

    def update(self, target, q, dq, dt):
        error = target - q
        # TODO (Week 5 Step 4): add the integral term (with the clamp described in the guide).
        # The D term uses the measured velocity -dq instead of the change in error, so it doesn't kick
        # when the target jumps.
        self.integral = float(np.clip(self.integral + error * dt, -1.0, 1.0))
        tau = self.kp * error + self.ki * self.integral - self.kd * dq
        return float(np.clip(tau, -TAU_MAX, TAU_MAX))


if __name__ == "__main__":
    kp, ki, kd = (float(v) for v in sys.argv[1:4]) if len(sys.argv) >= 4 else (20.0, 0.0, 1.0)
    ChannelFactoryInitialize(1, "lo")
    pub = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub.Init()
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)
    while state is None:
        print("waiting for rt/lowstate ... is the simulator running?")
        time.sleep(1.0)

    q_hold = np.array([state.motor_state[i].q for i in range(NUM_MOTORS)])
    pid = PID(kp, ki, kd)
    cmd, crc = unitree_hg_msg_dds__LowCmd_(), CRC()
    log = []
    t0 = time.perf_counter()
    while (t := time.perf_counter() - t0) < DURATION:
        target = START if t < 1.0 else STEP
        q, dq = state.motor_state[ELBOW].q, state.motor_state[ELBOW].dq
        tau = pid.update(target, q, dq, DT)
        for i in range(NUM_MOTORS):
            m = cmd.motor_cmd[i]
            if i == ELBOW:                     # torque only: the motor's own PD is off, our PID decides
                m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 1, 0.0, 0.0, tau, 0.0, 0.0
            else:                              # every other joint holds still
                m.mode, m.q, m.dq, m.tau, m.kp, m.kd = 1, float(q_hold[i]), 0.0, 0.0, 40.0, 1.0
        cmd.crc = crc.Crc(cmd)
        pub.Write(cmd)
        log.append((t, target, q, tau))
        time.sleep(DT)
    for i in range(NUM_MOTORS):                # damping mode at the end
        m = cmd.motor_cmd[i]
        m.q, m.dq, m.tau, m.kp, m.kd = 0.0, 0.0, 0.0, 0.0, 1.0
    cmd.crc = crc.Crc(cmd)
    for _ in range(50):
        pub.Write(cmd)
        time.sleep(DT)

    t, target, q, tau = np.array(log).T
    after = t >= 1.0
    ts, qs = t[after] - 1.0, q[after]
    size = STEP - START
    rise = ts[np.argmax(qs >= START + 0.9 * size)] if (qs >= START + 0.9 * size).any() else float("nan")
    overshoot = max(0.0, (qs.max() - STEP) / size * 100)
    sse = STEP - qs[ts > DURATION - 1.5].mean()
    print(f"KP={kp:g} KI={ki:g} KD={kd:g}: rise time {rise:.2f} s, overshoot {overshoot:.0f} %, "
          f"steady-state error {np.degrees(sse):+.1f} deg")

    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    a1.plot(t, target, "--", label="target")
    a1.plot(t, q, label="elbow angle")
    a1.set_ylabel("rad")
    a1.legend()
    a1.set_title(f"Right elbow step response, KP={kp:g} KI={ki:g} KD={kd:g}")
    a2.plot(t, tau)
    a2.set_ylabel("torque (N·m)")
    a2.set_xlabel("time (s)")
    out = f"step_{kp:g}_{ki:g}_{kd:g}.png"
    fig.savefig(out, dpi=100)
    print("saved", out)
