"""Week 6 starter: load the G1 recordings and look at them (Robotics Foundations, Week 6).

    python analyze.py                 # summary of every run, and plots in plots/
Unzip week-6-data.zip in this folder first, so the files are in week6_data/.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = "week6_data"
JOINTS = ["L hip pitch", "L hip roll", "L hip yaw", "L knee", "L ankle pitch", "L ankle roll",
          "R hip pitch", "R hip roll", "R hip yaw", "R knee", "R ankle pitch", "R ankle roll",
          "waist yaw", "waist roll", "waist pitch",
          "L shoulder pitch", "L shoulder roll", "L shoulder yaw", "L elbow", "L wrist roll", "L wrist pitch", "L wrist yaw",
          "R shoulder pitch", "R shoulder roll", "R shoulder yaw", "R elbow", "R wrist roll", "R wrist pitch", "R wrist yaw"]


def load(name):
    """One run as a dict of NumPy arrays: run["q"] has shape (rows, 29), run["t"] shape (rows,), ..."""
    rows = [json.loads(line) for line in open(os.path.join(DATA, name))]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def summary(name, run):
    t = run["t"]
    print(f"\n{name}: {len(t)} rows, {t[-1]:.1f} s")
    print(f"  max tilt {run['tilt_deg'].max():.1f} deg at t = {t[run['tilt_deg'].argmax()]:.2f} s")
    err = run["q_target"] - run["q"]
    rms = np.sqrt((err ** 2).mean(axis=0))
    worst = np.argsort(rms)[::-1][:3]
    print("  worst tracking (RMS of q_target - q):", ", ".join(f"{JOINTS[i]} {rms[i]:.2f} rad" for i in worst))
    # TODO (Week 6): add your own checks here. Ideas in the guide: time steps, jumps, frozen sensors, bias.
    dt = np.diff(t)
    gaps = np.flatnonzero(dt > 0.03)
    print(f"  time step: min {dt.min():.3f} s, max {dt.max():.3f} s, {len(gaps)} gaps")
    for i in gaps[:5]:
        print(f"    gap of {dt[i]:.2f} s at t = {t[i]:.2f} s")
    steps = np.abs(np.diff(run["q"], axis=0))
    for j in np.flatnonzero(steps.max(axis=0) > 0.4):
        k = steps[:, j].argmax()
        print(f"  JUMP {JOINTS[j]}: {steps[k, j]:.2f} rad in one step at t = {t[k]:.2f} s")
    same = np.flatnonzero((np.diff(run["gyro"], axis=0) == 0).all(axis=1))
    if len(same):
        print(f"  gyro frozen in {len(same)} steps, between t = {t[same[0]]:.2f} and {t[same[-1]]:.2f} s")
    still = (run["cmd"] == 0).all(axis=1)
    if still.any():
        print("  gyro mean while standing still:", np.round(run["gyro"][still].mean(axis=0), 3))
    if "tag_seen" in run:
        print(f"  tag seen {run['tag_seen'].mean() * 100:.0f} % of the time")


def plot_run(name, run):
    os.makedirs("plots", exist_ok=True)
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
    ax[0].plot(run["t"], run["cmd"])
    ax[0].set_ylabel("command")
    ax[0].legend(["forward", "sideways", "turn"], loc="upper right")
    ax[1].plot(run["t"], run["tilt_deg"])
    ax[1].set_ylabel("tilt (deg)")
    ax[2].plot(run["t"], run["gyro"])
    ax[2].set_ylabel("gyro (rad/s)")
    ax[2].legend(["x", "y", "z"], loc="upper right")
    ax[2].set_xlabel("time (s)")
    fig.suptitle(name)
    out = os.path.join("plots", name.replace(".jsonl", ".png"))
    fig.savefig(out, dpi=90)
    plt.close(fig)
    print("  saved", out)


def plot_joint(name, run, i):
    """Target and measured angle of joint i (motor index) over time."""
    os.makedirs("plots", exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(run["t"], run["q_target"][:, i], label="q_target")
    ax.plot(run["t"], run["q"][:, i], label="q")
    ax.set_title(f"{name}: {JOINTS[i]}")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("rad")
    ax.legend()
    out = os.path.join("plots", f"{name.replace('.jsonl', '')}_joint{i}.png")
    fig.savefig(out, dpi=90)
    plt.close(fig)
    print("  saved", out)


if __name__ == "__main__":
    for name in sorted(os.listdir(DATA)):
        if name.endswith(".jsonl"):
            run = load(name)
            summary(name, run)
            plot_run(name, run)
