import matplotlib.pyplot as plt
from analyze import *

def save(name):
    plt.tight_layout()
    plt.savefig(f"plots/{name}.png")
    plt.close()
    print("saved plots/" + name + ".png")

# 1. Right knee jump, day1_walk
r = load("day1_walk.jsonl"); t = r["t"]; m = (t > 40.5) & (t < 42)
j = JOINTS.index("R knee")
plt.figure(figsize=(8, 3)); plt.plot(t[m], r["q"][m, j], ".-", label="q"); plt.plot(t[m], r["q_target"][m, j], label="q_target")
plt.title("day1_walk: R knee jump at 41.28 s"); plt.xlabel("time (s)"); plt.ylabel("rad"); plt.legend(); save("zoom_knee_jump")

# 2. Frozen gyro, day2_walk
r = load("day2_walk.jsonl"); t = r["t"]; m = (t > 7) & (t < 10)
plt.figure(figsize=(8, 3)); plt.plot(t[m], r["gyro"][m], ".-"); plt.axvspan(8.0, 8.96, alpha=0.2, color="red")
plt.title("day2_walk: gyro frozen 8.00 to 8.96 s"); plt.xlabel("time (s)"); plt.ylabel("rad/s"); plt.legend(["x", "y", "z"]); save("zoom_gyro_frozen")

# 3. Log gap, day1_push
r = load("day1_push.jsonl"); t = r["t"]
plt.figure(figsize=(8, 3)); plt.plot(t[1:], np.diff(t), ".")
plt.title("day1_push: time between log steps"); plt.xlabel("time (s)"); plt.ylabel("step (s)"); save("zoom_log_gap")

# 4. Camera tag, day1_push
plt.figure(figsize=(8, 3)); plt.plot(t, r["tag_seen"].astype(int)); plt.plot(t, r["tilt_deg"] / 17, alpha=0.5)
plt.title("day1_push: tag seen (1 = yes) and tilt (scaled)"); plt.xlabel("time (s)"); plt.legend(["tag seen", "tilt / 17 deg"]); save("zoom_tag")

# 5. Gyro z bias while standing still, both days
plt.figure(figsize=(8, 3))
for f in ["day1_walk.jsonl", "day2_stand.jsonl", "day2_walk.jsonl"]:
    r = load(f); still = (r["cmd"] == 0).all(axis=1)
    plt.hist(r["gyro"][still, 2], bins=50, alpha=0.5, label=f)
plt.title("gyro z while standing still"); plt.xlabel("rad/s"); plt.legend(); save("zoom_gyro_bias")
