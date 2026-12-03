# G1 test data: diagnosis report

Author: Armando Cristerna
Date: 2026-12-03

## Summary
I found five problems in the G1 test logs: the left ankle stops following its target, the gyro reads wrong on day 2 (a 1 second freeze and a steady bias), the right knee has a one-step spike, and the push log is missing about 20 steps. The most serious is the left ankle, because it gets worse over time and could be a real sensor or motor fault. The team should first check the left ankle sensor and recalibrate the IMU before the next test.

## Findings

### 1. Left ankle stops following its target
- File and time: day1_walk.jsonl, from about 21 s to the end
- Evidence: after about 21 s the measured angle drops away from the target and never catches up, ending about 0.75 rad off, while the right ankle stays within 0.04 rad (plots/day1_walk_joint4.png, plots/day1_walk_joint10.png)
- Likely cause: a sensor offset, since the robot kept walking without stumbling; a weak motor is possible but less likely
- Planted, real, or not sure? Why: real, because the gap builds up gradually instead of one clean spike
- What I would check next on the robot: put both ankles at the same angle and compare the readings, then check the left ankle cable and motor temperature

### 2. Right knee reading jumps for one step
- File and time: day1_walk.jsonl, at 41.28 s
- Evidence: the knee reading jumps from 0.61 to 1.46 rad and back within one 0.02 s step, a 0.85 rad change when the joint can move at most about 0.4 rad per step; the target did not change (plots/zoom_knee_jump.png)
- Likely cause: a glitch in the sensor reading or the logger, since a real knee could not move that fast
- Planted, real, or not sure? Why: likely planted, because it is one perfect single-step spike and the robot kept walking normally
- What I would check next on the robot: plot the hip and other leg joints at 41.28 s to confirm nothing else reacted, and watch the knee reading for repeat spikes

### 3. Gyro reading freezes for about 1 second
- File and time: day2_walk.jsonl, from 8.00 to 8.96 s
- Evidence: gyro x, y and z are exactly identical for 49 steps in a row, while before and after they show normal small noise (plots/zoom_gyro_frozen.png)
- Likely cause: the robot did not go perfectly still; the sensor driver or logger repeated the same stale reading
- Planted, real, or not sure? Why: likely planted, because it starts and stops cleanly and the normal noise disappears completely
- What I would check next on the robot: check the rest of the IMU and joint logs at 8.00 to 8.96 s, and watch for repeated identical gyro values, since the walking controller would be balancing blind during a freeze

### 4. Log is missing about 20 steps
- File and time: day1_push.jsonl, at 29.98 s
- Evidence: every step is 0.02 s apart except one jump of 0.42 s, so about 20 steps are missing (plots/zoom_log_gap.png)
- Likely cause: the logger dropped data, for example from a busy computer or a network hiccup; the robot itself behaved normally
- Planted, real, or not sure? Why: not sure; the timing is steady until one single dot out of place, which could be a real hiccup or a planted gap
- What I would check next on the robot: check the logging computer's CPU load and network around that time, and scan the other logs for any step gap bigger than 0.02 s

### 5. Gyro z reads 0.164 rad/s while standing still on day 2
- File and time: day2_stand.jsonl, the whole run
- Evidence: standing still, the average gyro z is 0.164 rad/s (about 9 degrees per second), while the calm part of day1_walk (after 85 s) averages 0.003; x and y stay near 0 on both days
- Likely cause: a gyro bias, meaning the IMU was not calibrated or drifted before day 2
- Planted, real, or not sure? Why: not sure; a steady offset on one axis is a common real IMU problem, but it could also be added on purpose
- What I would check next on the robot: recalibrate the IMU, then let the robot stand still and confirm all three gyro readings average near 0; also test how the balance controller behaves with a biased gyro

## Checked and normal
- Big ankle target swings while walking (day1_walk, about 50 to 77 s): both ankles show them, so they are normal walking motion, not a fault.
- Gyro readings rising after about 9.8 s on day2_walk: the robot starts moving, so the gyro should rise.

## How I searched
- Plotted target vs measured angle for each joint and compared left with right.
- Computed tracking error for each joint with analyze.py.
- Looked for one-step jumps bigger than the joint can move.
- Checked the time between log steps for gaps bigger than 0.02 s.
- Looked for sensor values repeated many steps in a row.
- Compared the average gyro while standing still on day 1 and day 2.
- Made zoomed plots of each problem in plots/.
