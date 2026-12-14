"""
localization.py
===============
Member 2 - Localization & State Estimation (Section 3.7.1)

Input : processed_sensor_data.csv   (output of Member 1 / signal_processing)
Output: estimated robot (exoskeleton) state, plots, CSV and a summary

Pipeline
--------
1. Joint Angle Estimation       -> 2-state Kalman filter per joint (encoder angle + motor speed)
                                   + IMU cross-check of the knee angle
2. Body Orientation Estimation  -> pelvis pitch, thigh pitch, shank pitch (from IMUs + joint angles)
3. Foot Position (Fwd Kinem.)   -> planar 2-link leg model (hip -> knee -> ankle) in the sagittal plane
4. Gait Phase Detection         -> stance / swing from foot pressure (+ heel/flat/push-off sub-phases)
5. Plots + saved results

Conventions (same as Member 1's simulation)
-------------------------------------------
* Angles in radians, time in seconds, sagittal plane only.
* hip  : thigh flexion relative to the pelvis (+ = thigh swings forward)
* knee : knee flexion (+ = shank folds backward)
* thigh_pitch = pelvis_pitch + hip
* shank_pitch = pelvis_pitch + hip - knee      (this is what the shank IMU measures)
* Foot position is expressed in the hip frame: x forward, z up (so the foot is at z < 0).

Run:  python localization.py [path/to/processed_sensor_data.csv]
"""

import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass
class Config:
    # --- robot parameters (REPLACE with the real exoskeleton dimensions) ---
    gear_ratio: float = 100.0      # same value used by Member 1 (motor speed = 100 * joint speed)
    thigh_length: float = 0.40     # m  (hip -> knee)    ASSUMED
    shank_length: float = 0.40     # m  (knee -> ankle)  ASSUMED
    foot_height: float = 0.08      # m  (ankle -> sole)  ASSUMED

    # --- Kalman filter tuning ---
    sigma_angle: float = 0.032     # rad    encoder noise left after Member 1's filter (~1.86 deg RMSE)
    sigma_speed: float = 0.094     # rad/s  motor-speed noise after filter (9.4 rad/s / gear ratio)
    sigma_accel: float = 4.0       # rad/s^2 process noise (how fast joint speed may change)

    # --- IMU / encoder fusion for the knee ---
    knee_imu_weight: float = 0.25  # 0 = encoder only, 1 = IMU-derived knee only

    # --- gait phase detection (foot pressure, normalised 0..1) ---
    p_on: float = 0.15             # total pressure above this  -> foot loaded
    p_off: float = 0.09            # total pressure below this  -> foot unloaded (hysteresis)
    contact_thr: float = 0.12      # per-sensor threshold for heel / forefoot contact
    min_phase_time: float = 0.12   # s  ignore stance/swing segments shorter than this


# --------------------------------------------------------------------------
# 0. Data loading
# --------------------------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path)
    t = df["time_s"].to_numpy()
    dt = float(np.median(np.diff(t)))
    return df, t, dt


# --------------------------------------------------------------------------
# 1. Joint angle estimation
# --------------------------------------------------------------------------
class JointKalmanFilter:
    """
    2-state Kalman filter  x = [angle, angular_velocity]
        prediction : constant-velocity model, random acceleration noise
        update 1   : encoder angle           z1 = angle
        update 2   : motor speed / gear ratio z2 = angular_velocity
    Causal (uses only past samples), so it can run in real time on the robot.
    """

    def __init__(self, dt, sigma_angle, sigma_speed, sigma_accel):
        self.F = np.array([[1.0, dt], [0.0, 1.0]])
        self.Q = sigma_accel ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2],
                                              [dt ** 3 / 2, dt ** 2]])
        self.H = np.eye(2)
        self.R = np.diag([sigma_angle ** 2, sigma_speed ** 2])

    def run(self, angle_meas, speed_meas):
        n = len(angle_meas)
        x = np.array([angle_meas[0], speed_meas[0]])
        P = np.diag([self.R[0, 0], self.R[1, 1]])
        out = np.zeros((n, 2))
        out[0] = x
        I = np.eye(2)
        for k in range(1, n):
            # predict
            x = self.F @ x
            P = self.F @ P @ self.F.T + self.Q
            # update (both measurements at once)
            z = np.array([angle_meas[k], speed_meas[k]])
            S = self.H @ P @ self.H.T + self.R
            K = P @ self.H.T @ np.linalg.inv(S)
            x = x + K @ (z - self.H @ x)
            P = (I - K @ self.H) @ P
            out[k] = x
        return out[:, 0], out[:, 1]


def estimate_joint_angles(df, dt, cfg):
    """Return dict with estimated angle / velocity for each joint + encoder-only reference."""
    joints = ["left_hip", "left_knee", "right_hip", "right_knee"]
    kf = JointKalmanFilter(dt, cfg.sigma_angle, cfg.sigma_speed, cfg.sigma_accel)
    est = {}
    for j in joints:
        q_enc = df[f"{j}_rad"].to_numpy()
        w_joint = df[f"{j}_motor_speed_rad_s"].to_numpy() / cfg.gear_ratio  # motor -> joint side
        q_hat, dq_hat = kf.run(q_enc, w_joint)
        est[j] = {"q_enc": q_enc, "q": q_hat, "dq": dq_hat, "dq_motor": w_joint}
    return est


def knee_from_imu(df):
    """Knee angle implied by the IMUs:  knee = pelvis + hip - shank."""
    return {
        "left_knee": df["pelvis_pitch_rad"] + df["left_hip_rad"] - df["left_shank_pitch_rad"],
        "right_knee": df["pelvis_pitch_rad"] + df["right_hip_rad"] - df["right_shank_pitch_rad"],
    }


def fuse_knee_with_imu(est, df, cfg):
    """Blend the Kalman knee estimate with the IMU-derived knee angle (sensor redundancy)."""
    imu_knee = knee_from_imu(df)
    for side in ("left", "right"):
        key = f"{side}_knee"
        q_imu = imu_knee[key].to_numpy()
        est[key]["q_imu"] = q_imu
        est[key]["q_fused"] = (1 - cfg.knee_imu_weight) * est[key]["q"] + cfg.knee_imu_weight * q_imu
    for key in ("left_hip", "right_hip"):
        est[key]["q_fused"] = est[key]["q"]
    return est


# --------------------------------------------------------------------------
# 2. Body orientation estimation
# --------------------------------------------------------------------------
def estimate_body_orientation(df, est, dt):
    """Pelvis / thigh / shank pitch angles (sagittal plane) and the pelvis pitch rate."""
    pelvis = df["pelvis_pitch_rad"].to_numpy()
    ori = {
        "pelvis_pitch": pelvis,
        "pelvis_pitch_rate": np.gradient(pelvis, dt),
        "left_thigh_pitch": pelvis + est["left_hip"]["q_fused"],
        "right_thigh_pitch": pelvis + est["right_hip"]["q_fused"],
        "left_shank_pitch": df["left_shank_pitch_rad"].to_numpy(),
        "right_shank_pitch": df["right_shank_pitch_rad"].to_numpy(),
    }
    return ori


# --------------------------------------------------------------------------
# 3. Foot position using forward kinematics
# --------------------------------------------------------------------------
def forward_kinematics(hip, knee, pelvis, cfg):
    """
    Planar 2-link FK in the hip frame (x forward, z up).
        thigh angle  th1 = pelvis + hip           (measured from the vertical, + forward)
        shank angle  th2 = pelvis + hip - knee
        knee  = (  L1 sin th1,  -L1 cos th1 )
        ankle = knee + ( L2 sin th2, -L2 cos th2 )
        sole  = ankle + ( 0, -foot_height )       (foot kept flat - ankle angle not measured)
    Returns dict of arrays: knee_x/z, ankle_x/z, foot_x/z
    """
    th1 = pelvis + hip
    th2 = pelvis + hip - knee
    kx = cfg.thigh_length * np.sin(th1)
    kz = -cfg.thigh_length * np.cos(th1)
    ax = kx + cfg.shank_length * np.sin(th2)
    az = kz - cfg.shank_length * np.cos(th2)
    return {"knee_x": kx, "knee_z": kz, "ankle_x": ax, "ankle_z": az,
            "foot_x": ax, "foot_z": az - cfg.foot_height}


def estimate_foot_positions(est, ori, cfg):
    pelvis = ori["pelvis_pitch"]
    left = forward_kinematics(est["left_hip"]["q_fused"], est["left_knee"]["q_fused"], pelvis, cfg)
    right = forward_kinematics(est["right_hip"]["q_fused"], est["right_knee"]["q_fused"], pelvis, cfg)
    return {"left": left, "right": right}


# --------------------------------------------------------------------------
# 4. Gait phase detection (stance / swing)
# --------------------------------------------------------------------------
def _hysteresis(signal, on, off, init=False):
    state = np.zeros(len(signal), dtype=bool)
    s = init
    for k, v in enumerate(signal):
        if not s and v > on:
            s = True
        elif s and v < off:
            s = False
        state[k] = s
    return state


def _remove_short_segments(state, min_len):
    """Flip any run shorter than min_len samples (fills pressure dropouts / spikes)."""
    state = state.copy()
    changed = True
    while changed:
        changed = False
        edges = np.flatnonzero(np.diff(state.astype(int))) + 1
        bounds = np.concatenate(([0], edges, [len(state)]))
        for a, b in zip(bounds[:-1], bounds[1:]):
            if (b - a) < min_len and a > 0 and b < len(state):   # keep first/last run
                state[a:b] = ~state[a:b]
                changed = True
                break
    return state


def detect_gait_phase(heel, fore, dt, cfg):
    """
    Returns
      stance : bool array, True = stance, False = swing
      sub    : int array, 0 swing | 1 heel strike / loading | 2 foot flat | 3 push-off (toe-off)
    """
    total = heel + fore
    stance = _hysteresis(total, cfg.p_on, cfg.p_off)
    stance = _remove_short_segments(stance, int(round(cfg.min_phase_time / dt)))

    h = heel > cfg.contact_thr
    f = fore > cfg.contact_thr
    sub = np.zeros(len(stance), dtype=int)
    sub[stance & ~f] = 1          # only heel (or neither, e.g. the brief mid-stance dip) -> loading
    sub[stance & h & f] = 2       # both -> flat foot
    sub[stance & f & ~h] = 3      # only forefoot -> push-off
    # fill tiny dropouts inside stance (e.g. the brief "dip" when load moves heel -> forefoot)
    for k in range(1, len(sub)):
        if stance[k] and not h[k] and not f[k]:
            sub[k] = 2 if sub[k - 1] in (1, 2) else sub[k - 1]
    return stance, sub


def gait_events(stance, t):
    """Heel-strike (swing->stance) and toe-off (stance->swing) times."""
    d = np.diff(stance.astype(int))
    return t[1:][d == 1], t[1:][d == -1]


def gait_metrics(stance_l, stance_r, t, dt):
    hs_l, to_l = gait_events(stance_l, t)
    hs_r, to_r = gait_events(stance_r, t)
    m = {}
    for side, hs in (("left", hs_l), ("right", hs_r)):
        if len(hs) > 1:
            m[f"{side}_stride_time_s"] = float(np.mean(np.diff(hs)))
    st = (stance_l.mean() + stance_r.mean()) / 2
    m["stance_percent"] = 100 * st
    m["swing_percent"] = 100 * (1 - st)
    m["double_support_percent"] = 100 * float(np.mean(stance_l & stance_r))
    if "left_stride_time_s" in m:
        m["cadence_steps_per_min"] = 2 * 60 / m["left_stride_time_s"]
    m["left_heel_strikes"] = len(hs_l)
    m["right_heel_strikes"] = len(hs_r)
    return m, (hs_l, to_l, hs_r, to_r)


# --------------------------------------------------------------------------
# 5. Evaluation helpers + plots
# --------------------------------------------------------------------------
def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def _shade_stance(ax, t, stance, color):
    d = np.diff(np.concatenate(([0], stance.astype(int), [0])))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color=color, alpha=0.15, lw=0)


def plot_joint_angles(t, est, out):
    fig, axs = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    names = {"left_hip": "Left Hip", "left_knee": "Left Knee",
             "right_hip": "Right Hip", "right_knee": "Right Knee"}
    for ax, (k, title) in zip(axs.ravel(), names.items()):
        ax.plot(t, np.rad2deg(est[k]["q_enc"]), color="gray", alpha=0.6, label="Filtered encoder (Member 1)")
        ax.plot(t, np.rad2deg(est[k]["q_fused"]), color="tab:blue", lw=2, label="Estimated angle")
        ax.set_title(title)
        ax.set_ylabel("Angle (deg)")
        ax.grid(alpha=0.3)
    for ax in axs[1]:
        ax.set_xlabel("Time (s)")
    axs[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Joint Angle Estimation")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_joint_velocity(t, est, out):
    fig, axs = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    names = {"left_hip": "Left Hip", "left_knee": "Left Knee",
             "right_hip": "Right Hip", "right_knee": "Right Knee"}
    for ax, (k, title) in zip(axs.ravel(), names.items()):
        ax.plot(t, est[k]["dq_motor"], color="gray", alpha=0.6, label="Motor speed / gear ratio")
        ax.plot(t, est[k]["dq"], color="tab:red", lw=2, label="Estimated velocity")
        ax.set_title(title)
        ax.set_ylabel("Velocity (rad/s)")
        ax.grid(alpha=0.3)
    for ax in axs[1]:
        ax.set_xlabel("Time (s)")
    axs[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Joint Velocity Estimation")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_knee_fusion(t, est, out):
    fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, k, title in zip(axs, ("left_knee", "right_knee"), ("Left Knee", "Right Knee")):
        ax.plot(t, np.rad2deg(est[k]["q"]), label="Encoder + motor-speed Kalman estimate")
        ax.plot(t, np.rad2deg(est[k]["q_imu"]), alpha=0.7, label="IMU-derived (pelvis + hip - shank)")
        ax.plot(t, np.rad2deg(est[k]["q_fused"]), "k--", label="Fused knee angle")
        ax.set_title(title)
        ax.set_ylabel("Angle (deg)")
        ax.grid(alpha=0.3)
    axs[-1].set_xlabel("Time (s)")
    axs[0].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_orientation(t, ori, out):
    fig, axs = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axs[0].plot(t, np.rad2deg(ori["pelvis_pitch"]), color="tab:purple", lw=2)
    axs[0].set_title("Body (Pelvis) Pitch Orientation")
    axs[0].set_ylabel("Pitch (deg)")
    axs[0].grid(alpha=0.3)
    axs[1].plot(t, np.rad2deg(ori["left_thigh_pitch"]), label="Left thigh")
    axs[1].plot(t, np.rad2deg(ori["right_thigh_pitch"]), label="Right thigh")
    axs[1].plot(t, np.rad2deg(ori["left_shank_pitch"]), "--", label="Left shank")
    axs[1].plot(t, np.rad2deg(ori["right_shank_pitch"]), "--", label="Right shank")
    axs[1].set_title("Leg Segment Orientation (from vertical)")
    axs[1].set_xlabel("Time (s)")
    axs[1].set_ylabel("Pitch (deg)")
    axs[1].legend(ncol=4, fontsize=8)
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_foot_positions(t, foot, out):
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    # time series
    for side, c in (("left", "tab:blue"), ("right", "tab:orange")):
        axs[0].plot(t, foot[side]["foot_x"], color=c, label=f"{side} foot x (forward)")
        axs[0].plot(t, foot[side]["foot_z"], color=c, ls="--", label=f"{side} foot z (height)")
    axs[0].set_title("Foot Position in Hip Frame (Forward Kinematics)")
    axs[0].set_xlabel("Time (s)")
    axs[0].set_ylabel("Position (m)")
    axs[0].legend(fontsize=8, ncol=2)
    axs[0].grid(alpha=0.3)
    # x-z path
    for side, c in (("left", "tab:blue"), ("right", "tab:orange")):
        axs[1].plot(foot[side]["foot_x"], foot[side]["foot_z"], color=c, label=f"{side} foot")
        axs[1].plot(foot[side]["foot_x"][0], foot[side]["foot_z"][0], "o", color=c)
    axs[1].plot(0, 0, "k^", ms=10, label="hip")
    axs[1].set_title("Foot Path (x-z plane)")
    axs[1].set_xlabel("x forward (m)")
    axs[1].set_ylabel("z (m)")
    axs[1].axis("equal")
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_stick_figure(est, ori, foot, cfg, out, frames=6, t=None):
    """Leg pose snapshots (stick figure) over one gait cycle."""
    fig, ax = plt.subplots(figsize=(10, 6))
    n = len(est["left_hip"]["q"])
    idx = np.linspace(0, min(n - 1, int(2.0 / (t[1] - t[0]))), frames).astype(int)  # first ~2 s = 1 cycle
    for i_f, k in enumerate(idx):
        ox = i_f * 0.35   # shift each snapshot to the right
        for side, c in (("left", "tab:blue"), ("right", "tab:orange")):
            f = foot[side]
            xs = [ox, ox + f["knee_x"][k], ox + f["ankle_x"][k]]
            zs = [0, f["knee_z"][k], f["ankle_z"][k]]
            ax.plot(xs, zs, "-o", color=c, lw=2, label=side if i_f == 0 else None)
        ax.text(ox, 0.05, f"t={t[k]:.2f}s", ha="center", fontsize=8)
    ax.set_title("Estimated Leg Pose - Stick Figure Snapshots (1 gait cycle)")
    ax.set_xlabel("x (m, snapshots shifted for clarity)")
    ax.set_ylabel("z (m)")
    ax.axis("equal")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_gait_phase(t, df, st_l, st_r, sub_l, sub_r, events, out):
    hs_l, to_l, hs_r, to_r = events
    fig, axs = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    # left / right pressure + stance shading
    for ax, side, st, hs, to, c in ((axs[0], "left", st_l, hs_l, to_l, "tab:blue"),
                                    (axs[1], "right", st_r, hs_r, to_r, "tab:orange")):
        ax.plot(t, df[f"{side}_heel_pressure"], label="heel", color="tab:red")
        ax.plot(t, df[f"{side}_forefoot_pressure"], label="forefoot", color="tab:green")
        _shade_stance(ax, t, st, c)
        for x in hs:
            ax.axvline(x, color="k", ls=":", lw=1)
        for x in to:
            ax.axvline(x, color="gray", ls="--", lw=1)
        ax.set_ylabel("Pressure (norm.)")
        ax.set_title(f"{side.capitalize()} foot - shaded = STANCE, dotted = heel strike, dashed = toe off")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
    # timeline
    axs[2].step(t, st_l.astype(int) + 2.5, where="post", color="tab:blue", label="Left (1 = stance)")
    axs[2].step(t, st_r.astype(int) + 0.0, where="post", color="tab:orange", label="Right (1 = stance)")
    axs[2].fill_between(t, 2.5, 2.5 + st_l, step="post", color="tab:blue", alpha=0.25)
    axs[2].fill_between(t, 0, st_r, step="post", color="tab:orange", alpha=0.25)
    axs[2].set_yticks([0.5, 3.0])
    axs[2].set_yticklabels(["Right", "Left"])
    axs[2].set_title("Gait Phase Timeline (Stance / Swing)")
    axs[2].set_xlabel("Time (s)")
    axs[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(csv_path="processed_sensor_data.csv", out_dir="localization_results"):
    cfg = Config()
    os.makedirs(out_dir, exist_ok=True)

    df, t, dt = load_data(csv_path)
    print(f"Loaded {len(df)} samples, dt = {dt:.3f} s ({1 / dt:.0f} Hz)")

    # 1. joint angles
    est = estimate_joint_angles(df, dt, cfg)
    est = fuse_knee_with_imu(est, df, cfg)

    # 2. orientation
    ori = estimate_body_orientation(df, est, dt)

    # 3. foot positions
    foot = estimate_foot_positions(est, ori, cfg)

    # 4. gait phase
    st_l, sub_l = detect_gait_phase(df["left_heel_pressure"].to_numpy(),
                                    df["left_forefoot_pressure"].to_numpy(), dt, cfg)
    st_r, sub_r = detect_gait_phase(df["right_heel_pressure"].to_numpy(),
                                    df["right_forefoot_pressure"].to_numpy(), dt, cfg)
    metrics, events = gait_metrics(st_l, st_r, t, dt)

    # ---- checks / summary ----
    print("\n=== Joint angle estimation ===")
    for k in ("left_hip", "left_knee", "right_hip", "right_knee"):
        d_num = np.gradient(est[k]["q_enc"], dt)
        print(f"{k:11s} | est-vs-encoder RMS diff: {np.rad2deg(rmse(est[k]['q'], est[k]['q_enc'])):.2f} deg"
              f" | velocity: KF vs motor-speed RMS diff: {rmse(est[k]['dq'], est[k]['dq_motor']):.3f} rad/s")
    for side in ("left", "right"):
        k = f"{side}_knee"
        print(f"{k}: encoder vs IMU-derived knee RMS disagreement = "
              f"{np.rad2deg(rmse(est[k]['q'], est[k]['q_imu'])):.2f} deg")

    print("\n=== Foot kinematics ===")
    for side in ("left", "right"):
        f = foot[side]
        print(f"{side}: foot x range [{f['foot_x'].min():.3f}, {f['foot_x'].max():.3f}] m, "
              f"foot z range [{f['foot_z'].min():.3f}, {f['foot_z'].max():.3f}] m")
    step_len = np.abs(foot["left"]["foot_x"] - foot["right"]["foot_x"])
    print(f"max foot-to-foot separation (step length proxy): {step_len.max():.3f} m")

    print("\n=== Gait phase detection ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}")

    # ---- save numeric results ----
    out = pd.DataFrame({"time_s": t})
    for k in ("left_hip", "left_knee", "right_hip", "right_knee"):
        out[f"{k}_angle_est_rad"] = est[k]["q_fused"]
        out[f"{k}_velocity_est_rad_s"] = est[k]["dq"]
    out["pelvis_pitch_rad"] = ori["pelvis_pitch"]
    out["pelvis_pitch_rate_rad_s"] = ori["pelvis_pitch_rate"]
    out["left_thigh_pitch_rad"] = ori["left_thigh_pitch"]
    out["right_thigh_pitch_rad"] = ori["right_thigh_pitch"]
    for side in ("left", "right"):
        for key in ("knee_x", "knee_z", "ankle_x", "ankle_z", "foot_x", "foot_z"):
            out[f"{side}_{key}_m"] = foot[side][key]
    out["left_stance"] = st_l.astype(int)
    out["right_stance"] = st_r.astype(int)
    out["left_subphase"] = sub_l
    out["right_subphase"] = sub_r
    out.to_csv(os.path.join(out_dir, "localization_results.csv"), index=False)
    pd.Series(metrics).to_csv(os.path.join(out_dir, "gait_metrics.csv"), header=["value"])

    # ---- plots ----
    plot_joint_angles(t, est, os.path.join(out_dir, "joint_angle_estimation.png"))
    plot_joint_velocity(t, est, os.path.join(out_dir, "joint_velocity_estimation.png"))
    plot_knee_fusion(t, est, os.path.join(out_dir, "knee_encoder_imu_fusion.png"))
    plot_orientation(t, ori, os.path.join(out_dir, "body_orientation.png"))
    plot_foot_positions(t, foot, os.path.join(out_dir, "foot_position_fk.png"))
    plot_stick_figure(est, ori, foot, cfg, os.path.join(out_dir, "stick_figure.png"), t=t)
    plot_gait_phase(t, df, st_l, st_r, sub_l, sub_r, events, os.path.join(out_dir, "gait_phase_detection.png"))
    print(f"\nSaved results to ./{out_dir}/")


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else "processed_sensor_data.csv"
    main(csv)
