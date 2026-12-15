"""
control.py  -  Section 3.8 Control Techniques
Lower-Limb Walking Exoskeleton (AI 441, Fall 2026)

Simplified simulation of the hip and knee joints of both legs (sagittal plane).
  1. Closed-loop cascade control: position PID (outer) + torque/current loop (inner)
  2. Comparison P / PD / PID / PID + gravity feed-forward
  3. Assist-as-needed (AAN) control with a "virtual tunnel" around the reference
Reference trajectories follow the walking data of Section 3.7 (2 s stride time).

Run:  python control.py            -> prints summary, saves figures + control_results.csv
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
DT, T_END = 0.001, 10.0                      # 1 kHz control loop, 10 s walk
G = 9.81
N_GEAR, ETA, KT = 100.0, 0.8, 0.10           # gear ratio, efficiency, motor torque const [Nm/A]
TAU_MAX = 100.0                              # joint torque limit (Table 3.7)
TAU_MOTOR_BW = 200.0                         # torque (current) loop bandwidth [rad/s]
ZETA_SEED = 1

# ---------------- plant parameters (from Table 3.6, Section 3.4.3) ----------------
# Joint index: 0 = hip, 1 = knee.  Inertia includes reflected motor inertia (N^2 * Jm).
J = np.array([4.5, 1.8])                     # kg m^2
B = np.array([2.0, 1.5])                     # viscous friction  [Nm s/rad]
MR_TOTAL = np.array([6.73, 1.77])            # sum(m_i r_i) human+exo  [kg m]
MR_EXO = np.array([2.19, 0.63])              # sum(m_i r_i) exoskeleton only [kg m]


def gravity(q, mr):
    """Gravity torque on [hip, knee] (rad). Knee uses the absolute shank angle q1-q2."""
    return np.array([-G * mr[0] * np.sin(q[0]), G * mr[1] * np.sin(q[0] - q[1])])


def reference(t, phase=0.0):
    """Walking reference [hip, knee] and its derivatives (rad), stride time 2 s."""
    w = 2 * np.pi / 2.0
    d2r = np.pi / 180
    h0, ha = 15 * d2r, 20 * d2r              # hip  -5..35 deg
    k0, ka = 35 * d2r, 25 * d2r              # knee 10..60 deg
    ph = w * t + phase
    q = np.array([h0 + ha * np.sin(ph), k0 + ka * np.sin(ph - 1.0)])
    dq = np.array([ha * w * np.cos(ph), ka * w * np.cos(ph - 1.0)])
    ddq = np.array([-ha * w**2 * np.sin(ph), -ka * w**2 * np.sin(ph - 1.0)])
    return q, dq, ddq


# ---------------- controllers ----------------
class JointPID:
    """Position PID with filtered derivative, anti-windup (clamping) and torque limit."""
    def __init__(self, kp, ki, kd, tau_d=0.02, use_i=True, use_d=True):
        self.kp, self.ki, self.kd, self.tau_d = np.array(kp), np.array(ki), np.array(kd), tau_d
        self.use_i, self.use_d = use_i, use_d
        self.i = np.zeros(2); self.q_prev = None; self.dq_f = np.zeros(2)

    def reset(self, q0):
        self.i = np.zeros(2); self.q_prev = q0.copy(); self.dq_f = np.zeros(2)

    def update(self, q_ref, dq_ref, q_meas):
        # velocity from filtered differentiation of the measured angle
        raw = (q_meas - self.q_prev) / DT
        a = DT / (self.tau_d + DT)
        self.dq_f += a * (raw - self.dq_f)
        self.q_prev = q_meas.copy()
        e, de = q_ref - q_meas, dq_ref - self.dq_f
        u = self.kp * e
        if self.use_d:
            u = u + self.kd * de
        if self.use_i:
            u_try = u + self.ki * self.i
            sat = np.abs(u_try) >= TAU_MAX
            self.i += np.where(sat & (np.sign(e) == np.sign(u_try)), 0.0, e * DT)  # clamp
            u = u + self.ki * self.i
        return u


KP, KI, KD = np.array([1000.0, 400.0]), np.array([300.0, 120.0]), np.array([135.0, 54.0])


# ---------------- simulation ----------------
def simulate(ctrl, phase=0.0, ff_gravity=False, kappa=None, disturbance=True,
             aan=None, seed=ZETA_SEED, noise_deg=0.3):
    """Simulate one leg. Returns dict of time series.
    ctrl      : JointPID or None (when aan is used)
    ff_gravity: add model-based gravity feed-forward (with a 10 % model error)
    kappa     : user ability (0..1): fraction of the required torque the user supplies
    aan       : dict(delta, kp, kd) -> assist-as-needed virtual tunnel instead of PID
    """
    rng = np.random.default_rng(seed)
    n = int(T_END / DT) + 1
    t = np.arange(n) * DT
    q_ref0, dq_ref0, _ = reference(0.0, phase)
    q = q_ref0 + np.deg2rad([3.0, -3.0])          # start with a 3 deg offset
    dq = np.zeros(2)
    tau_act = np.zeros(2)                          # torque after current-loop lag
    if ctrl is not None:
        ctrl.reset(q.copy())
    rec = {k: np.zeros((n, 2)) for k in ("q", "ref", "tau", "tau_user", "dq")}
    q_m_prev, dq_f = q.copy(), np.zeros(2)
    for k in range(n):
        tk = t[k]
        q_r, dq_r, ddq_r = reference(tk, phase)
        q_meas = q + rng.normal(0, np.deg2rad(noise_deg), 2)       # encoder noise

        # ---- user (human) torque ----
        tau_user = np.zeros(2)
        if kappa is not None:
            tau_nom = J * ddq_r + B * dq_r - gravity(q_r, MR_TOTAL)       # torque needed to follow ref
            tau_exo_w = -gravity(q_r, MR_EXO)                             # exo own-weight compensation
            tau_user = kappa * (tau_nom - tau_exo_w) + np.array([30.0, 12.0]) * (q_r - q)

        # ---- exoskeleton command ----
        if aan is None:
            tau_cmd = ctrl.update(q_r, dq_r, q_meas)
            if ff_gravity:
                tau_cmd = tau_cmd - 0.9 * gravity(q_r, MR_TOTAL)          # 10 % model error
        else:
            raw = (q_meas - q_m_prev) / DT; q_m_prev = q_meas.copy()
            dq_f += DT / (0.02 + DT) * (raw - dq_f)
            e = q_r - q_meas
            dz = e - np.clip(e, -aan["delta"], aan["delta"])              # dead-zone: no help inside tunnel
            tau_cmd = aan["kp"] * dz + aan["kd"] * (dq_r - dq_f) * (np.abs(dz) > 0) \
                      - gravity(q_r, MR_EXO)                             # support own weight only
        tau_cmd = np.clip(tau_cmd, -TAU_MAX, TAU_MAX)

        # ---- inner torque (current) loop: first-order lag ----
        tau_act += DT * TAU_MOTOR_BW * (tau_cmd - tau_act)

        # ---- disturbance: constant bias + short push at t = 6 s (crutch / stumble) ----
        tau_d = np.zeros(2)
        if disturbance:
            tau_d = np.array([8.0, 4.0]) + (np.array([20.0, 10.0]) if 6.0 <= tk < 6.3 else 0.0)

        # ---- joint dynamics: J ddq = tau + tau_user + gravity + dist - b dq ----
        ddq = (tau_act + tau_user + gravity(q, MR_TOTAL) - tau_d - B * dq) / J
        dq += ddq * DT
        q += dq * DT

        rec["q"][k], rec["ref"][k], rec["tau"][k], rec["tau_user"][k], rec["dq"][k] = q, q_r, tau_act, tau_user, dq
    rec["t"] = t
    rec["err"] = rec["ref"] - rec["q"]
    return rec


def rmse(x): return float(np.sqrt(np.mean(np.square(x))))
def torque_to_current(tau): return tau / (N_GEAR * ETA * KT)          # motor current [A]


# ---------------- figures ----------------
NAMES = ["Hip", "Knee"]
C = {"ref": "#1f3a68", "act": "#d1495b", "err": "#2e8b57"}


def fig_block_diagram(path):
    fig, ax = plt.subplots(figsize=(11, 4.4)); ax.set_xlim(0, 22); ax.set_ylim(0, 8); ax.axis("off")
    def box(x, y, w, h, txt, fc="#dbe6f4"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1", fc=fc, ec="#1f3a68", lw=1.4))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.5)
    def arrow(x1, y1, x2, y2, txt=None, dx=0, dy=0.35):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, lw=1.3, color="#333"))
        if txt: ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, txt, ha="center", fontsize=8)
    box(0.2, 4.6, 3.2, 1.8, "Trajectory\nplanner (3.7)\n$q_{ref}(t)$", "#fde9d9")
    ax.add_patch(plt.Circle((4.6, 5.5), 0.45, fc="white", ec="#333")); ax.text(4.6, 5.5, "\u03a3", ha="center", va="center", fontsize=12)
    box(6.0, 4.6, 3.2, 1.8, "AAN / PID\nposition\ncontroller")
    box(10.4, 4.6, 2.8, 1.8, "Torque limit\n+ safety\n(\u00b1100 Nm)", "#f9d7d7")
    box(14.4, 4.6, 3.0, 1.8, "Driver +\ncurrent loop\n$I=\\tau/(N\\eta K_t)$")
    box(18.4, 4.6, 3.4, 1.8, "BLDC + 100:1\nreducer + joint\n(+ user torque)", "#e2f0d9")
    box(10.2, 1.0, 5.8, 1.6, "Sensors + signal processing (3.6)\n+ state estimation (3.7.1)", "#fff2cc")
    box(6.0, 2.9, 3.4, 1.1, "Gait phase\n(stance / swing)", "#fff2cc")
    arrow(3.4, 5.5, 4.15, 5.5, "$q_{ref}$"); arrow(5.05, 5.5, 6.0, 5.5, "e")
    arrow(9.2, 5.5, 10.4, 5.5, "$\\tau_{cmd}$"); arrow(13.2, 5.5, 14.4, 5.5); arrow(17.4, 5.5, 18.4, 5.5, "$\\tau$")
    ax.plot([20.1, 20.1], [4.6, 1.8], color="#333", lw=1.3); arrow(20.1, 1.8, 16.2, 1.8)
    ax.text(20.3, 3.2, "joint angle,\nspeed, current", fontsize=8)
    ax.plot([10.0, 4.6], [1.8, 1.8], color="#333", lw=1.3); arrow(4.6, 1.8, 4.6, 5.05, "$q_{meas}$ (\u2212)", dx=-0.9, dy=-0.2)
    arrow(7.7, 1.8, 7.7, 2.9); arrow(7.7, 4.0, 7.7, 4.6, "assist level", dx=1.2, dy=-0.1)
    ax.set_title("Figure 3.8.1 \u2013 Closed-loop control block diagram (one joint)", fontsize=10)
    fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)


def fig_tracking(recL, recR, path):
    fig, ax = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for c, (rec, side) in enumerate([(recL, "Left"), (recR, "Right")]):
        for r in range(2):
            a = ax[r, c]
            a.plot(rec["t"], np.rad2deg(rec["ref"][:, r]), color=C["ref"], lw=1.6, label="Desired")
            a.plot(rec["t"], np.rad2deg(rec["q"][:, r]), color=C["act"], lw=1.1, ls="--", label="Actual")
            a.set_title(f"{side} {NAMES[r].lower()}"); a.set_ylabel("Angle (deg)"); a.grid(alpha=.3)
    ax[0, 0].legend(loc="upper right", fontsize=8); ax[1, 0].set_xlabel("Time (s)"); ax[1, 1].set_xlabel("Time (s)")
    fig.suptitle("Figure 3.8.2 – Desired vs actual joint angles (PID + gravity feed-forward)")
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


def fig_error(recL, recR, path):
    fig, ax = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for c, (rec, side) in enumerate([(recL, "Left"), (recR, "Right")]):
        for r in range(2):
            a = ax[r, c]
            a.plot(rec["t"], np.rad2deg(rec["err"][:, r]), color=C["err"], lw=1)
            a.axhline(0, color="k", lw=.6); a.axvspan(6.0, 6.3, color="orange", alpha=.25)
            a.set_title(f"{side} {NAMES[r].lower()}  (RMSE {np.rad2deg(rmse(rec['err'][:, r])):.2f}°)")
            a.set_ylabel("Error (deg)"); a.grid(alpha=.3)
    ax[1, 0].set_xlabel("Time (s)"); ax[1, 1].set_xlabel("Time (s)")
    fig.suptitle("Figure 3.8.3 – Tracking error (orange band: 0.3 s external push at t = 6 s)")
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


def fig_compare(recs, labels, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    cols = ["#999999", "#e69f00", "#1f3a68", "#2e8b57"]
    for j in range(2):
        for rec, lb, col in zip(recs, labels, cols):
            ax[j].plot(rec["t"], np.rad2deg(rec["err"][:, j]), lw=1, color=col, label=lb)
        ax[j].set_title(f"{NAMES[j]} tracking error"); ax[j].set_xlabel("Time (s)"); ax[j].set_ylabel("Error (deg)"); ax[j].grid(alpha=.3)
        ax[j].set_ylim(-25, 25)
    ax[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Figure 3.8.4 – Effect of P, PD, PID and gravity feed-forward (left leg)")
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


def fig_torque(rec, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for j in range(2):
        a = ax[j]; a.plot(rec["t"], rec["tau"][:, j], color=C["act"], lw=1, label="Joint torque (Nm)")
        a.axhline(TAU_MAX, color="k", ls=":", lw=.8); a.axhline(-TAU_MAX, color="k", ls=":", lw=.8)
        a.set_title(f"{NAMES[j]} actuator torque and motor current"); a.set_xlabel("Time (s)"); a.set_ylabel("Torque (Nm)"); a.grid(alpha=.3)
        b = a.twinx(); b.plot(rec["t"], torque_to_current(rec["tau"][:, j]), color=C["ref"], lw=.6, alpha=.6)
        b.set_ylabel("Motor current (A)")
    fig.suptitle("Figure 3.8.5 – Control effort (left leg, PID + feed-forward)")
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


def fig_aan(rows, rec_demo, path):
    kap = [r["kappa"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8))
    ax[0].plot(kap, [r["pid_tau"] for r in rows], "o-", color="#1f3a68", label="Rigid PID (full assist)")
    ax[0].plot(kap, [r["aan_tau"] for r in rows], "s-", color="#2e8b57", label="Assist-as-needed")
    ax[0].set_xlabel("User ability κ"); ax[0].set_ylabel("Exo torque RMS (Nm)"); ax[0].set_title("Assistance effort"); ax[0].legend(fontsize=8)
    ax[1].plot(kap, [r["pid_err"] for r in rows], "o-", color="#1f3a68"); ax[1].plot(kap, [r["aan_err"] for r in rows], "s-", color="#2e8b57")
    ax[1].set_xlabel("User ability κ"); ax[1].set_ylabel("Tracking RMSE (deg)"); ax[1].set_title("Tracking error")
    r = rec_demo
    ax[2].plot(r["t"], np.rad2deg(r["ref"][:, 1]), color=C["ref"], label="Desired"); ax[2].plot(r["t"], np.rad2deg(r["q"][:, 1]), "--", color=C["act"], label="Actual")
    ax[2].set_title("Knee, AAN, κ = 0.6"); ax[2].set_xlabel("Time (s)"); ax[2].set_ylabel("Angle (deg)"); ax[2].legend(fontsize=8)
    for a in ax: a.grid(alpha=.3)
    fig.suptitle("Figure 3.8.6 – Assist-as-needed control compared with rigid position control")
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


# ---------------- main ----------------
def main():
    import csv
    # 1) controller variants (left leg), same disturbance and noise
    variants = [("P only", dict(use_i=False, use_d=False), False),
                ("PD", dict(use_i=False, use_d=True), False),
                ("PID", dict(use_i=True, use_d=True), False),
                ("PID + gravity FF", dict(use_i=True, use_d=True), True)]
    recs, table = [], []
    for name, kw, ff in variants:
        rec = simulate(JointPID(KP, KI, KD, **kw), phase=0.0, ff_gravity=ff)
        recs.append(rec)
        table.append((name, *[np.rad2deg(rmse(rec["err"][:, j])) for j in range(2)],
                      *[np.rad2deg(np.abs(rec["err"][:, j]).max()) for j in range(2)]))
    print("\nTable 3.8.1  controller comparison (left leg, 10 s, with disturbance)")
    print(f"{'Controller':<18}{'RMSE hip':>10}{'RMSE knee':>11}{'max hip':>9}{'max knee':>10}   [deg]")
    for r in table: print(f"{r[0]:<18}{r[1]:>10.2f}{r[2]:>11.2f}{r[3]:>9.2f}{r[4]:>10.2f}")

    # 2) final controller on both legs (right leg half a cycle later)
    left = recs[3]
    right = simulate(JointPID(KP, KI, KD), phase=np.pi, ff_gravity=True, seed=2)
    print("\nFinal controller (PID + FF):")
    for side, rec in (("Left", left), ("Right", right)):
        for j in range(2):
            print(f"  {side} {NAMES[j]:<5} RMSE {np.rad2deg(rmse(rec['err'][:, j])):.2f} deg | "
                  f"max |e| {np.rad2deg(np.abs(rec['err'][:, j]).max()):.2f} deg | "
                  f"peak torque {np.abs(rec['tau'][:, j]).max():.1f} Nm | "
                  f"peak current {torque_to_current(np.abs(rec['tau'][:, j]).max()):.2f} A | "
                  f"RMS torque {rmse(rec['tau'][:, j]):.1f} Nm")
    # steady-state error in the last 2 s before the push (t 4..6 s)
    m = (left["t"] >= 4) & (left["t"] < 6)
    print("  mean |e| 4-6 s (hip, knee): %.3f, %.3f deg" % tuple(np.rad2deg(np.abs(left["err"][m]).mean(axis=0))))
    # recovery time after the push (|e| < 1 deg)
    after = left["t"] >= 6.3
    for j in range(2):
        idx = np.where(after & (np.abs(np.rad2deg(left["err"][:, j])) > 1.0))[0]
        print(f"  {NAMES[j]} recovery after push: {(left['t'][idx[-1]] - 6.3) if len(idx) else 0:.2f} s (to |e| < 1 deg)")

    # 3) assist-as-needed vs rigid PID for different user abilities
    aan_par = dict(delta=np.deg2rad(2.0), kp=np.array([600.0, 250.0]), kd=np.array([60.0, 25.0]))
    rows = []
    print("\nTable 3.8.2  AAN vs rigid PID (left leg, hip+knee averaged)")
    print(f"{'kappa':>6}{'PID tau':>10}{'PID err':>10}{'AAN tau':>10}{'AAN err':>10}")
    demo = None
    for kappa in (0.2, 0.4, 0.6, 0.8, 1.0):
        p = simulate(JointPID(KP, KI, KD), ff_gravity=True, kappa=kappa)
        a = simulate(None, kappa=kappa, aan=aan_par)
        if abs(kappa - 0.6) < 1e-9: demo = a
        row = dict(kappa=kappa, pid_tau=np.mean([rmse(p["tau"][:, j]) for j in range(2)]),
                   pid_err=np.rad2deg(np.mean([rmse(p["err"][:, j]) for j in range(2)])),
                   aan_tau=np.mean([rmse(a["tau"][:, j]) for j in range(2)]),
                   aan_err=np.rad2deg(np.mean([rmse(a["err"][:, j]) for j in range(2)])))
        rows.append(row)
        print(f"{kappa:>6.1f}{row['pid_tau']:>10.1f}{row['pid_err']:>10.2f}{row['aan_tau']:>10.1f}{row['aan_err']:>10.2f}")

    # figures + csv
    fig_block_diagram(f"{OUT}/fig_3_8_1_block_diagram.png")
    fig_tracking(left, right, f"{OUT}/fig_3_8_2_desired_vs_actual.png")
    fig_error(left, right, f"{OUT}/fig_3_8_3_tracking_error.png")
    fig_compare(recs, [v[0] for v in variants], f"{OUT}/fig_3_8_4_controller_comparison.png")
    fig_torque(left, f"{OUT}/fig_3_8_5_torque_current.png")
    fig_aan(rows, demo, f"{OUT}/fig_3_8_6_assist_as_needed.png")
    with open(f"{OUT}/control_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t"] + [f"{s}_{n}_{k}" for s in ("L", "R") for n in ("hip", "knee") for k in ("ref_deg", "act_deg", "err_deg", "tau_Nm")])
        for i in range(0, len(left["t"]), 10):
            row = [f"{left['t'][i]:.3f}"]
            for rec in (left, right):
                for j in range(2):
                    row += [f"{np.rad2deg(rec['ref'][i, j]):.4f}", f"{np.rad2deg(rec['q'][i, j]):.4f}",
                            f"{np.rad2deg(rec['err'][i, j]):.4f}", f"{rec['tau'][i, j]:.3f}"]
            w.writerow(row)
    print("\nSaved figures and control_results.csv in", OUT)


if __name__ == "__main__":
    main()
