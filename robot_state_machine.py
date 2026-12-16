"""
robot_state_machine.py
Member 5 - Robot Task Flowchart & Decision-Making (Section 4)

PROTOTYPE FOR SIMULATION ONLY. Several values in FSMConfig are provisional
(no sitting/standing recordings exist yet). Not cleared for use on a person.

Joint order everywhere: [left_hip, left_knee, right_hip, right_knee]
Units: radians, rad/s, seconds. Angles: 0 = straight leg, + = flexion.

Call RobotStateMachine.step(frame) once per sensor sample (100 Hz).
This module does not drive motors: it returns a Command for the controller.
"""
from collections import deque
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

JOINTS = ("left_hip", "left_knee", "right_hip", "right_knee")
HIPS, KNEES = [0, 2], [1, 3]
D2R = np.pi / 180.0


class State(Enum):
    INIT = auto()            # posture not yet known, motors off
    SITTING = auto()
    SIT_TO_STAND = auto()
    STANDING = auto()
    STAND_TO_SIT = auto()
    WALKING = auto()
    EMERGENCY_STOP = auto()  # latched


class Mode(Enum):
    """What the controller is being asked to do."""
    DISABLED = auto()     # no motor torque
    COMPLIANT = auto()    # support own weight only, user moves freely
    TRAJECTORY = auto()   # track q_ref / dq_ref
    GAIT_ASSIST = auto()  # assist-as-needed, synchronised to gait_phase


@dataclass
class SensorFrame:
    t: float
    q: np.ndarray                # Member 2, fused joint angles
    dq: np.ndarray               # Member 2, Kalman joint velocities
    pelvis_pitch: float          # Member 2 (pass-through of Member 1 IMU)
    left_stance: bool            # Member 2 (needs a causal, real-time version)
    right_stance: bool
    current: np.ndarray = None   # Member 1, motor current [A]
    estop_button: bool = False   # NEW hardware input, not in current code


@dataclass
class Command:
    state: State
    mode: Mode
    motor_enable: bool
    q_ref: np.ndarray = None
    dq_ref: np.ndarray = None
    gait_phase: float = None     # 0..1 since last left heel strike
    reset_controller: bool = False  # True on every mode change (clear PID integrator)
    reason: str = ""


@dataclass
class FSMConfig:
    # ---- [DATA] from localization_results.csv (walking only) and Member 1 noise ----
    still_vel: float = 0.28        # rad/s; 3 x velocity noise (0.094)
    walk_vel: float = 0.37         # rad/s; half the lowest 1 s walking RMS (0.74)
    vel_window: float = 1.0        # s; half of the 2.0 s stride
    step_timeout: float = 1.5      # s; lift-offs are 1.0 s apart while walking
    sit_down_knee: float = 45 * D2R  # walking never has BOTH knees above 35.3 deg
    sit_down_hip: float = 25 * D2R   # walking never has BOTH hips above 15.6 deg

    # ---- [DESIGN] midpoint of walking maximum and Member 3's 90 deg sitting pose ----
    seated_hip: float = 62 * D2R
    seated_knee: float = 75 * D2R
    upright_max: float = 45 * D2R    # midpoint of 0 (standing) and 90 (sitting)

    # ---- [PROVISIONAL] must be calibrated with sit/stand recordings ----
    forward_lean_sign: float = -1.0  # inferred from localization.py FK; CONFIRM on the IMU
    lean_trigger: float = 10 * D2R   # exceeds the whole walking pelvis excursion
    intent_hold: float = 0.3         # s a sit/stand intent must persist
    still_hold: float = 0.5          # s to accept a posture at start-up
    traj_time: float = 3.0           # s; Member 3's example
    traj_timeout: float = 2.0        # s extra before a transition is a fault
    target_tol: float = 10 * D2R

    # ---- [SAFETY] confirm with mechanical / electrical design ----
    hip_limits: tuple = (-20 * D2R, 110 * D2R)   # placeholder
    knee_limits: tuple = (-5 * D2R, 110 * D2R)   # placeholder
    max_vel: float = 3.0             # rad/s; about 2 x walking peak (1.48)
    max_current: float = 12.5        # A; Member 4's TAU_MAX / (N * ETA * KT)
    max_track_err: float = 10 * D2R  # Member 4 sim peak is 4.3 deg
    max_trunk_tilt: float = 45 * D2R # placeholder
    max_dt: float = 0.05             # s; 5 missed samples at 100 Hz
    fault_hold: float = 0.05         # s a noisy violation must persist
    airborne_hold: float = 0.3       # s; walking data never has both feet unloaded
    contact_debounce: float = 0.05   # s


class RobotStateMachine:
    def __init__(self, planner, config=None, initial_state=State.INIT):
        """planner(theta0_deg, thetaf_deg, tf, dt) -> (t, theta_deg, omega_deg_s).
        This is the signature of Member 3's cubic_traj (one joint per call).
        initial_state other than INIT is for offline replay only."""
        self.planner = planner
        self.cfg = config or FSMConfig()
        self.state = initial_state
        self.log = []                 # (time, from, to, reason)
        self._t = None
        self._timers = {}
        self._vel = deque()           # (t, dq)
        self._contact = None          # debounced [left, right]
        self._liftoffs = deque(maxlen=2)  # (t, side)
        self._last_liftoff = None
        self._heel_strike = None
        self._stride = None
        self._traj = None             # (t0, time, q[n,4], dq[n,4])
        self._lean_ref = 0.0 if initial_state == State.SITTING else None
        self._reason = ""
        self._software_stop = None
        self._last_frame = None
        self._last_mode = None

    # ------------------------------------------------------------ public API
    def emergency_stop(self, reason="software request"):
        """For other modules (e.g. controller fault). Acts on the next step()."""
        self._software_stop = reason

    def reset(self):
        """Operator acknowledgement after a stop. Returns True if accepted."""
        f = self._last_frame
        if (self.state != State.EMERGENCY_STOP or f is None or f.estop_button
                or not self._healthy_values(f) or not self._still()
                or not self._within_limits(f)):
            return False
        self._software_stop = None
        self._timers.clear()
        self._go(State.INIT, f.t, "operator reset")
        return True

    def step(self, f):
        cfg = self.cfg
        dt = None if self._t is None else f.t - self._t
        self._t = f.t
        self._last_frame = f

        fault = self._immediate_fault(f, dt)
        if fault is None and self._healthy_values(f):
            self._update_features(f)
            fault = self._sustained_fault(f)
        if fault and self.state != State.EMERGENCY_STOP:
            self._go(State.EMERGENCY_STOP, f.t, fault)

        handler = {
            State.INIT: self._init, State.SITTING: self._sitting,
            State.STANDING: self._standing, State.WALKING: self._walking,
            State.SIT_TO_STAND: self._transition,
            State.STAND_TO_SIT: self._transition,
        }.get(self.state)
        if handler:
            handler(f)
        return self._command(f)

    # ------------------------------------------------------------ helpers
    def _go(self, new, t, reason):
        self.log.append((round(float(t), 3), self.state.name, new.name, reason))
        self.state, self._reason = new, reason
        self._timers.clear()
        self._liftoffs.clear()
        if new not in (State.SIT_TO_STAND, State.STAND_TO_SIT):
            self._traj = None
        if new == State.SITTING:
            self._lean_ref = None

    def _held(self, key, condition, duration):
        """True once `condition` has been continuously true for `duration`."""
        if not condition:
            self._timers.pop(key, None)
            return False
        start = self._timers.setdefault(key, self._t)
        return self._t - start >= duration - 1e-9

    @staticmethod
    def _healthy_values(f):
        values = [f.t, f.pelvis_pitch, *f.q, *f.dq]
        if f.current is not None:
            values += list(f.current)
        return len(f.q) == 4 and len(f.dq) == 4 and bool(np.all(np.isfinite(values)))

    def _within_limits(self, f):
        c = self.cfg
        hip, knee = np.asarray(f.q)[HIPS], np.asarray(f.q)[KNEES]
        return bool(np.all((hip >= c.hip_limits[0]) & (hip <= c.hip_limits[1])) and
                    np.all((knee >= c.knee_limits[0]) & (knee <= c.knee_limits[1])))

    # ------------------------------------------------------------ safety
    def _immediate_fault(self, f, dt):
        if f.estop_button:
            return "E-stop button"
        if self._software_stop:
            return self._software_stop
        if not self._healthy_values(f):
            return "invalid sensor value"
        if dt is not None and not 0 < dt <= self.cfg.max_dt + 1e-9:
            return "sensor timing gap"
        return None

    def _sustained_fault(self, f):
        c = self.cfg
        upright = self.state in (State.STANDING, State.WALKING,
                                 State.SIT_TO_STAND, State.STAND_TO_SIT)
        error = 0.0
        if self._traj is not None:
            q_ref, _ = self._reference(f.t)
            error = np.max(np.abs(q_ref - f.q))
        checks = [
            ("joint limit", not self._within_limits(f), c.fault_hold),
            ("joint over-speed", np.max(np.abs(f.dq)) > c.max_vel, c.fault_hold),
            ("motor over-current", f.current is not None
             and np.max(np.abs(f.current)) > c.max_current, c.fault_hold),
            ("tracking error", error > c.max_track_err, 0.1),
            ("trunk tilt (possible fall)", abs(f.pelvis_pitch) > c.max_trunk_tilt, 0.1),
            ("both feet unloaded", upright and not any(self._contact), c.airborne_hold),
        ]
        fault = None
        for name, bad, hold in checks:   # evaluate all so every timer updates
            if self._held("fault:" + name, bad, hold) and fault is None:
                fault = name
        return fault

    # ------------------------------------------------------------ features
    def _update_features(self, f):
        c = self.cfg
        self._vel.append((f.t, np.array(f.dq, dtype=float)))
        while f.t - self._vel[0][0] > c.vel_window:
            self._vel.popleft()

        raw = [bool(f.left_stance), bool(f.right_stance)]
        if self._contact is None:
            self._contact = raw
            return
        for side in (0, 1):
            changed = raw[side] != self._contact[side]
            if self._held(f"contact{side}", changed, c.contact_debounce):
                self._contact[side] = raw[side]
                if not raw[side]:
                    self._liftoffs.append((f.t, side))
                    self._last_liftoff = f.t
                elif side == 0:
                    if self._heel_strike is not None:
                        period = f.t - self._heel_strike
                        self._stride = period if period < 2 * c.step_timeout else None
                    self._heel_strike = f.t

    def _vel_rms(self):
        """Per-joint RMS velocity over the window, or None until it is full."""
        if not self._vel or self._t - self._vel[0][0] < 0.95 * self.cfg.vel_window:
            return None
        v = np.array([d for _, d in self._vel])
        return np.sqrt(np.mean(v ** 2, axis=0))

    def _still(self):
        rms = self._vel_rms()
        return rms is not None and bool(np.all(rms < self.cfg.still_vel))

    def _seated(self, q):
        q = np.asarray(q)
        return bool(np.all(q[HIPS] > self.cfg.seated_hip) and
                    np.all(q[KNEES] > self.cfg.seated_knee))

    def _upright(self, q):
        return bool(np.all(np.abs(q) < self.cfg.upright_max))

    # ------------------------------------------------------------ states
    def _init(self, f):
        hold = self.cfg.still_hold
        sit = self._held("sit", self._still() and self._seated(f.q), hold)
        stand = self._held("stand", self._still() and self._upright(f.q)
                           and all(self._contact), hold)
        if sit:
            self._go(State.SITTING, f.t, "still, hips and knees flexed")
        elif stand:
            self._go(State.STANDING, f.t, "still, legs extended, both feet loaded")

    def _sitting(self, f):
        c = self.cfg
        if self._lean_ref is None:
            self._lean_ref = f.pelvis_pitch
        lean = c.forward_lean_sign * (f.pelvis_pitch - self._lean_ref)
        intent = self._seated(f.q) and all(self._contact) and lean > c.lean_trigger
        if self._held("rise", intent, c.intent_hold):
            self._start_trajectory(f, 0.0, State.SIT_TO_STAND,
                                   "forward trunk lean with both feet loaded")

    def _standing(self, f):
        c = self.cfg
        q, dq = np.asarray(f.q), np.asarray(f.dq)
        sit_intent = (all(self._contact)
                      and np.all(q[KNEES] > c.sit_down_knee)
                      and np.all(q[HIPS] > c.sit_down_hip)
                      and np.all(dq > c.still_vel))      # all four flexing together
        if self._held("lower", sit_intent, c.intent_hold / 2):
            self._start_trajectory(f, 90.0, State.STAND_TO_SIT,
                                   "both legs flexing together")
            return

        rms = self._vel_rms()
        if rms is None or len(self._liftoffs) < 2 or not np.all(rms > c.walk_vel):
            return
        (t0, s0), (t1, s1) = self._liftoffs
        if s0 != s1 and t1 - t0 <= c.step_timeout and f.t - t1 <= c.step_timeout:
            self._go(State.WALKING, f.t, "alternating steps and joint motion")

    def _walking(self, f):
        no_steps = (self._last_liftoff is None
                    or f.t - self._last_liftoff > self.cfg.step_timeout)
        if no_steps and self._still() and all(self._contact) and self._upright(f.q):
            self._go(State.STANDING, f.t, "steps stopped, joints still")

    def _transition(self, f):
        c = self.cfg
        rising = self.state == State.SIT_TO_STAND
        if self._traj is None:
            self._go(State.EMERGENCY_STOP, f.t, "no trajectory")
            return
        t0, time, q_traj, _ = self._traj
        elapsed = f.t - t0
        if elapsed < time[-1]:
            return
        reached = np.max(np.abs(q_traj[-1] - f.q)) < c.target_tol
        if reached and self._still():
            self._go(State.STANDING if rising else State.SITTING, f.t,
                     "target posture reached")
        elif elapsed > time[-1] + c.traj_timeout:
            self._go(State.EMERGENCY_STOP, f.t, "transition timed out")

    # ------------------------------------------------------------ planner link
    def _start_trajectory(self, f, target_deg, new_state, reason):
        """Plan from the CURRENT angle of each joint and validate the result."""
        try:
            qs, ws = [], []
            for angle in np.rad2deg(f.q):
                t, q, w = self.planner(float(angle), target_deg,
                                       self.cfg.traj_time, 0.01)
                t, q, w = (np.asarray(x, dtype=float) for x in (t, q, w))
                ok = (np.all(np.isfinite(q)) and np.all(np.isfinite(w))
                      and abs(q[0] - angle) < 1.0 and abs(q[-1] - target_deg) < 1.0
                      and abs(w[-1]) < 1.0
                      and q.min() >= min(angle, target_deg) - 1.0
                      and q.max() <= max(angle, target_deg) + 1.0)
                if not ok:
                    raise ValueError("start, end or range check failed")
                qs.append(q)
                ws.append(w)
        except Exception as err:
            self._go(State.EMERGENCY_STOP, f.t, f"bad trajectory: {err}")
            return
        self._go(new_state, f.t, reason)
        self._traj = (f.t, t, np.deg2rad(np.array(qs).T), np.deg2rad(np.array(ws).T))

    def _reference(self, now):
        t0, time, q, dq = self._traj
        s = now - t0
        return (np.array([np.interp(s, time, q[:, j]) for j in range(4)]),
                np.array([np.interp(s, time, dq[:, j]) for j in range(4)]))

    # ------------------------------------------------------------ output
    def _command(self, f):
        mode = {
            State.INIT: Mode.DISABLED, State.EMERGENCY_STOP: Mode.DISABLED,
            State.SITTING: Mode.COMPLIANT, State.STANDING: Mode.COMPLIANT,
            State.WALKING: Mode.GAIT_ASSIST,
            State.SIT_TO_STAND: Mode.TRAJECTORY, State.STAND_TO_SIT: Mode.TRAJECTORY,
        }[self.state]
        cmd = Command(self.state, mode, mode != Mode.DISABLED,
                      reset_controller=mode != self._last_mode, reason=self._reason)
        self._last_mode = mode
        if mode == Mode.TRAJECTORY:
            cmd.q_ref, cmd.dq_ref = self._reference(f.t)
        if mode == Mode.GAIT_ASSIST and self._stride and self._heel_strike is not None:
            cmd.gait_phase = ((f.t - self._heel_strike) / self._stride) % 1.0
        return cmd


def frame_from_row(row, **extra):
    """Build a SensorFrame from one row of Member 2's localization_results.csv."""
    return SensorFrame(
        t=float(row["time_s"]),
        q=np.array([row[f"{j}_angle_est_rad"] for j in JOINTS], dtype=float),
        dq=np.array([row[f"{j}_velocity_est_rad_s"] for j in JOINTS], dtype=float),
        pelvis_pitch=float(row["pelvis_pitch_rad"]),
        left_stance=float(row["left_stance"]) >= 0.5,
        right_stance=float(row["right_stance"]) >= 0.5,
        **extra,
    )
