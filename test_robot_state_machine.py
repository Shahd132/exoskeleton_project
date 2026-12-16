
import os
import numpy as np
import pandas as pd

from trajectory_planning import cubic_traj
from robot_state_machine import (
    D2R, Mode, RobotStateMachine, SensorFrame,
    State, frame_from_row
)

DT = 0.01
CSV = "localization_results/localization_results.csv"


class Rig:
    """Simple synthetic test setup."""

    def __init__(self, deg=0, **kw):
        self.fsm = RobotStateMachine(cubic_traj, **kw)
        self.t = 0.0
        self.q = np.full(4, deg * D2R)

    def step(self, q=None, dq=None, pelvis=0,
             stance=(True, True), **kw):
        q = self.q if q is None else np.asarray(q, float)
        dq = np.zeros(4) if dq is None else np.asarray(dq, float)

        self.q = q.copy()
        frame = SensorFrame(
            self.t, q, dq, pelvis, *stance, **kw
        )

        cmd = self.fsm.step(frame)
        self.t += DT
        return cmd

    def hold(self, seconds, **kw):
        for _ in range(round(seconds / DT)):
            cmd = self.step(**kw)
        return cmd

    def follow(self, seconds=3.6):
        """Simulate perfect tracking of the planned trajectory."""
        cmd = self.step()

        for _ in range(round(seconds / DT)):
            if cmd.q_ref is None:
                cmd = self.step()
            else:
                cmd = self.step(q=cmd.q_ref, dq=cmd.dq_ref)

        return cmd


def seated_rig():
    r = Rig(90)
    r.hold(2.0)
    assert r.fsm.state == State.SITTING
    return r


def standing_rig():
    r = Rig(0)
    r.hold(2.0)
    assert r.fsm.state == State.STANDING
    return r


# 1. Replay Member 2's real walking data
def test_replay_walking_csv():
    fsm = RobotStateMachine(
        cubic_traj, initial_state=State.STANDING
    )

    for _, row in pd.read_csv(CSV).iterrows():
        fsm.step(frame_from_row(row))

    assert [x[2] for x in fsm.log] == ["WALKING"], fsm.log
    print("Walking detected at:", fsm.log[0][0], "s")


# 2. Do not initialize while walking
def test_no_initialisation_mid_walk():
    fsm = RobotStateMachine(cubic_traj)

    for _, row in pd.read_csv(CSV).iterrows():
        cmd = fsm.step(frame_from_row(row))

    assert fsm.state == State.INIT
    assert not cmd.motor_enable


# 3. Return to standing after walking stops
def test_walk_then_stop():
    fsm = RobotStateMachine(
        cubic_traj, initial_state=State.STANDING
    )

    for _, row in pd.read_csv(CSV).iterrows():
        fsm.step(frame_from_row(row))

    t = fsm._t

    for k in range(1, 301):
        fsm.step(SensorFrame(
            t + k * DT,
            np.full(4, 0.15),
            np.zeros(4),
            0.0, True, True
        ))

    assert fsm.state == State.STANDING


# 4. Detect initial sitting and standing postures
def test_startup_postures():
    seated_rig()
    standing_rig()

    r = Rig(55)
    r.hold(3.0)
    assert r.fsm.state == State.INIT


# 5. Sitting to standing
def test_sit_to_stand():
    r = seated_rig()
    r.hold(0.5, pelvis=-15 * D2R)

    assert r.fsm.state == State.SIT_TO_STAND

    r.follow()
    assert r.fsm.state == State.STANDING


# 6. Ignore backward leaning
def test_backward_lean_does_not_stand_up():
    r = seated_rig()
    r.hold(2.0, pelvis=15 * D2R)

    assert r.fsm.state == State.SITTING


# 7. Standing to sitting
def test_stand_to_sit():
    r = standing_rig()

    for k in range(120):
        r.step(
            q=np.full(4, k * 0.5 * D2R),
            dq=np.full(4, 50 * D2R)
        )

        if r.fsm.state == State.STAND_TO_SIT:
            break

    assert r.fsm.state == State.STAND_TO_SIT

    r.follow()
    assert r.fsm.state == State.SITTING


# 8. Emergency stop and reset
def test_estop_button_latches_and_resets():
    r = standing_rig()

    cmd = r.step(estop_button=True)
    assert cmd.state == State.EMERGENCY_STOP
    assert not cmd.motor_enable

    assert not r.fsm.reset()

    r.hold(1.5)
    assert r.fsm.state == State.EMERGENCY_STOP

    assert r.fsm.reset()
    assert r.fsm.state == State.INIT

    r.hold(1.0)
    assert r.fsm.state == State.STANDING


# 9. Safety conditions
def test_safety_triggers():
    cases = {
        "nan": dict(q=[np.nan, 0, 0, 0]),
        "limit": dict(q=[0, 130 * D2R, 0, 0]),
        "speed": dict(dq=[4, 0, 0, 0]),
        "current": dict(current=np.array([13., 0, 0, 0])),
        "tilt": dict(pelvis=60 * D2R),
        "airborne": dict(stance=(False, False))
    }

    for name, values in cases.items():
        r = standing_rig()
        r.hold(0.5, **values)
        assert r.fsm.state == State.EMERGENCY_STOP, name

    r = standing_rig()
    r.t += 0.2
    r.step()
    assert r.fsm.state == State.EMERGENCY_STOP


# 10. Ignore one abnormal speed reading
def test_single_spike_is_ignored():
    r = standing_rig()
    r.step(dq=[4, 0, 0, 0])
    r.hold(0.5)

    assert r.fsm.state == State.STANDING


# 11. Detect a joint that cannot follow the trajectory
def test_stuck_joint_trips_tracking_error():
    r = seated_rig()
    r.hold(0.5, pelvis=-15 * D2R)
    r.hold(2.0)

    assert r.fsm.state == State.EMERGENCY_STOP
    assert r.fsm.log[-1][3] == "tracking error"


# 12. Reject an invalid trajectory planner
def test_bad_planner_is_rejected():
    def wrong_sign(a, b, tf, dt):
        t = np.arange(0, tf + dt / 2, dt)
        d = b - a

        q = a + 3*d*t**2/tf**2 + 2*d*t**3/tf**3
        w = 6*d*t/tf**2 + 6*d*t**2/tf**3

        return t, q, w

    r = seated_rig()
    r.fsm.planner = wrong_sign
    r.hold(0.5, pelvis=-15 * D2R)

    assert r.fsm.state == State.EMERGENCY_STOP


# 13. Simplified integration test with Member 4
def test_closed_loop_with_member4():
    try:
        import control as m4
    except ImportError:
        print("SKIPPED: control.py not found")
        return

    r = seated_rig()
    pids = [
        m4.JointPID(m4.KP, m4.KI, m4.KD)
        for _ in range(2)
    ]

    q = r.q.copy()
    dq = np.zeros(4)
    tau = np.zeros(4)

    peak_tau = 0.0
    peak_err = 0.0

    for k in range(700):
        current = m4.torque_to_current(tau)
        lean = -15 * D2R if k < 60 else 0.0

        cmd = r.step(
            q=q, dq=dq, pelvis=lean, current=current
        )

        assert cmd.state != State.EMERGENCY_STOP

        if cmd.mode != Mode.TRAJECTORY:
            continue

        for leg, pid in enumerate(pids):
            s = slice(2 * leg, 2 * leg + 2)

            if cmd.reset_controller:
                pid.reset(q[s].copy())

            for _ in range(round(DT / m4.DT)):
                u = pid.update(
                    cmd.q_ref[s], cmd.dq_ref[s], q[s]
                )

                u = np.clip(
                    u - m4.gravity(q[s], m4.MR_TOTAL),
                    -m4.TAU_MAX, m4.TAU_MAX
                )

                tau[s] += (
                    m4.DT * m4.TAU_MOTOR_BW * (u - tau[s])
                )

                acc = (
                    tau[s] + m4.gravity(q[s], m4.MR_TOTAL)
                    - m4.B * dq[s]
                ) / m4.J

                dq[s] += acc * m4.DT
                q[s] += dq[s] * m4.DT

        peak_tau = max(peak_tau, np.abs(tau).max())
        peak_err = max(
            peak_err, np.abs(cmd.q_ref - q).max()
        )

    assert r.fsm.state == State.STANDING

    print(f"Peak torque: {peak_tau:.1f} Nm")
    print(f"Peak error: {peak_err / D2R:.2f} degrees")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    tests = [
        value for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    ]

    failed = 0

    for test in tests:
        try:
            test()
            print("PASS", test.__name__)
        except Exception as error:
            failed += 1
            print("FAIL", test.__name__, repr(error))

    print(f"\n{len(tests) - failed}/{len(tests)} passed")

    raise SystemExit(1 if failed else 0)
