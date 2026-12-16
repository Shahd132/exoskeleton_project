import csv
import os
import numpy as np

from trajectory_planning import cubic_traj
from robot_state_machine import (
    RobotStateMachine,
    State,
    SensorFrame,
    frame_from_row,
)
from control import JointPID, KP, KI, KD, TAU_MAX


# Files
BASE = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(BASE, "localization_results", "localization_results.csv")
OUTPUT = os.path.join(BASE, "fsm_integration_results.csv")

print("Looking for CSV at:", INPUT)
print("File exists:", os.path.exists(INPUT))

def main():

    if not os.path.exists(INPUT):
        raise FileNotFoundError(
            "localization_results.csv was not found in the project folder."
        )

    # Create FSM
    fsm = RobotStateMachine(
        cubic_traj,
        initial_state=State.STANDING
    )

    # Two PID controllers:
    # Left controller = left hip + left knee
    # Right controller = right hip + right knee
    #
    # P-only is used here to test the interface at the
    # localization sampling rate, not controller performance.
    left_pid = JointPID(KP, KI, KD, use_i=False, use_d=False)
    right_pid = JointPID(KP, KI, KD, use_i=False, use_d=False)

    controllers = [left_pid, right_pid]

    initialized = False
    total_frames = 0
    commands_sent = 0
    disabled_frames = 0

    with open(INPUT, "r", newline="") as source, \
         open(OUTPUT, "w", newline="") as destination:

        reader = csv.DictReader(source)

        writer = csv.writer(destination)
        writer.writerow([
            "time_s",
            "state",
            "mode",
            "motor_enable",
            "q_ref_available",
            "dq_ref_available",
            "left_hip_torque",
            "left_knee_torque",
            "right_hip_torque",
            "right_knee_torque",
        ])

        for row in reader:

            # Convert Member 2 data into an FSM sensor frame
            frame = frame_from_row(row)

            q = np.asarray(frame.q, dtype=float)
            dq = np.asarray(frame.dq, dtype=float)

            if q.shape != (4,) or dq.shape != (4,):
                raise ValueError(
                    "Expected four joint values: "
                    "left hip, left knee, right hip, right knee."
                )

            # Initialize both controllers using measured angles
            if not initialized:
                left_pid.reset(q[:2])
                right_pid.reset(q[2:])
                initialized = True

            # Run FSM
            command = fsm.step(frame)

            # Reset PID when requested by FSM
            if command.reset_controller:
                left_pid.reset(q[:2])
                right_pid.reset(q[2:])

            torques = np.zeros(4)

            # Pass FSM references to Member 4 PID controllers
            if (
                command.motor_enable
                and command.q_ref is not None
                and command.dq_ref is not None
            ):

                q_ref = np.asarray(command.q_ref, dtype=float)
                dq_ref = np.asarray(command.dq_ref, dtype=float)

                if q_ref.shape != (4,) or dq_ref.shape != (4,):
                    raise ValueError("FSM references must contain four joints.")

                torques[:2] = left_pid.update(
                    q_ref[:2], dq_ref[:2], q[:2]
                )

                torques[2:] = right_pid.update(
                    q_ref[2:], dq_ref[2:], q[2:]
                )

                torques = np.clip(torques, -TAU_MAX, TAU_MAX)
                commands_sent += 1

            else:
                disabled_frames += 1

            writer.writerow([
                frame.t,
                command.state.name,
                command.mode.name,
                command.motor_enable,
                command.q_ref is not None,
                command.dq_ref is not None,
                *torques.tolist(),
            ])

            total_frames += 1

    print("\nFSM + Controller Interface Test")
    print("--------------------------------")
    print("Total sensor frames:", total_frames)
    print("Commands sent to PID:", commands_sent)
    print("Disabled frames:", disabled_frames)
    print("Final FSM state:", fsm.state.name)
    print("Output saved to:", OUTPUT)


if __name__ == "__main__":
    main()