#!/usr/bin/env python3
"""Isolated joint4 diagnostic.

Enables ONLY joint4 in MIT mode, holding its current position with the same
gains config/rebotarm_rs.yaml uses (kp=50, kd=5) - no commanded motion, just
a hold. While it runs, gently push/pull the joint and watch the printed
live position vs. target:

  - if it resists and `err` stays small          -> torque IS working;
    the app-level issue is elsewhere (software/config, not this motor).
  - if it moves freely and `err` grows with no
    resistance, matching what you felt by hand   -> confirms zero torque
    output, i.e. almost certainly the joint4 power connection, not comms
    (fault report and register reads for joint4 already came back clean).

Run:
    conda activate handteleop
    python diagnostics/diagnose_joint4.py [--duration 15] [--channel can4]

Ctrl+C stops early; the motor is disabled either way on exit.
"""
from __future__ import annotations

import argparse
import time

from motorbridge import CallError, Controller, Mode

MOTOR_ID = 4
FEEDBACK_ID = 0xFD
MODEL = "rs-00"
KP, KD = 50.0, 5.0  # matches config/rebotarm_rs.yaml joint4 MIT gains


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--channel", default="can4")
    args = parser.parse_args()

    ctrl = Controller(args.channel)
    m = ctrl.add_robstride_motor(MOTOR_ID, FEEDBACK_ID, MODEL)

    try:
        pos0 = m.robstride_get_param_f32(0x7019)
        print(f"current position: {pos0:+.4f} rad")
        print("enabling joint4, MIT mode, holding this exact position...")
        # Mode-then-enable, matching RebotArmEndPose.start()'s real sequence
        # (JointGroup.mode_mit() -> ensure_mode, then JointGroup.enable() ->
        # Controller.enable_all()) - the first version of this script had
        # these reversed, which can matter for some actuator firmwares.
        m.ensure_mode(Mode.MIT, 1000)
        ctrl.enable_all()
        time.sleep(0.2)

        print("try gently pushing/pulling joint4 now - watch err below.")
        print("Ctrl+C to stop early.\n")
        t_end = time.monotonic() + args.duration
        while time.monotonic() < t_end:
            m.send_mit(pos0, 0.0, KP, KD, 0.0)
            m.request_feedback()
            ctrl.poll_feedback_once()
            try:
                pos = m.robstride_get_param_f32(0x7019, 60)
            except CallError:
                pos = float("nan")
            print(f"  target={pos0:+.4f}  live_pos={pos:+.4f}  err={pos0 - pos:+.4f}   ", end="\r")
            time.sleep(0.05)
        print()
    except KeyboardInterrupt:
        print("\nstopped early")
    finally:
        try:
            m.disable()
        except Exception:
            pass
        ctrl.shutdown()
        ctrl.close()
        print("joint4 disabled.")


if __name__ == "__main__":
    main()
