"""Replay recorded G2 positions at their original speed using GDK servo control."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

from .g2_adapter import ACTION_NAMES, ARM_HIGH, ARM_LOW, ARM_NAMES, HIGH, LOW, G2Robot, wait_for_initial_state
from .settings import read_config, stop_options

TOPIC = "/hal/joint_states"
PREDICTION_TOPIC = "/sh_inference/predicted/joint_states"
RECORDED_NAMES = tuple(f"arm_{side}_j{i}" for side in ("l", "r") for i in range(1, 8))
ROOT = Path(__file__).resolve().parent
CLOSED_GRIPPER_RECORDINGS = {
    ROOT / "sh_lerobot" / "episode_000000_0.mcap",
    ROOT / "sh_lerobot" / "episode_000001_0.mcap",
}
SERVO_HZ = 100.


def load_trajectory(path, cfg, *, topic=TOPIC, speed=1.):
    if topic not in (TOPIC, PREDICTION_TOPIC):
        raise ValueError(f"Unsupported trajectory topic {topic}")
    if not np.isfinite(speed) or not 0. < speed <= 1.:
        raise ValueError("Replay speed must be in (0, 1]")
    predicted = topic == PREDICTION_TOPIC
    expected_names = ACTION_NAMES if predicted else RECORDED_NAMES
    stamps, positions = [], []
    with path.open("rb") as stream:
        reader = make_reader(stream, validate_crcs=True, decoder_factories=[DecoderFactory()])
        for schema, _, msg, state in reader.iter_decoded_messages(topics=[topic], log_time_order=False):
            if schema.name != "sensor_msgs/msg/JointState":
                raise ValueError(f"Unexpected schema {schema.name} on {topic}")
            if (len(state.name) != len(expected_names) or set(state.name) != set(expected_names)
                    or len(state.position) != len(expected_names)):
                raise ValueError(f"Unexpected arm layout in frame {len(stamps)}")
            angles = dict(zip(state.name, state.position))
            positions.append([angles[name] for name in expected_names])
            stamps.append(msg.log_time)
    if len(stamps) < 2:
        raise ValueError(f"Missing trajectory on {topic}")
    seconds = (np.asarray(stamps, dtype=np.int64) - stamps[0]) / 1e9
    intervals = np.diff(seconds)
    if np.any(intervals <= 0) or intervals.max() > cfg["max_servo_gap_s"]:
        raise ValueError("Recorded timestamps are discontinuous")
    targets = np.asarray(positions, dtype=np.float64) if predicted else np.deg2rad(positions)
    low, high = (LOW, HIGH) if predicted else (ARM_LOW, ARM_HIGH)
    if not np.isfinite(targets).all() or np.any(targets < low) or np.any(targets > high):
        raise ValueError("Trajectory positions exceed the configured G2 joint limits")
    delta_deg = np.rad2deg(np.abs(np.diff(targets[:, :14], axis=0)))
    if predicted:
        peak_speed = float((delta_deg / (intervals[:, None] / speed)).max())
        speed_limit = cfg["jump_detection"]["feedback_max_speed_deg_s"]
        if peak_speed >= speed_limit:
            raise ValueError(f"Predicted trajectory reaches {peak_speed:.1f} deg/s at speed {speed:g}; "
                             f"choose --speed below {speed * speed_limit / peak_speed:.3f}")
        jumps = int(np.count_nonzero((delta_deg >= cfg["jump_detection"]["estop_step_deg"]).any(axis=1)))
        print(f"Prediction arm max interval step {delta_deg.max():.3f} deg; {jumps} large boundaries; "
              f"peak at requested speed {peak_speed:.1f} deg/s", flush=True)
    elif delta_deg.max() >= cfg["jump_detection"]["estop_step_deg"]:
        raise ValueError("Recorded trajectory contains an excessive single-frame jump")
    if not predicted and path.resolve() in CLOSED_GRIPPER_RECORDINGS:
        # The operator confirmed that both OmniPickers were closed throughout.
        # The varying 0-100 channels have no established position calibration.
        closed = cfg["gripper_closed_rad"]
        if closed != 0.0:
            raise ValueError("Expected OmniPicker closed position of 0 rad")
        targets = np.column_stack((targets, np.full((len(targets), 2), closed)))
    return seconds / speed, targets


def preflight(robot, first, cfg, *, wait_for_feedback=True):
    robot.check_status(startup_timeout_s=cfg["initial_status_timeout_s"])
    if wait_for_feedback:
        current = wait_for_initial_state(robot, cfg["initial_status_timeout_s"])
    else:
        current = robot.read_state()
    error = np.rad2deg(np.abs(current.position[:14] - first[:14]))
    joint = int(np.argmax(error))
    print(f"Start error {error[joint]:.3f} deg at {ARM_NAMES[joint]}", flush=True)
    return current


def servo_trajectory(seconds, targets):
    """Interpolate the recorded positions onto the SDK's 100 Hz time grid."""
    ticks = np.append(np.arange(0., seconds[-1], 1. / SERVO_HZ), seconds[-1])
    positions = np.column_stack([np.interp(ticks, seconds, values) for values in targets.T])
    return ticks, positions


def replay(robot, seconds, targets, cfg, log):
    robot.validate_stop_capability()
    preflight(robot, targets[0], cfg)
    ticks, positions = servo_trajectory(seconds, targets)
    log_started = time.monotonic()
    reason = "interrupted"

    def record(kind, **fields):
        log.write(json.dumps(dict(kind=kind, elapsed_s=time.monotonic()-log_started, **fields)) + "\n")

    try:
        robot.prepare_control()
        print("Moving to the recorded start pose...", flush=True)
        if len(targets[0]) == len(ACTION_NAMES):
            robot.send_action(targets[0])
        else:
            robot.send_arm_positions(targets[0])
        record("start_pose", target_rad=targets[0].tolist())
        print(f"Streaming {seconds[-1]:.3f}s of recorded motion at {SERVO_HZ:g} Hz", flush=True)
        started = time.monotonic()
        feedback_due = progress_due = started
        sent = skipped = tick = 0
        while tick < len(ticks):
            time.sleep(max(0., started + ticks[tick] - time.monotonic()))
            # Follow recorded wall time. Do not queue a burst of old points
            # after a late SDK call or OS scheduling pause.
            now = time.monotonic()
            current = max(tick, int(np.searchsorted(ticks, now-started, side="right"))-1)
            skipped += current - tick
            offset, target = ticks[current], positions[current]
            before = time.monotonic()
            robot.send_servo_positions(target, control_period=.02)
            after = time.monotonic()
            source_frame = max(0, int(np.searchsorted(seconds, offset, side="right"))-1)
            record("command", tick=current, frame=source_frame, recorded_s=float(offset),
                   target_rad=target.tolist(), sdk_s=after-before, lateness_s=before-started-offset)
            sent += 1
            if after >= feedback_due or current+1 == len(ticks):
                sample = robot.read_state()
                actual = sample.position[:len(target)]
                record("feedback", frame=source_frame, recorded_s=float(offset),
                       timestamp_ns=sample.timestamp_ns, actual_rad=actual.tolist(),
                       max_error_deg=float(np.rad2deg(np.abs(actual-target)).max()))
                feedback_due = time.monotonic() + .05
            if after >= progress_due or current+1 == len(ticks):
                print(f"{source_frame+1}/{len(seconds)}  recorded={offset:.2f}s  wall={after-started:.2f}s",
                      flush=True)
                log.flush()
                progress_due = after + 1.
            tick = current + 1
        record("timing", recorded_duration_s=float(seconds[-1]), actual_duration_s=time.monotonic()-started,
               servo_commands=sent, skipped_servo_ticks=skipped)
        reason = "completed"
    except Exception as exc:
        reason = str(exc)
        raise
    finally:
        report = robot.emergency_stop(reason)
        if report.get("physical_estop_required", True) and not report.get("manual_operator_action_required", False):
            print("SDK stop unconfirmed. Use the physical E-stop.", file=sys.stderr, flush=True)
        record("stop", reason=reason, stop=report)
        log.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--topic", choices=(TOPIC, PREDICTION_TOPIC), default=TOPIC,
                        help="recorded arms are degrees; predicted named arms/tools are native radians")
    parser.add_argument("--speed", type=float, default=1., help="playback speed in (0, 1]; 0.25 is quarter speed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="read hardware status and compare start pose")
    mode.add_argument("--live", action="store_true", help="replay arm positions on the G2")
    parser.add_argument("--manual-estop", action=argparse.BooleanOptionalAction, default=None,
                        help="use the operator's physical E-stop; default from config")
    parser.add_argument("--ignore-chassis-pedal-fault", action=argparse.BooleanOptionalAction, default=None,
                        help="compatibility option for manual E-stop mode; default from config")
    parser.add_argument("--frames", type=int, help="limit replay to the first N frames")
    args = parser.parse_args()
    config = read_config(ROOT / "config.json")
    manual, ignore = stop_options(config["robot"], args.manual_estop, args.ignore_chassis_pedal_fault)
    cfg = dict(config["robot"], manual_estop=manual, ignore_chassis_pedal_fault=ignore)
    seconds, targets = load_trajectory(args.file, cfg, topic=args.topic, speed=args.speed)
    if args.frames is not None:
        if not 1 <= args.frames <= len(seconds):
            parser.error(f"--frames must be in [1, {len(seconds)}]")
        seconds, targets = seconds[:args.frames], targets[:args.frames]
    has_grippers = targets.shape[1] == len(ACTION_NAMES)
    if args.topic == PREDICTION_TOPIC:
        mode_label = "predicted arms and grippers in native radians"
    else:
        mode_label = "arms and both grippers closed (0 rad)" if has_grippers else "arms only"
    print(f"{args.file.name}  {args.topic}  {len(seconds)} frames  {seconds[-1]:.3f}s  "
          f"speed={args.speed:g}  {mode_label}", flush=True)
    if not (args.live or args.check):
        return
    robot = G2Robot(cfg)
    try:
        if args.check:
            preflight(robot, targets[0], cfg)
        else:
            path = Path(config["execution"]["log_dir"]) / datetime.now(timezone.utc).strftime("replay_%Y%m%d_%H%M%S_%f.jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as log:
                print(f"Replay log: {path}", flush=True)
                joints = ACTION_NAMES if has_grippers else ARM_NAMES
                log.write(json.dumps(dict(file=str(args.file.resolve()), topic=args.topic, unit="radians",
                                          speed=args.speed, joints=joints, frames=len(seconds)))+"\n")
                replay(robot, seconds, targets, cfg, log)
    finally:
        robot.close()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(str(exc))
