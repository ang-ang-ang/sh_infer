"""Validate SH assets and dispatch the independent model/robot HTTP services."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
import traceback

import numpy as np

from .control import ServoLoop
from .g2_adapter import G2Robot, validate_stop_config
from .run_log import RunLog
from .safety import validate_safety_config
from .rtc import ActionTimeline
from .model_bridge import SHPolicy
from .settings import stop_options


def load_config(path: Path):
    path = path.resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    for section in ("model", "execution"):
        if section in config:
            for key, value in list(config[section].items()):
                if key.endswith("_dir") or key.endswith("_path") or key in {"checkpoint", "base_model", "norm_stats", "data_path", "prompt_embedding", "project_root"}:
                    if isinstance(value, str):
                        candidate = Path(value).expanduser()
                        config[section][key] = str((candidate if candidate.is_absolute() else path.parent / candidate).resolve())
    robot = config["robot"]
    if robot["action_horizon"] != 48 or robot["action_hz"] != 20 or robot["servo_hz"] != 100:
        raise ValueError("SH/G2 configuration requires horizon=48, action_hz=20, servo_hz=100")
    if not config["execution"].get("instruction", "").strip():
        config["execution"]["instruction"] = config["model"]["prompt"]
    log_dir = Path(config["execution"].get("log_dir", "runs")).expanduser()
    config["execution"]["log_dir"] = str((log_dir if log_dir.is_absolute() else path.parent / log_dir).resolve())
    validate_safety_config(robot)
    ActionTimeline(np.zeros(16), robot["action_hz"], robot["servo_hz"], robot["rtc"]["blend_steps"])
    if not 1 <= robot["replan_steps"] < 48 or not np.isfinite(robot["max_servo_gap_s"]) or robot["max_servo_gap_s"] <= 0:
        raise ValueError("RTC requires replan_steps in [1,47] and a positive servo gap timeout")
    return config


def check_assets(config):
    model = config["model"]
    required = [model["project_root"], model["checkpoint"], model["base_model"], model["norm_stats"], model["data_path"], model["prompt_embedding"]]
    missing = [path for path in required if not Path(path).exists()]
    if missing:
        raise FileNotFoundError("Missing configured asset(s):\n" + "\n".join(missing))
    stats = json.loads(Path(model["norm_stats"]).read_text(encoding="utf-8"))
    for key in ("observation.state", "action"):
        for bound in ("q01", "q99"):
            values = stats["norm_stats"][key][bound]
            if len(values) != 16 or not np.isfinite(values).all():
                raise ValueError(f"{key}/{bound} must contain 16 finite values")
    metadata = stats.get("metadata", {})
    if metadata.get("action_horizon", 48) != 48:
        raise ValueError("Configured norm stats do not describe the required 48-step horizon")
    mask = metadata.get("delta_mask")
    if mask is not None and mask != [True] * 7 + [False] + [True] * 7 + [False]:
        raise ValueError(f"Unexpected SH delta_mask: {mask}")
    info_path = Path(model["data_path"]) / "meta" / "info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if int(info.get("fps", 20)) != 20:
            raise ValueError(f"SH checkpoint expects 20 Hz data, got {info.get('fps')}")
        if info.get("robot_type") != "custom_bimanual":
            raise ValueError(f"Expected custom_bimanual SH data, got {info.get('robot_type')}")
    embedding = np.load(model["prompt_embedding"], allow_pickle=False) if str(model["prompt_embedding"]).lower().endswith(".npy") else None
    if embedding is not None and (embedding.shape != (1, 64, 4096) or not np.isfinite(embedding).all()):
        raise ValueError(f"Prompt embedding must be finite [1,64,4096], got {embedding.shape}")
    embedding_meta = Path(model["prompt_embedding"]).with_name("embedding.json")
    if embedding_meta.is_file():
        metadata = json.loads(embedding_meta.read_text(encoding="utf-8"))
        cached_prompt = metadata.get("identity", {}).get("prompt")
        if cached_prompt is not None and cached_prompt != model["prompt"]:
            raise ValueError(f"Prompt embedding was generated for {cached_prompt!r}, configured prompt is {model['prompt']!r}")


def dry_run(config):
    from .test_safety import FakeRobot
    robot = FakeRobot()
    servo = ServoLoop(robot, config["robot"])
    actions = np.zeros((48, 16))
    actions[:, [7, 15]] = 1
    servo.start()
    try:
        servo.submit(actions, 0, 0)
        servo.wait_until_steps(2, 2)
    finally:
        servo.stop("dry_run_complete")
    if not robot.commands or robot.stop_calls != 1:
        raise AssertionError("Fake robot command/stop smoke test failed")
    print("dry-run ok: fake G2 feedback, RTC queue, 100 Hz servo and latched stop; no GDK or model loaded")


def run(config, cycles: int, replan_steps: int, dry: bool):
    config = copy.deepcopy(config)
    if not 1 <= replan_steps < 48:
        raise ValueError("replan_steps must be in [1,47] for RTC look-ahead")
    config["robot"]["replan_steps"] = replan_steps
    check_assets(config)
    if dry:
        dry_run(config)
        return
    manual, ignore = stop_options(config["robot"])
    config["robot"].update(manual_estop=manual, ignore_chassis_pedal_fault=ignore)
    if not manual:
        validate_stop_config(config["robot"])
    from datetime import datetime, timezone
    run_dir = Path(config["execution"]["log_dir"]) / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    log = RunLog(run_dir)
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    robot = servo = None
    armed = False
    status = "starting"
    count = 0
    try:
        policy = SHPolicy(config)
        robot = G2Robot(config["robot"])
        robot.validate_stop_capability()
        robot.observe(config["execution"]["instruction"])
        # Build/check initial feedback before changing control mode.
        servo = ServoLoop(robot, config["robot"], log.emit)
        armed = True
        robot.prepare_control()
        servo.start()
        while cycles <= 0 or count < cycles:
            observed_at = time.monotonic()
            source_frame = servo.observation_frame()
            images, state, timestamp_ns = robot.observe(config["execution"]["instruction"])
            actions, inference_s = policy.predict(images, state)
            servo.check()  # Late inference cannot restart a tripped session.
            evidence = run_dir / f"cycle_{count:06d}.npz"
            np.savez_compressed(evidence, raw_actions=actions, state=state, timestamp_ns=timestamp_ns,
                                source_frame=source_frame, inference_s=inference_s)
            horizon_s = config["robot"]["action_horizon"] / config["robot"]["action_hz"]
            candidate, info = servo.submit(actions, source_frame, count, expires_at=observed_at + horizon_s,
                                           final_steps=replan_steps if count + 1 == cycles else None)
            np.savez_compressed(run_dir / f"cycle_{count:06d}_rtc.npz", actions=candidate, **info)
            item = {"cycle": count, "timestamp_ns": timestamp_ns, "inference_s": inference_s, **info}
            log.emit("cycle", **item)
            print(json.dumps(item, ensure_ascii=False), flush=True)
            # Full old horizon continues while the next prediction runs. K is
            # now a re-observation cadence, not a truncation of the horizon.
            servo.wait_until_steps(info["first_editable_frame"] + replan_steps,
                                   float(config["robot"]["sync_chunk_timeout_s"]))
            count += 1
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        if armed and servo is not None:
            servo.trip("keyboard_interrupt", fault=False)
        print("Stopping after Ctrl-C", flush=True)
    except Exception as exc:
        status = "fault"
        if armed and servo is not None:
            servo.trip(str(exc), {"stage": "main"})
        log.emit("fault", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        try:
            if armed and servo is not None:
                servo.stop(status, fault=status == "fault")
        except Exception:
            status = "stop_failed"
            raise
        finally:
            try:
                # Never release the SDK underneath a blocked servo call.
                if robot is not None and (servo is None or not servo.threads_alive()):
                    robot.close()
            finally:
                log.finish(status=status, completed_cycles=count, servo_sent=0 if servo is None else servo.sent,
                           completed_action_steps=0 if servo is None else servo.completed_sent_steps,
                           physical_robot_connected=robot is not None)
                print(f"Run evidence: {run_dir}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--cycles", type=int, default=None, help="0 means run until Ctrl-C")
    parser.add_argument("--replan-steps", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="exercise both HTTP services with a loopback fake robot")
    parser.add_argument("--manual-estop", action=argparse.BooleanOptionalAction, default=None,
                        help="use the operator's physical E-stop; default from config")
    parser.add_argument("--ignore-chassis-pedal-fault", action=argparse.BooleanOptionalAction, default=None,
                        help="compatibility option for manual E-stop mode; default from config")
    parser.add_argument("--check-only", action="store_true", help="validate assets without loading the model or robot")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.check_only:
        check_assets(config)
        print("asset check ok")
        return 0
    cycles = config["execution"].get("cycles", 0) if args.cycles is None else args.cycles
    steps = config["robot"]["replan_steps"] if args.replan_steps is None else args.replan_steps
    from .manager import run as run_services

    run_services(config, int(cycles), int(steps), bool(args.dry_run), manual_estop=args.manual_estop,
                 ignore_chassis_pedal_fault=args.ignore_chassis_pedal_fault)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
