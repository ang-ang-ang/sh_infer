"""Own the GDK session, observations, model HTTP client and motion queue."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import threading
import time
import uuid
import numpy as np
from .control import ServoLoop
from .g2_adapter import G2Robot, validate_stop_config, wait_for_initial_state
from .observation import encode
from .run_log import RunLog
from .safety import SafetyTrip
from .service_http import JSON, request, serve, service_args
from .settings import load_config, stop_options

LEASE_S = 3.0


class RobotService:
    routes = dict.fromkeys(("/start", "/heartbeat", "/observe", "/infer", "/execute", "/stop"), JSON)

    def __init__(self, config, model_url, dry_run=False, manual_estop=None, ignore_chassis_pedal_fault=None):
        manual_estop, ignore_chassis_pedal_fault = stop_options(
            config["robot"], manual_estop, ignore_chassis_pedal_fault)
        self.config = config
        self.model_url = model_url
        self.manual_estop = manual_estop
        self.ignore_chassis_pedal_fault = ignore_chassis_pedal_fault
        self.health = {"role": "robot", "dry_run": dry_run, "manual_estop": manual_estop,
                       "ignore_chassis_pedal_fault": ignore_chassis_pedal_fault}
        self.operation = threading.Lock()
        self.lifecycle = threading.Lock()
        self.closing = threading.Event()
        self.session = self.robot = self.servo = self.log = None
        self.phase = "idle"
        self.cycle = 0
        self.last_beat = 0.
        self.observation = self.prediction = None
        self.outcome = None

    def start(self, data):
        token = uuid.UUID(hex=data["session"]).hex
        if token != data["session"] or type(data["replan_steps"]) is not int or not 1 <= data["replan_steps"] < 48:
            raise ValueError("Invalid session or replan cadence")
        single_step = data.get("single_step", False)
        if type(single_step) is not bool or (single_step and data["replan_steps"] != 1):
            raise ValueError("Single-step execution requires one action step")
        with self.lifecycle:
            if self.session is not None or self.closing.is_set():
                raise RuntimeError("Robot service already used by a session")
            self.session = token
            self.last_beat = time.monotonic()
        robot_cfg = self.config["robot"]
        robot_cfg["replan_steps"] = data["replan_steps"]
        robot_cfg["manual_estop"] = self.manual_estop
        robot_cfg["ignore_chassis_pedal_fault"] = self.ignore_chassis_pedal_fault
        if not self.health["dry_run"] and not self.manual_estop:
            validate_stop_config(robot_cfg)
        peer = request(self.model_url, "/health")
        if peer != {"role": "model", "dry_run": self.health["dry_run"], "instance": data["model_instance"]}:
            raise RuntimeError("Robot and manager selected different model services or run modes")
        self.model_instance = peer["instance"]
        folder = Path(self.config["execution"]["log_dir"]) / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        self.log = RunLog(folder)
        (folder / "config.json").write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.health["dry_run"]:
            from .simulated_robot import FakeRobot
            self.robot = FakeRobot()
            self.robot.check_status()
        else:
            self.robot = G2Robot(robot_cfg)
            self.robot.validate_stop_capability()
            self.robot.check_status(startup_timeout_s=robot_cfg.get("initial_status_timeout_s", 5.0))
        # Camera subscriptions start more slowly than joint feedback. Warm them
        # before creating the running feedback guard or changing control mode.
        wait_for_initial_state(self.robot, robot_cfg.get("initial_status_timeout_s", 5.0))
        images, _, stamp = self.robot.observe(self.config["execution"]["instruction"])
        self.log.emit("cameras_ready", timestamp_ns=stamp,
                      image_shapes={name: list(image.shape) for name, image in images.items()})
        servo = ServoLoop(self.robot, robot_cfg, self.log.emit, single_step=single_step)
        with self.lifecycle:
            if self.closing.is_set():
                raise RuntimeError("Session stopped during startup")
            self.servo = servo
        self.robot.prepare_control()
        servo.start()
        self.phase = "observe"
        self.last_beat = time.monotonic()
        threading.Thread(target=self.watch_manager, name="manager-lease", daemon=True).start()
        return {"run_dir": str(folder), "single_step": single_step}

    def watch_manager(self):
        while not self.closing.wait(.2):
            if time.monotonic() - self.last_beat > LEASE_S:
                self.finish("manager heartbeat expired", True)
                return

    def handle(self, path, data):
        if path != "/start" and (self.session is None or data.get("session") != self.session):
            raise ValueError("Unknown session")
        if path == "/stop":
            return self.finish(str(data["reason"]), data["reason"] != "completed")
        if path == "/heartbeat":
            if self.closing.is_set():
                raise RuntimeError("Session stopped")
            if self.servo is not None:
                self.servo.check()
            self.last_beat = time.monotonic()
            return {}
        if not self.operation.acquire(blocking=False):
            raise RuntimeError("Another robot operation is in progress")
        failed_start = False
        try:
            if self.closing.is_set():
                raise RuntimeError("Session stopped")
            if path == "/start":
                if self.session is not None:
                    raise ValueError("Session already started")
                try:
                    return self.start(data)
                except Exception as exc:
                    failed_start = self.session is not None
                    if failed_start:
                        self.closing.set()
                        if self.log is not None and self.servo is None:
                            self.log.emit("fault", stage="startup", error=str(exc))
                    raise
            self.servo.check()
            if path != "/" + self.phase or type(data.get("cycle")) is not int or data["cycle"] != self.cycle:
                raise ValueError("Unexpected stage or stale cycle")
            if path == "/observe":
                self.started = time.monotonic()
                self.source_frame = self.servo.observation_frame()
                self.observation = self.robot.observe(self.config["execution"]["instruction"])
                self.obs_id = uuid.uuid4().hex
                self.phase = "infer"
                return {"id": self.obs_id}
            if data.get("id") != self.obs_id:
                raise ValueError("Observation ID mismatch")
            horizon_s = self.config["robot"]["action_horizon"] / self.config["robot"]["action_hz"]
            remaining = horizon_s - (time.monotonic() - self.started)
            if remaining <= 0:
                raise RuntimeError("Observation exceeded action horizon")
            images, state, stamp = self.observation
            if path == "/infer":
                result = request(self.model_url, "/predict", encode(self.obs_id, images, state, stamp), timeout=remaining)
                if result.get("id") != self.obs_id or result.get("instance") != self.model_instance:
                    raise RuntimeError("Model result does not match the observation or model instance")
                actions = np.asarray(result["actions"], dtype=np.float64)
                elapsed = float(result["inference_s"])
                if actions.shape != (48, 16) or not np.isfinite(actions).all() or not np.isfinite(elapsed) or elapsed < 0:
                    raise ValueError("Invalid model prediction")
                self.servo.check()
                self.prediction = actions, elapsed
                self.phase = "execute"
                return {"id": self.obs_id, "inference_s": elapsed}
            actions, elapsed = self.prediction
            final_cycle = data.get("final_cycle", False)
            if type(final_cycle) is not bool:
                raise ValueError("final_cycle must be boolean")
            cadence = self.config["robot"]["replan_steps"]
            self.robot.check_status()
            candidate, info = self.servo.submit(actions, self.source_frame, self.cycle,
                                                expires_at=self.started + horizon_s,
                                                final_steps=cadence if final_cycle else None)
            evidence = self.log.path / f"cycle_{self.cycle:06d}"
            np.savez_compressed(str(evidence) + ".npz", raw_actions=actions, state=state, timestamp_ns=stamp,
                                source_frame=self.source_frame, inference_s=elapsed)
            np.savez_compressed(str(evidence) + "_rtc.npz", actions=candidate, **info)
            item = {"id": self.obs_id, "timestamp_ns": stamp, "inference_s": elapsed, **info}
            self.log.emit("cycle", **item)
            if self.servo.single_step:
                self.servo.send_single_step(self.started + horizon_s)
            first = info["first_editable_frame"]
            completed = self.servo.wait_until_steps(first + cadence, self.config["robot"]["sync_chunk_timeout_s"])
            item.update(executed_steps=completed - first, early_replan=completed < first + cadence)
            self.log.emit("execution", cycle=self.cycle, executed_steps=item["executed_steps"],
                          early_replan=item["early_replan"])
            self.cycle += 1
            self.phase = "done" if self.servo.single_step else "observe"
            self.observation = self.prediction = None
            return item
        except Exception as exc:
            if self.servo is not None and path != "/start":
                self.servo.trip(str(exc), {"stage": path})
            raise
        finally:
            self.operation.release()
            if failed_start:
                self.finish("startup_failed", True)

    def finish(self, reason, fault):
        # Latch before waiting for an in-flight camera/HTTP operation to drain.
        with self.lifecycle:
            self.closing.set()
            servo = self.servo
        if servo is not None:
            servo.trip(reason, fault=fault)
        with self.operation:
            if self.outcome is None:
                status = "fault" if fault or (servo is not None and servo.fault is not None) else reason
                try:
                    if servo is not None:
                        servo.stop(reason, fault=fault)
                except Exception:
                    status = "stop_failed"
                    raise
                finally:
                    try:
                        if self.robot is not None and (servo is None or not servo.threads_alive()):
                            self.robot.close()
                    finally:
                        self.outcome = {"status": status, "completed_cycles": self.cycle}
                        if self.log is not None:
                            self.log.finish(**self.outcome, servo_sent=servo.sent if servo else 0,
                                            completed_action_steps=servo.completed_sent_steps if servo else 0,
                                            skipped_servo_ticks=servo.skipped_servo_ticks if servo else 0,
                                            control_transport=("joint_control_request" if servo.single_step else "joint_servo_control") if servo else None,
                                            physical_robot_connected=self.robot is not None and not self.health["dry_run"])
            if self.outcome["status"] == "stop_failed":
                raise RuntimeError("Robot stop could not be confirmed")
            return self.outcome

    def close(self):
        self.finish("service_shutdown", True)


def main():
    parser = service_args("robot", 8766)
    parser.add_argument("--model-url", default="http://127.0.0.1:8765")
    parser.add_argument("--manual-estop", action=argparse.BooleanOptionalAction, default=None,
                        help="use the operator's physical E-stop; default from config")
    parser.add_argument("--ignore-chassis-pedal-fault", action=argparse.BooleanOptionalAction, default=None,
                        help="compatibility option for manual E-stop mode; default from config")
    args = parser.parse_args()
    serve(RobotService(load_config(args.config), args.model_url, args.dry_run,
                       args.manual_estop, args.ignore_chassis_pedal_fault), args)


if __name__ == "__main__":
    main()
