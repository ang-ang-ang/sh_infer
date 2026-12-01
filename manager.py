"""Start the independent HTTP services and asynchronously coordinate each cycle."""
import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid
from .service_http import request
from .settings import read_config, stop_options
from .g2_adapter import validate_stop_config


def run(config, cycles=None, replan_steps=None, dry_run=False, model_url=None, robot_url=None,
        manual_estop=None, ignore_chassis_pedal_fault=None):
    manual_estop, ignore_chassis_pedal_fault = stop_options(
        config["robot"], manual_estop, ignore_chassis_pedal_fault)
    if not dry_run and not manual_estop:
        validate_stop_config(config["robot"])
    root = Path(__file__).resolve().parent
    execution = config["execution"]
    model_cfg = config.get("services", {}).get("model", {})
    robot_cfg = config.get("services", {}).get("robot", {})
    timeout = float(robot_cfg.get("startup_timeout_s", 120))
    base = Path(execution["log_dir"])
    base.mkdir(parents=True, exist_ok=True)
    manager = uuid.uuid4().hex
    config_path = base / f"manager-{manager}.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    processes, files, ready = [], [], []
    shared = {"session": uuid.uuid4().hex, "model_instance": None}

    def launch(role, url, default_port, python, service_model_url=None):
        explicit = url is not None
        ready_path = None if explicit else base / f".{manager}-{role}.ready"
        command = [python, "-m", f"sh_infer.{role}_service", "--config", str(config_path),
                   "--port", str(default_port)]
        if role == "robot":
            command.extend(["--model-url", service_model_url])
            if manual_estop:
                command.append("--manual-estop")
            if ignore_chassis_pedal_fault:
                command.append("--ignore-chassis-pedal-fault")
        if dry_run:
            command.append("--dry-run")
        if ready_path is not None:
            command.extend(["--ready-file", str(ready_path)])
        stdout_path = base / f".{manager}-{role}.log"
        stream = stdout_path.open("w", encoding="utf-8")
        files.append(stream)
        process = subprocess.Popen(command, cwd=root.parent, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        processes.append(process)
        ready.append(ready_path)
        if explicit:
            origin = url
        else:
            deadline = time.monotonic() + timeout
            while not ready_path.exists():
                if process.poll() is not None:
                    raise RuntimeError(f"{role} service exited during startup: {stdout_path.read_text(errors='replace')[-4000:]}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{role} service did not become ready. Log: {stdout_path}")
                time.sleep(.1)
            origin = ready_path.read_text(encoding="utf-8")
        health = wait_health(origin, process if not explicit else None, timeout)
        if health.get("role") != role or bool(health.get("dry_run")) != dry_run:
            raise RuntimeError(f"{role} health mismatch: {health}")
        if role == "robot" and (bool(health.get("manual_estop")) != manual_estop or
                                bool(health.get("ignore_chassis_pedal_fault")) != ignore_chassis_pedal_fault):
            raise RuntimeError(f"Robot service operating mode mismatch: {health}")
        return origin, health

    robot_origin = None
    completed_normally = False
    try:
        model_python = model_cfg.get("python", sys.executable)
        robot_python = robot_cfg.get("python", sys.executable)
        model_origin, model_health = launch("model", model_url, int(model_cfg.get("port", 8765)), model_python)
        shared["model_instance"] = model_health["instance"]
        chosen_robot_url = robot_url or robot_cfg.get("url")
        robot_origin, robot_health = launch("robot", chosen_robot_url, int(robot_cfg.get("port", 8766)),
                                            robot_python, model_origin)
        robot_data = {"session": shared["session"], "model_instance": model_health["instance"],
                      "replan_steps": replan_steps if replan_steps is not None else config["robot"]["replan_steps"]}
        limit = config["execution"].get("cycles", 0) if cycles is None else cycles
        robot_data["single_step"] = limit == 1 and robot_data["replan_steps"] == 1
        async def exchange(path, data=None, request_timeout=5):
            return await asyncio.to_thread(request, robot_origin, path, data, request_timeout)

        async def maintain_lease():
            while True:
                await asyncio.sleep(.7)
                await exchange("/heartbeat", {"session": shared["session"]}, 1.5)

        async def coordinate():
            start = await exchange("/start", robot_data, timeout)
            if robot_data["single_step"] and start.get("single_step") is not True:
                raise RuntimeError("Robot service did not confirm single-step execution")
            print(json.dumps({"robot_service": robot_origin, "model_service": model_origin,
                              "run_dir": start.get("run_dir"), "dry_run": dry_run}), flush=True)
            lease = asyncio.create_task(maintain_lease())
            completed = 0
            try:
                while limit <= 0 or completed < limit:
                    phase = {"session": shared["session"], "cycle": completed}
                    observation = await exchange("/observe", phase)
                    phase["id"] = observation["id"]
                    await exchange("/infer", phase, 45)
                    phase["final_cycle"] = completed + 1 == limit
                    cycle = await exchange("/execute", phase, 35)
                    print(json.dumps(cycle, ensure_ascii=False), flush=True)
                    completed += 1
                return {"completed_cycles": completed}
            finally:
                lease.cancel()
                await asyncio.gather(lease, return_exceptions=True)

        result = asyncio.run(coordinate())
        completed_normally = True
        return result
    finally:
        if robot_origin is not None:
            try:
                request(robot_origin, "/stop", {"session": shared["session"],
                                               "reason": "completed" if completed_normally else "manager_failure"},
                        timeout=10)
            except Exception as exc:
                print(f"Robot stop request failed: {exc}. Use physical E-stop if needed.", file=sys.stderr, flush=True)
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        for stream in files:
            stream.close()
        for path in ready:
            if path is not None:
                path.unlink(missing_ok=True)
        config_path.unlink(missing_ok=True)


def wait_health(origin, process, timeout):
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"Service exited during initialization: {last_error}")
        try:
            return request(origin, "/health", timeout=2)
        except Exception as exc:
            last_error = exc
            time.sleep(.2)
    raise TimeoutError(f"Service health timeout: {last_error}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "config.json")
    parser.add_argument("--cycles", type=int)
    parser.add_argument("--replan-steps", type=int)
    parser.add_argument("--dry-run", action="store_true", help="run both HTTP services against a loopback fake robot")
    parser.add_argument("--manual-estop", action=argparse.BooleanOptionalAction, default=None,
                        help="use the operator's physical E-stop; default from config")
    parser.add_argument("--ignore-chassis-pedal-fault", action=argparse.BooleanOptionalAction, default=None,
                        help="compatibility option for manual E-stop mode; default from config")
    parser.add_argument("--model-url", help="use an already-running model service")
    parser.add_argument("--robot-url", help="use an already-running robot service")
    args = parser.parse_args()
    result = run(read_config(args.config), args.cycles, args.replan_steps, args.dry_run, args.model_url, args.robot_url,
                 args.manual_estop, args.ignore_chassis_pedal_fault)
    print(f"Manager completed: {result}", flush=True)


if __name__ == "__main__":
    main()
