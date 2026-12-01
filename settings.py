"""Configuration and asset checks for the HTTP services."""
import json
from pathlib import Path

import numpy as np


def stop_options(robot, manual_estop=None, ignore_chassis_pedal_fault=None):
    manual = robot.get("manual_estop", True) if manual_estop is None else manual_estop
    ignore = (manual and robot.get("ignore_chassis_pedal_fault", True)
              if ignore_chassis_pedal_fault is None else ignore_chassis_pedal_fault)
    if ignore and not manual:
        raise ValueError("Ignoring chassis pedal status requires manual E-stop mode")
    return manual, ignore


def read_config(path: Path):
    path = path.resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    for section in ("model", "execution"):
        if section in config:
            for key, value in list(config[section].items()):
                if key.endswith("_dir") or key.endswith("_path") or key in {"checkpoint", "base_model", "norm_stats", "data_path", "prompt_embedding", "project_root"}:
                    if isinstance(value, str):
                        candidate = Path(value).expanduser()
                        config[section][key] = str((candidate if candidate.is_absolute() else path.parent / candidate).resolve())
    return config


def load_config(path: Path):
    from .rtc import ActionTimeline
    from .safety import validate_safety_config

    config = read_config(path)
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
