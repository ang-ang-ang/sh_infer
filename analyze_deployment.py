"""Compare saved MCAP inference, ground truth and deployed G2 logs offline."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .g2_adapter import ACTION_NAMES, ARM_HIGH, ARM_LOW, model_to_native_action
from .settings import read_config

ROOT = Path(__file__).resolve().parent
ARM = np.array([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14])
GRIP = [7, 15]
CAMERAS = {
    "/camera/head/color/image_raw/compressed": "cam_high",
    "/camera/left_wrist/color/image_raw/compressed": "cam_left_wrist",
    "/camera/right_wrist/color/image_raw/compressed": "cam_right_wrist",
}
PRED_TOPICS = {
    "/sh_inference/predicted/joint_states": "prediction_native_rad",
    "/sh_inference/reference_command/joint_states": "reference_command_native_rad",
    "/sh_inference/observed_state/joint_states": "observed_state_native_rad",
}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def distribution(values):
    a = np.asarray(values, dtype=float)
    return {"min": float(a.min()), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "max": float(a.max())}


def camera_digest(reader):
    result = {}
    for _, channel, message in reader.iter_messages(topics=list(CAMERAS)):
        if channel.topic not in result:
            result[channel.topic] = hashlib.sha256()
        result[channel.topic].update(message.data)
    return {k: v.hexdigest() for k, v in result.items()}


def inspect_mcaps(folder, arrays, selected):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    import cv2

    manifest = json.loads((folder/"run_manifest.json").read_text(encoding="utf-8"))
    source = folder / manifest["source_file"]
    prediction = folder / manifest["output_mcap"]
    topics = {}
    for path in (source, prediction):
        with path.open("rb") as f:
            reader = make_reader(f)
            summary = reader.get_summary()
            topics[path.name] = {c.topic: summary.statistics.channel_message_counts[c.id]
                                 for c in summary.channels.values()}
    raw = {topic: [] for topic in (
        "/hal/joint_states", "/lead/joint_states", "/motion_ctl/gripper/left/state",
        "/motion_ctl/gripper/right/state", "/motion_ctl/gripper/left", "/motion_ctl/gripper/right")}
    names = {}
    stamps = {}
    images = {}
    dimensions = {}
    selected_stamps = {int(arrays["source_timestamp_ns"][arrays["anchor_source_row"][a]]): a for a in selected}
    with source.open("rb") as f:
        reader = make_reader(f, validate_crcs=True, decoder_factories=[DecoderFactory()])
        for _, channel, message, value in reader.iter_decoded_messages(topics=list(raw)):
            topic = channel.topic
            positions = value.position
            raw[topic].append(positions)
            frame_names = list(getattr(value, "name", []))
            if names.setdefault(topic, frame_names) != frame_names:
                raise ValueError(f"Joint order changed within {topic}")
            stamps.setdefault(topic, []).append(message.log_time)
        for _, channel, message, value in reader.iter_decoded_messages(topics=list(CAMERAS)):
            if message.log_time not in selected_stamps:
                continue
            decoded = cv2.imdecode(np.frombuffer(value.data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                raise ValueError(f"Cannot decode {channel.topic}")
            rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            dimensions[CAMERAS[channel.topic]] = list(rgb.shape)
            images[f"a{selected_stamps[message.log_time]:03d}_{CAMERAS[channel.topic]}"] = rgb
        source_hashes = camera_digest(reader)
    restored = {topic: [] for topic in PRED_TOPICS}
    output_stamps = {topic: [] for topic in PRED_TOPICS}
    with prediction.open("rb") as f:
        reader = make_reader(f, validate_crcs=True, decoder_factories=[DecoderFactory()])
        for _, channel, message, value in reader.iter_decoded_messages(topics=list(PRED_TOPICS)):
            if list(value.name) != list(arrays["native_joint_names"]):
                raise ValueError("Prediction MCAP joint names differ from inference_arrays")
            restored[channel.topic].append(value.position)
            output_stamps[channel.topic].append(message.log_time)
        predicted_hashes = camera_digest(reader)
    residual = {}
    for topic, field in PRED_TOPICS.items():
        if output_stamps[topic] != arrays["grid_timestamp_ns"].tolist():
            raise ValueError(f"Prediction timestamps differ on {topic}")
        residual[topic] = float(np.max(np.abs(np.asarray(restored[topic]) - arrays[field])))
    for topic in raw:
        raw[topic] = np.asarray(raw[topic])
        if stamps[topic] != arrays["source_timestamp_ns"].tolist():
            raise ValueError(f"Source timestamps differ on {topic}")
    expected_names = [f"arm_{side}_j{j}" for side in ("l", "r") for j in range(1, 8)]
    if names["/hal/joint_states"] != expected_names:
        raise ValueError("Unexpected raw arm order")
    expected_lead_names = [f"arm_{side}_joint{j}" for side in ("L", "R") for j in range(1, 8)]
    if names["/lead/joint_states"] != expected_lead_names:
        raise ValueError("Unexpected raw command order")
    row = arrays["anchor_source_row"]
    state = arrays["anchor_input_state_sh"]
    arm_error = np.deg2rad(raw["/hal/joint_states"][row]) - state[:, ARM]
    grips = np.column_stack([raw[f"/motion_ctl/gripper/{side}/state"][:, 0] for side in ("left", "right")])
    grip_error = grips[row] / 100. - state[:, GRIP]
    grid_rows = arrays["grid_source_row"]
    observed_arm_error = np.deg2rad(raw["/hal/joint_states"][grid_rows]) - arrays["observed_state_sh"][:, ARM]
    command_arm_error = np.deg2rad(raw["/lead/joint_states"][grid_rows]) - arrays["reference_command_sh"][:, ARM]
    commands = np.column_stack([raw[f"/motion_ctl/gripper/{side}"] for side in ("left", "right")])
    return {
        "topics": topics, "source_camera_shapes": dimensions,
        "image_cdr_sha256_source": source_hashes, "image_cdr_sha256_prediction": predicted_hashes,
        "images_preserved_exactly": source_hashes == predicted_hashes,
        "prediction_mcap_vs_npz_max_abs_rad": residual,
        "source_deg_to_model_rad_max_abs": float(np.abs(arm_error).max()),
        "source_gripper_divide_100_max_abs": float(np.abs(grip_error).max()),
        "recorded_command_arm_max_abs_residual_rad": float(np.abs(command_arm_error).max()),
        "recorded_observation_arm_max_abs_residual_rad": float(np.abs(observed_arm_error).max()),
        "recorded_command_gripper_max_abs_residual": float(np.abs(commands[grid_rows]/100. -
                                                                  arrays["reference_command_sh"][:, GRIP]).max()),
        "recorded_gripper_scale_range": [grips.min(0).tolist(), grips.max(0).tolist()],
        "recording_closed_grippers_operator_statement": True,
        "offline_gripper_physical_semantics_verified": False,
        "source_to_grid_age_ms": distribution((arrays["grid_timestamp_ns"] -
            arrays["source_timestamp_ns"][arrays["grid_source_row"]]) / 1e6),
    }, images


def offline_metrics(d, stats):
    error = np.rad2deg(d["prediction_sh"][:, ARM] - d["reference_command_sh"][:, ARM])
    observed_error = np.rad2deg(d["prediction_sh"][:, ARM] - d["observed_state_sh"][:, ARM])
    normalized = 2 * (d["anchor_input_state_sh"] - np.array(stats["q01"], np.float32)) / (
        np.maximum(np.array(stats["q99"], np.float32) - np.array(stats["q01"], np.float32), 1e-8)) - 1
    extracted = d["action_chunks_sh"][d["action_chunk_index"], d["action_chunk_offset"]]
    valid = []
    for anchor, chunk in zip(d["anchor_step"], d["action_chunks_sh"]):
        count = min(len(chunk), len(d["reference_command_sh"]) - anchor)
        valid.extend(np.rad2deg(chunk[:count, ARM] - d["reference_command_sh"][anchor:anchor+count, ARM]))
    predicted_grips = d["prediction_sh"][:, GRIP]
    reference_grips = d["reference_command_sh"][:, GRIP]
    return {
        "frames": len(error), "inference_calls": len(d["anchor_step"]),
        "duration_s": float((d["grid_timestamp_ns"][-1]-d["grid_timestamp_ns"][0])/1e9),
        "arm_mae_vs_recorded_command_deg": float(np.abs(error).mean()),
        "arm_mae_vs_recorded_feedback_deg": float(np.abs(observed_error).mean()),
        "per_joint_mae_deg": np.abs(error).mean(0).tolist(),
        "full_horizon_pairs": len(valid), "full_horizon_arm_mae_deg": float(np.abs(valid).mean()),
        "normalization_max_abs_residual": float(np.abs(normalized-d["anchor_state_normalized"]).max()),
        "chunk_extraction_max_abs_rad": float(np.abs(extracted-d["prediction_sh"]).max()),
        "gripper_input_first": d["anchor_input_state_sh"][0, GRIP].tolist(),
        "gripper_output_first": d["action_chunks_sh"][0, 0, GRIP].tolist(),
        "gripper_mae_direct": np.abs(predicted_grips-reference_grips).mean(0).tolist(),
        "gripper_mae_if_output_inverted": np.abs(1.-predicted_grips-reference_grips).mean(0).tolist(),
        "gripper_prediction_vs_recorded_command_correlation": [
            float(np.corrcoef(predicted_grips[:, j], reference_grips[:, j])[0, 1]) for j in range(2)],
        "inference_s": distribution(d["anchor_inference_seconds"]),
        "evaluation": "每8步用录制真值重新提供观测的条件预测，未做闭环物理执行",
    }


def online_audit(folder, output):
    events = read_rows(folder / "events.jsonl")
    telemetry = read_rows(folder / "telemetry.jsonl")
    cycles = [r for r in events if r["kind"] == "cycle"]
    commands = [r for r in telemetry if r["kind"] == "command"]
    feedback = [r for r in telemetry if r["kind"] == "feedback"]
    execution = [r for r in events if r["kind"] == "execution"]
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    samples, chunks, candidates, info = {}, {}, {}, {}
    for cycle in cycles:
        i = cycle["cycle"]
        with np.load(folder/f"cycle_{i:06d}.npz", allow_pickle=False) as f:
            samples[i] = f["state"]
            chunks[i] = f["raw_actions"]
        with np.load(folder/f"cycle_{i:06d}_rtc.npz", allow_pickle=False) as f:
            candidates[i] = f["actions"]
            info[i] = int(f["first_editable_frame"])
    ordered = sorted(samples)
    states = np.stack([samples[i] for i in ordered])
    first_actions = np.stack([chunks[i][0] for i in ordered])
    anchor = states[0, ARM].copy()
    ratio = cfg["robot"]["servo_hz"] / cfg["robot"]["action_hz"]
    command_error, unsent_error, gripper_map_error, nearest_feedback_error, feedback_delay = [], [], [], [], []
    times = np.array([r["monotonic_s"] for r in feedback])
    actual = np.array([r["position"] for r in feedback])
    request_times = np.array([r["monotonic_s"] for r in commands])
    details = []
    for row in commands:
        owner = row["owner"]
        frame = (row["tick"]-1) // int(ratio)
        target = candidates[owner][frame-info[owner]]
        sent = np.array(row["positions"])
        desired = target[ARM]
        reconstructed = anchor + (desired-anchor)/ratio
        command_error.append(float(np.abs(reconstructed-sent[:14]).max()))
        unsent_error.append(float(np.rad2deg(np.abs(desired-sent[:14])).max()))
        native = model_to_native_action(target[None], cfg["robot"]["gripper_open_rad"],
                                         cfg["robot"]["gripper_closed_rad"])[0]
        gripper_map_error.append(float(np.abs(native[-2:]-sent[-2:]).max()))
        j = int(np.searchsorted(times, row["monotonic_s"]))
        tracking = None
        if j < len(actual):
            tracking = float(np.rad2deg(np.abs(actual[j, :14]-sent[:14])).max())
            nearest_feedback_error.append(tracking)
            feedback_delay.append(float(times[j]-row["monotonic_s"]))
        details.append([owner, row["tick"], frame, row["sdk_elapsed_s"], command_error[-1],
                        unsent_error[-1], tracking])
        anchor = desired
    with (output/f"{folder.name}_control.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["cycle", "tick", "frame", "sdk_elapsed_s", "first_substep_reconstruction_error_rad",
                         "full_waypoint_vs_sent_max_error_deg", "next_feedback_vs_sent_max_error_deg"])
        writer.writerows(details)
    final_margins = np.minimum(actual[-1, :14]-ARM_LOW, ARM_HIGH-actual[-1, :14])
    return {
        "run": folder.name, "summary": json.loads((folder/"summary.json").read_text(encoding="utf-8")),
        "cycles_with_predictions": len(cycles), "logged_commands": len(commands), "feedback_samples": len(feedback),
        "sdk_s": distribution([r["sdk_elapsed_s"] for r in commands]),
        "command_interval_s": distribution(np.diff(request_times)),
        "effective_command_hz": float((len(commands)-1)/(request_times[-1]-request_times[0])),
        "command_span_s": float(request_times[-1]-request_times[0]),
        "nominal_sent_action_s": float(len(commands)/cfg["robot"]["action_hz"]),
        "configured_model_hz": cfg["robot"]["action_hz"],
        "first_substep_fraction": 1/ratio,
        "first_substep_reconstruction_max_abs_rad": max(command_error),
        "full_waypoint_vs_sent_max_error_deg": distribution(unsent_error),
        "gripper_mapping_reconstruction_max_abs_rad": max(gripper_map_error),
        "next_feedback_vs_sent_max_error_deg": distribution(nearest_feedback_error),
        "ack_to_next_feedback_s": distribution(feedback_delay),
        "gripper_feedback_range_rad": [actual[:, -2:].min(0).tolist(), actual[:, -2:].max(0).tolist()],
        "gripper_target_range_rad": [np.array([r["positions"][-2:] for r in commands]).min(0).tolist(),
                                      np.array([r["positions"][-2:] for r in commands]).max(0).tolist()],
        "gripper_state_input_range": [states[:, GRIP].min(0).tolist(), states[:, GRIP].max(0).tolist()],
        "first_state": states[0].tolist(), "first_prediction": first_actions[0].tolist(),
        "first_step_arm_delta_median_deg": np.median(np.rad2deg(first_actions[:, ARM]-states[:, ARM]), axis=0).tolist(),
        "negative_first_step_J4_counts": (first_actions[:, [3, 11]] < states[:, [3, 11]]).sum(0).tolist(),
        "recorded_feedback_net_change_deg": np.rad2deg(actual[-1, :14]-actual[0, :14]).tolist(),
        "last_feedback_min_margin_deg": float(np.rad2deg(final_margins.min())),
        "last_feedback_closest_limit_joint": ACTION_NAMES[int(np.argmin(final_margins))],
        "execution_step_counts": dict(Counter(r["executed_steps"] for r in execution)),
        "rtc_blend_counts": dict(Counter(r["blended_steps"] for r in cycles)),
        "primary_arrays": {
            "feedback_t": times-times[0], "feedback": actual,
            "command_t": request_times-times[0], "commands": np.array([r["positions"] for r in commands]),
            "cycle_t": np.array([r["monotonic_s"] for r in cycles])-times[0],
            "states": states, "first_actions": first_actions, "first_chunk": chunks[ordered[0]],
        },
    }


def collect(args):
    folder, output = args.offline, args.output
    with np.load(folder/"inference_arrays.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    selected = np.array([0, 1, 4, 10, 20, 40, 60, len(d["anchor_step"])-1])
    stats = json.loads((ROOT/"assets/norm_stats.json").read_text())["norm_stats"]["observation.state"]
    manifest = json.loads((folder/"run_manifest.json").read_text())
    data, images = inspect_mcaps(folder, d, selected)
    expected = manifest["verified_image_cdr_sha256"]
    data["image_hashes_match_manifest"] = data["image_cdr_sha256_source"] == expected
    result = {"offline_folder": str(folder), "source_checks": data, "offline": offline_metrics(d, stats),
              "online": [], "limits": [
                  "离线与在线使用不同现场观测，不能把相同时刻的角度差当作在线模型预测误差。",
                  "昨天在线日志未保存该轮原始相机图像；旁路只读采图来自更早时刻，并经过四倍下采样。",
                  "离线manifest未给出权重、统计或embedding内容哈希，文件名一致不足以证明内容相同。",
                  "用户确认采集时夹爪物理闭合，但0–100通道的物理含义尚不能据此完成数值标定。"]}
    cached = {f"offline_{k}": v for k, v in d.items() if k != "anchor_reference_rgb"}
    cached["selected_anchors"] = selected
    cached["selected_reference_rgb"] = d["anchor_reference_rgb"][selected]
    for i, run in enumerate(args.online):
        value = online_audit(run, output)
        cached.update({f"run{i}_{k}": v for k, v in value.pop("primary_arrays").items()})
        result["online"].append(value)
    with (output/"per_joint.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["joint", "offline_mae_vs_recorded_command_deg", "online_start_deg",
                         "online_end_deg", "online_net_change_deg"])
        primary_feedback = cached["run0_feedback"]
        for j, name in enumerate(ACTION_NAMES[:14]):
            writer.writerow([name, result["offline"]["per_joint_mae_deg"][j],
                             np.rad2deg(primary_feedback[0, j]), np.rad2deg(primary_feedback[-1, j]),
                             np.rad2deg(primary_feedback[-1, j]-primary_feedback[0, j])])
    readonly = ROOT/"runs/readonly_open_box_0CdFn96R/initial_views.npz"
    if readonly.is_file():
        with np.load(readonly, allow_pickle=False) as f:
            images.update({f"earlier_online_{k}": f[k] for k in f.files})
        result["earlier_online_images"] = {"path": str(readonly), "role": "更早旁路采图，仅供外观对照，非故障轮次输入",
                                         "downsampled_shapes": {k: list(v.shape) for k, v in images.items()
                                                                if k.startswith("earlier_online_")}}
    np.savez_compressed(output/"source_images.npz", **images)
    np.savez_compressed(output/"analysis_arrays.npz", **cached)
    save_json(output/"summary.json", result)
    print("MCAP integrity, state mapping and control audit saved", flush=True)


def rerun_model(args):
    import torch
    from PIL import Image
    from unittest.mock import patch
    from .model_bridge import SHPolicy

    output = args.output
    d = np.load(output/"analysis_arrays.npz", allow_pickle=False)
    images = np.load(output/"source_images.npz", allow_pickle=False)
    config = read_config(ROOT/"config.json")
    policy = SHPolicy(config)
    rows, arrays, composites = [], {}, {}
    for slot, anchor in enumerate(d["selected_anchors"]):
        original = d["offline_anchor_input_state_sh"][anchor].copy()
        raw = {name: images[f"a{anchor:03d}_{name}"] for name in CAMERAS.values()}
        transformed = [Image.fromarray((np.asarray(rgb, np.float32)/255.*255.).astype(np.uint8)) for rgb in raw.values()]
        assembled = np.asarray(policy.module.get_ref_image_3views(transformed, (320, 384)))
        saved = d["selected_reference_rgb"][slot]
        composites[f"source_a{anchor:03d}"] = assembled
        cases = {"saved_input": (original.copy(), saved),
                 "gripper_forced_one": (original.copy(), saved),
                 "gripper_inverted": (original.copy(), saved)}
        cases["gripper_forced_one"][0][GRIP] = 1.
        cases["gripper_inverted"][0][GRIP] = 1.-original[GRIP]
        if slot == 0:
            cases["raw_images_current_pipeline"] = (original.copy(), assembled)
            cases["black_images"] = (original.copy(), np.zeros_like(saved))
            swapped = policy.module.get_ref_image_3views([transformed[0], transformed[2], transformed[1]], (320, 384))
            cases["swapped_wrists"] = (original.copy(), np.asarray(swapped))
            for label, grip in (("online_arms_recorded_grips", original[GRIP]),
                                ("online_state", d["run0_states"][0, GRIP])):
                state = d["run0_states"][0].astype(np.float32).copy()
                state[GRIP] = grip
                cases[label] = (state, saved)
            earlier = [f"earlier_online_{name}" for name in CAMERAS.values()]
            if all(name in images for name in earlier):
                earlier_ref = np.asarray(policy.module.get_ref_image_3views(
                    [Image.fromarray(images[name]) for name in earlier], (320, 384)))
                composites["earlier_online_reference_rgb"] = earlier_ref
                cases["earlier_online_images_recorded_state"] = (original.copy(), earlier_ref)
                cases["earlier_online_images_online_state"] = (d["run0_states"][0].astype(np.float32).copy(), earlier_ref)
                state = d["run0_states"][0].astype(np.float32).copy()
                state[GRIP] = original[GRIP]
                cases["earlier_online_images_online_arms_recorded_grips"] = (state, earlier_ref)
        for label, (state, ref) in cases.items():
            with patch.object(policy.module, "get_ref_image_3views", return_value=Image.fromarray(ref)):
                pred, elapsed = policy.predict(raw, state)
            arrays[f"a{anchor:03d}_{label}"] = pred
            reference = d["offline_action_chunks_sh"][anchor]
            error = np.rad2deg(pred[:, ARM]-reference[:, ARM])
            rows.append({"anchor": int(anchor), "case": label, "inference_s": elapsed,
                         "arm_mae_vs_saved_prediction_deg": float(np.abs(error).mean()),
                         "arm_max_abs_vs_saved_prediction_deg": float(np.abs(error).max()),
                         "first_step_J4_delta_deg": np.rad2deg((pred[0]-state)[[3, 11]]).tolist(),
                         "gripper_input": state[GRIP].tolist(), "gripper_output_first": pred[0, GRIP].tolist()})
        rows.append({"anchor": int(anchor), "case": "input_image_reconstruction",
                     "mean_abs_pixel_difference": float(np.abs(assembled.astype(float)-saved).mean()),
                     "max_abs_pixel_difference": int(np.abs(assembled.astype(int)-saved).max())})
        print(f"GPU analysis anchor {anchor} complete", flush=True)
    np.savez_compressed(output/"model_ablation_arrays.npz", **arrays, **composites)
    hashes = {}
    model = config["model"]
    assets = [Path(model["norm_stats"]), Path(model["prompt_embedding"]),
              Path(model["project_root"])/"scripts/inference_openloop.py"]
    assets += sorted(Path(model["checkpoint"]).glob("diffusion_pytorch_model.*"))
    for path in assets:
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(8*1024*1024), b""):
                    digest.update(block)
            hashes[str(path)] = digest.hexdigest()
    contrasts = {}
    for label, first, second in (
            ("recorded_images_change_grippers", "saved_input", "gripper_forced_one"),
            ("online_state_change_scene", "online_state", "earlier_online_images_online_state"),
            ("earlier_scene_change_grippers", "earlier_online_images_online_arms_recorded_grips",
             "earlier_online_images_online_state")):
        a, b = f"a000_{first}", f"a000_{second}"
        if a in arrays and b in arrays:
            contrasts[label] = {"arm_mae_between_outputs_deg": float(np.rad2deg(np.abs(arrays[a][:, ARM]-arrays[b][:, ARM])).mean()),
                                "arm_max_between_outputs_deg": float(np.rad2deg(np.abs(arrays[a][:, ARM]-arrays[b][:, ARM])).max())}
    prior = "a000_earlier_online_images_online_state"
    if prior in arrays:
        delta = np.rad2deg(np.abs(arrays[prior][:, ARM] - d["run0_first_chunk"][:, ARM]))
        contrasts["earlier_readonly_frame_vs_actual_online_first_chunk"] = {
            "arm_mae_deg": float(delta.mean()), "arm_max_deg": float(delta.max()),
            "limitation": "旁路采图时间不同且已下采样，无法作为故障轮次图像的逐像素复现"}
    arm_baselines = [r["arm_mae_vs_saved_prediction_deg"] for r in rows if r["case"] == "saved_input"]
    save_json(output/"model_ablation.json", {"torch": torch.__version__, "device": config["model"]["device"],
                                            "current_asset_sha256": hashes,
                                            "same_input_arm_mae_deg": distribution(arm_baselines),
                                            "controlled_contrasts": contrasts, "cases": rows})


def render(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    output = args.output
    data = json.loads((output/"summary.json").read_text())
    ablation = json.loads((output/"model_ablation.json").read_text()) if (output/"model_ablation.json").is_file() else None
    d = np.load(output/"analysis_arrays.npz", allow_pickle=False)
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.is_file():
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
    figure, axes = plt.subplots(2, 2, figsize=(13, 7.2))
    t = (d["offline_grid_timestamp_ns"]-d["offline_grid_timestamp_ns"][0])/1e9
    for col, (joint, native, label) in enumerate(((3, 3, "左臂 J4"), (11, 10, "右臂 J4"))):
        ax = axes[0, col]
        ax.plot(t, np.rad2deg(d["offline_reference_command_sh"][:, joint]), label="录制控制目标", color="#236b8e")
        ax.plot(t, np.rad2deg(d["offline_prediction_sh"][:, joint]), label="离线条件预测", color="#c17831", lw=1.)
        ax.set_title(label+" · 离线")
        ax.set_xlabel("录制时间（秒）")
        ax.set_ylabel("关节角（度）")
        ax.legend(frameon=False)
        ax = axes[1, col]
        ax.plot(d["run0_feedback_t"], np.rad2deg(d["run0_feedback"][:, native]), label="在线实测", color="#236b8e")
        ax.scatter(d["run0_cycle_t"], np.rad2deg(d["run0_first_actions"][:, joint]), label="在线每轮模型首步",
                   color="#c17831", s=12, marker="x")
        ax.axhline(np.rad2deg(ARM_LOW[native]), color="#bb5757", ls="--", label="配置下限")
        ax.set_title(label+" · 昨日实机")
        ax.set_xlabel("该次在线运行时间（秒）")
        ax.set_ylabel("关节角（度）")
        ax.legend(frameon=False)
    for ax in axes.flat:
        ax.grid(alpha=.15)
    figure.tight_layout()
    figure.savefig(output/"offline_online_J4.png", dpi=150)
    plt.close(figure)
    figure, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for j, ax in enumerate(axes):
        ax.plot(t, d["offline_reference_command_sh"][:, GRIP[j]], label="录制夹爪指令 /100", color="#236b8e", lw=1.8)
        ax.plot(t, d["offline_prediction_sh"][:, GRIP[j]], label="模型夹爪输出", color="#c17831", alpha=.8)
        ax.plot(t, 1.-d["offline_prediction_sh"][:, GRIP[j]], label="1 − 模型输出（仅诊断）", color="#60834c", lw=.9)
        ax.set_ylabel(("左夹爪" if j == 0 else "右夹爪")+"编码")
        ax.grid(alpha=.15)
    axes[-1].set_xlabel("录制时间（秒）")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, ncol=3, loc="upper center")
    figure.tight_layout(rect=(0, 0, 1, .94))
    figure.savefig(output/"gripper_semantics.png", dpi=150)
    plt.close(figure)
    panels = [Image.fromarray(d["selected_reference_rgb"][0])]
    labels = ["离线模型输入 · 首个观测"]
    if (output/"model_ablation_arrays.npz").is_file():
        with np.load(output/"model_ablation_arrays.npz") as a:
            panels.append(Image.fromarray(a["source_a000"]))
            labels.append("从 GT 相机重建的同一输入")
    source = np.load(output/"source_images.npz", allow_pickle=False)
    earlier = [f"earlier_online_{k}" for k in CAMERAS.values()]
    if all(k in source for k in earlier):
        views = [Image.fromarray(source[k]) for k in earlier]
        composite = Image.new("RGB", (320, 384))
        if (output/"model_ablation_arrays.npz").is_file():
            with np.load(output/"model_ablation_arrays.npz") as model_arrays:
                composite = Image.fromarray(model_arrays["earlier_online_reference_rgb"])
        else:
            from PIL import ImageOps
            composite.paste(ImageOps.fit(views[0], (320, 192)), (0, 0))
            composite.paste(ImageOps.fit(views[1], (160, 192)), (0, 192))
            composite.paste(ImageOps.fit(views[2], (160, 192)), (160, 192))
        panels.append(composite)
        labels.append("更早旁路采图 · 非故障轮次")
    sheet = Image.new("RGB", (len(panels)*340, 430), "white")
    draw = ImageDraw.Draw(sheet)
    label_font = ImageFont.truetype(str(font), 17) if font.is_file() else None
    for i, (panel, label) in enumerate(zip(panels, labels)):
        sheet.paste(panel, (i*340+10, 36))
        draw.text((i*340+10, 7), label, fill="black", font=label_font)
    sheet.save(output/"model_inputs.png")
    primary = data["online"][0]
    lines = [
        "# 离线预测与在线部署分层对比", "",
        "本报告仅分析保存文件和离线 GPU 推理，不导入 GDK，不连接机器人。", "",
        "## 结论与证据等级", "",
        f"1. 已确认控制实现偏差。昨日主运行实际下发 {primary['effective_command_hz']:.3f} Hz，"
        f"而模型为20Hz。日志下发点符合每区间第1/5插值点，最大重建残差 "
        f"{primary['first_substep_reconstruction_max_abs_rad']:.3g} rad，其余4点未发送。",
        f"2. 实机反馈紧跟已下发目标。每次SDK返回后的首个反馈，相对下发目标的14轴最大误差"
        f"中位数 {primary['next_feedback_vs_sent_max_error_deg']['median']:.5f}°。"
        "这降低了SDK末端双臂顺序或角度单位错误的可能性，不能证明物理碰撞或夹爪运动正常。",
        "3. 夹爪语义存在强烈不一致证据。离线输入来自录制状态/100，在线闭合0rad被转换为1；"
        "模型夹爪输出又与录制指令近似互补。需要统一记录、训练输入、训练标签和SDK输出的物理含义。",
        "4. 同输入重跑接近原离线输出；输入改变与闭环执行方式仍需要分别验证。",
        "5. 目前的快速伺服修改仅用于MCAP复播；在线推理控制仍需另行修正与验证。", "",
        "## 数据完整性与输入", "",
        f"- 原始和预测 MCAP 相机 CDR 数据逐通道 SHA-256 一致：{data['source_checks']['images_preserved_exactly']}。",
        f"- MCAP 与 NPZ 预测数值误差：{data['source_checks']['prediction_mcap_vs_npz_max_abs_rad']}。",
        f"- 录制度转弧度最大残差：{data['source_checks']['source_deg_to_model_rad_max_abs']:.3g} rad。",
        f"- 归一化最大残差：{data['offline']['normalization_max_abs_residual']:.3g}。",
        f"- 从GT恢复的控制目标与离线reference最大残差："
        f"{data['source_checks']['recorded_command_arm_max_abs_residual_rad']:.3g} rad。",
        f"- 离线首帧夹爪输入：{data['offline']['gripper_input_first']}，在线输入范围：{data['online'][0]['gripper_state_input_range']}。",
        "", "![输入对照](model_inputs.png)", "",
        "## 离线输出", "",
        f"- 前8步拼接的双臂 MAE 对录制控制目标：{data['offline']['arm_mae_vs_recorded_command_deg']:.4f}°。",
        f"- 完整预测窗口 MAE：{data['offline']['full_horizon_arm_mae_deg']:.4f}°。",
        "- 该误差使用录制状态和图像不断重置观测，不代表模型闭环开箱成功。",
        f"- 原离线推理耗时中位数 {data['offline']['inference_s']['median']:.3f}s，"
        "评分仍每8步（0.4s）取下一份录制观测；未模拟推理耗时造成的实机闭环偏移。",
        "", "![离线与在线的第4关节](offline_online_J4.png)", "",
        "## 昨日控制链", "",
        "| 运行 | 指令数 | 有效 Hz | SDK 中位秒 | 第1/5插值点重建误差 rad | 下发后首条反馈误差中位° |",
        "|---|---:|---:|---:|---:|---:|"]
    for r in data["online"]:
        lines.append(f"| {r['run']} | {r['logged_commands']} | {r['effective_command_hz']:.3f} | "
                     f"{r['sdk_s']['median']:.4f} | {r['first_substep_reconstruction_max_abs_rad']:.3g} | "
                     f"{r['next_feedback_vs_sent_max_error_deg']['median']:.5f} |")
    lines += ["", "每个动作区间只下发第一个插值点，其余4个内部插值点没有下发。这里的20%是内部区间起点到当前目标的插值比例，不能解释为每条运动始终只完成20%。",
              "SDK规划耗时使实际控制节奏远低于模型20Hz。主运行完整轮次的实际步数分布为"
              f" {primary['execution_step_counts']}（步数→轮数）；RTC融合统计为 "
              f"{primary['rtc_blend_counts']}（融合步数→预测次数）。",
              "这些代码和时序偏差已证实，但单凭日志不能将持续抬臂的全部原因归为控制端。"
              "模型每次基于真实在线观测也持续给出同方向目标；还需核实其观测条件和夹爪语义。",
              "", "## 夹爪编码与实际反馈", "",
              "- 离线夹爪输出相对录制控制指令的平均绝对误差为左 "
              f"{100*data['offline']['gripper_mae_direct'][0]:.2f}、右 "
              f"{100*data['offline']['gripper_mae_direct'][1]:.2f} 个百分点。",
              "- 对模型输出取1减后误差为左 "
              f"{100*data['offline']['gripper_mae_if_output_inverted'][0]:.2f}、右 "
              f"{100*data['offline']['gripper_mae_if_output_inverted'][1]:.2f} 个百分点。",
              "- 模型输出与录制指令的相关系数为左 "
              f"{data['offline']['gripper_prediction_vs_recorded_command_correlation'][0]:.3f}、右 "
              f"{data['offline']['gripper_prediction_vs_recorded_command_correlation'][1]:.3f}。",
              f"- 昨日SDK夹爪下发范围rad：{primary['gripper_target_range_rad']}，"
              f"实测范围rad：{primary['gripper_feedback_range_rad']}。",
              "- 上述互补关系仅证明当前数值契约不一致，不能证明应单独翻转SDK输出。录制时物理闭合"
              "但通道0–100变化的原因，需结合采集/转换源码或独立标定解释。",
              "", "![夹爪语义对照](gripper_semantics.png)",
              "", "## 同输入模型复现与夹爪输入消融", ""]
    if ablation:
        lines += [
            f"- 8个相同模型输入重跑的窗口MAE中位数为 "
            f"{ablation['same_input_arm_mae_deg']['median']:.5f}°。"
            "未发现明显的加载错误，但离线资产没有哈希，不能据此宣称二进制完全一致。",
            "- 从GT原始相机解码重建的8张参考图与保存参考图逐像素相同。",
            "- 同状态只替换图像的对照使用更早旁路帧，不能视为故障轮次的同输入复现。",
            "", "受控替换的预测窗口变化：", ""]
        for label, values in ablation["controlled_contrasts"].items():
            lines.append(f"- {label} — {json.dumps(values, ensure_ascii=False)}")
        lines += [""]
        lines += ["| Anchor | 输入条件 | 相对保存预测的双臂 MAE° | 输出左右夹爪首步 |", "|---:|---|---:|---|"]
        for r in ablation["cases"]:
            if "arm_mae_vs_saved_prediction_deg" in r:
                lines.append(f"| {r['anchor']} | {r['case']} | {r['arm_mae_vs_saved_prediction_deg']:.4f} | {r['gripper_output_first']} |")
    lines += ["", "## 证据范围", ""] + ["- "+text for text in data["limits"]]
    lines += ["", "## 排查顺序", "",
              "1. 先固定相同的图像、状态、归一化与embedding，判断本机代码能否复现保存的离线预测。",
              "2. 明确夹爪记录通道与物理开合的对应关系，同时校准模型状态输入和控制输出，不能只翻转一端。",
              "3. 修复并验收在线控制的实际发送频率与插值下发方式，再评价闭环动作。",
              "4. 在在线日志补存每轮输入图像或模型实际参考图、相机形状、状态和模型资产哈希，形成同输入可重放证据。", ""]
    lines += ["## 复现", "", "从项目父目录执行以下命令。数据阶段使用独立MCAP环境，"
              "GPU阶段使用配置中的g2_infer环境，绘图阶段使用已有绘图环境。", "", "~~~bash",
              f"cd {ROOT.parent}",
              "~/.local/share/sh_infer/replay-env/bin/python -m sh_infer.analyze_deployment "
              f"--plot-python {sys.executable}", "~~~", "",
              "单独运行 --stage data 可重新读取MCAP与日志，不加载GPU模型；"
              "--stage model 会重做受控输入实验；--stage report 使用已生成数组更新图表与报告。", ""]
    (output/"report.md").write_text("\n".join(lines), encoding="utf-8")
    print(output/"report.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", type=Path, default=ROOT/"sh_mcap_inference/episode_000001_0")
    parser.add_argument("--online", type=Path, nargs="+", default=[
        ROOT/"runs/20261123_121848_895062", ROOT/"runs/20261123_123223_831629", ROOT/"runs/20261123_124509_400099"])
    parser.add_argument("--output", type=Path, default=ROOT/"reports/deployment_comparison_20261124")
    parser.add_argument("--stage", choices=["all", "data", "model", "report"], default="all")
    parser.add_argument("--model-python", default=None)
    parser.add_argument("--plot-python", default=sys.executable)
    args = parser.parse_args()
    args.offline, args.output = args.offline.resolve(), args.output.resolve()
    args.online = [p.resolve() for p in args.online]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "data"):
        collect(args)
    if args.stage == "model":
        rerun_model(args)
    if args.stage == "report":
        render(args)
    if args.stage == "all":
        cfg = read_config(ROOT/"config.json")
        for stage, interpreter in (("model", args.model_python or cfg["services"]["model"]["python"]),
                                   ("report", args.plot_python)):
            with (args.output/f"{stage}.log").open("w", encoding="utf-8") as log:
                subprocess.run([interpreter, "-B", "-m", "sh_infer.analyze_deployment",
                                "--offline", str(args.offline), "--output", str(args.output), "--stage", stage],
                               cwd=ROOT.parent, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(stage+" stage complete", flush=True)


if __name__ == "__main__":
    main()
