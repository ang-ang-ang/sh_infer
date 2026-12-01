"""Read G2 cameras/state and compare one prediction to a recorded MCAP, without motion."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .g2_adapter import G2Robot, model_to_native_action
from .observation import CAMERAS
from .settings import read_config

ROOT = Path(__file__).resolve().parent
ARM = np.array([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14])
GRIP = [7, 15]
CHANNELS = ([f"左臂 J{i}" for i in range(1, 8)] + ["左夹爪"] +
            [f"右臂 J{i}" for i in range(1, 8)] + ["右夹爪"])
RAW_NAMES = {
    "/hal/joint_states": [f"arm_{side}_j{i}" for side in ("l", "r") for i in range(1, 8)],
    "/lead/joint_states": [f"arm_{side}_joint{i}" for side in ("L", "R") for i in range(1, 8)],
}
CAMERA_TOPICS = {
    "/camera/head/color/image_raw/compressed": "cam_high",
    "/camera/left_wrist/color/image_raw/compressed": "cam_left_wrist",
    "/camera/right_wrist/color/image_raw/compressed": "cam_right_wrist",
}


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def read_reference(path):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    raw = {topic: [] for topic in RAW_NAMES}
    for side in ("left", "right"):
        raw[f"/motion_ctl/gripper/{side}/state"] = []
        raw[f"/motion_ctl/gripper/{side}"] = []
    stamps = {topic: [] for topic in raw}
    with path.open("rb") as f:
        reader = make_reader(f, validate_crcs=True, decoder_factories=[DecoderFactory()])
        for schema, channel, msg, value in reader.iter_decoded_messages(topics=list(raw)):
            topic = channel.topic
            stamps[topic].append(msg.log_time)
            if topic in RAW_NAMES:
                if schema.name != "sensor_msgs/msg/JointState" or set(value.name) != set(RAW_NAMES[topic]):
                    raise ValueError(f"Unexpected reference joint layout on {topic}")
                named = dict(zip(value.name, value.position))
                raw[topic].append([named[name] for name in RAW_NAMES[topic]])
            else:
                raw[topic].append(float(value.position[0] if topic.endswith("/state") else value.position))
    times = np.asarray(stamps["/hal/joint_states"], dtype=np.int64)
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Missing or unordered reference positions")
    state, command = np.zeros((len(times), 16)), np.zeros((len(times), 16))
    for topic, values in raw.items():
        if stamps[topic] != times.tolist():
            raise ValueError(f"Reference timestamps differ on {topic}")
        a = np.asarray(values, dtype=float)
        if topic in RAW_NAMES:
            destination = state if topic == "/hal/joint_states" else command
            destination[:, ARM] = np.deg2rad(a)
        else:
            column = 7 if "/left" in topic else 15
            destination = state if topic.endswith("/state") else command
            destination[:, column] = a/100.
    return times, state, command


def align_reference(times, states, commands, current, horizon_t):
    seconds = (times-times[0])/1e9
    available = seconds <= seconds[-1]-horizon_t[-1]
    if not available.any():
        raise ValueError("Reference trajectory is shorter than the model horizon")
    errors = np.sqrt(np.mean(np.rad2deg(states[:, ARM]-current[ARM])**2, axis=1))
    frame = int(np.argmin(np.where(available, errors, np.inf)))
    query = seconds[frame]+horizon_t
    observed = np.column_stack([np.interp(query, seconds, state) for state in states.T])
    target = np.column_stack([np.interp(query, seconds, command) for command in commands.T])
    # Gripper commands are discrete changes, so preserve the preceding command.
    source_rows = np.searchsorted(seconds, query, side="right")-1
    target[:, GRIP] = commands[source_rows][:, GRIP]
    return frame, seconds[frame], float(errors[frame]), observed, target


def capture(args, cfg):
    robot = G2Robot(cfg["robot"])
    try:
        images, state, stamp = robot.observe(cfg["execution"]["instruction"])
        after = robot.read_state()
        native = model_to_native_action(state[None], cfg["robot"]["gripper_open_rad"],
                                        cfg["robot"]["gripper_closed_rad"])[0]
        np.savez_compressed(args.output/"observation.npz", **images, state=state,
                            native_state=native, timestamp_ns=stamp,
                            native_feedback_after=after.position, timestamp_after_ns=after.timestamp_ns)
    finally:
        robot.close()
    write_json(args.output/"capture.json", {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(), "sdk_timestamp_ns": stamp,
        "image_shapes": {k: list(v.shape) for k, v in images.items()},
        "motion_commands": robot.action_commands, "control_mode_changes": robot.mode_changes,
        "arm_feedback_change_during_capture_deg": float(np.rad2deg(np.abs(after.position[:14]-native[:14])).max()),
        "state": state.tolist(), "reference": str(args.reference), "instruction": cfg["execution"]["instruction"],
    })
    print("Read-only camera/state capture saved", flush=True)


def predict(args, cfg):
    from PIL import Image
    from .model_bridge import SHPolicy

    with np.load(args.output/"observation.npz", allow_pickle=False) as f:
        state = f["state"]
        images = {name: f[name] for name in CAMERAS}
    policy = SHPolicy(cfg)
    actions, elapsed = policy.predict(images, state)
    # Reproduce the policy's float conversion before constructing its reference image.
    views = [Image.fromarray((images[k].astype(np.float32)/255.*255.).astype(np.uint8)) for k in CAMERAS]
    reference = policy.module.get_ref_image_3views(views, (320, 384))
    reference.save(args.output/"model_input.png")
    for name, image in images.items():
        Image.fromarray(image).save(args.output/f"{name}.png")
    np.savez_compressed(args.output/"prediction.npz", actions=actions, state=state,
                        horizon_t=np.arange(len(actions))/cfg["robot"]["action_hz"])
    write_json(args.output/"inference.json", {
        "inference_s": elapsed, "shape": list(actions.shape), "model": cfg["model"],
        "mode": "current_observation_single_prediction_no_motion",
    })
    print(f"Prediction saved: {actions.shape}, {elapsed:.3f}s", flush=True)


def compare(args):
    with np.load(args.output/"prediction.npz", allow_pickle=False) as f:
        state, pred, t = f["state"], f["actions"], f["horizon_t"]
    times, observed, commands = read_reference(args.reference)
    frame, reference_s, rmse, gt_state, gt_cmd = align_reference(times, observed, commands, state, t)
    anchor = observed[frame]
    np.savez_compressed(args.output/"comparison.npz", time_s=t, current_state=state, prediction=pred,
                        gt_state=gt_state, gt_command=gt_cmd, gt_anchor=anchor,
                        reference_frame=frame, reference_time_s=reference_s)
    # Save the matched GT images so the pose alignment can be assessed visually.
    import cv2
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    with args.reference.open("rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, channel, message, value in reader.iter_decoded_messages(
                topics=list(CAMERA_TOPICS), starting_at=int(times[frame]), ending_before=int(times[frame])+1):
            bgr = cv2.imdecode(np.frombuffer(value.data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Cannot decode matched GT camera {channel.topic}")
            cv2.imwrite(str(args.output/f"gt_{CAMERA_TOPICS[channel.topic]}.png"), bgr)
    metrics = []
    for j, name in enumerate(CHANNELS):
        scale = 1. if j in GRIP else 180./np.pi
        error = (pred[:, j]-gt_cmd[:, j])*scale
        delta_error = ((pred[:, j]-state[j])-(gt_cmd[:, j]-anchor[j]))*scale
        metrics.append({
            "channel": name, "index": j, "unit": "0–1编码" if j in GRIP else "度",
            "initial_current": float(state[j]*scale), "initial_gt": float(anchor[j]*scale),
            "initial_difference": float((state[j]-anchor[j])*scale),
            "predicted_last_change": float((pred[-1, j]-state[j])*scale),
            "gt_command_last_change": float((gt_cmd[-1, j]-anchor[j])*scale),
            "absolute_target_mae": float(np.abs(error).mean()),
            "absolute_target_max_error": float(np.abs(error).max()),
            "relative_change_mae": float(np.abs(delta_error).mean()),
        })
    with (args.output/"per_channel.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    arm_error = np.rad2deg(pred[:, ARM]-gt_cmd[:, ARM])
    delta_error = np.rad2deg((pred[:, ARM]-state[ARM])-(gt_cmd[:, ARM]-anchor[ARM]))
    result = {
        "reference": str(args.reference), "alignment": "closest recorded 14-arm-joint pose with a complete future window",
        "reference_frame": frame, "reference_time_s": reference_s, "reference_start_pose_arm_rmse_deg": rmse,
        "reference_first_pose_arm_rmse_deg": float(np.sqrt(np.mean(np.rad2deg(observed[0, ARM]-state[ARM])**2))),
        "future_samples": len(t), "model_horizon_s": len(t)/20., "last_target_time_s": float(t[-1]),
        "arm_target_mae_deg": float(np.abs(arm_error).mean()),
        "arm_target_max_error_deg": float(np.abs(arm_error).max()),
        "arm_relative_change_mae_deg": float(np.abs(delta_error).mean()),
        "per_channel": metrics, "movement_commands_sent": 0,
        "limitations": [
            "当前场景与录制示范并非同一时刻；姿态最近匹配只能提供条件对照，不能作为真实在线误差标签。",
            "夹爪采用模型原始0–1编码展示，SDK反馈通过当前部署映射转换；记录编码与物理开合仍需核准。",
            "一次观测生成48步未来目标，机器人不会随预测运动；每个点都属于该次预测窗口。",
        ],
    }
    write_json(args.output/"comparison.json", result)
    print(f"Reference frame {frame}, time {reference_s:.3f}s, starting pose RMSE {rmse:.3f} deg", flush=True)


def render(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont
    from PIL.ImageOps import contain

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.is_file():
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False})
    summary = json.loads((args.output/"comparison.json").read_text())
    capture = json.loads((args.output/"capture.json").read_text())
    info = json.loads((args.output/"inference.json").read_text())
    d = np.load(args.output/"comparison.npz", allow_pickle=False)
    for relative in (False, True):
        figure, axes = plt.subplots(4, 4, figsize=(17, 12), sharex=True)
        for j, ax in enumerate(axes.flat):
            scale = 1. if j in GRIP else 180./np.pi
            offset_pred = d["current_state"][j] if relative else 0.
            offset_gt = d["gt_anchor"][j] if relative else 0.
            ax.plot(d["time_s"], (d["prediction"][:, j]-offset_pred)*scale,
                    label="当前图像预测", color="#176d9a", lw=1.9)
            ax.plot(d["time_s"], (d["gt_command"][:, j]-offset_gt)*scale,
                    label="GT控制目标", color="#c5762d", lw=1.5)
            ax.plot(d["time_s"], (d["gt_state"][:, j]-offset_gt)*scale,
                    label="GT实测轨迹", color="#69804f", ls="--", lw=1.2)
            ax.scatter([0.], [(d["current_state"][j]-offset_pred)*scale], c="#272a30",
                       s=16, zorder=4, label="当前读取值")
            unit = "编码" if j in GRIP else "°"
            label = "变化" if relative else "目标"
            ax.set_title(f"{CHANNELS[j]} · {label}（{unit}）", fontsize=11)
            ax.grid(alpha=.18)
            ax.set_xlim(0., d["time_s"][-1])
            if j >= 12:
                ax.set_xlabel("预测未来时间（秒）")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        title = "16通道预测变化量与GT对照" if relative else "16通道预测目标与GT对照"
        figure.suptitle(title, fontsize=20, y=.99)
        figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .967), ncol=4, frameon=False)
        figure.tight_layout(rect=(0, .02, 1, .935), h_pad=2.4)
        figure.savefig(args.output/("changes_16.png" if relative else "targets_16.png"), dpi=160)
        plt.close(figure)
    sheet = Image.new("RGB", (1180, 730), "white")
    draw = ImageDraw.Draw(sheet)
    label_font = ImageFont.truetype(str(font), 23) if font.is_file() else None
    for row, prefix in enumerate(("", "gt_")):
        draw.text((15, row*365+7), "当前真实图像" if row == 0 else
                  f"匹配GT图像 · {summary['reference_time_s']:.2f}s", fill="#252a30", font=label_font)
        for col, name in enumerate(CAMERAS):
            path = args.output/f"{prefix}{name}.png"
            if path.is_file():
                with Image.open(path) as im:
                    view = contain(im.convert("RGB"), (380, 310))
                sheet.paste(view, (col*390+10+(380-view.width)//2, row*365+44))
    sheet.save(args.output/"current_gt_views.png")
    lines = [
        "# 当前静止观测的预测与GT对比", "",
        "本次只读取SDK状态和图像，未切换控制模式或发送运动指令。", "",
        f"- 读取时间UTC：{capture['captured_at_utc']}。",
        f"- 模型耗时：{info['inference_s']:.3f}秒，预测48步、20Hz，窗口2.4秒。",
        f"- 参考文件：{summary['reference']}。",
        f"- 对齐方式：按14个手臂关节选择最近姿态，并保证GT未来窗口完整。参考帧"
        f"{summary['reference_frame']}，位于录制{summary['reference_time_s']:.3f}秒。",
        f"- 当前姿态与GT参考起点的关节RMSE：{summary['reference_start_pose_arm_rmse_deg']:.3f}°。",
        f"- 未来14轴目标相对GT控制目标的MAE：{summary['arm_target_mae_deg']:.3f}°，"
        f"最大单关节差：{summary['arm_target_max_error_deg']:.3f}°。",
        f"- 各自起点对齐后的变化量MAE：{summary['arm_relative_change_mae_deg']:.3f}°。",
        f"- SDK运动指令数：{capture['motion_commands']}，控制模式切换数：{capture['control_mode_changes']}。",
        f"- 采集期间双臂读数的最大变化：{capture['arm_feedback_change_during_capture_deg']:.6f}°。",
        "", "![当前图像与匹配GT图像](current_gt_views.png)", "",
        "![16通道目标](targets_16.png)", "", "![16通道变化量](changes_16.png)", "",
        "| 通道 | 单位 | 当前值 | GT起点 | 预测末点变化 | GT末点变化 | 目标MAE | 最大差 |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for m in summary["per_channel"]:
        lines.append(f"| {m['channel']} | {m['unit']} | {m['initial_current']:.3f} | {m['initial_gt']:.3f} | "
                     f"{m['predicted_last_change']:.3f} | {m['gt_command_last_change']:.3f} | "
                     f"{m['absolute_target_mae']:.3f} | {m['absolute_target_max_error']:.3f} |")
    lines += ["", "## 对比范围", ""]+["- "+x for x in summary["limitations"]]+[""]
    lines += ["## 重新采集并预测", "", "~~~bash", f"cd {ROOT.parent}",
              "source ~/.cache/agibot/app/env.sh",
              "~/.local/share/sh_infer/replay-env/bin/python -m sh_infer.compare_current "
              f"--plot-python {sys.executable}", "~~~", ""]
    (args.output/"report.md").write_text("\n".join(lines), encoding="utf-8")
    print(args.output/"report.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path,
                        default=ROOT/"sh_mcap_inference/episode_000001_0/episode_000001_0.mcap")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("all", "capture", "predict", "compare", "report"), default="all")
    parser.add_argument("--plot-python", default=sys.executable)
    args = parser.parse_args()
    args.reference = args.reference.resolve()
    if args.output is None:
        args.output = ROOT/"reports"/datetime.now(timezone.utc).strftime("current_prediction_%Y%m%d_%H%M%S_%f")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = read_config(ROOT/"config.json")
    if args.stage in ("all", "capture"):
        capture(args, cfg)
    if args.stage == "predict":
        predict(args, cfg)
    if args.stage in ("all", "compare"):
        # all needs the prediction stage before comparing reference trajectories.
        if args.stage == "all":
            command = [cfg["services"]["model"]["python"], "-B", "-m", "sh_infer.compare_current",
                       "--stage", "predict", "--output", str(args.output)]
            with (args.output/"model.log").open("w") as log:
                subprocess.run(command, cwd=ROOT.parent, stdout=log, stderr=subprocess.STDOUT, check=True)
        compare(args)
    if args.stage == "report":
        render(args)
    if args.stage == "all":
        subprocess.run([args.plot_python, "-B", "-m", "sh_infer.compare_current", "--stage", "report",
                        "--output", str(args.output)], cwd=ROOT.parent, check=True)
    print("Artifacts:", args.output, flush=True)


if __name__ == "__main__":
    main()
