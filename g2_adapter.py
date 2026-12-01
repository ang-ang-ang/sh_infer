"""Small, explicit agibot_gdk adapter for the G2 dual-arm OmniPicker.

Importing this module never initializes or moves a robot.  The SDK is loaded
only when :class:`G2Robot` is constructed.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import importlib
import threading
import time

import numpy as np

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
JOINT_REQUEST_LIFETIME_S = 1.0
ARM_NAMES = tuple(
    f"idx{base + i:02d}_arm_{side}_joint{i + 1}"
    for base, side in ((21, "l"), (61, "r"))
    for i in range(7)
)
GRIPPER_NAMES = ("idx31_gripper_l_inner_joint1", "idx71_gripper_r_inner_joint1")
ACTION_NAMES = ARM_NAMES + GRIPPER_NAMES
BODY_NAMES = tuple(f"idx{i:02d}_body_joint{i}" for i in range(1, 6))
HEAD_NAMES = tuple(f"idx{10 + i:02d}_head_joint{i}" for i in range(1, 4))
POSE_NAMES = BODY_NAMES + HEAD_NAMES + ACTION_NAMES

ARM_LOW = np.array(
    [-3.071796, -2.059505, -3.071796, -2.495838, -3.071796, -1.012308, -1.535907] * 2,
    dtype=np.float64,
)
ARM_HIGH = np.array(
    [3.071796, 2.059505, 3.071796, 1.012308, 3.071796, 1.012308, 1.535907] * 2,
    dtype=np.float64,
)
LOW = np.r_[ARM_LOW, [-0.785, -0.785]]
HIGH = np.r_[ARM_HIGH, [0.0, 0.0]]


@dataclass(frozen=True)
class State:
    """G2 SDK ordering: left arm, right arm, left gripper, right gripper."""

    position: np.ndarray
    velocity: np.ndarray
    timestamp_ns: int


class ObservationUnavailable(RuntimeError):
    """A camera packet is missing or the current sensor samples do not align."""


def decode_image(image):
    if image is None:
        raise RuntimeError("GDK camera returned no image")
    encoding = str(getattr(image.encoding, "name", image.encoding)).rsplit(".", 1)[-1].upper()
    if int(image.bit_depth) != 8:
        raise ValueError(f"Expected rgb8/bgr8; got {image.encoding}, depth={image.bit_depth}")
    if encoding in ("JPEG", "PNG"):
        try:
            from PIL import Image
        except ImportError:  # The vendor robot_control environment ships OpenCV.
            import cv2
            decoded = cv2.imdecode(np.frombuffer(bytes(image.data), dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None or decoded.shape[:2] != (image.height, image.width):
                raise ValueError("Invalid compressed GDK image")
            return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        with Image.open(BytesIO(bytes(image.data))) as decoded:
            if decoded.size != (image.width, image.height):
                raise ValueError("Decoded camera dimensions do not match GDK metadata")
            return np.array(decoded.convert("RGB"), copy=True)
    if encoding == "UNCOMPRESSED":
        color = getattr(image, "color_format", "")
        color = str(getattr(color, "name", color)).rsplit(".", 1)[-1].upper()
    else:
        color = {"RGB8": "RGB", "BGR8": "BGR"}.get(encoding)
    if color not in ("RGB", "BGR"):
        raise ValueError(f"Unsupported camera format: {image.encoding}, {getattr(image, 'color_format', None)}")
    array = np.frombuffer(image.data, dtype=np.uint8).reshape(int(image.height), int(image.width), 3)
    return np.ascontiguousarray(array[..., ::-1] if color == "BGR" else array)


def _state_from_packets(joints, ends) -> State:
    by_name = {item["name"]: item for item in joints["states"]}
    selected = [by_name[name] for name in ARM_NAMES]
    for item in selected:
        if item.get("error_code", 0):
            raise RuntimeError(f"{item['name']} motor error {item['error_code']}")
    position = [item["motor_position"] for item in selected]
    velocity = [item["motor_velocity"] for item in selected]
    for side, name in zip(("left", "right"), GRIPPER_NAMES):
        end = ends[f"{side}_end_state"]
        index = end["names"].index(name)
        item = end["end_states"][index]
        if item.get("err_code", 0):
            raise RuntimeError(f"{name} end-effector error {item['err_code']}")
        position.append(item["position"])
        velocity.append(item["velocity"])
    position = np.asarray(position, dtype=np.float64)
    velocity = np.asarray(velocity, dtype=np.float64)
    if position.shape != (16,) or velocity.shape != (16,) or not np.isfinite(position).all() or not np.isfinite(velocity).all():
        raise RuntimeError("GDK returned an incomplete or non-finite 16-D joint state")
    return State(position, velocity, int(joints["timestamp"]))


def wait_for_initial_state(robot, timeout_s):
    """Allow GDK subscriptions to deliver their first joint and tool packets."""
    if not np.isfinite(timeout_s) or timeout_s < 0:
        raise ValueError("Initial feedback timeout must be finite and nonnegative")
    deadline = time.monotonic() + timeout_s
    waiting = False
    while True:
        try:
            return robot.read_state()
        except RuntimeError as exc:
            if str(exc) not in ("Failed to get joint states", "Failed to get end state"):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"No complete joint/end feedback within {timeout_s:g}s: {exc}") from exc
            if not waiting:
                print(f"Waiting up to {timeout_s:g}s for initial joint/end feedback...", flush=True)
                waiting = True
            time.sleep(min(.05, remaining))


def sdk_to_model_state(native_state: np.ndarray, opened: float, closed: float) -> np.ndarray:
    """Convert grouped native feedback to SH's interleaved arm/closedness layout."""
    native = np.asarray(native_state, dtype=np.float64)
    if native.shape != (16,) or not np.isfinite(native).all() or opened == closed:
        raise ValueError("Expected a finite native 16-D state and distinct gripper endpoints")
    left_grip = (native[14] - opened) / (closed - opened)
    right_grip = (native[15] - opened) / (closed - opened)
    model = np.r_[native[:7], left_grip, native[7:14], right_grip]
    if not np.isfinite(model).all():
        raise ValueError("Converted model state is non-finite")
    return model.astype(np.float32)


def model_to_native_action(model_action: np.ndarray, opened: float, closed: float) -> np.ndarray:
    """Convert SH absolute actions to G2 grouped native joint positions."""
    action = np.asarray(model_action, dtype=np.float64)
    if action.ndim != 2 or action.shape[1] != 16 or not np.isfinite(action).all() or opened == closed:
        raise ValueError("Expected a finite Nx16 SH action chunk and distinct gripper endpoints")
    native = np.empty_like(action)
    native[:, :7] = action[:, :7]
    native[:, 7:14] = action[:, 8:15]
    native[:, 14] = opened + np.clip(action[:, 7], 0.0, 1.0) * (closed - opened)
    native[:, 15] = opened + np.clip(action[:, 15], 0.0, 1.0) * (closed - opened)
    return native


class G2Robot:
    def __init__(self, config: dict, sdk=None):
        self.config = config
        self.sdk = sdk if sdk is not None else importlib.import_module("agibot_gdk")
        self.arm_commands = self.action_commands = self.mode_changes = 0
        self.last_emergency_stop = None
        self.halted = threading.Event()
        self.command_lock = threading.Lock()
        self.stop_lock = threading.Lock()
        self.last_gripper_positions = [None, None]
        self._camera_ready = False
        if self.sdk.gdk_init() != self.sdk.GDKRes.kSuccess:
            raise RuntimeError("GDK initialization failed; source the vendor env.sh first")
        try:
            self.robot = self.sdk.Robot()
            self.camera = self.sdk.Camera()
        except Exception:
            self.sdk.gdk_release()
            raise

    def read_state(self) -> State:
        return _state_from_packets(self.robot.get_joint_states(), self.robot.get_end_state())

    def check_status(self, *, startup_timeout_s=0.0):
        # The GDK subscription can connect before the first sample arrives.
        # Only the initial read gets a grace period. Servo checks fail immediately.
        if not np.isfinite(startup_timeout_s) or startup_timeout_s < 0:
            raise ValueError("startup_timeout_s must be finite and nonnegative")
        if self.config.get("manual_estop", False):
            return {}
        deadline = time.monotonic() + startup_timeout_s
        while True:
            try:
                status = self.robot.get_whole_body_status()
                break
            except RuntimeError as exc:
                if not startup_timeout_s or str(exc) != "Failed to get whole body status":
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"No /hal/whole_body_status sample within {startup_timeout_s:g} s") from exc
                time.sleep(min(.1, remaining))
        for side in ("left", "right"):
            if status[f"{side}_arm_error"] or status[f"{side}_end_error"]:
                raise RuntimeError(f"{side} arm/end-effector reports fault: {status}")
            if str(status[f"{side}_end_model"]).lower() != "omnipicker":
                raise RuntimeError(f"This SH checkpoint requires OmniPicker; {side} has {status[f'{side}_end_model']}")
        return status

    def validate_stop_capability(self):
        if self.config.get("manual_estop", False):
            return
        validate_stop_config(self.config)
        cfg = self.config["emergency_stop"]
        if not callable(getattr(self.robot, cfg["sdk_method"], None)):
            raise RuntimeError(f"Configured stop method is absent: {cfg['sdk_method']}")

    def emergency_stop(self, reason: str, details=None):
        """Latch output, serialize against in-flight sends, invoke verified API.

        No status read or disk logging is permitted to delay the stop request.
        Python/GDK calls cannot guarantee a real-time or safety-rated E-stop.
        """
        self.halted.set()
        with self.stop_lock:
            if self.last_emergency_stop is not None:
                return self.last_emergency_stop
            cfg = self.config.get("emergency_stop", {})
            report = {"reason": str(reason), "details": details or {}, "requested_at_monotonic": time.monotonic(),
                      "command_accepted": False, "stopped_mode_observed": False,
                      "safety_rated_estop_verified": False}
            if self.config.get("manual_estop", False):
                report.update(method="manual_physical_estop", manual_operator_action_required=True,
                              physical_estop_required=True)
                self.last_emergency_stop = report
                return report
            try:
                self.validate_stop_capability()
                # An already-running SDK send must return before the stop call;
                # every subsequent send rechecks the latch inside this lock.
                if not self.command_lock.acquire(timeout=float(cfg.get("send_drain_timeout_s", .25))):
                    raise TimeoutError("In-flight GDK send did not return; physical E-stop required")
                try:
                    method = getattr(self.robot, cfg["sdk_method"])
                    result = method(*cfg.get("sdk_args", []))
                finally:
                    self.command_lock.release()
                report.update(method=cfg["sdk_method"], result=repr(result))
                expected = cfg["success_return"]
                # bool is an int in Python; do not accidentally accept False=0.
                report["command_accepted"] = (result is None if expected is None else
                                              type(result) is type(expected) and result == expected)
                if not report["command_accepted"]:
                    report["error"] = "Stop API returned an unexpected result"
            except Exception as exc:
                report["error"] = repr(exc)
            if report["command_accepted"]:
                report["physical_estop_required"] = False
            else:
                report["physical_estop_required"] = True
            self.last_emergency_stop = report
            return report

    def observe(self, instruction: str):
        # GDK can return a missing-frame error immediately even with timeout_ms
        # set. Wait for subscription startup, then allow only a brief runtime
        # retry so the old action queue is not blocked by a disconnected camera.
        initial = not self._camera_ready
        timeout_s = self.config.get("initial_status_timeout_s", 5.0) if initial else self.config.get("camera_retry_timeout_s", .2)
        if not np.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("Observation retry timeout must be finite and nonnegative")
        deadline = time.monotonic() + timeout_s
        waiting = False
        while True:
            try:
                observation = self._observe_once()
                self._camera_ready = True
                return observation
            except RuntimeError as exc:
                missing_initial_state = initial and str(exc) in ("Failed to get joint states", "Failed to get end state")
                if not isinstance(exc, ObservationUnavailable) and not missing_initial_state:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"No synchronized camera/state observation within {timeout_s:g}s: {exc}") from exc
                if initial and not waiting:
                    print(f"Waiting up to {timeout_s:g}s for G2 camera frames: {exc}", flush=True)
                    waiting = True
                time.sleep(min(.05, remaining))

    def _observe_once(self):
        state = self.read_state()
        images, timestamps = {}, [state.timestamp_ns]
        for name in CAMERAS:
            type_name = self.config["camera_types"][name]
            camera_type = getattr(self.sdk.CameraType, type_name)
            try:
                frame = self.camera.get_nearest_image(camera_type, state.timestamp_ns, self.config["camera_timeout_ms"])
            except RuntimeError as exc:
                if str(exc) == "Failed to get nearest image":
                    raise ObservationUnavailable(f"{name} ({type_name}): {exc}") from exc
                raise RuntimeError(f"{name} ({type_name}): {exc}") from exc
            if frame is None:
                raise ObservationUnavailable(f"{name} ({type_name}): GDK camera returned no image")
            images[name] = decode_image(frame)
            timestamps.append(int(frame.timestamp_ns))
        if (max(timestamps) - min(timestamps)) / 1e9 > self.config["max_sensor_skew_s"]:
            raise ObservationUnavailable(f"Joint/camera timestamps are not synchronized: {dict(zip(('state',) + CAMERAS, timestamps))}")
        current = self.read_state().timestamp_ns
        if (current - min(timestamps)) / 1e9 > self.config["max_sensor_age_s"]:
            raise ObservationUnavailable("Observation is stale in the robot clock domain")
        return images, sdk_to_model_state(state.position, self.config["gripper_open_rad"], self.config["gripper_closed_rad"]), int(state.timestamp_ns)

    def _send_arms_locked(self, positions):
        if self.halted.is_set():
            raise RuntimeError("Robot output is latched off after stop; create a new session to restart")
        request = self.sdk.JointControlReq()
        request.life_time = JOINT_REQUEST_LIFETIME_S
        request.joint_names = list(ARM_NAMES)
        request.joint_positions = positions.tolist()
        request.joint_velocities = [0.3] * len(ARM_NAMES)
        self.action_commands += 1
        result = self.robot.joint_control_request(request)
        if result != 0:
            raise RuntimeError(f"joint_control_request returned {result}")

    def send_arm_positions(self, positions):
        values = np.asarray(positions, dtype=np.float64)
        if values.shape != (14,) or not np.isfinite(values).all() or np.any(values < ARM_LOW) or np.any(values > ARM_HIGH):
            raise ValueError("Expected 14 native arm positions within joint limits")
        with self.command_lock:
            self._send_arms_locked(values)

    def send_action(self, native_positions: np.ndarray):
        values = np.asarray(native_positions, dtype=np.float64)
        if values.shape != (16,) or not np.isfinite(values).all():
            raise ValueError("Expected a finite native 16-D action")
        with self.command_lock:
            self._send_arms_locked(values[:14])
            for i, group in enumerate(("left_tool", "right_tool")):
                if self.halted.is_set():
                    raise RuntimeError("Robot output stopped during joint command")
                position = float(values[14 + i])
                if self.last_gripper_positions[i] == position:
                    continue
                joint = self.sdk.JointState()
                joint.position = position
                tool = self.sdk.JointStates()
                tool.group, tool.target_type = group, "omnipicker"
                tool.states, tool.nums = [joint], 1
                result = self.robot.move_ee_pos(tool)
                if result != 0:
                    raise RuntimeError(f"move_ee_pos({group}) returned {result}")
                self.last_gripper_positions[i] = position

    def send_servo_positions(self, native_positions, control_period=0.02):
        """Stream arms and optional OmniPickers through the normal GDK channel."""
        values = np.asarray(native_positions, dtype=np.float64)
        if values.shape not in ((14,), (16,)) or not np.isfinite(values).all():
            raise ValueError("Expected finite native 14-D or 16-D positions")
        request = self.sdk.JointServoControlReq()
        request.control_period = control_period
        request.joint_names = list(ACTION_NAMES[:len(values)])
        request.joint_positions = values.tolist()
        with self.command_lock:
            if self.halted.is_set():
                raise RuntimeError("Robot output is latched off after stop")
            self.action_commands += 1
            result = self.robot.joint_servo_control(request, False)
            if result != 0:
                raise RuntimeError(f"joint_servo_control returned {result}")

    def prepare_control(self):
        self.validate_stop_capability()
        self.check_status()
        with self.command_lock:
            if self.halted.is_set():
                raise RuntimeError("Stopped session cannot restart")
            self.mode_changes += 1
            result = self.robot.set_control_mode(1)
            if result != 0:
                raise RuntimeError(f"set_control_mode returned {result}")

    def close(self):
        try:
            self.camera.close_camera()
        finally:
            self.sdk.gdk_release()


def validate_stop_config(config):
    cfg = config.get("emergency_stop", {})
    if cfg.get("status") != "verified" or not cfg.get("verified", False) or not cfg.get("verification_reference", "").strip():
        raise RuntimeError("Live execution blocked: G2 automatic emergency-stop API is pending (待定). The user manual documents terminal/physical E-stop operations, not a GDK call. A verified SDK contract and verification_reference are required.")
    name = cfg.get("sdk_method")
    if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
        raise ValueError("A public, verified SDK stop method is required")
    if "success_return" not in cfg or not isinstance(cfg.get("sdk_args", []), list):
        raise ValueError("Stop API arguments and expected return value must be explicit")
    if not 0 < float(cfg.get("send_drain_timeout_s", .25)) <= 1:
        raise ValueError("Invalid send-drain timeout")
