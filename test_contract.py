from __future__ import annotations

import unittest
from types import SimpleNamespace
import threading
from unittest.mock import Mock, patch

import numpy as np

from .control import MODEL_HIGH, MODEL_LOW, select_and_clip_actions
from .g2_adapter import model_to_native_action, sdk_to_model_state
from .g2_adapter import ARM_NAMES, G2Robot
from .g2_adapter import State, wait_for_initial_state
from .observation import CAMERAS, decode, encode
from .model_service import ModelService


class G2LayoutContractTests(unittest.TestCase):
    def test_initial_state_wait_retries_only_missing_first_packets(self):
        sample = State(np.zeros(16), np.zeros(16), 123)
        robot = SimpleNamespace(read_state=Mock(side_effect=[
            RuntimeError("Failed to get joint states"), RuntimeError("Failed to get end state"), sample,
            RuntimeError("Failed to get joint states")]))
        with patch("sh_infer.g2_adapter.time.monotonic", return_value=0.), \
                patch("sh_infer.g2_adapter.time.sleep") as sleep:
            self.assertIs(wait_for_initial_state(robot, 5.), sample)
        self.assertEqual(sleep.call_count, 2)
        # Normal reads after initialization retain their existing error behavior.
        with self.assertRaisesRegex(RuntimeError, "Failed to get joint states"):
            robot.read_state()

    def test_initial_state_wait_timeout_and_motor_errors(self):
        robot = SimpleNamespace(read_state=Mock(side_effect=RuntimeError("Failed to get joint states")))
        with patch("sh_infer.g2_adapter.time.monotonic", side_effect=[0., 5.]):
            with self.assertRaisesRegex(TimeoutError, "No complete joint/end feedback within 5s"):
                wait_for_initial_state(robot, 5.)
        robot.read_state.side_effect = RuntimeError("motor error 12832")
        with patch("sh_infer.g2_adapter.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "motor error 12832"):
                wait_for_initial_state(robot, 5.)
        sleep.assert_not_called()

    def test_servo_constructor_waits_for_first_joint_and_end_samples(self):
        from .control import ServoLoop
        from .test_safety import FakeRobot, config
        robot = FakeRobot()
        original = robot.read_state
        reads = Mock(side_effect=[RuntimeError("Failed to get joint states"),
                                  RuntimeError("Failed to get end state"), original()])
        robot.read_state = reads
        with patch("sh_infer.g2_adapter.time.sleep") as sleep:
            servo = ServoLoop(robot, config())
        self.assertEqual(reads.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(servo.sent, 0)
        self.assertFalse(servo.threads_alive())

    def test_service_feedback_timeout_is_before_mode_switch_and_cleans_up(self):
        import tempfile
        from pathlib import Path
        from .robot_service import RobotService
        from .settings import load_config

        cfg = load_config(Path(__file__).with_name("config.json"))
        peer = {"role": "model", "dry_run": False, "instance": "test-model"}
        with tempfile.TemporaryDirectory() as folder:
            cfg["execution"]["log_dir"] = folder
            cfg["robot"]["initial_status_timeout_s"] = 0.
            with patch("sh_infer.robot_service.request", return_value=peer), \
                    patch("sh_infer.robot_service.G2Robot", autospec=True) as adapter:
                robot = adapter.return_value
                robot.read_state.side_effect = RuntimeError("Failed to get joint states")
                service = RobotService(cfg, "http://unused")
                data = {"session": "0"*32, "replan_steps": 8, "model_instance": "test-model"}
                with self.assertRaisesRegex(TimeoutError, "No complete joint/end feedback"):
                    service.handle("/start", data)
                service.close()
                robot.prepare_control.assert_not_called()
                robot.send_action.assert_not_called()
                robot.close.assert_called_once()

    def test_observation_wire_round_trip(self):
        images = {name: np.full((12, 18, 3), index, dtype=np.uint8)
                  for index, name in enumerate(CAMERAS)}
        state = np.linspace(-1, 1, 16, dtype=np.float32)
        wire = encode("observation-1", images, state, 123456789)
        obs_id, restored, restored_state = decode(wire)
        self.assertEqual(obs_id, "observation-1")
        np.testing.assert_array_equal(restored_state, state)
        for name in CAMERAS:
            np.testing.assert_array_equal(restored[name], images[name])

    def test_model_http_handler_passes_decoded_observation_to_policy(self):
        class Policy:
            def predict(self, images, state):
                self.images, self.state = images, state.copy()
                return np.tile(state, (48, 1)), 0.125

        policy = Policy()
        service = ModelService(policy)
        images = {name: np.zeros((4, 6, 3), np.uint8) for name in CAMERAS}
        state = np.linspace(-1, 1, 16, dtype=np.float32)
        response = service.handle("/predict", encode("obs-7", images, state, 987654321))
        self.assertEqual(response["id"], "obs-7")
        self.assertEqual(response["instance"], service.health["instance"])
        self.assertEqual(response["inference_s"], 0.125)
        np.testing.assert_array_equal(policy.state, state)
        self.assertEqual(np.asarray(response["actions"]).shape, (48, 16))

    def test_sdk_request_uses_mc_example_arm_and_omnipicker_interfaces(self):
        class SDK:
            class JointControlReq:
                pass

            class JointState:
                pass

            class JointStates:
                pass

        class Robot:
            def __init__(self):
                self.arm_request = None
                self.tools = []

            def joint_control_request(self, request):
                self.arm_request = request
                return 0

            def move_ee_pos(self, request):
                self.tools.append(request)
                return 0

        adapter = G2Robot.__new__(G2Robot)
        adapter.config = {"control_period_s": 0.02}
        adapter.sdk = SDK
        adapter.robot = Robot()
        adapter.halted = threading.Event()
        adapter.command_lock = threading.Lock()
        adapter.last_gripper_positions = [None, None]
        adapter.action_commands = 0
        values = np.arange(16, dtype=np.float64)
        adapter.send_action(values)
        request = adapter.robot.arm_request
        self.assertEqual(request.life_time, 1.0)
        self.assertEqual(request.joint_names, list(ARM_NAMES))
        self.assertEqual(request.joint_positions, values[:14].tolist())
        self.assertEqual(request.joint_velocities, [0.3] * 14)
        self.assertEqual(len(adapter.robot.tools), 2)
        self.assertEqual([tool.group for tool in adapter.robot.tools], ["left_tool", "right_tool"])
        self.assertEqual([tool.target_type for tool in adapter.robot.tools], ["omnipicker", "omnipicker"])
        self.assertEqual([tool.states[0].position for tool in adapter.robot.tools], [14, 15])

    def test_gdk_robot_waits_for_status_stream_startup(self):
        status = {f"{side}_{key}": value for side in ("left", "right") for key, value in
                  (("arm_estop", 0), ("arm_error", 0), ("end_error", 0), ("end_model", "omnipicker"))}
        missing = RuntimeError("Failed to get whole body status")
        reader = Mock(side_effect=[missing, status, missing])
        robot = G2Robot.__new__(G2Robot)
        robot.config = {"manual_estop": False}
        robot.robot = SimpleNamespace(get_whole_body_status=reader)
        with patch("sh_infer.g2_adapter.time.sleep") as sleep:
            self.assertIs(robot.check_status(startup_timeout_s=5), status)
            with self.assertRaisesRegex(RuntimeError, "Failed to get whole body status"):
                robot.check_status()
        sleep.assert_called_once_with(.1)

    def test_first_status_deadline_and_faults(self):
        robot = G2Robot.__new__(G2Robot)
        robot.config = {"manual_estop": False}
        reader = Mock(side_effect=RuntimeError("Failed to get whole body status"))
        robot.robot = SimpleNamespace(get_whole_body_status=reader)
        with patch("sh_infer.g2_adapter.time.monotonic", side_effect=[0., 5.]):
            with self.assertRaisesRegex(TimeoutError, "/hal/whole_body_status"):
                robot.check_status(startup_timeout_s=5)
        reader.side_effect = None
        reader.return_value = {"left_arm_error": 1}
        with patch("sh_infer.g2_adapter.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "reports fault"):
                robot.check_status(startup_timeout_s=5)
            sleep.assert_not_called()

    def test_startup_status_timeout_releases_robot_before_any_motion(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from .robot_service import RobotService
        from .settings import load_config

        config = load_config(Path(__file__).with_name("config.json"))
        peer = {"role": "model", "dry_run": False, "instance": "test-model"}
        data = {"model_instance": "test-model", "session": "0" * 32, "replan_steps": 1}
        with TemporaryDirectory() as logs, patch("sh_infer.robot_service.request", return_value=peer), \
                patch("sh_infer.robot_service.G2Robot", autospec=True) as adapter:
            config["execution"]["log_dir"] = logs
            robot = adapter.return_value
            robot.check_status.side_effect = TimeoutError("No /hal/whole_body_status sample")
            service = RobotService(config, "http://localhost", manual_estop=True)
            with self.assertRaisesRegex(TimeoutError, "/hal/whole_body_status"):
                service.handle("/start", data)
            robot.check_status.assert_called_once_with(startup_timeout_s=5)
            service.close()
            robot.close.assert_called_once_with()
            robot.prepare_control.assert_not_called()
            robot.send_action.assert_not_called()
            self.assertIn("No /hal/whole_body_status sample",
                          (service.log.path / "events.jsonl").read_text(encoding="utf-8"))

    def test_native_feedback_becomes_interleaved_model_state(self):
        native = np.arange(16, dtype=np.float64)
        result = sdk_to_model_state(native, -0.785, 0.0)
        np.testing.assert_allclose(result[[0, 1, 6]], native[[0, 1, 6]])
        np.testing.assert_allclose(result[7], (native[14] + 0.785) / 0.785)
        np.testing.assert_allclose(result[8:15], native[7:14])
        np.testing.assert_allclose(result[15], (native[15] + 0.785) / 0.785)

    def test_model_action_becomes_grouped_native_action(self):
        model = np.zeros((2, 16), dtype=np.float64)
        model[:, 7] = 1.0
        model[:, 15] = 0.5
        native = model_to_native_action(model, -0.785, 0.0)
        np.testing.assert_allclose(native[:, :7], model[:, :7])
        np.testing.assert_allclose(native[:, 7:14], model[:, 8:15])
        np.testing.assert_allclose(native[:, 14], 0.0)
        np.testing.assert_allclose(native[:, 15], -0.3925)

    def test_action_boundary_clips_joint_and_gripper_values(self):
        actions = np.zeros((48, 16), dtype=np.float64)
        actions[:, 0] = MODEL_HIGH[0] + 1
        actions[:, 7] = -2
        actions[:, 15] = 2
        selected, clipped = select_and_clip_actions(actions, {"replan_steps": 3})
        self.assertEqual(selected.shape, (3, 16))
        self.assertEqual(clipped, 3 * 3)
        np.testing.assert_allclose(selected[:, 0], MODEL_HIGH[0])
        np.testing.assert_allclose(selected[:, 7], MODEL_LOW[7])
        np.testing.assert_allclose(selected[:, 15], MODEL_HIGH[15])


class CameraObservationTests(unittest.TestCase):
    def adapter(self, *, ready=False):
        from .test_safety import config
        robot = G2Robot.__new__(G2Robot)
        robot.config = config()
        robot._camera_ready = ready
        robot.sdk = SimpleNamespace(CameraType=SimpleNamespace(**{
            value: value for value in robot.config["camera_types"].values()}))
        robot.read_state = Mock(return_value=State(np.zeros(16), np.zeros(16), 1_000_000_000))
        robot.camera = SimpleNamespace(get_nearest_image=Mock(side_effect=self.image))
        return robot

    def image(self, camera_type, timestamp_ns=1_000_000_000, timeout_ms=1000.):
        index = ("kHeadColor", "kHandLeftColor", "kHandRightColor").index(camera_type)
        return SimpleNamespace(encoding="RGB8", bit_depth=8, height=2, width=3,
                               data=bytes([index]) * 18, timestamp_ns=timestamp_ns)

    def test_cold_cameras_retry_and_keep_view_identity(self):
        robot = self.adapter()
        frames = robot.camera.get_nearest_image
        frames.side_effect = [RuntimeError("Failed to get nearest image"),
                              self.image("kHeadColor"), self.image("kHandLeftColor"), self.image("kHandRightColor")]
        with patch("sh_infer.g2_adapter.time.sleep") as sleep:
            images, state, stamp = robot.observe("open box")
        self.assertEqual(sleep.call_count, 1)
        self.assertTrue(robot._camera_ready)
        self.assertEqual(stamp, 1_000_000_000)
        self.assertEqual(state.shape, (16,))
        for index, name in enumerate(CAMERAS):
            np.testing.assert_array_equal(images[name], np.full((2, 3, 3), index, np.uint8))
        self.assertEqual([call.args[0] for call in frames.call_args_list],
                         ["kHeadColor", "kHeadColor", "kHandLeftColor", "kHandRightColor"])

    def test_running_camera_recovers_from_one_missing_frame(self):
        robot = self.adapter(ready=True)
        robot.camera.get_nearest_image.side_effect = [None, self.image("kHeadColor"),
                                                     self.image("kHandLeftColor"), self.image("kHandRightColor")]
        with patch("sh_infer.g2_adapter.time.sleep") as sleep:
            images, _, _ = robot.observe("open box")
        self.assertEqual(set(images), set(CAMERAS))
        sleep.assert_called_once()

    def test_unaligned_packets_are_reacquired_without_reusing_old_views(self):
        robot = self.adapter()
        robot.camera.get_nearest_image.side_effect = [self.image("kHeadColor"),
            self.image("kHandLeftColor", 1_300_000_000), self.image("kHandRightColor"),
            self.image("kHeadColor"), self.image("kHandLeftColor"), self.image("kHandRightColor")]
        with patch("sh_infer.g2_adapter.time.sleep") as sleep:
            robot.observe("open box")
        self.assertEqual(robot.camera.get_nearest_image.call_count, 6)
        sleep.assert_called_once()

    def test_missing_camera_timeout_identifies_view_and_runtime_budget(self):
        for ready, timeout in ((False, 5.), (True, .2)):
            with self.subTest(ready=ready):
                robot = self.adapter(ready=ready)
                def missing_wrist(kind, stamp, timeout_ms):
                    if kind == "kHandRightColor":
                        raise RuntimeError("Failed to get nearest image")
                    return self.image(kind)
                robot.camera.get_nearest_image.side_effect = missing_wrist
                with patch("sh_infer.g2_adapter.time.monotonic", side_effect=[0., timeout]), \
                        patch("sh_infer.g2_adapter.time.sleep") as sleep:
                    with self.assertRaisesRegex(TimeoutError, f"within {timeout:g}s: cam_right_wrist.*kHandRightColor"):
                        robot.observe("open box")
                sleep.assert_not_called()

    def test_camera_device_and_decode_errors_are_not_retried(self):
        for error in (RuntimeError("camera transport disconnected"), ValueError("bad RGB payload")):
            with self.subTest(error=error):
                robot = self.adapter()
                robot.camera.get_nearest_image.side_effect = error
                with patch("sh_infer.g2_adapter.time.sleep") as sleep:
                    with self.assertRaisesRegex(type(error), str(error)):
                        robot.observe("open box")
                sleep.assert_not_called()

    def test_initial_missing_joint_packet_can_arrive_but_runtime_errors_propagate(self):
        robot = self.adapter()
        state = robot.read_state.return_value
        robot.read_state.side_effect = [RuntimeError("Failed to get end state"), state, state]
        with patch("sh_infer.g2_adapter.time.sleep") as sleep:
            robot.observe("open box")
        sleep.assert_called_once()
        robot.read_state.side_effect = RuntimeError("Failed to get end state")
        with patch("sh_infer.g2_adapter.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "Failed to get end state"):
                robot.observe("open box")
        sleep.assert_not_called()

    def test_service_camera_timeout_precedes_control_mode_and_releases_sdk(self):
        import tempfile
        from pathlib import Path
        from .robot_service import RobotService
        from .settings import load_config
        cfg = load_config(Path(__file__).with_name("config.json"))
        peer = {"role": "model", "dry_run": False, "instance": "test-model"}
        with tempfile.TemporaryDirectory() as folder:
            cfg["execution"]["log_dir"] = folder
            with patch("sh_infer.robot_service.request", return_value=peer), \
                    patch("sh_infer.robot_service.G2Robot", autospec=True) as adapter:
                robot = adapter.return_value
                robot.read_state.return_value = State(np.zeros(16), np.zeros(16), 1_000_000_000)
                robot.observe.side_effect = TimeoutError("cam_right_wrist: no image within 5s")
                service = RobotService(cfg, "http://unused")
                data = {"session": "0"*32, "replan_steps": 8, "model_instance": "test-model"}
                with self.assertRaisesRegex(TimeoutError, "cam_right_wrist"):
                    service.handle("/start", data)
                robot.prepare_control.assert_not_called()
                robot.send_action.assert_not_called()
                robot.send_servo_positions.assert_not_called()
                robot.close.assert_called_once()
                self.assertIn("cam_right_wrist", (service.log.path / "events.jsonl").read_text())

    def test_slow_camera_startup_does_not_create_a_feedback_gap(self):
        import tempfile
        import time
        from pathlib import Path
        from .robot_service import RobotService
        from .settings import load_config
        from .simulated_robot import FakeRobot
        cfg = load_config(Path(__file__).with_name("config.json"))
        peer = {"role": "model", "dry_run": False, "instance": "test-model"}
        robot = FakeRobot()
        robot.validate_stop_capability = Mock()
        robot.check_status = Mock(return_value={})
        observe = robot.observe
        def slow_start(instruction):
            time.sleep(.55)  # Longer than the running feedback timeout.
            return observe(instruction)
        robot.observe = slow_start
        with tempfile.TemporaryDirectory() as folder:
            cfg["execution"]["log_dir"] = folder
            with patch("sh_infer.robot_service.request", return_value=peer), \
                    patch("sh_infer.robot_service.G2Robot", return_value=robot):
                service = RobotService(cfg, "http://unused")
                try:
                    service.handle("/start", {"session": "0"*32, "replan_steps": 8, "model_instance": "test-model"})
                    time.sleep(.1)
                    service.servo.check()
                    self.assertEqual(robot.commands, [])
                finally:
                    service.finish("completed", False)


if __name__ == "__main__":
    unittest.main()
