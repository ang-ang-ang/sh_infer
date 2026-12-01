"""Replay startup and streaming regression tests; use the MCAP environment."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from .g2_adapter import ACTION_NAMES, G2Robot, State
from .replay_mcap import PREDICTION_TOPIC, load_trajectory, preflight, replay, servo_trajectory


class PredictionTrajectoryTests(unittest.TestCase):
    def test_prediction_uses_native_radians_named_order_grippers_and_scaled_time(self):
        positions = np.zeros((2, 16))
        positions[:, 14:] = [[-.2, -.6], [-.3, -.5]]
        positions[:, 0] = [.3, .4]
        schema = SimpleNamespace(name="sensor_msgs/msg/JointState")
        messages = [
            (schema, None, SimpleNamespace(log_time=1000000000+i*50000000),
             SimpleNamespace(name=list(reversed(ACTION_NAMES)), position=row[::-1].tolist()))
            for i, row in enumerate(positions)
        ]
        reader = SimpleNamespace(iter_decoded_messages=Mock(return_value=iter(messages)))
        cfg = {"max_servo_gap_s": .25, "jump_detection": {
            "feedback_max_speed_deg_s": 240., "estop_step_deg": 12.}}
        with TemporaryDirectory() as tmp, patch("sh_infer.replay_mcap.make_reader", return_value=reader), \
                redirect_stdout(StringIO()):
            path = Path(tmp)/"prediction.mcap"
            path.touch()
            seconds, targets = load_trajectory(path, cfg, topic=PREDICTION_TOPIC, speed=.25)
        np.testing.assert_array_equal(targets, positions)
        np.testing.assert_allclose(seconds, [0., .2])
        self.assertEqual(reader.iter_decoded_messages.call_args.kwargs["topics"], [PREDICTION_TOPIC])

    def test_large_prediction_boundary_requires_speed_within_existing_limit(self):
        schema = SimpleNamespace(name="sensor_msgs/msg/JointState")
        messages = [
            (schema, None, SimpleNamespace(log_time=1000000000+i*50000000),
             SimpleNamespace(name=list(ACTION_NAMES), position=[np.deg2rad(i*17.6)]+[0.]*15))
            for i in range(2)
        ]
        cfg = {"max_servo_gap_s": .25, "jump_detection": {
            "feedback_max_speed_deg_s": 240., "estop_step_deg": 12.}}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"prediction.mcap"
            path.touch()
            for speed in (1., .25):
                reader = SimpleNamespace(iter_decoded_messages=Mock(return_value=iter(messages)))
                with patch("sh_infer.replay_mcap.make_reader", return_value=reader), redirect_stdout(StringIO()):
                    if speed == 1.:
                        with self.assertRaisesRegex(ValueError, "choose --speed"):
                            load_trajectory(path, cfg, topic=PREDICTION_TOPIC, speed=speed)
                    else:
                        seconds, targets = load_trajectory(path, cfg, topic=PREDICTION_TOPIC, speed=speed)
                        self.assertAlmostEqual(seconds[-1], .2)
                        self.assertAlmostEqual(targets[-1, 0], np.deg2rad(17.6))


class ReplayStartupTests(unittest.TestCase):
    def setUp(self):
        self.config = {"initial_status_timeout_s": .15}
        self.target = np.zeros(16)
        self.sample = State(np.zeros(16), np.zeros(16), 123)
        self.robot = SimpleNamespace(check_status=Mock(), read_state=Mock())

    def test_delayed_joint_and_end_samples_are_retried_at_startup(self):
        self.robot.read_state.side_effect = [
            RuntimeError("Failed to get joint states"),
            RuntimeError("Failed to get end state"),
            self.sample,
        ]
        with patch("sh_infer.g2_adapter.time.monotonic", return_value=0.), \
                patch("sh_infer.g2_adapter.time.sleep") as sleep:
            self.assertIs(preflight(self.robot, self.target, self.config), self.sample)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(self.robot.read_state.call_count, 3)

    def test_missing_first_sample_has_bounded_wait(self):
        self.robot.read_state.side_effect = RuntimeError("Failed to get end state")
        with patch("sh_infer.g2_adapter.time.monotonic", side_effect=[0., 0., .15]), \
                patch("sh_infer.g2_adapter.time.sleep") as sleep:
            with self.assertRaisesRegex(TimeoutError, "No complete joint/end feedback"):
                preflight(self.robot, self.target, self.config)
        sleep.assert_called_once_with(.05)

    def test_motor_or_end_effector_errors_are_not_retried(self):
        self.robot.read_state.side_effect = RuntimeError("left end-effector error 4")
        with patch("sh_infer.g2_adapter.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "end-effector error"):
                preflight(self.robot, self.target, self.config)
        sleep.assert_not_called()

    def test_sample_loss_after_startup_is_not_retried(self):
        self.robot.read_state.side_effect = RuntimeError("Failed to get end state")
        with patch("sh_infer.replay_mcap.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "Failed to get end state"):
                preflight(self.robot, self.target, self.config, wait_for_feedback=False)
        sleep.assert_not_called()

    def test_start_pose_difference_is_reported_without_a_custom_tolerance(self):
        self.sample.position[0] = np.deg2rad(4.)
        self.robot.read_state.side_effect = [RuntimeError("Failed to get end state"), self.sample]
        with patch("sh_infer.g2_adapter.time.monotonic", return_value=0.), \
                patch("sh_infer.g2_adapter.time.sleep"):
            self.assertIs(preflight(self.robot, self.target, self.config), self.sample)


class ReplayStreamingTests(unittest.TestCase):
    def test_resampling_preserves_recorded_times_and_closed_grippers(self):
        seconds = np.array([0., .033, .066])
        targets = np.zeros((3, 16))
        targets[:, 0] = seconds * .1
        ticks, values = servo_trajectory(seconds, targets)
        self.assertEqual(ticks[-1], seconds[-1])
        np.testing.assert_allclose(values[:, 0], ticks * .1)
        np.testing.assert_array_equal(values[:, 14:], 0.)
        np.testing.assert_array_equal(values[-1], targets[-1])

    def test_servo_sdk_request_contains_arms_and_tools_in_normal_mode(self):
        robot = G2Robot.__new__(G2Robot)
        robot.sdk = SimpleNamespace(JointServoControlReq=SimpleNamespace)
        robot.robot = SimpleNamespace(joint_servo_control=Mock(return_value=0))
        robot.command_lock = threading.Lock()
        robot.halted = threading.Event()
        robot.action_commands = 0
        values = np.zeros(16)
        robot.send_servo_positions(values)
        req, low_latency = robot.robot.joint_servo_control.call_args.args
        self.assertEqual(req.joint_names, list(ACTION_NAMES))
        self.assertEqual(req.joint_positions, values.tolist())
        self.assertEqual(req.control_period, .02)
        self.assertFalse(low_latency)
        robot.halted.set()
        with self.assertRaisesRegex(RuntimeError, "latched off"):
            robot.send_servo_positions(values)
        self.assertEqual(robot.action_commands, 1)

    def test_delayed_servo_uses_recorded_wall_time_without_waiting_for_arrival(self):
        class Clock:
            now = 0.

            def monotonic(self):
                return self.now

            def sleep(self, duration):
                self.now += duration

        clock = Clock()
        seconds = np.linspace(0., .2, 7)
        targets = np.zeros((7, 16))
        targets[:, 0] = seconds * .1
        sent = []

        def send(values, control_period):
            sent.append((clock.now, values.copy()))
            clock.now += .024 if len(sent) == 3 else .001

        # Feedback deliberately stays at the initial pose. Streaming is
        # paced by the recording, not a per-frame position tolerance.
        robot = SimpleNamespace(
            validate_stop_capability=Mock(), check_status=Mock(), prepare_control=Mock(),
            read_state=lambda: State(np.zeros(16), np.zeros(16), round(clock.now*1e9)+1),
            send_action=Mock(), send_servo_positions=send,
            emergency_stop=Mock(return_value={"manual_operator_action_required": True}),
        )
        evidence = StringIO()
        with patch("sh_infer.replay_mcap.time", clock), redirect_stdout(StringIO()):
            replay(robot, seconds, targets, {"initial_status_timeout_s": .15}, evidence)
        rows = [json.loads(s) for s in evidence.getvalue().splitlines()]
        timing = next(r for r in rows if r["kind"] == "timing")
        self.assertLess(timing["actual_duration_s"], .22)
        self.assertGreater(timing["skipped_servo_ticks"], 0)
        commands = [r for r in rows if r["kind"] == "command"]
        self.assertFalse(any(np.isclose(r["recorded_s"], .03) for r in commands))
        self.assertTrue(all(0. <= r["lateness_s"] < .01 for r in commands))
        np.testing.assert_array_equal(sent[-1][1], targets[-1])
        robot.send_action.assert_called_once()
        robot.emergency_stop.assert_called_once_with("completed")


if __name__ == "__main__":
    unittest.main()
