"""No GDK import, model load, network, or real robot command in these tests."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
import numpy as np
from .control import ServoLoop
from .g2_adapter import G2Robot, State, validate_stop_config
from .rtc import ActionTimeline
from .safety import FeedbackGuard, JumpDetector, SafetyTrip, raise_on_trip, validate_safety_config


def config():
    result = json.loads(Path(__file__).with_name('config.json').read_text(encoding='utf-8'))['robot']
    result.pop('manual_estop', None)
    result.pop('ignore_chassis_pedal_fault', None)
    return result


class FakeRobot:
    def __init__(self):
        self.position = np.zeros(16)
        self.commands = []
        self.stop_calls = 0
        self.halted = False
        self.lock = threading.Lock()
        self.feedback_fault = False

    def read_state(self):
        with self.lock:
            position = self.position.copy()
            if self.feedback_fault:
                position[0] += .5
            return State(position, np.zeros(16), time.monotonic_ns())

    def check_status(self):
        return {}

    def send_action(self, values):
        self._record_command(values)

    def send_servo_positions(self, values, control_period=0.02):
        self._record_command(values)

    def _record_command(self, values):
        with self.lock:
            if self.halted:
                raise RuntimeError('latched')
            self.position = values.copy()
            self.commands.append(values.copy())

    def emergency_stop(self, reason, details=None):
        with self.lock:
            self.halted = True
            self.stop_calls += 1
        return {'reason':reason, 'command_accepted':True, 'stopped_mode_observed':True, 'physical_estop_required':False}


def block(deg=0):
    actions = np.zeros((48, 16))
    actions[:, 0] = np.deg2rad(deg)
    actions[:, [7, 15]] = 1
    return actions


class DetectorTests(unittest.TestCase):
    def test_boundary_large_step_trips(self):
        events = JumpDetector(config(), np.zeros(16)).preview(block(20))
        self.assertEqual(events[0].joint, '左臂 J1')
        with self.assertRaises(SafetyTrip): raise_on_trip(events)

    def test_right_joint_name_and_exact_threshold(self):
        actions = block(); actions[0, 11] = np.deg2rad(12)
        events = JumpDetector(config(), np.zeros(16)).preview(actions)
        self.assertEqual(events[0].joint, '右臂 J4')
        self.assertTrue(events[0].triggers_stop)

    def test_normal_and_gripper_steps(self):
        a = block(); a[:,0] = np.deg2rad(np.arange(48)*.1); a[::2,7] = 0
        self.assertEqual(JumpDetector(config(), np.zeros(16)).preview(a), [])

    def test_reversal_across_chunks(self):
        detector = JumpDetector(config(), np.zeros(16))
        events=[]
        for i, angle in enumerate([3,0,3,0]):
            events += detector.step(block(angle)[0], cycle=i, boundary=True)
        self.assertTrue(any(e.rule=='reversal_window' and e.triggers_stop for e in events))

    def test_preview_does_not_consume_history(self):
        d=JumpDetector(config(), np.zeros(16)); d.preview(block(20))
        np.testing.assert_array_equal(d.previous,np.zeros(16))
        self.assertEqual(len(d.window),0)

    def test_nonfinite_rejected(self):
        a=block(); a[0,0]=np.nan
        with self.assertRaises(SafetyTrip): JumpDetector(config(),np.zeros(16)).preview(a)

    def test_bad_thresholds_rejected(self):
        c=config(); c['jump_detection']['estop_step_deg']=float('nan')
        with self.assertRaises(ValueError): validate_safety_config(c)

    def test_feedback_jump_and_stale(self):
        g=FeedbackGuard(config()); state=State(np.zeros(16),np.zeros(16),1000000000)
        g.check(state,1.)
        with self.assertRaises(SafetyTrip): g.check(state,1.6)
        values=np.zeros(16); values[0]=.5
        with self.assertRaises(SafetyTrip): g.check(State(values,np.zeros(16),1050000000),1.05)


class RTCTests(unittest.TestCase):
    def test_same_time_overlap_and_expired_prefix(self):
        q=ActionTimeline(np.zeros(16)); old=block(); old[:,0]=np.arange(48)*.01
        actions,info=q.prepare(old,0,0); q.commit(actions,info)
        for _ in range(43): q.advance()
        before=q.interval_target.copy(); new=block(20)
        result,info=q.prepare(new,8,1)
        self.assertEqual(info['first_editable_frame'],9)
        self.assertEqual(info['discarded_prefix_steps'],1)
        self.assertEqual(info['blended_steps'],8)
        alpha=(1-np.cos(np.pi/8))/2
        self.assertAlmostEqual(result[0,0],old[9,0]*(1-alpha)+new[1,0]*alpha)
        q.commit(result,info)
        np.testing.assert_array_equal(q.interval_target,before)
        self.assertEqual(q.plan[8][0],old[8,0])

    def test_fusion_lowers_boundary(self):
        q=ActionTimeline(np.zeros(16)); a,i=q.prepare(block(),0,0);q.commit(a,i)
        for _ in range(40):q.advance()
        fused,info=q.prepare(block(20),8,1)
        self.assertLess(fused[0,0],np.deg2rad(1))
        np.testing.assert_array_equal(fused[:,7],1)

    def test_expired_and_stale_rejected(self):
        q=ActionTimeline(np.zeros(16));a,i=q.prepare(block(),0,0);q.commit(a,i)
        with self.assertRaises(SafetyTrip):q.prepare(block(),0,1)
        for _ in range(240):q.advance()
        with self.assertRaises(SafetyTrip):q.prepare(block(),0,2)
        with self.assertRaises(SafetyTrip):q.advance()

    def test_smooth_interpolation_and_no_catch_up(self):
        q=ActionTimeline(np.zeros(16)); a,i=q.prepare(block(5),0,0);q.commit(a,i)
        emitted=np.array([q.advance()[0] for _ in range(5)])
        np.testing.assert_allclose(np.rad2deg(emitted),[1,2,3,4,5])


class ServoTests(unittest.TestCase):
    def test_each_interpolation_tick_reaches_sdk_and_full_waypoint(self):
        robot = FakeRobot()
        periods = []
        send = robot.send_servo_positions
        def record(target, control_period):
            periods.append(control_period)
            send(target, control_period)
        robot.send_servo_positions = record
        servo = ServoLoop(robot, config())
        servo.submit(block(5), 0, 0, final_steps=1)
        origin = time.monotonic()
        # A deterministic clock exposes all five substeps, including the final
        # target, without making the assertion depend on OS thread scheduling.
        for tick in range(5):
            command = servo._continuous_tick([], origin + tick * .01 + 1e-8)
            servo.send_deadline = time.monotonic() + .25
            servo._send_command(command)
        np.testing.assert_allclose(np.rad2deg(np.array(robot.commands)[:, 0]), [1, 2, 3, 4, 5])
        self.assertEqual(periods, [.02] * 5)
        self.assertEqual(servo.completed_sent_steps, 1)

    def test_sdk_delay_skips_stale_ticks_without_stretching_trajectory(self):
        robot = FakeRobot()
        rows = []
        send = robot.send_servo_positions
        first = True
        def delayed_send(target, control_period):
            nonlocal first
            if first:
                first = False
                time.sleep(.12)
            send(target, control_period)
        robot.send_servo_positions = delayed_send
        servo = ServoLoop(robot, config(), lambda kind, **row: rows.append((kind, row)))
        servo.start()
        try:
            actions = block()
            actions[:, 0] = np.deg2rad(np.arange(48) * .1)
            started = time.monotonic()
            servo.submit(actions, 0, 0, final_steps=8)
            self.assertEqual(servo.wait_until_steps(8, 2), 8)
            self.assertLess(time.monotonic() - started, .85)
            commands = [row for k, row in rows if k == "command"]
            self.assertGreaterEqual(commands[1]["tick"], 12)
            self.assertGreaterEqual(servo.skipped_servo_ticks, 10)
            self.assertLess(len(robot.commands), 35)
            self.assertEqual(servo.timeline.tick, 40)
            self.assertAlmostEqual(robot.commands[-1][0], actions[7, 0])
            self.assertGreaterEqual(sum(k == "feedback" for k, _ in rows), 5)
        finally:
            servo.stop()

    def test_slow_inference_keeps_output_running_and_preserves_rtc_overlap(self):
        robot = FakeRobot()
        servo = ServoLoop(robot, config())
        servo.start()
        try:
            servo.submit(block(1), 0, 0)
            servo.wait_until_steps(8, 2)
            source = servo.observation_frame()
            before = len(robot.commands)
            # Match the observed model latency while the old 48-step block runs.
            time.sleep(.45)
            self.assertGreater(len(robot.commands) - before, 30)
            _, info = servo.submit(block(2), source, 1, final_steps=8)
            self.assertGreaterEqual(info["discarded_prefix_steps"], 8)
            self.assertEqual(info["blended_steps"], 8)
            end = info["first_editable_frame"] + 8
            self.assertEqual(servo.wait_until_steps(end, 2), end)
            self.assertAlmostEqual(robot.commands[-1][0], np.deg2rad(2))
        finally:
            servo.stop()

    def test_continuous_uses_servo_and_observes_final_step_limit(self):
        robot = FakeRobot()
        rows = []
        robot.send_action = lambda target: self.fail("Continuous control must not use blocking planning requests")
        servo = ServoLoop(robot, config(), lambda kind, **row: rows.append((kind, row)))
        servo.start()
        try:
            started = time.monotonic()
            servo.submit(block(5), 0, 0, final_steps=8)
            self.assertEqual(servo.wait_until_steps(8, 2), 8)
            self.assertLess(time.monotonic() - started, 1)
            sent = len(robot.commands)
            time.sleep(.07)
            self.assertEqual(len(robot.commands), sent)
            self.assertAlmostEqual(robot.commands[-1][0], np.deg2rad(5))
            self.assertGreaterEqual(sent, 30)
            self.assertEqual(servo.timeline.tick, 40)
            self.assertTrue(all(row["transport"] == "joint_servo_control" for k, row in rows if k == "command"))
            self.assertIsNone(servo.send_deadline)
            self.assertIsNone(servo.fault)
        finally:
            servo.stop()
        self.assertFalse(servo.threads_alive())

    def test_continuous_fault_or_deadline_during_send_prevents_next_command(self):
        for trigger in ("feedback", "deadline"):
            with self.subTest(trigger=trigger):
                robot = FakeRobot()
                servo = ServoLoop(robot, config())
                entered = threading.Event()
                send = robot.send_servo_positions

                def blocked_send(target, control_period):
                    entered.set()
                    if trigger == "feedback":
                        robot.feedback_fault = True
                    servo.stop_event.wait(1.5)
                    send(target, control_period)

                robot.send_servo_positions = blocked_send
                servo.start()
                try:
                    servo.submit(block(), 0, 0, expires_at=time.monotonic() + .65)
                    self.assertTrue(entered.wait(.3))
                    reason = "feedback_jump" if trigger == "feedback" else "exceeded deadline"
                    with self.assertRaisesRegex(SafetyTrip, reason):
                        servo.wait_until_steps(2, 2)
                    self.assertEqual(servo.completed_sent_steps, 0)
                finally:
                    servo.stop()
                self.assertEqual(robot.commands, [])
                self.assertEqual(robot.stop_calls, 1)

    def test_single_blocking_request_is_monitored_and_sent_only_once(self):
        robot = FakeRobot()
        rows = []
        send = robot.send_action
        def slow_send(target):
            time.sleep(.349)
            send(target)
        robot.send_action = slow_send
        servo = ServoLoop(robot, config(), lambda kind, **row: rows.append((kind, row)), single_step=True)
        servo.start()
        try:
            _, info = servo.submit(block(5), 0, 0)
            self.assertEqual(info["queued_steps"], 1)
            before = len(rows)
            servo.send_single_step(time.monotonic() + 2)
            servo.wait_until_steps(1, 1)
            self.assertGreaterEqual(sum(k == "feedback" for k, _ in rows[before:]), 3)
            with self.assertRaisesRegex(RuntimeError, "already dispatched"):
                servo.send_single_step(time.monotonic() + 2)
            self.assertEqual(len(robot.commands), 1)
            self.assertAlmostEqual(robot.commands[0][0], np.deg2rad(5))
        finally:
            servo.stop()

    def test_single_step_fault_while_sdk_is_in_flight(self):
        robot = FakeRobot()
        send = robot.send_action
        def wait_for_fault(target):
            robot.feedback_fault = True
            self.assertTrue(servo.stop_event.wait(.5))
            send(target)
        robot.send_action = wait_for_fault
        servo = ServoLoop(robot, config(), single_step=True)
        servo.start()
        try:
            servo.submit(block(), 0, 0)
            with self.assertRaises(RuntimeError):
                servo.send_single_step(time.monotonic() + 2)
            self.assertEqual(servo.completed_sent_steps, 0)
            self.assertEqual(robot.commands, [])
            self.assertIn("feedback_jump", str(servo.fault))
        finally:
            servo.stop()

    def test_single_step_deadline_while_sdk_is_in_flight(self):
        robot = FakeRobot()
        servo = ServoLoop(robot, config(), single_step=True)
        robot.send_action = lambda target: self.assertTrue(servo.stop_event.wait(.8))
        servo.start()
        try:
            servo.submit(block(), 0, 0)
            with self.assertRaisesRegex(SafetyTrip, "exceeded deadline"):
                servo.send_single_step(time.monotonic() + .15)
            self.assertEqual(servo.completed_sent_steps, 0)
        finally:
            servo.stop()

    def test_rejected_chunk_never_sent_and_latches(self):
        robot=FakeRobot();servo=ServoLoop(robot,config());servo.start()
        try:
            with self.assertRaises(SafetyTrip):servo.submit(block(20),0,0)
            sent=len(robot.commands);time.sleep(.03)
            self.assertEqual(len(robot.commands),sent)
            self.assertTrue(all(np.all(c==0) for c in robot.commands))
            with self.assertRaises(SafetyTrip):servo.submit(block(),1,1)
            self.assertEqual(robot.stop_calls,1)
        finally:servo.stop()
        self.assertEqual(robot.stop_calls,1)

    def test_commands_continue_while_inference_waits(self):
        robot=FakeRobot();servo=ServoLoop(robot,config());servo.start()
        try:
            servo.submit(block(),0,0);servo.wait_until_steps(1,2)
            sent=servo.sent;servo.wait_until_steps(3,2)
            self.assertGreater(servo.sent,sent)
            self.assertGreaterEqual(servo.timeline.completed_steps,3)
        finally:servo.stop()

    def test_feedback_fault_during_inference_stops(self):
        robot=FakeRobot();servo=ServoLoop(robot,config());servo.start()
        try:
            servo.submit(block(),0,0);servo.wait_until_steps(1,2)
            robot.feedback_fault=True
            self.assertTrue(servo.stop_event.wait(.5))
            servo.thread.join(1)
            self.assertEqual(robot.stop_calls,1)
            self.assertIsNotNone(servo.fault)
        finally:servo.stop()

    def test_timeout_and_queue_exhaustion(self):
        robot=FakeRobot();servo=ServoLoop(robot,config())
        with self.assertRaises(TimeoutError):servo.wait_until_steps(1,.01)
        servo.timeline.started=True;servo.timeline.tick=240
        servo.start();self.assertTrue(servo.stop_event.wait(.5));servo.stop()
        self.assertEqual(robot.stop_calls,1)


class StopAdapterTests(unittest.TestCase):
    def adapter(self,result=0):
        class SDKRobot:
            def __init__(self):self.calls=[]
            def verified_stop(self,*args):self.calls.append(args);return result
        r=G2Robot.__new__(G2Robot);r.config=config()
        r.config['manual_estop']=False
        r.config['emergency_stop'].update(status='verified',verified=True,verification_reference='fake-only contract',sdk_method='verified_stop',sdk_args=[7])
        r.robot=SDKRobot();r.halted=threading.Event();r.command_lock=threading.Lock();r.stop_lock=threading.Lock();r.last_emergency_stop=None
        return r

    def test_default_blocks_without_unknown_mode_call(self):
        with self.assertRaises(RuntimeError):validate_stop_config(config())
        r=self.adapter();r.config=config();report=r.emergency_stop('test')
        self.assertEqual(r.robot.calls,[])
        self.assertTrue(report['physical_estop_required'])

    def test_pending_status_rejects_even_with_verified_boolean(self):
        r=self.adapter()
        r.config['emergency_stop']['status']='pending'
        with self.assertRaisesRegex(RuntimeError,'pending'):r.validate_stop_capability()
        report=r.emergency_stop('test')
        self.assertFalse(report['command_accepted'])
        self.assertEqual(r.robot.calls,[])

    def test_confirmed_api_called_once_and_output_latched(self):
        r=self.adapter();report=r.emergency_stop('test')
        self.assertTrue(report['command_accepted']);self.assertFalse(report['physical_estop_required'])
        self.assertEqual(r.robot.calls,[(7,)])
        self.assertIs(r.emergency_stop('again'),report)
        self.assertTrue(r.halted.is_set())

    def test_error_false_none_not_accepted_as_zero(self):
        for result in (False,None,1):
            r=self.adapter(result);report=r.emergency_stop('test')
            self.assertFalse(report['command_accepted']);self.assertTrue(report['physical_estop_required'])

    def test_status_not_read_before_stop(self):
        r=self.adapter();calls=r.robot.calls
        for name in ("get_motion_control_status", "get_chassis_power_state", "get_chest_power_state"):
            setattr(r.robot, name, lambda: (_ for _ in ()).throw(AssertionError("stop status must not be read")))
        report=r.emergency_stop('test')
        self.assertTrue(report['command_accepted']);self.assertFalse(report['physical_estop_required'])

    def test_manual_stop_mode_never_calls_unverified_sdk_method(self):
        robot=StopAdapterTests().adapter()
        robot.config['manual_estop']=True
        report=robot.emergency_stop('test')
        self.assertTrue(report['manual_operator_action_required'])
        self.assertTrue(report['physical_estop_required'])
        self.assertFalse(report['command_accepted'])
        self.assertTrue(robot.halted.is_set())
        self.assertEqual(robot.robot.calls,[])

    def test_manual_mode_does_not_read_or_check_estop_status(self):
        robot=StopAdapterTests().adapter()
        robot.config.update(manual_estop=True,ignore_chassis_pedal_fault=True)
        def unexpected_read():
            raise AssertionError("manual E-stop mode must not read any safety status")
        robot.robot.get_whole_body_status=unexpected_read
        robot.robot.get_motion_control_status=unexpected_read
        robot.robot.get_chassis_power_state=unexpected_read
        robot.robot.get_chest_power_state=unexpected_read
        robot.robot.get_motion_control_status=unexpected_read
        robot.check_status()

    def test_manual_service_finish_does_not_wait_for_sdk_stop_confirmation(self):
        from .robot_service import RobotService
        robot=FakeRobot()
        stops=[]
        def manual_stop(reason,details=None):
            stops.append(reason)
            robot.halted=True
            return {'reason':reason,'command_accepted':False,'stopped_mode_observed':False,
                    'physical_estop_required':True,'manual_operator_action_required':True}
        robot.emergency_stop=manual_stop
        robot.close=lambda:None
        service=RobotService({'robot':config()},'http://127.0.0.1:8765',dry_run=True,manual_estop=True)
        service.robot=robot
        service.servo=ServoLoop(robot,config())
        service.servo.start()
        result=service.finish('completed',False)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(stops,['completed'])


class IntegrationTests(unittest.TestCase):
    def test_normal_cli_dispatches_to_http_services(self):
        from unittest.mock import patch
        from .run_g2_infer import main
        with patch('sh_infer.manager.run') as run_services:
            self.assertEqual(main(['--config', str(Path(__file__).with_name('config.json')),
                                   '--cycles', '2', '--replan-steps', '3', '--dry-run']), 0)
        args = run_services.call_args.args
        self.assertEqual(args[1:], (2, 3, True))

    def test_manager_requires_sdk_stop_only_when_manual_mode_is_disabled(self):
        from unittest.mock import patch
        from .manager import run as run_services
        from .settings import load_config
        config = load_config(Path(__file__).with_name('config.json'))
        config["robot"]["manual_estop"] = False
        config["robot"]["ignore_chassis_pedal_fault"] = False
        with patch('sh_infer.manager.subprocess.Popen') as launch:
            with self.assertRaisesRegex(RuntimeError, 'Live execution blocked'):
                run_services(config)
        launch.assert_not_called()

    def test_manual_mode_defaults_from_config(self):
        from .settings import load_config, stop_options
        c = load_config(Path(__file__).with_name('config.json'))
        self.assertEqual(stop_options(c["robot"]), (True, True))
        self.assertEqual(stop_options({}), (True, True))

    def test_main_lifecycle_and_evidence(self):
        import tempfile
        from unittest.mock import patch
        from .run_g2_infer import load_config, run
        class Robot(FakeRobot):
            closed=False
            def validate_stop_capability(self):pass
            def prepare_control(self):pass
            def observe(self,instruction):return {},np.zeros(16),time.monotonic_ns()
            def close(self):self.closed=True
        class Policy:
            def __init__(self,c):pass
            def predict(self,images,state):time.sleep(.06);return block(),.06
        with tempfile.TemporaryDirectory() as tmp:
            c=load_config(Path(__file__).with_name('config.json'))
            c['execution']['log_dir']=tmp
            c['robot']['emergency_stop'].update(status='verified',verified=True,verification_reference='fake SDK test only',sdk_method='verified_stop')
            robot=Robot()
            with patch('sh_infer.run_g2_infer.SHPolicy',Policy),patch('sh_infer.run_g2_infer.G2Robot',return_value=robot):
                run(c,2,1,False)
            self.assertTrue(robot.closed);self.assertEqual(robot.stop_calls,1)
            folder=next(Path(tmp).iterdir())
            summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['status'],'completed')
            self.assertEqual(summary['completed_cycles'],2)
            self.assertEqual(summary['accepted_stop_commands'],1)
            self.assertIsNone(summary['logging_error'])
            self.assertTrue((folder/'cycle_000001_rtc.npz').is_file())
            telemetry=[json.loads(line) for line in (folder/'telemetry.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertTrue(any(row['kind']=='feedback' for row in telemetry))
            self.assertTrue(any(row['kind']=='command' for row in telemetry))

    def test_stop_failure_is_not_successful_completion(self):
        robot=FakeRobot()
        robot.emergency_stop=lambda *args,**kwargs:{'physical_estop_required':True,'command_accepted':False}
        servo=ServoLoop(robot,config())
        with self.assertRaisesRegex(SafetyTrip,'could not be confirmed'):servo.stop()

    def test_nonfinite_proposal_stops_existing_queue(self):
        robot=FakeRobot();servo=ServoLoop(robot,config())
        a=block();a[0,0]=float('inf')
        with self.assertRaises(SafetyTrip):servo.submit(a,0,0)
        self.assertEqual(robot.stop_calls,1);self.assertTrue(servo.stop_event.is_set())

    def test_inflight_send_timeout_does_not_race_stop(self):
        r=StopAdapterTests().adapter()
        r.config['emergency_stop']['send_drain_timeout_s']=.01
        r.command_lock.acquire()
        try:
            result=r.emergency_stop('test')
        finally:r.command_lock.release()
        self.assertTrue(result['physical_estop_required'])
        self.assertTrue(r.halted.is_set())
        self.assertEqual(r.robot.calls,[])

    def test_estop_signals_are_never_read_when_manual_mode_is_disabled(self):
        r=StopAdapterTests().adapter()
        r.robot.get_whole_body_status=lambda:{f'{side}_{key}':value for side in ('left','right') for key,value in [('arm_estop',0),('arm_error',0),('end_error',0),('end_model','omnipicker')]}
        r.config["ignore_chassis_pedal_fault"] = False
        def unexpected_read():
            raise AssertionError("E-stop status must not be read")
        for name in ("get_chassis_power_state", "get_chest_power_state", "get_motion_control_status"):
            setattr(r.robot, name, unexpected_read)
        r.check_status()


if __name__=='__main__':unittest.main()
