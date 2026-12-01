"""Independent servo, asynchronous RTC queue, and latched fault shutdown."""
from __future__ import annotations
import threading
import time
import numpy as np
from .g2_adapter import HIGH as NATIVE_HIGH, LOW as NATIVE_LOW
from .g2_adapter import JOINT_REQUEST_LIFETIME_S
from .g2_adapter import model_to_native_action, sdk_to_model_state, wait_for_initial_state
from .rtc import ActionTimeline
from .safety import JumpDetector, FeedbackGuard, SafetyTrip, raise_on_trip, validate_actions

MODEL_LOW = np.r_[NATIVE_LOW[:7], 0.0, NATIVE_LOW[7:14], 0.0]
MODEL_HIGH = np.r_[NATIVE_HIGH[:7], 1.0, NATIVE_HIGH[7:14], 1.0]


def clip_actions(actions):
    values = validate_actions(actions)
    clipped = np.clip(values, MODEL_LOW, MODEL_HIGH)
    return clipped, int(np.count_nonzero(clipped != values))


def select_and_clip_actions(actions, config):
    values = validate_actions(actions)
    if values.shape != (48, 16):
        raise ValueError("Policy must return [48,16]")
    k = int(config["replan_steps"])
    if not 1 <= k <= 48:
        raise ValueError("replan_steps must be in [1,48]")
    return clip_actions(values[:k])


class ServoLoop:
    def __init__(self, robot, config, emit=None, *, single_step=False):
        self.robot, self.config = robot, config
        self.single_step = single_step
        self.send_deadline = None
        self.acknowledged_at = None
        self.clock_origin = None
        self.skipped_servo_ticks = 0
        self.plan_expires_at = float("inf")
        self.final_frame = None
        self.emit = emit or (lambda *args, **kwargs: None)
        current = wait_for_initial_state(robot, config.get("initial_status_timeout_s", 5.0))
        if np.any(current.position < NATIVE_LOW - 1e-4) or np.any(current.position > NATIVE_HIGH + 1e-4):
            raise SafetyTrip("Initial feedback is outside physical joint limits")
        initial = sdk_to_model_state(current.position, config["gripper_open_rad"], config["gripper_closed_rad"])
        rtc = config["rtc"]
        self.timeline = ActionTimeline(initial, config["action_hz"], config["servo_hz"], rtc["blend_steps"] if rtc["enabled"] else 0)
        self.detector = JumpDetector(config, initial)
        self.feedback_guard = FeedbackGuard(config)
        self.feedback_guard.check(current, time.monotonic())
        self.lock = threading.RLock()
        self.condition = threading.Condition(self.lock)
        self.trip_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.tripped = threading.Event()
        self.fault = None
        self.stop_report = None
        self.sent = 0
        self.accepted_chunks = 0
        self.completed_sent_steps = 0
        self.last_target = current.position.copy()
        self.tracking_since = None
        self.tracking_samples = 0
        self.last_tracking_stamp = None
        self.thread = threading.Thread(target=self._run, name="sh-g2-servo", daemon=True)
        self.sender = threading.Thread(target=self._send_loop, name="sh-g2-output", daemon=True)

    def threads_alive(self):
        return self.thread.is_alive() or self.sender.is_alive()

    def start(self):
        self.robot.check_status()
        if not self.single_step:
            self.sender.start()
        self.thread.start()

    def check(self):
        if self.fault is not None:
            raise SafetyTrip(f"G2 servo stopped: {self.fault}") from self.fault
        if self.stop_event.is_set():
            raise SafetyTrip("G2 servo session is stopped")

    def observation_frame(self):
        with self.lock:
            self.check()
            return self.timeline.first_editable

    def submit(self, actions, source_frame, cycle, *, expires_at=None, final_steps=None):
        """Audit raw proposal, check fused future, and commit atomically."""
        event_rows = []
        info = None
        candidate = None
        try:
            with self.lock:
                self.check()
                raw = validate_actions(actions)
                clipped, clip_count = clip_actions(raw)
                now = time.monotonic()
                if expires_at is None:
                    expires_at = now + self.config["action_horizon"] / self.config["action_hz"]
                if not np.isfinite(expires_at) or now >= expires_at:
                    raise SafetyTrip("Observation expired before submission")
                candidate, info = self.timeline.prepare(clipped, source_frame, cycle)
                first = info["first_editable_frame"]
                discard = info["discarded_prefix_steps"]
                # Detector history includes the current immutable interval's
                # target even when interpolation has not reached it yet.
                raw_events = self.detector.preview(raw[discard:], cycle, first)
                events = self.detector.preview(candidate, cycle, first)
                event_rows = [("raw_candidate", e) for e in raw_events] + [("rtc_candidate", e) for e in events]
                info.update(clipped_values=clip_count, raw_warning_events=len(raw_events),
                            rtc_warning_events=len(events), raw_stop_events=sum(e.triggers_stop for e in raw_events),
                            rtc_stop_events=sum(e.triggers_stop for e in events))
                raise_on_trip(events)
                queued = candidate[:1] if self.single_step else candidate
                info["queued_steps"] = len(queued)
                self.timeline.commit(queued, info)
                self.plan_expires_at = expires_at
                self.final_frame = None if final_steps is None else first + final_steps
                self.accepted_chunks += 1
                self.condition.notify_all()
        except Exception as exc:
            self.trip(str(exc), {"cycle": cycle, "stage": "preflight"})
            if candidate is not None:
                self.emit("rejected_candidate", actions=candidate.tolist(), rtc=info)
            for stream, event in event_rows:
                self.emit("jump_event", stream=stream, **event.as_dict())
            raise
        for stream, event in event_rows:
            self.emit("jump_event", stream=stream, **event.as_dict())
        return candidate, info

    def wait_until_steps(self, target_steps, timeout_s):
        deadline = time.monotonic() + timeout_s
        with self.condition:
            while self.completed_sent_steps < target_steps:
                self.check()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("G2 execution step wait timed out")
                self.condition.wait(min(.05, remaining))
            self.check()
            return self.completed_sent_steps

    def trip(self, reason, details=None, fault=True):
        # Set before acquiring either lock so no new plan/send is admitted.
        self.stop_event.set()
        self.tripped.set()
        with self.trip_lock:
            if self.stop_report is not None:
                return self.stop_report
            if fault and self.fault is None:
                self.fault = SafetyTrip(reason)
            try:
                report = self.robot.emergency_stop(reason, details)
            except Exception as exc:
                report = {"reason": reason, "error": repr(exc), "command_accepted": False, "physical_estop_required": True}
            self.stop_report = report
            manual = report.get("manual_operator_action_required", False)
            if manual and fault:
                print("G2 输出已锁定。需要立即停止机器人时请使用物理急停。", flush=True)
            elif not manual and report.get("physical_estop_required", True):
                print("G2 停止未确认：请立即使用物理急停。 " + str(report), flush=True)
            with self.condition:
                self.timeline.plan.clear()
                self.condition.notify_all()
            # Safety action must precede logging (which could fail or block).
            self.emit("stop", fault=fault, **report)
            return report

    def _tracking_check(self, state, now):
        if not self.config.get("tracking_error_check", False) or state.timestamp_ns == self.last_tracking_stamp:
            return
        self.last_tracking_stamp = state.timestamp_ns
        if np.max(abs(state.position[:14] - self.last_target[:14])) > self.config["max_tracking_error_rad"]:
            self.tracking_since = now if self.tracking_since is None else self.tracking_since
            self.tracking_samples += 1
            if now - self.tracking_since >= self.config["tracking_error_duration_s"] and self.tracking_samples >= self.config["tracking_error_min_samples"]:
                raise SafetyTrip("Sustained arm tracking error")
        else:
            self.tracking_since, self.tracking_samples = None, 0

    def _next_command(self, events):
        """Advance one interpolation tick; audit each new 20 Hz waypoint once."""
        admission = self.timeline.admission()
        if admission is not None:
            target, frame, owner, boundary = admission
            events.extend(self.detector.step(target, owner, frame, boundary))
            raise_on_trip(events)
        model_target = self.timeline.advance()
        native = model_to_native_action(model_target[None], self.config["gripper_open_rad"],
                                        self.config["gripper_closed_rad"])[0]
        return native, self.timeline.tick, self.timeline.last_owner

    def _send_command(self, command):
        native, tick, owner = command
        with self.lock:
            self.check()
            started = time.monotonic()
            if started >= self.send_deadline:
                raise SafetyTrip("SDK request exceeded deadline before dispatch")
        if self.single_step:
            self.robot.send_action(native)
        else:
            self.robot.send_servo_positions(native, control_period=self.config["control_period_s"])
        acknowledged = time.monotonic()
        with self.condition:
            self.last_target = native
            self.sent += 1
            on_time = acknowledged < self.send_deadline
            if on_time and not self.stop_event.is_set():
                self.acknowledged_at = acknowledged
                if not self.single_step:
                    # Count only intervals whose targets have actually reached
                    # the SDK. An acknowledgement is not a physical-arrival check.
                    self.completed_sent_steps = tick // self.timeline.ratio
            self.send_deadline = None
            self.condition.notify_all()
        if not on_time:
            self.trip("SDK request exceeded deadline", {"stage": "sdk_send", "tick": tick})
        self.emit("command", tick=tick, positions=native.tolist(), owner=owner,
                  sdk_elapsed_s=acknowledged - started,
                  transport="joint_control_request" if self.single_step else "joint_servo_control",
                  skipped_servo_ticks=self.skipped_servo_ticks)
        self.check()

    def _send_loop(self):
        events = []
        period = 1 / self.config["servo_hz"]
        try:
            while True:
                with self.condition:
                    while True:
                        if self.stop_event.is_set():
                            return
                        finished = self.final_frame is not None and self.timeline.completed_steps >= self.final_frame
                        if not self.timeline.started or finished:
                            self.condition.wait()
                            continue
                        now = time.monotonic()
                        due = now if self.clock_origin is None else self.clock_origin + self.timeline.tick * period
                        if now < due:
                            self.condition.wait(due - now)
                            continue
                        events = []
                        command = self._continuous_tick(events, now)
                        self.send_deadline = min(self.plan_expires_at, now + self.config["max_servo_gap_s"])
                        break
                try:
                    self._send_command(command)
                finally:
                    for event in events:
                        self.emit("jump_event", stream="admitted_target", **event.as_dict())
                    events = []
        except Exception as exc:
            if not self.stop_event.is_set():
                self.trip(str(exc), {"stage": "sdk_send", "sent": self.sent})
                for event in events:
                    self.emit("jump_event", stream="admitted_target", **event.as_dict())

    def _continuous_tick(self, events, now):
        # This clock belongs to the sender, independently of inference and
        # feedback. After a delayed call, select the current target instead of
        # replaying a backlog of stale ticks or stretching the trajectory.
        if now >= self.plan_expires_at:
            raise SafetyTrip("Observation expired before dispatch")
        period = 1 / self.config["servo_hz"]
        if self.clock_origin is None:
            self.clock_origin = now
        due_tick = max(self.timeline.tick + 1, int((now - self.clock_origin) / period) + 1)
        if self.final_frame is not None:
            due_tick = min(due_tick, self.final_frame * self.timeline.ratio)
        self.skipped_servo_ticks += due_tick - self.timeline.tick - 1
        while self.timeline.tick < due_tick:
            command = self._next_command(events)
        return command

    def send_single_step(self, expires_at):
        """The HTTP execution thread owns one blocking GDK planning request."""
        with self.lock:
            self.check()
            if not self.single_step or self.timeline.tick or not self.timeline.started or self.send_deadline is not None:
                raise RuntimeError("Single-step command unavailable or already dispatched")
            now = time.monotonic()
            if now >= expires_at:
                raise SafetyTrip("Single-step observation expired before dispatch")
            # One command may occupy up to its one-second GDK request lifetime.
            self.send_deadline = min(expires_at, now + JOINT_REQUEST_LIFETIME_S)
        events = []
        try:
            with self.lock:
                # This diagnostic mode sends one full model waypoint via the
                # planning API, rather than only its first interpolation fifth.
                for _ in range(self.timeline.ratio):
                    command = self._next_command(events)
            self._send_command(command)
        except Exception as exc:
            self.trip(str(exc), {"stage": "single_step", "sent": self.sent})
            raise
        finally:
            for event in events:
                self.emit("jump_event", stream="admitted_target", **event.as_dict())

    def _run(self):
        period = 1 / self.config["servo_hz"]
        next_tick = last_tick = time.monotonic()
        status_due = feedback_due = next_tick
        try:
            while not self.stop_event.is_set():
                now = time.monotonic()
                if now - last_tick > self.config["max_servo_gap_s"]:
                    raise SafetyTrip("Servo scheduling/SDK gap exceeded maximum")
                last_tick = now
                if now >= status_due:
                    self.robot.check_status()
                    status_due = now + .1
                if now >= feedback_due:
                    state = self.robot.read_state()
                    try:
                        self.feedback_guard.check(state, now)
                    except Exception:
                        # Preserve the sample only after the safety trip below.
                        self.failed_feedback = {"timestamp_ns": state.timestamp_ns, "position": state.position.tolist()}
                        raise
                    self.emit("feedback", timestamp_ns=state.timestamp_ns, position=state.position.tolist(), velocity=state.velocity.tolist())
                    self._tracking_check(state, now)
                    feedback_due = now + 1 / self.config["action_hz"]
                with self.condition:
                    now = time.monotonic()
                    if now - last_tick > self.config["max_servo_gap_s"]:
                        raise SafetyTrip("Servo scheduling/SDK gap exceeded maximum")
                    if self.stop_event.is_set():
                        return
                    if self.send_deadline is not None and now >= self.send_deadline:
                        raise SafetyTrip("SDK request exceeded deadline")
                    if self.single_step:
                        if self.acknowledged_at is not None and self.feedback_guard.last_fresh >= self.acknowledged_at:
                            self.completed_sent_steps = 1
                    self.condition.notify_all()
                next_tick += period
                finished = time.monotonic()
                if finished > next_tick:
                    next_tick = finished + period
                self.stop_event.wait(max(0., next_tick - finished))
        except Exception as exc:
            try:
                self.trip(str(exc), {"stage": "servo", "sent": self.sent, "failed_feedback": getattr(self, "failed_feedback", None)})
            except Exception:
                # Output is already latched; retain original fault if logging fails.
                pass

    def stop(self, reason="session_end", fault=False):
        try:
            self.trip(reason, fault=fault)
        finally:
            for thread in (self.thread, self.sender):
                if thread.ident is not None and thread is not threading.current_thread():
                    thread.join(timeout=3)
            if self.threads_alive():
                raise RuntimeError("GDK servo call has not returned; use physical E-stop, do not release SDK")
        if self.stop_report is None or (self.stop_report.get("physical_estop_required", True)
                                       and not self.stop_report.get("manual_operator_action_required", False)):
            raise SafetyTrip("Software stop could not be confirmed; physical E-stop required")
