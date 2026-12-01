"""Joint-target screening; all angles use SH absolute joint radians."""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import asdict, dataclass
import math

import numpy as np

JOINTS = tuple(list(range(7)) + list(range(8, 15)))
NAMES = {index: f"{side}臂 J{j + 1}" for side, indices in (("左", range(7)), ("右", range(8, 15))) for j, index in enumerate(indices)}


class SafetyTrip(RuntimeError):
    pass


def validate_actions(actions):
    values = np.asarray(actions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 16 or not len(values) or not np.isfinite(values).all():
        raise SafetyTrip("Expected nonempty finite [N,16] absolute targets")
    return values


def validate_safety_config(config):
    cfg = config["jump_detection"]
    for key in ("warn_step_deg", "estop_step_deg", "estop_boundary_step_deg", "reversal_step_deg", "feedback_step_deg", "feedback_max_speed_deg_s", "feedback_timeout_s"):
        if not math.isfinite(float(cfg[key])) or float(cfg[key]) <= 0:
            raise ValueError(f"jump_detection.{key} must be finite and positive")
    if cfg["warn_step_deg"] > min(cfg["estop_step_deg"], cfg["estop_boundary_step_deg"]):
        raise ValueError("Warning threshold must not exceed stop thresholds")
    count, window = cfg["reversal_count"], cfg["reversal_window"]
    if type(count) is not int or type(window) is not int or not 2 <= count <= window:
        raise ValueError("Reversal count must be an integer in [2, window]")
    if cfg.get("include_grippers", False):
        raise ValueError("Degree thresholds apply only to 14 arm joints, not gripper closedness")
    if not cfg.get("enabled", True):
        raise ValueError("Live execution requires jump detection enabled")


@dataclass(frozen=True)
class JumpEvent:
    cycle: int
    step: int
    joint_index: int
    joint: str
    previous_rad: float
    new_rad: float
    delta_deg: float
    boundary: bool
    rule: str
    triggers_stop: bool

    def as_dict(self):
        return asdict(self)


class JumpDetector:
    """Stateful screening; preview checks do not consume executed history.

    Reversals span chunk boundaries. The window counts opposite-direction
    pairs whose two magnitudes both exceed reversal_step_deg. One event is
    emitted per joint when the rolling count first crosses its threshold.
    """
    def __init__(self, config, initial):
        self.config = config.get("jump_detection", config)
        self.previous = validate_actions(np.asarray(initial)[None])[0].copy()
        self.previous_delta = np.zeros(14)
        self.window = deque(maxlen=int(self.config["reversal_window"]))
        self.reversal_active = np.zeros(14, dtype=bool)

    def step(self, target, cycle=0, step=0, boundary=False):
        target = validate_actions(np.asarray(target)[None])[0]
        delta = np.rad2deg(target[list(JOINTS)] - self.previous[list(JOINTS)])
        limit = self.config["estop_boundary_step_deg"] if boundary else self.config["estop_step_deg"]
        events = []
        def event(j, rule, stop):
            idx = JOINTS[j]
            return JumpEvent(int(cycle), int(step), idx, NAMES[idx], float(self.previous[idx]), float(target[idx]),
                             float(delta[j]), bool(boundary), rule, bool(stop))
        for j in np.flatnonzero(abs(delta) > self.config["warn_step_deg"]):
            events.append(event(j, "boundary_step" if boundary else "step", abs(delta[j]) >= limit))
        # Include exact stop threshold even if configured equal to warning.
        for j in np.flatnonzero((abs(delta) >= limit) & (abs(delta) <= self.config["warn_step_deg"])):
            events.append(event(j, "boundary_step" if boundary else "step", True))
        threshold = self.config["reversal_step_deg"]
        reverse = (delta * self.previous_delta < 0) & (abs(delta) >= threshold) & (abs(self.previous_delta) >= threshold)
        self.window.append(reverse)
        active = np.sum(list(self.window), axis=0) >= self.config["reversal_count"]
        for j in np.flatnonzero(active & ~self.reversal_active):
            events.append(event(j, "reversal_window", True))
        self.reversal_active = active
        self.previous_delta = delta
        self.previous = target.copy()
        return events

    def preview(self, actions, cycle=0, first_step=0, boundary=True):
        clone = copy.deepcopy(self)
        events = []
        for i, target in enumerate(validate_actions(actions)):
            events.extend(clone.step(target, cycle, first_step + i, boundary and i == 0))
        return events


def raise_on_trip(events):
    trips = [e for e in events if e.triggers_stop]
    if trips:
        event = trips[0]
        raise SafetyTrip(f"{event.rule}: {event.joint} {event.delta_deg:+.2f} deg, cycle={event.cycle}, step={event.step}")


class FeedbackGuard:
    """Monitor fresh native feedback independently of inference progress."""
    def __init__(self, config):
        self.config = config["jump_detection"]
        self.previous = None
        self.last_fresh = None

    def check(self, state, now):
        if self.last_fresh is None:
            self.last_fresh = now
        previous = self.previous
        if previous is not None:
            if state.timestamp_ns < previous.timestamp_ns:
                raise SafetyTrip("G2 feedback clock moved backwards")
            if state.timestamp_ns == previous.timestamp_ns:
                if now - self.last_fresh >= self.config["feedback_timeout_s"]:
                    raise SafetyTrip("G2 feedback timestamp stopped updating")
                return
            elapsed = (state.timestamp_ns - previous.timestamp_ns) / 1e9
            if elapsed > self.config["feedback_timeout_s"]:
                raise SafetyTrip("G2 feedback timestamp gap exceeded timeout")
            delta = np.rad2deg(state.position[:14] - previous.position[:14])
            speed = abs(delta) / elapsed
            bad = (abs(delta) >= self.config["feedback_step_deg"]) | (speed >= self.config["feedback_max_speed_deg_s"])
            if bad.any():
                j = int(np.flatnonzero(bad)[0])
                raise SafetyTrip(f"feedback_jump: native joint {j}, {delta[j]:+.3f} deg in {elapsed:.4f}s")
        self.previous = state
        self.last_fresh = now
