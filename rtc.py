"""Execution-layer RTC: latency cropping, immutable active interval, overlap.

This is an asynchronous action queue, not diffusion-time gradient guidance.
The clock advances on successful servo ticks; a slow SDK never causes a burst
of catch-up commands. The queue has at most one horizon of future targets.
"""
from __future__ import annotations
import math
import numpy as np
from .safety import JOINTS, SafetyTrip, validate_actions


class ActionTimeline:
    def __init__(self, initial, action_hz=20, servo_hz=100, blend_steps=8):
        ratio = servo_hz / action_hz
        if not math.isfinite(ratio) or ratio < 1 or not float(ratio).is_integer():
            raise ValueError("servo_hz must be an integer multiple of action_hz")
        if type(blend_steps) is not int or not 0 <= blend_steps <= 48:
            raise ValueError("blend_steps must be an integer in [0,48]")
        self.ratio = int(ratio)
        self.blend_steps = blend_steps
        self.tick = 0
        self.started = False
        self.plan = {}
        self.owner = {}
        self.last_source = -1
        self.last = validate_actions(np.asarray(initial)[None])[0].copy()
        self.anchor = self.last.copy()
        self.interval_target = self.last.copy()
        self.last_owner = None

    @property
    def first_editable(self):
        return (self.tick + self.ratio - 1) // self.ratio

    @property
    def completed_steps(self):
        return self.tick // self.ratio

    def prepare(self, actions, source_frame, cycle):
        values = validate_actions(actions)
        if values.shape != (48, 16):
            raise SafetyTrip("Expected a complete [48,16] horizon")
        if type(source_frame) is not int or source_frame < 0 or source_frame <= self.last_source:
            raise SafetyTrip("Stale or out-of-order action chunk")
        first = max(source_frame, self.first_editable)
        discard = first - source_frame
        if discard >= len(values):
            raise SafetyTrip("Inference exceeded action horizon; entire chunk expired")
        result = values[discard:].copy()
        overlap = 0
        while overlap < min(self.blend_steps, len(result)) and first + overlap in self.plan:
            overlap += 1
        if overlap:
            alpha = (1 - np.cos(np.pi * np.arange(1, overlap + 1) / overlap)) / 2
            old = np.stack([self.plan[first + i] for i in range(overlap)])[:, list(JOINTS)]
            result[:overlap, list(JOINTS)] = old * (1 - alpha[:, None]) + result[:overlap, list(JOINTS)] * alpha[:, None]
        return result, {"source_frame": source_frame, "first_editable_frame": first, "cycle": cycle,
                        "discarded_prefix_steps": discard, "blended_steps": overlap, "inserted_steps": len(result)}

    def commit(self, actions, info):
        first = info["first_editable_frame"]
        if first < self.first_editable:
            raise SafetyTrip("Cannot replace an active or completed action interval")
        for i, target in enumerate(actions):
            self.plan[first + i] = target.copy()
            self.owner[first + i] = info["cycle"]
        self.last_source = info["source_frame"]
        self.started = True

    def admission(self):
        if not self.started or self.tick % self.ratio:
            return None
        frame = self.completed_steps
        if frame not in self.plan:
            raise SafetyTrip("RTC queue exhausted before next inference; stopping")
        owner = self.owner[frame]
        return self.plan[frame].copy(), frame, owner, owner != self.last_owner

    def advance(self):
        if not self.started:
            return self.last.copy()
        within = self.tick % self.ratio
        if within == 0:
            item = self.admission()
            self.anchor = self.last.copy()
            self.interval_target, frame, self.last_owner = item[:3]
            # Past intervals must not be used again during overlap fusion.
            for key in list(self.plan):
                if key < frame:
                    del self.plan[key]
                    del self.owner[key]
        alpha = (within + 1) / self.ratio
        self.last = self.anchor + (self.interval_target - self.anchor) * alpha
        self.last[[7, 15]] = self.interval_target[[7, 15]]
        self.tick += 1
        return self.last.copy()
