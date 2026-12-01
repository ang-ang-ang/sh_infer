"""Loopback-only robot for exercising the full HTTP path without GDK."""
import threading
import time
import numpy as np
from .g2_adapter import State, sdk_to_model_state
from .observation import CAMERAS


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

    def observe(self, instruction):
        sample = self.read_state()
        images = {name: np.zeros((32, 48, 3), np.uint8) for name in CAMERAS}
        return images, sdk_to_model_state(sample.position, -0.785, 0.0), sample.timestamp_ns

    def prepare_control(self):
        self.check_status()

    def close(self):
        pass
