"""Shared control-clock operations; this class makes no feasibility claim."""
import numpy as np


class ControlSchedule:
    @property
    def duration_s(self):
        return float(self.execution_knots[-1] - self.execution_knots[0])

    def source_at(self, time_s):
        return np.interp(time_s, self.execution_knots, self.source_knots)

    def window(self, start, count):
        if type(start) is not int or type(count) is not int or start < 0 or count < 1:
            raise ValueError('Expected nonnegative start and positive horizon')
        indices = np.minimum(np.arange(start, start + count), len(self.controls) - 1)
        return self.controls[indices].copy()

    def bind(self, model_path, initial_state, integration_dt_s, control_hold_s):
        from agent_retarget.common import digest
        if digest(model_path) != self.model_sha256:
            raise ValueError('Solver model differs from the control schedule model')
        if not np.array_equal(initial_state, self.initial_state):
            raise ValueError('Solver initialization differs from the control schedule')
        if integration_dt_s != self.integration_dt_s or control_hold_s != self.control_hold_s:
            raise ValueError('Solver physics/control clock differs from the schedule')
