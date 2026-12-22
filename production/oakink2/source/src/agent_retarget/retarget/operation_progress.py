"""Low-frequency timing for executed and measured operation stages."""
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from ..common import dump


class OperationProgress:
    """Live evidence only. Physics and signed receipts remain authoritative."""

    def __init__(self, path, scope, heartbeat_s=15.0):
        self.path = Path(path)
        self.scope = scope
        self.interval = heartbeat_s
        self.started = monotonic()
        self.last_write = -float("inf")
        self.stages = []
        self.counts = {}
        self.status = "running"

    def transition(self, stage, **counts):
        now = monotonic()
        self._close_stage(now)
        self.stages.append(dict(name=stage, start_utc=self._utc_now(),
                                start_wall_s=now-self.started))
        self.heartbeat(force=True, **counts)

    def heartbeat(self, *, force=False, **counts):
        self.counts.update(counts)
        now = monotonic()
        if force or now-self.last_write >= self.interval:
            dump(self.path, dict(schema="operation_stage_timing_v1", scope=self.scope,
                status=self.status, stage=self.stages[-1]["name"],
                updated_utc=self._utc_now(), elapsed_wall_s=now-self.started,
                stages=self.stages, **self.counts))
            self.last_write = now

    def finish(self, status, **counts):
        self._close_stage(monotonic())
        self.status = status
        self.heartbeat(force=True, **counts)

    def _close_stage(self, now):
        if self.stages:
            stage = self.stages[-1]
            elapsed = now-self.started
            stage.update(end_utc=self._utc_now(), end_wall_s=elapsed,
                         wall_s=elapsed-stage["start_wall_s"])

    @staticmethod
    def _utc_now():
        return datetime.now(timezone.utc).isoformat()
