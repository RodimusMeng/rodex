"""Optional per-case phase clocks. Measurement may never change a solver outcome."""
import contextlib
import contextvars
import functools
import json
import os
from pathlib import Path
import time
import uuid
import sys

_case = contextvars.ContextVar("accounting_case", default=None)
_phase = contextvars.ContextVar("accounting_phase", default=None)


@contextlib.contextmanager
def case_scope(output):
    parent = Path(output).resolve().parent
    token = _case.set(parent / "phase_timing.jsonl" if (parent / "RAW_INPUTS.json").is_file() else None)
    try:
        yield
    finally:
        _case.reset(token)


def active_phase():
    return _phase.get()


def _event(path, row):
    try:
        data = (json.dumps(row, separators=(",", ":")) + "\n").encode()
        fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
    except OSError as error:
        print(f"Case timing event unavailable: {error}", file=sys.stderr)


def timed(label):
    def decorate(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            path = _case.get()
            if path is None:
                return fn(*args, **kwargs)
            call = uuid.uuid4().hex
            parent = _phase.get()
            identity = dict(span=call, phase=label, parent=parent["span"] if parent else None)
            start = time.monotonic()
            _event(path, dict(identity, event="start", unix_s=time.time()))
            token = _phase.set(identity)
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:
                _event(path, dict(identity, event="end", unix_s=time.time(), seconds=time.monotonic()-start,
                                  status="error", error_type=type(exc).__name__))
                raise
            else:
                _event(path, dict(identity, event="end", unix_s=time.time(), seconds=time.monotonic()-start, status="ok"))
                return result
            finally:
                _phase.reset(token)
        return wrapped
    return decorate
