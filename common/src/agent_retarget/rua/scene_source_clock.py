"""Source RGB, motion rows and execution time are different clock domains."""
import json
from pathlib import Path

import numpy as np


def rgb_times(clock, frames):
    clock = np.asarray(clock, dtype=float)
    if clock.ndim != 1 or clock.size == 0 or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
        raise ValueError('Use the finite increasing RGB clock in seconds.')
    frames = list(frames)
    if any(type(frame) not in (int, np.int32, np.int64) or frame < 0 or frame >= len(clock) for frame in frames):
        raise ValueError('Use original zero-based RGB frame IDs.')
    return clock[np.asarray(frames, dtype=np.intp)]


def clock_rows(clock, seconds):
    clock, seconds = np.asarray(clock, dtype=float), np.asarray(seconds, dtype=float)
    if (clock.ndim != 1 or clock.size == 0 or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0)
            or seconds.ndim != 1 or not np.isfinite(seconds).all()):
        raise ValueError('Use finite increasing motion timestamps and a list of source seconds.')
    if np.any(seconds < clock[0] - 1.e-8) or np.any(seconds > clock[-1] + 1.e-8):
        raise ValueError('The source time lies outside the sampled motion interval.')
    right = np.searchsorted(clock, seconds, side='left').clip(0, len(clock)-1)
    left = np.maximum(0, right-1)
    return np.where(seconds-clock[left] <= clock[right]-seconds, left, right)


def rgb_frame_to_motion(task_card, rgb_frames, motion_times_s):
    source = json.loads(Path(task_card).read_bytes())['source']['times_s']
    seconds = rgb_times(source, rgb_frames)
    return seconds, clock_rows(motion_times_s, seconds)
