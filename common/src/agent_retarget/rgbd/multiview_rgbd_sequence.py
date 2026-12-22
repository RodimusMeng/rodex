"""Full RGB-D sequence with explicit measured camera pose at EVERY instant.

Moving-camera output has a distinct schema: legacy static-camera consumers
cannot silently read the first pose as the pose for the entire video.
"""
from pathlib import Path
import json
import numpy as np
from .rgbd_contract import rigid_transform,relative_file

SCHEMA='dex-calibrated-rgbd-sequence-v1'


def load(path, *, visual_review=False):
    path=Path(path);record=json.loads(path.read_text())
    depths={'estimated','measured'} if visual_review else {'estimated'}
    calibration={'estimated','measured'} if visual_review else {'measured'}
    if record.get('schema')!=SCHEMA or record.get('depth_source') not in depths or record.get('calibration_source') not in calibration:
        raise ValueError('Explicit estimated depth and measured per-frame camera poses required')
    clock=[]
    for frame in record['frames']:
        rigid_transform(frame['T_calibration_source_camera'])
        K=np.asarray(frame['intrinsics'],float)
        if K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:raise ValueError('Invalid per-frame intrinsics')
        relative_file(path.parent,frame['rgb']);relative_file(path.parent,frame['depth'])
        clock.append(frame['source_time_s'])
    if len(clock)<2 or not np.isfinite(clock).all() or np.any(np.diff(clock)<=0):raise ValueError('Complete increasing observed clock required')
    return record
