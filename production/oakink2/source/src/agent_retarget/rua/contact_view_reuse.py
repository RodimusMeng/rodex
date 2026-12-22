"""Identify identical local FK and camera inputs across reference versions."""
import hashlib
import json

import numpy as np


def render_identity(model_sha, binding_sha, qpos, event, phase_interval,
                    objective, group, time_s, geoms, camera_spec, renderer):
    state = np.ascontiguousarray(qpos, dtype='<f8')
    state_sha = hashlib.sha256(state.tobytes()).hexdigest()
    key = [model_sha, binding_sha, state_sha, event, phase_interval, objective,
           group, time_s, geoms, camera_spec, renderer]
    return hashlib.sha256(json.dumps(key, sort_keys=True, allow_nan=False).encode()).hexdigest()


def reuse_assessments(prior, digest, *, version, signatures, request_sha):
    from pathlib import Path

    if not prior or not all(
            row.get('assessment') == 'effective'
            and row.get('received_sha256') == row['image_sha256']
            and Path(row['path']).is_file() and digest(row['path']) == row['image_sha256']
            for row in prior.values()):
        return None
    return [
        dict(row, reference_version=version, input_sha256=signatures,
             camera_request_sha256=request_sha,
             retained_contact_handle=row.get('retained_contact_handle', old_handle))
        for old_handle, row in prior.items()
    ]
