"""Keep approved rigid-body inertia when a scoped work order changes colliders."""
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from agent_retarget.common import verified_digest


def retain(spec, mapping, frames, previous):
    """Bind each requested source member in the parent MJB and the new native scene."""
    model_path, bindings_path = (Path(previous[key]['path']) for key in ('model', 'bindings'))
    for key, path in [('model', model_path), ('bindings', bindings_path)]:
        if verified_digest(path) != previous[key]['sha256']:
            raise ValueError('The installed inertial baseline changed: ' + str(path))
    ids = tuple(previous['source_members'])
    if len(ids) != len(set(ids)) or not ids or not set(ids) <= mapping.keys():
        raise ValueError('Collision repair must bind each retained inertial to its source member')
    baseline = mujoco.MjModel.from_binary_path(str(model_path))
    bindings = json.loads(bindings_path.read_bytes())
    expected = {}
    for uid in ids:
        binding, = (item for item in bindings if item['object_id'] == uid)
        old = baseline.body(binding['body_name'])
        if int(old.id) != binding['body_id'] or not np.isfinite(old.mass[0]) or old.mass[0] <= 0:
            raise ValueError('Expected the installed movable source body for ' + uid)
        new_body = spec.body(mapping[uid])
        old_frame = np.asarray(binding.get('body_from_source_m', np.eye(4)))
        new_from_old = frames.get(uid, np.eye(4)) @ np.linalg.inv(old_frame)
        centre = new_from_old[:3,:3] @ old.ipos + new_from_old[:3,3]
        axes = new_from_old[:3,:3] @ Rotation.from_quat(old.iquat, scalar_first=True).as_matrix()
        new_body.explicitinertial = True
        new_body.mass = float(old.mass[0])
        new_body.ipos = centre
        new_body.iquat = Rotation.from_matrix(axes).as_quat(scalar_first=True)
        new_body.inertia = old.inertia
        expected[new_body.name] = (float(old.mass[0]), centre, axes, old.inertia.copy())
    return expected


def verify_retained(model, expected):
    for name, (mass, centre, axes, inertia) in expected.items():
        body = model.body(name)
        if not (np.isclose(body.mass[0], mass, rtol=0, atol=1e-12)
                and np.allclose(body.ipos, centre, rtol=0, atol=1e-12)
                and np.allclose(body.inertia, inertia, rtol=0, atol=1e-12)
                and np.allclose(Rotation.from_quat(body.iquat,scalar_first=True).as_matrix(),
                                axes, rtol=0, atol=1e-12)):
            raise ValueError('Compiled collision repair did not retain mass, COM, and inertia for ' + name)
