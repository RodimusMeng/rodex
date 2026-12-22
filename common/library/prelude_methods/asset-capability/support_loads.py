"""Measure actual passive support on the signed object-only scene."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from agent_retarget.retarget.execution import restore_integration_state


def passive_support(model, initial, grouped_bodies, seconds):
    gravity = np.asarray(model.opt.gravity)
    norm = np.linalg.norm(gravity)
    if model.nu or not norm or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError('Supply an object-only scene, nonzero gravity and a positive test interval')
    owners = {}
    for entity, names in grouped_bodies.items():
        if not names:
            raise ValueError(f'No installed body was supplied for {entity}')
        for name in names:
            body = model.body(name).id
            if not body or body in owners:
                raise ValueError(f'Invalid or duplicate support body {name}')
            owners[body] = entity
    start = restore_integration_state(model, initial)
    end = restore_integration_state(model, initial)
    steps = round(seconds / model.opt.timestep)
    if steps < 1:
        raise ValueError('The test interval is shorter than one simulation step')
    mujoco.mj_step(model, end, nstep=steps)
    if int(end.warning[mujoco.mjtWarning.mjWARN_BADQACC].number) or end.time <= start.time:
        raise ValueError('The passive simulation did not integrate through the requested test')
    mujoco.mj_forward(model, end)
    up = -gravity / norm
    entities = {name: dict(weight_n=0., body_motion_m={}, contacts={}) for name in grouped_bodies}
    for body, name in owners.items():
        result = entities[name]
        result['weight_n'] += float(model.body_mass[body] * norm)
        result['body_motion_m'][model.body(body).name] = float(np.linalg.norm(end.xpos[body] - start.xpos[body]))
    local_force = np.zeros(6)
    for index, contact in enumerate(end.contact):
        if contact.efc_address < 0:
            continue
        a, b = (int(model.geom_bodyid[g]) for g in contact.geom)
        if owners.get(a) == owners.get(b):
            continue
        mujoco.mj_contactForce(model, end, index, local_force)
        force_on_b = contact.frame.reshape(3, 3).T @ local_force[:3]
        for body, other, sign in ((a, b, -1.), (b, a, 1.)):
            if body not in owners:
                continue
            counterpart = owners.get(other, 'body:'+model.body(other).name)
            row = entities[owners[body]]['contacts'].setdefault(counterpart, dict(upward_force_n=0., points_world_m=[]))
            row['upward_force_n'] += float(sign * (force_on_b @ up))
            row['points_world_m'].append(contact.pos.tolist())
    return dict(actual_steps=steps, actual_seconds=float(end.time - start.time), endpoints=entities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'initialization', 'case_spec', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    spec = json.loads(args.case_spec.read_bytes())
    model = mujoco.MjModel.from_binary_path(str(args.model))
    with np.load(args.initialization, allow_pickle=False) as reset:
        result = passive_support(model, reset['episode_initial_state'], spec['body_groups'], spec['seconds'])
    result['input_sha256'] = {}
    for label, path in (('model', args.model), ('initialization', args.initialization), ('case_spec', args.case_spec)):
        with path.open('rb') as stream:
            result['input_sha256'][label] = hashlib.file_digest(stream, 'sha256').hexdigest()
    args.output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
