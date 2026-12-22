"""Read installed support faces, their orientation and their actual initialized contacts."""
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from agent_retarget.common import verified_digest
from agent_retarget.retarget.execution import restore_integration_state


def installed_support_faces(prepared,body_names):
    root = Path(prepared).resolve()
    model = root/'model.mjb'
    initialization = root/'INITIALIZATION.npz'
    return _measure(model,verified_digest(model),initialization,verified_digest(initialization),tuple(sorted(body_names)))


@lru_cache(maxsize=64)
def _measure(path,model_sha,reset,initialization_sha,names):
    model = mujoco.MjModel.from_binary_path(str(path))
    with np.load(reset,allow_pickle=False) as archive:
        state = restore_integration_state(model,archive['episode_initial_state'])
    gravity = np.asarray(model.opt.gravity)
    if np.linalg.norm(gravity) == 0:
        return dict(model_sha256=model_sha,unknown='Model gravity does not define up')
    up = -gravity/np.linalg.norm(gravity)
    faces = []
    for name in names:
        body = model.body(name).id
        for g in np.flatnonzero(model.geom_bodyid==body):
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            kind = model.geom_type[g]
            if kind not in (mujoco.mjtGeom.mjGEOM_PLANE,mujoco.mjtGeom.mjGEOM_BOX,mujoco.mjtGeom.mjGEOM_CYLINDER):
                continue
            rot = state.geom_xmat[g].reshape(3,3)
            plane = kind == mujoco.mjtGeom.mjGEOM_PLANE
            disk = kind == mujoco.mjtGeom.mjGEOM_CYLINDER
            axis = 2 if plane or disk else int(np.argmax(abs(rot.T@up)))
            normal = rot[:,axis].copy()
            if not plane and normal@up < 0:
                normal *= -1
            point = state.geom_xpos[g].copy()
            if not plane:
                point += normal*model.geom_size[g,1 if disk else axis]
            contacts = []
            for c in state.contact:
                if g in c.geom:
                    other = int(c.geom[1]) if c.geom[0]==g else int(c.geom[0])
                    contacts.append(dict(other_body=model.body(int(model.geom_bodyid[other])).name,
                                         point_world_m=c.pos.tolist(),gap_m=float(c.dist)))
            faces.append(dict(body=name,geom=model.geom(g).name,world_welded=bool(model.body_weldid[body]==0),
                              kind='plane' if plane else 'disk_end' if disk else 'box_face',radius_m=float(model.geom_size[g,0]) if disk else None,point_world_m=point.tolist(),normal_world=normal.tolist(),
                              angle_to_up_rad=float(np.arccos(np.clip(normal@up,-1,1))),height_along_up_m=float(point@up),
                              initial_contact_count=len(contacts),contact_examples=contacts[:8]))
    return dict(model_sha256=model_sha,initialization_sha256=initialization_sha,faces=faces,
                scope='Installed faces at episode initialization. Use registered original views to judge placement and whether edges affect the operation.')
