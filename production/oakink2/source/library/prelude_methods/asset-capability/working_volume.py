"""Measure a source-registered object trajectory through an installed cavity.

Use MuJoCo contacts on the actual model, adaptive intermediate poses, and the
working end expressed in receiver coordinates. Pose-only evidence is scoped to
collision capability. Drive forces, release and manipulation remain separate.
"""
import json

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from agent_retarget.scene_init.dexagent.scene import collidable_geoms, subtree
from agent_retarget.rua.native_initial_boundary import load_compiled_state
from agent_retarget.rua.prelude_delivery import bind


class InstalledPair:
    def __init__(self, folder, receiver, tool):
        self.model = mj.MjModel.from_binary_path(str(folder/'model.mjb'))
        self.data = load_compiled_state(self.model, folder/'INITIALIZATION.npz', 'episode_initial_state')
        bindings = {r['object_id']:r for r in json.loads((folder/'BINDINGS.json').read_bytes())}
        self.groups = []
        self.coordinates = []
        self.source_from_body = []
        for obj in (receiver,tool):
            binding = bindings[obj]
            body = int(self.model.body(binding['body_name']).id)
            self.source_from_body.append(np.linalg.inv(np.asarray(binding.get('body_from_source_m',np.eye(4)),dtype=float)))
            joint = int(self.model.body_jntadr[body])
            if joint<0 or self.model.jnt_type[joint]!=mj.mjtJoint.mjJNT_FREE:
                raise ValueError('Use a tracked free root for each member of this cavity check.')
            group=set(collidable_geoms(self.model,subtree(self.model,body)))
            if not group:
                raise ValueError('Member has no enabled colliders: '+obj)
            self.groups.append(group)
            self.coordinates.append(int(self.model.jnt_qposadr[joint]))
        if self.groups[0]&self.groups[1]:
            raise ValueError('The two collision groups must be disjoint.')
        self.identity = {name:bind(folder/name) for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json')}

    def pose(self, receiver, tool):
        for addr, source_pose, map_body in zip(self.coordinates,(receiver,tool),self.source_from_body,strict=True):
            matrix = source_pose @ map_body
            self.data.qpos[addr:addr+3] = matrix[:3,3]
            self.data.qpos[addr+3:addr+7] = Rotation.from_matrix(matrix[:3,:3]).as_quat(scalar_first=True)
        mj.mj_kinematics(self.model,self.data)
        mj.mj_comPos(self.model,self.data)
        mj.mj_collision(self.model,self.data)
        g1,g2=self.groups
        contacts=[]
        for contact in self.data.contact:
            i,j=int(contact.geom1),int(contact.geom2)
            if (i in g1 and j in g2) or (j in g1 and i in g2):
                if j in g1:
                    i,j=j,i
                contacts.append(dict(geoms=[self.model.geom(i).name,self.model.geom(j).name],
                    distance_mm=float(contact.dist*1000), world_xyz_m=contact.pos.tolist()))
        return contacts


def sample_poses(receiver, relative, frames, tip_local, sweep_step_m):
    """Subdivide based on rod travel plus rotating tip lever arm in the vessel."""
    tool_radius = float(np.linalg.norm(tip_local,axis=1).max())
    previous=None
    for i,f in enumerate(frames):
        if previous is not None:
            old_r,old_tool=receiver[i-1],relative[i-1]
            new_r,new_tool=receiver[i],relative[i]
            rr=Rotation.from_matrix([old_r[:3,:3],new_r[:3,:3]])
            rt=Rotation.from_matrix([old_tool[:3,:3],new_tool[:3,:3]])
            move=np.linalg.norm(new_tool[:3,3]-old_tool[:3,3]) + tool_radius*(rt[0].inv()*rt[1]).magnitude()
            splits=max(1,int(np.ceil(move/sweep_step_m)))
            if splits>1:
                u=np.arange(1,splits)/splits
                rotations=[Slerp([0.,1.],r)(u).as_matrix() for r in (rr,rt)]
                for j,a in enumerate(u):
                    bodies=[]
                    for before,after,rots in ((old_r,new_r,rotations[0]),(old_tool,new_tool,rotations[1])):
                        matrix=np.eye(4)
                        matrix[:3,:3]=rots[j]
                        matrix[:3,3]=(1-a)*before[:3,3]+a*after[:3,3]
                        bodies.append(matrix)
                    yield float(previous+(f-previous)*a),*bodies
        yield float(f),receiver[i],relative[i]
        previous=f


def sweep(pair, receiver, relative, frames, tip_local, rim_z, opening_xy, working_frames, sweep_step_m):
    rows=[]
    for frame, body, local in sample_poses(receiver,relative,frames,tip_local,sweep_step_m):
        tips=tip_local@local[:3,:3].T+local[:3,3]
        tip=tips[tips[:,2].argmin()]
        contacts=pair.pose(body,body@local)
        actual=[c for c in contacts if c['distance_mm'] < -0.0001]
        rows.append(dict(frame=frame,tip_local_m=tip.tolist(),
            tip_r_from_opening_m=float(np.linalg.norm(tip[:2]-opening_xy)),
            below_rim_m=float(rim_z-tip[2]),
            pair_contact_count=len(contacts),penetrating_contacts=len(actual),
            deepest_contact=min(actual,key=lambda row:row['distance_mm']) if actual else None))
    working=[r for r in rows if working_frames[0]<=r['frame']<=working_frames[1]]
    tips=np.asarray([r['tip_local_m'] for r in working])
    if len(tips)==0:
        raise ValueError('A working window must contain source poses.')
    blocked=[r for r in rows if r['deepest_contact'] is not None]
    return dict(samples=len(rows),working_samples=len(working),
        contact_samples=sum(r['pair_contact_count']>0 for r in rows), penetrating_samples=len(blocked),
        worst_contact=min(blocked,key=lambda r:r['deepest_contact']['distance_mm']) if blocked else None,
        start=rows[0],finish=rows[-1],working_span_xy_m=np.ptp(tips[:,:2],axis=0).tolist(),
        min_working_depth_m=min(r['below_rim_m'] for r in working),
        max_working_depth_m=max(r['below_rim_m'] for r in working),
        max_working_radius_m=max(r['tip_r_from_opening_m'] for r in working), rows=rows)


def contact_controls(pair, receiver, relative, directions, distances):
    """Confirm the same installed collider resists a deliberate change in the working pose."""
    results = {}
    for label,direction in directions.items():
        vector=np.asarray(direction,dtype=float)
        for distance in distances:
            pose=relative.copy()
            pose[:3,3]+=vector*distance
            contacts=[c for c in pair.pose(receiver,receiver@pose) if c['distance_mm']<0]
            if contacts:
                first=min(contacts,key=lambda c:c['distance_mm'])
                p=np.linalg.solve(receiver,np.r_[first['world_xyz_m'],1.])
                results[label]=dict(shift_m=distance,contact=first,receiver_xyz_m=p[:3].tolist())
                break
        else:
            results[label]=None
    return results
