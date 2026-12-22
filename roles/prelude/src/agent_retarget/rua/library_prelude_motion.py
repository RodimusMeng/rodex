"""Surface facts in the installed passive measurement, including sampled pair motion.

This reader gets an already checksum-verified small measurement.json. It does
not run physics, infer an object pair or set an acceptance threshold.
"""
import json
import math

from .library_prelude_parameters import inspect, _FILES


def _sampled_pair(rows,subject,reference):
    # The installed object poses use metres and wxyz. Use the reference frame
    # at each sample, so a common translation or rotation cancels.
    import numpy as np
    from scipy.spatial.transform import Rotation

    pose=np.asarray([[r['objects'][key]['pose_xyz_wxyz'] for key in (subject,reference)]
                    for r in rows],dtype=float)
    if pose.shape!=(len(rows),2,7) or not np.isfinite(pose).all():return
    a,b=pose[:,0],pose[:,1]
    inverse=Rotation.from_quat(b[:,[4,5,6,3]]).inv()
    xyz=inverse.apply(a[:,:3]-b[:,:3])
    orient=inverse*Rotation.from_quat(a[:,[4,5,6,3]])
    delta_mm=(xyz-xyz[0])*1000
    dist=np.linalg.norm(delta_mm,axis=1)
    angle=np.rad2deg((orient[0].inv()*orient).magnitude())
    contacts=[]
    for row in rows:
        forces=[c['normal_force_N'] for c in row['contacts'] if set(c['objects'])=={subject,reference}]
        contacts.append((bool(forces),math.fsum(forces)))
    return dict(subject=subject,reference=reference,
        final=dict(position_mm=float(dist[-1]),rotation_deg=float(angle[-1])),
        peak=dict(position_mm=float(dist.max()),rotation_deg=float(angle.max())),
        final_delta_xyz_mm=delta_mm[-1].tolist(),
        contact_samples=sum(hit for hit,_ in contacts),
        loaded_samples=sum(force>0 for _,force in contacts),
        final_normal_force_N=contacts[-1][1])


def passive_motion(request,packet):
    """The same ordered selection as the actual command. Peaks are over saved samples."""
    if (not request.get('installed_prelude_check') or not isinstance(packet,dict) or
            packet.get('kind')!='object_only_actual_mujoco' or packet.get('solver_status')!='measured'
            or packet.get('wrench_basis')!='unforced passive motion'):return
    info=inspect(dict(request=request,files=request['code']))
    if not info or info[0]!='task-scene-physics':return
    params=info[1]
    ids=params.get('objects')
    if (not isinstance(ids,list) or not 1<=len(ids)<=4 or len(set(ids))!=len(ids)
            or not all(isinstance(x,str) for x in ids)):return
    if params.get('passive_window_s') is not None:
        start,end=map(float,params['passive_window_s'])
        params=dict(params,goal_source_time_s=end,release_s=end-start)
    if packet['request']!=params:return
    for field,key in zip(('model','initialization','bindings','assets','source_track'),_FILES):
        if packet['inputs'][field]['sha256']!=request['inputs'][key]['sha256']:return
    rows=packet['rows']
    if (len(rows)<2 or rows[0]['elapsed_s']!=0 or rows[0]['phase']!='initial'
            or any(a['elapsed_s']>=b['elapsed_s'] or b['phase']!='release' for a,b in zip(rows,rows[1:]))):return
    world={}
    for oid in ids:
        changes=[row['objects'][oid]['change_from_start'] for row in rows]
        fields=('position_mm','rotation_deg')
        world[oid]=dict(final={k:changes[-1][k] for k in fields},peak={k:max(c[k] for c in changes) for k in fields})
    motion=dict(elapsed_s=rows[-1]['elapsed_s'],samples=len(rows),world=world)
    if len(ids)==2:
        pair=_sampled_pair(rows,*ids)
        if pair:motion['pair']=pair
    if len(json.dumps(motion,allow_nan=False))<=1800:return motion
