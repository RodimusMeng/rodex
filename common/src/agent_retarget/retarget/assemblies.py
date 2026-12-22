"""Audit unused secured parts as an inferred passive rigid assembly.

This does not model opening a cap, a screw thread, or any actuated mechanism.
Never connects an object to the world/robot or preserves a commanded world pose.
"""
import re
import numpy as np


def infer_passive_assemblies(context,object_ids,transforms):
    from scipy.spatial.transform import Rotation
    ids=list(map(str,object_ids));poses=np.asarray(transforms);objects=context['objects']
    if poses.shape!=(len(poses),len(ids),4,4) or not np.isfinite(poses).all():raise ValueError('Complete finite assembly poses required')
    active=set()
    for segment in context['segments']:
        annotation=segment['annotation']
        for key in ('obj_list','obj_list_lh','obj_list_rh'):active.update(annotation.get(key) or [])
    active_roots={objects.get(oid,{}).get('instance_root_id',oid) for oid in active}
    candidates=[];approved=[]
    for cap in ids:
        metadata=objects.get(cap,{});name=metadata.get('description',{}).get('obj_name','').lower()
        # Secure/shut metadata and constant relative motion alone cannot prove a
        # generic lid is rigidly attached. Limit this conservative model class to
        # unused capped toothpaste tubes; lift-off bottle/box lids stay free.
        if not ('toothpaste' in name and re.search(r'\bcap\b',name)):continue
        root=metadata.get('instance_root_id');siblings=[oid for oid in ids if oid!=cap and objects.get(oid,{}).get('instance_root_id')==root]
        secured=any('secure' in item or 'shut' in item for row in metadata.get('affordance',{}).values()
            for item in row.get('affordance',[])+row.get('affordance_instantiation',[]))
        record=dict(cap_object_id=cap,assembly_root_id=root,sibling_candidates=siblings,
            status='candidate',measured_joint_properties=False,opening_mechanism_certified=False)
        if cap in active or any(oid in active for oid in siblings) or root in active_roots:
            record['status']='officially_operated_assembly_cannot_be_fixed'
        elif not secured or len(siblings)!=1:
            record['status']='secured_part_identity_unresolved'
        else:
            body=siblings[0];relative=np.linalg.inv(poses[:,ids.index(body)])@poses[:,ids.index(cap)]
            translation=np.linalg.norm(relative[:,:3,3]-relative[0,:3,3],axis=-1)
            rotation=np.degrees(Rotation.from_matrix(relative[0,:3,:3].T@relative[:,:3,:3]).magnitude())
            record.update(body_object_id=body,maximum_relative_translation_m=float(translation.max()),maximum_relative_rotation_deg=float(rotation.max()))
            if translation.max()>.002 or rotation.max()>2:
                record['status']='source_relative_motion_not_rigid'
            else:
                record['status']='inferred_passive_closed_assembly'
                record.update(relative_position_m=relative[0,:3,3].tolist(),relative_quaternion_wxyz=Rotation.from_matrix(relative[0,:3,:3]).as_quat()[[3,0,1,2]].tolist(),
                    equality_name=f'assembly_rigid_{len(approved):03d}',type='passive_secured_toothpaste_cap',
                    both_parts_unused_in_all_official_operations=True,world_or_robot_attachment=False,static_world_target=False)
                approved.append(dict(record))
        candidates.append(record)
    return dict(version='inferred-passive-assemblies-v1',assemblies=approved,candidates=candidates,
        measured_physics=False,scope='Approximate rigid connection of unused secured cap/tube parts, confirmed by full-source relative rigidity and official component graph; not an opening/thread certificate')


def verify_active_assemblies(model,data,bindings,report):
    """Every active equality must be a declared internal unused-part connection."""
    import mujoco
    declared={row['equality_name']:row for row in report.get('assemblies',[])}
    mapping={b['object_id']:int(model.jnt_bodyid[b['joint_id']]) for b in bindings}
    seen=set()
    for eid in np.flatnonzero(data.eq_active):
        name=model.eq(int(eid)).name;record=declared.get(name)
        if record is None:raise ValueError('Active equality lacks an explicit passive mechanism audit')
        if record['type']!='passive_secured_toothpaste_cap' or not record['both_parts_unused_in_all_official_operations']:
            raise ValueError('Only audited unused secured assemblies allowed')
        bodies=[int(model.eq_obj1id[eid]),int(model.eq_obj2id[eid])]
        expected=[mapping[record['body_object_id']],mapping[record['cap_object_id']]]
        if model.eq_type[eid]!=mujoco.mjtEq.mjEQ_WELD or bodies!=expected or 0 in bodies or len(set(bodies))!=2:
            raise ValueError('Assembly must connect two explicit free source objects, never robot or world')
        if record['world_or_robot_attachment'] or record['static_world_target']:raise ValueError('Global object assistance forbidden')
        expected_pose=np.r_[record['relative_position_m'],record['relative_quaternion_wxyz']]
        if not np.allclose(model.eq_data[eid,3:10],expected_pose,atol=1e-10,rtol=0):raise ValueError('Assembly equality pose changed')
        seen.add(name)
    if seen!=set(declared):raise ValueError('Declared assembly not active in frozen model')
    return dict(verified=True,active_internal_assemblies=sorted(seen),object_world_attachment=False,
        estimated_physics=True,opening_mechanism_certified=False)
