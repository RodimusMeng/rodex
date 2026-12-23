"""Independent DexAgent Table II pose metrics on complete original references.

No legacy evaluator, optimizer, model call, geometry sampler or generated
reference supplies the score. Same formulas do not imply same benchmark clips.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from agent_retarget.common import digest, dump
from agent_retarget.scene_init.source_frame_registration import source_pose_observations

PAPER='https://arxiv.org/html/2609.35318v1#S4.SS2'


def score(actual,reference):
    """Poses [time, object, xyz+wxyz], metres; strict paper mean thresholds."""
    actual,reference=(np.asarray(v,dtype=float) for v in (actual,reference))
    if (actual.shape!=reference.shape or actual.ndim!=3 or actual.shape[-1]!=7
            or not actual.shape[0] or not actual.shape[1]
            or not np.isfinite(actual).all() or not np.isfinite(reference).all()):
        raise ValueError('Matched complete finite time/object pose arrays required')
    aq,rq=actual[...,3:],reference[...,3:]
    an,rn=(np.linalg.norm(q,axis=-1,keepdims=True) for q in (aq,rq))
    if np.any(an<1e-12) or np.any(rn<1e-12):raise ValueError('Zero quaternion')
    position=np.linalg.norm(actual[...,:3]-reference[...,:3],axis=-1)
    dot=np.clip(np.abs(np.sum((aq/an)*(rq/rn),axis=-1)),0.,1.)
    rotation=2*np.arctan2(np.sqrt(np.maximum(0.,1-dot*dot)),dot)
    epos,erot=float(position.mean()),float(rotation.mean())
    return dict(dexagent_epos_m=epos,dexagent_erot_rad=erot,
        dexagent_success=bool(epos<.1 and erot<.5),
        per_object_position_m=position.mean(axis=0).tolist(),
        per_object_rotation_rad=rotation.mean(axis=0).tolist()),position,rotation


def interpolate(times,poses,query):
    """Common-clock linear position and shortest-arc rotation; no pose fitting."""
    times,query=np.asarray(times),np.asarray(query)
    if (np.any(np.diff(times)<=0) or query.min()<times[0]-1e-8 or query.max()>times[-1]+1e-8):
        raise ValueError('Incomplete/nonmonotonic clock or extrapolation')
    query=np.clip(query,times[0],times[-1]);out=np.empty((len(query),poses.shape[1],7))
    for i in range(poses.shape[1]):
        for ax in range(3):out[:,i,ax]=np.interp(query,times,poses[:,i,ax])
        rotation=Slerp(times,Rotation.from_quat(poses[:,i,[4,5,6,3]]))(query).as_quat()
        out[:,i,3:]=rotation[:,[3,0,1,2]]
    return out


def aligned_scores(model,archive,reference,bindings):
    import mujoco
    data=mujoco.MjData(model)
    mujoco.mj_setState(model,data,archive['initial_integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION)
    times=np.r_[data.time,archive['time_s']];qpos=np.vstack([data.qpos,archive['qpos']])
    ids=list(map(str,reference['object_ids']))
    if ids!=[b['object_id'] for b in bindings] or len(set(ids))!=len(ids):
        raise ValueError('Canonical object scope/order changed')
    if (len(archive['ctrl'])!=len(archive['qpos']) or not np.isfinite(qpos).all()
            or not np.isfinite(archive['qvel']).all() or np.any(np.diff(times)<=0)):
        raise ValueError('Truncated/nonfinite control archive')
    sk,ek=(np.asarray(archive[k]) for k in ('source_clock_knots_s','execution_clock_knots_s'))
    if (len(sk)!=len(ek) or np.any(np.diff(sk)<=0) or np.any(np.diff(ek)<=0)
            or not np.allclose(sk[[0,-1]],reference['time_s'][[0,-1]],rtol=0,atol=1e-7)
            or times[0]>ek[0]+1e-7 or times[-1]<ek[-1]-1e-7
            or archive['reference_source_time_s'][-1]<sk[-1]-1e-7):
        raise ValueError('Partial source or incompatible declared clocks')
    body_ids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,b['body_name']) for b in bindings]
    if min(body_ids)<0:raise ValueError('Original object body missing')
    actual=np.empty((len(qpos),len(ids),7))
    for i,q in enumerate(qpos):
        data.qpos[:]=q;mujoco.mj_kinematics(model,data)
        actual[i,:,:3]=data.xpos[body_ids];actual[i,:,3:]=data.xquat[body_ids]
    actual=source_pose_observations(actual,bindings)
    grid=reference['time_s'][1:];query=np.interp(grid,sk,ek)
    aligned=interpolate(times,actual,query)
    result,pos,rot=score(aligned,reference['object_poses'][1:])
    return dict(result,object_ids=ids,source_frames=len(grid),execution_frames=len(archive['ctrl']),
        source_duration_s=float(sk[-1]-sk[0])),dict(source_time_s=grid,
        execution_time_for_source_s=query,actual_pose_wxyz=aligned,
        original_reference_pose_wxyz=reference['object_poses'][1:],position_error_m=pos,rotation_error_rad=rot)


def evaluate(candidate):
    candidate=Path(candidate).resolve()
    if not (candidate/'inputs/SOURCE.json').is_file():
        raise ValueError('Original dataset reference required; visual estimates are not GT')
    from .stage_source import load
    source=load(candidate/'inputs');parent=candidate/'prepared'
    source.verify_prepared(parent)
    execution=candidate/'execution';record=execution/'EXECUTION.json'
    report=json.loads(record.read_text())
    if (not report.get('full_source_coverage') or not report.get('independently_replayed')
            or not report.get('replay',{}).get('verified') or report.get('failure')):
        raise ValueError('Complete independently replayed execution required')
    for name,key in [('model.mjb','model_sha256'),('execution.npz','execution_sha256')]:
        if digest(execution/name)!=report.get('input_sha256',{}).get(name,report.get(key)):
            raise ValueError('Executed input changed after replay')
    if digest(execution/'model.mjb')!=digest(parent/'model.mjb'):
        raise ValueError('Immutable physical model changed')
    files=[record,execution/'model.mjb',execution/'execution.npz',execution/'protocol.json',
        parent/'reference.npz',parent/'BINDINGS.json',parent/'source_scope.json',candidate/'inputs/SOURCE.json']
    hashes=dict(source.record['input_sha256']);hashes.update({str(p):digest(p) for p in files})
    output=candidate/'metrics/dexagent';receipt=output/'METRICS.json'
    if receipt.exists():
        cached=json.loads(receipt.read_text())
        if cached['evaluator_sha256']!=digest(__file__) or cached['input_sha256']!=hashes:
            raise ValueError('Frozen evaluation inputs or implementation changed')
        if cached['arrays_sha256']!=digest(output/'aligned_poses.npz'):raise ValueError('Metric arrays changed')
        return cached
    protocol=json.loads((execution/'protocol.json').read_text());bindings=protocol['object_bindings']
    if bindings!=json.loads((parent/'BINDINGS.json').read_text()):raise ValueError('Executed object scope changed')
    if not json.loads((parent/'source_scope.json').read_text())['whole_parent']:raise ValueError('Partial source')
    with np.load(execution/'execution.npz',allow_pickle=False) as z:archive={k:z[k] for k in z.files}
    with np.load(parent/'reference.npz',allow_pickle=False) as z:reference={k:z[k] for k in z.files}
    import mujoco
    model=mujoco.MjModel.from_binary_path(str(execution/'model.mjb'))
    result,arrays=aligned_scores(model,archive,reference,bindings)
    source.verify_prepared(parent)
    if any(digest(p)!=h for p,h in hashes.items()):raise ValueError('Evaluation input changed during scoring')
    output.mkdir(parents=True,exist_ok=False)
    atomic_npz(np.savez_compressed, output/'aligned_poses.npz',**arrays)
    thresholds=protocol['config']['physical_thresholds']
    value=dict(schema='dexagent-trajectory-evaluation-v1',paper=PAPER,section='IV-B / Table II',
        primary_variant='source_clock/all_objects',variants={'source_clock/all_objects':result},
        source_key=source.key,source_id=source.original_source_id,dataset=source.dataset,
        source_duration_s=result['source_duration_s'],source_frames=result['source_frames'],
        execution_frames=result['execution_frames'],object_ids=result['object_ids'],complete_parent=True,
        physical_valid=all(report['replay'][k]<=thresholds[k] for k in
            ('maximum_penetration_m','maximum_joint_limit_violation')),
        paper_success_thresholds=dict(position_m=.1,rotation_rad=.5,comparison='strict less than both'),
        sampling='Frozen original-reference grid excluding t0; full endpoint retained, all objects, common source/execution clock; no alignment fitting',
        reference_kind='Verified immutable original object motion; robot IK/revisions are not truth',
        exact_dexagent_clip_match=False,
        clip_match_reason='Table II OakInk clip manifest not verified; this source is framework/regression evidence',
        paper_head_to_head=False,task_success=None,counts_as_additional_source=False,
        evaluation_complete=True,independent_control_replay=report['replay'],
        evaluator_sha256=digest(__file__),input_sha256=hashes,
        arrays_sha256=digest(output/'aligned_poses.npz'))
    dump(receipt,value);return value


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--candidate',type=Path,required=True);args=p.parse_args()
    value=evaluate(args.candidate)
    print(json.dumps(value['variants'][value['primary_variant']]))
