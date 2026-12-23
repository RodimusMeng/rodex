"""Evaluate complete committed motion without relabelling estimates as GT.

Independent numerical replay has already been performed by the execution
provider. This consumer binds that result to the actual archive and preserves
failure. RGB-D generation-reference agreement is explicitly not a peer score.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json

import numpy as np

from agent_retarget.rgbd.visual_evidence import digest, write
from .reference import resample_targets
from agent_retarget.scene_init.source_frame_registration import source_pose_observations


def evaluate(candidate, output):
    import mujoco
    candidate, output = Path(candidate).resolve(), Path(output).resolve()
    execution = candidate/'execution'
    report = json.loads((execution/'EXECUTION.json').read_text())
    if not report['full_source_coverage'] or not report['independently_replayed'] or report.get('failure'):
        raise ValueError('Incomplete or erroneous execution cannot be scored as complete')
    hashes = {name:digest(execution/name) for name in ('model.mjb', 'execution.npz', 'protocol.json')}
    recorded = report.get('input_sha256', {})
    for name, key in (('model.mjb', 'model_sha256'), ('execution.npz', 'execution_sha256')):
        if recorded.get(name, report.get(key)) != hashes[name]:
            raise ValueError('Execution changed after independent replay')
    protocol = json.loads((execution/'protocol.json').read_text())
    if not report['replay']['verified']:
        raise ValueError('Independent replay failed')
    parent = candidate/'prepared'
    from .stage_source import receipt as source_receipt
    source_file,source_record=source_receipt(candidate/'inputs')
    provided = source_file.name=='SOURCE.json'
    if provided:
        from .stage_source import load as load_source
        source = load_source(candidate/'inputs')
        source.verify_prepared(parent)
    prepared = json.loads((parent/'protocol.json').read_text())
    if prepared['reference_sha256'] != digest(parent/'reference.npz'):
        raise ValueError('Prepared estimated reference changed')
    with np.load(parent/'reference.npz', allow_pickle=False) as z:
        reference = {k:z[k].copy() for k in z.files}
    with np.load(execution/'execution.npz', allow_pickle=False) as z:
        arrays = {k:z[k].copy() for k in z.files}
    model = mujoco.MjModel.from_binary_path(str(execution/'model.mjb'))
    bindings = protocol['object_bindings']
    if len(arrays['ctrl']) != report['control_frames'] or len(arrays['qpos']) != len(arrays['ctrl']):
        raise ValueError('Evaluation must include every committed control')
    clock = arrays['reference_source_time_s']
    if not np.allclose(reference['time_s'][[0,-1]], arrays['source_clock_knots_s'][[0,-1]], atol=1e-7, rtol=0):
        raise ValueError('Estimated reference and execution cover different source intervals')
    targets = resample_targets(model, reference, bindings, clock, 0)
    data = mujoco.MjData(model)
    poses = []
    for q in arrays['qpos']:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        poses.append([np.r_[data.xpos[b['body_id']], data.xquat[b['body_id']]] for b in bindings])
    poses = source_pose_observations(np.asarray(poses),bindings)
    position = np.linalg.norm(poses[:,:,:3]-targets[:,:,:3], axis=-1)
    dot = np.sum(poses[:,:,3:]*targets[:,:,3:], axis=-1)
    rotation = 2*np.arccos(np.clip(np.abs(dot), 0, 1))
    thresholds = protocol['config']['physical_thresholds']
    physical = bool(all(report['replay'][k] <= thresholds[k] for k in
        ('maximum_penetration_m', 'maximum_joint_limit_violation')))
    review_path = candidate/'source_review/SOURCE_REVIEW.json'
    reviewed = json.loads(review_path.read_text()) if review_path.exists() else None
    output.mkdir(parents=True, exist_ok=False)
    result = dict(schema='dex-estimated-execution-metrics-v1', evaluation_complete=True,
        full_source_coverage=True, independent_control_replay=report['replay'],
        control_frames=len(clock), source_duration_s=float(reference['time_s'][-1]-reference['time_s'][0]),
        physical_valid=physical, original_physical_thresholds=thresholds,
        reference_kind='Frozen estimated generation reference; NOT GT',
        peer_benchmark_comparable=False, task_success=None,
        source_video_review=reviewed.get('review') if reviewed else None,
        source_video_review_passed=reviewed.get('passed') if reviewed else None,
        estimated_reference_agreement=dict(position_unit='m', rotation_unit='rad',
            mean_position_m=float(position.mean()), mean_rotation_rad=float(rotation.mean()),
            per_object=[dict(object_id=b['object_id'],mean_position_m=float(position[:,i].mean()),
                mean_rotation_rad=float(rotation[:,i].mean()), final_position_m=float(position[-1,i]),
                final_rotation_rad=float(rotation[-1,i])) for i,b in enumerate(bindings)]),
        search_cost=dict(speculative_microsteps=report.get('speculative_microsteps', 0),
            executed_microsteps=int(arrays['ticks'].sum()),
            provider_wall_s=report.get('wall_time_s', report.get('wall_s'))),
        input_sha256={**{str(execution/name):h for name,h in hashes.items()},
            str(execution/'EXECUTION.json'):digest(execution/'EXECUTION.json'),
            str(parent/'reference.npz'):digest(parent/'reference.npz')})
    result['input_sha256'][str(source_file)]=digest(source_file)
    result['input_sha256'].update(source_record.get('input_sha256',{}))
    for name in ('MOTION.npz','GEOMETRY.npz','CONTEXT.json'):
        path=candidate/'inputs'/name
        if path.is_file():result['input_sha256'][str(path)]=digest(path)
    if provided:
        result.update(schema='dex-provided-reference-execution-metrics-v1',
            reference_kind='Immutable protocol-provided original human/object reference',
            source_label_provenance=source.label_provenance,
            provided_reference_agreement=result.pop('estimated_reference_agreement'))
        result['input_sha256'].update(source.record['input_sha256'])
        result['input_sha256'][str(candidate/'inputs/SOURCE.json')]=digest(candidate/'inputs/SOURCE.json')
        # Raw-source tracking is numerical evidence, not automatically an
        # official task-success verdict or a complete peer benchmark protocol.
    atomic_npz(np.savez_compressed, output/'agreement.npz', source_time_s=clock,
        position_error_m=position, rotation_error_rad=rotation, actual_object_poses=poses)
    write(output/'METRICS.json', result)
    return result
