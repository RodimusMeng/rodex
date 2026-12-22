"""The source object contract and matching saved pose evidence for one round."""
from pathlib import Path

import numpy as np

from ..common import verified_digest


class RoundObjectTargets:
    def __init__(self, operation, source_adapter):
        self.operation = operation
        self.source_adapter = source_adapter
        self.source = None
        self.phase_cache = {}

    def describe(self, phase_id):
        if phase_id not in self.phase_cache:
            self.phase_cache[phase_id] = self._describe(phase_id)
        return dict(self.phase_cache[phase_id])

    def _describe(self, phase_id):
        node = self.operation.node(phase_id, ())
        goal = node['object_goal']
        phase = node['phase']
        lo, hi = [float(self.operation.clock[phase[k]]) for k in ('start', 'end')]
        from .semantic_gt_focus import role_focus
        result = dict(phase_id=phase_id, source_window_s=[lo, hi], semantic_attention=role_focus(goal),
                      task_card_sha256=self.operation.binding['sha256'],
                      entities=goal['targets'], expected_change=goal['expected_relative_change'],
                      preserve=goal['preserve'], support=goal['support'],
                      reference_relations=goal['reference_relations'],
                      next_dependency=goal.get('next_dependency'),
                      instruction='Use the intended motion and the relations that must remain. '
                                  'Use the source track for the target and compare saved candidate states separately. '
                                  'In dynamics choose hand actions and support to produce the object result.')
        if self.source is None:
            adapter = self.source_adapter()
            if ((getattr(adapter, 'record', {}) or {}).get('source_kind')
                    != 'provided_human_reference'):
                self.source = {}
            else:
                from ..scene_init.source import world_from_source
                sample = adapter.sample()
                track = Path(adapter.motion_path)
                expected = adapter.record.get('input_sha256', {}).get(str(track))
                sha = verified_digest(track)
                if expected != sha:
                    raise ValueError('The official object-motion binding changed.')
                self.source = dict(sample, motion_sha256=sha, source_to_sim=world_from_source(adapter.motion))
        if not self.source:
            return dict(result, authority='source_video_and_reviewed_task_relations')
        clock = np.asarray(self.source['source_time_s'])
        rows = (clock >= lo-1e-8) & (clock <= hi+1e-8)
        tracks = {}
        from scipy.spatial.transform import Rotation
        from .terminal_gt_backtrace import motion_envelope,phase_focus
        motion={}
        for j, uid in enumerate(self.source['object_ids']):
            keep = rows & np.isfinite(self.source['object_transforms'][:, j]).all(axis=(1, 2))
            if not keep.any():
                continue
            pose = self.source['source_to_sim'] @ self.source['object_transforms'][keep, j]
            xyz = pose[:, :3, 3]
            relative = pose[:, :3, :3] @ pose[0, :3, :3].T
            rotations = np.degrees(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2)-1)/2,-1,1)))
            distances = np.linalg.norm(xyz-xyz[0],axis=1)
            try:
                q=Rotation.from_matrix(pose[:,:3,:3]).as_quat()[:,[3,0,1,2]]
                motion[uid]=motion_envelope(clock[keep],np.c_[xyz,q])
                intervals=motion[uid].get('motion_intervals_s',[])
                if len(intervals)>8:
                    motion[uid]['motion_intervals_count']=len(intervals);motion[uid].pop('motion_intervals_s',None)
            except (ValueError,TypeError) as exc:
                motion[uid]=dict(status='source_motion_window_unavailable',reason=str(exc),active_window_s=None)
            tracks[uid] = dict(source_motion_window=motion[uid],samples=len(pose), source_samples_s=[float(clock[keep][0]),float(clock[keep][-1])],
                start_world_m=xyz[0].round(6).tolist(), end_world_m=xyz[-1].round(6).tolist(),
                maximum_translation_from_start_m=round(float(distances.max()),6),
                maximum_rotation_from_start_deg=round(float(rotations.max()),3))
        result['semantic_attention']=phase_focus(dict(object_goal=goal,phase_mentions=phase.get('entity_ids',[])),motion)
        return dict(result, authority='provided_human_reference', motion_sha256=self.source['motion_sha256'],
                    axes='registered simulation world', object_tracks=tracks,
                    context_entities_without_gt=sorted({item['entity_id'] for item in goal['targets']}-tracks.keys()))


def compare_selected_poses(state, artifact, times, relative_pairs=()):
    """Compare already available states to the mounted object reference without stepping."""
    import mujoco
    from ..retarget.reference import resample_targets
    from ..retarget.reference_execution import replay_binding_scope
    from ..scene_init.bindings import component_poses

    prepared=Path(state['prepared'])
    reference=prepared/'reference.npz'
    if verified_digest(reference)!=state['reference_version']:
        raise ValueError('Candidate reference changed.')
    with np.load(reference,allow_pickle=False) as archive:
        target=dict(archive)
    pose_path=Path(artifact['path']) if artifact else reference
    if artifact and verified_digest(pose_path)!=artifact['sha256']:
        raise ValueError('Selected actual pose archive changed.')
    model_path=prepared/'model.mjb'
    if artifact and artifact.get('model_sha256') and verified_digest(model_path)!=artifact['model_sha256']:
        raise ValueError('Selected actual states use a different model.')
    with np.load(pose_path,allow_pickle=False) as archive:
        clock=archive[artifact.get('clock','time_s') if artifact else 'time_s']
        indices=np.unique([int(np.argmin(abs(clock-time))) for time in times])
        indices=indices[(clock[indices]>=target['time_s'][0])&(clock[indices]<=target['time_s'][-1])]
        states=archive['qpos'][indices]
    if not len(indices):
        return {'status':'no_same_clock_pose_samples'}
    objects,_=replay_binding_scope(prepared,target)
    model=mujoco.MjModel.from_binary_path(str(model_path))
    sample_times=clock[indices]
    actual=component_poses(model,states,objects)
    expected=resample_targets(model,target,objects,sample_times,0)
    error=np.linalg.norm(actual[...,:3]-expected[...,:3],axis=2)
    from scipy.spatial.transform import Rotation
    # Both archives use xyz + unit wxyz in the registered simulation world.
    # The shortest relative rotation is invariant under q -> -q. Its rotvec
    # gives the direction needed to move the actual object toward its GT.
    target_q=Rotation.from_quat(expected[...,3:][...,[1,2,3,0]].reshape(-1,4))
    actual_q=Rotation.from_quat(actual[...,3:][...,[1,2,3,0]].reshape(-1,4))
    correction=(target_q*actual_q.inv()).as_rotvec(degrees=True).reshape(actual.shape[:2]+(3,))
    angle=np.linalg.norm(correction,axis=-1)
    delta=expected[...,:3]-actual[...,:3]
    points={obj['object_id']:dict(position_error_m=error[:,i].round(6).tolist(),
                position_error_mm=(error[:,i]*1000).round(3).tolist(),
                angle_error_deg=angle[:,i].round(3).tolist(),
                target_minus_actual_world_m=delta[:,i].round(6).tolist(),
                rotation_correction_world_deg=correction[:,i].round(3).tolist(),
                target_world_m=expected[:,i,:3].round(6).tolist(),
                candidate_world_m=actual[:,i,:3].round(6).tolist())
            for i,obj in enumerate(objects)}
    from .semantic_gt_focus import relative_pose_summary
    pair=relative_pose_summary(sample_times,actual,expected,[o['object_id'] for o in objects],relative_pairs)
    return dict(relative_pose_gt=pair,basis=(artifact.get('basis','real_control_probe') if artifact else 'prepared_reference_FK'),
                reference_version=state['reference_version'], source_times_s=sample_times.tolist(),
                objects=points,new_simulation_steps=0,
                interpretation='Source-aligned sampled position and shortest rotation errors for every tracked object. Use both, plus object motion, support, semantics and the next dependency. A zero FK error is not proof of physical execution; these are not a score gate.')
