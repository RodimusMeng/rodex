"""Field-scoped hand ablation: original objects/scene, estimated human hands.

The exporter opens only an allowlist of original object/clock arrays. Neither
MANO labels, original hand geometry, old robot IK nor solved controls are used.
The common stage-source, IK, solver, publication and evaluation paths remain.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json
import shutil
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from agent_retarget.common import digest, dump
from agent_retarget.scene_init.source import source_times, world_from_source
from .source_bundle import PreparedSource

SCHEMA = 'dex-object-reference-estimated-hands-v1'
OBJECT_FIELDS = ('object_ids', 'object_transforms', 'frame_ids', 'source_time_s',
                 'source_nominal_fps', 'world_from_source')


def project_objects(path):
    with np.load(path, allow_pickle=False) as archive:
        result = {k: archive[k].copy() for k in OBJECT_FIELDS if k in archive.files}
    source_times(result)
    return result


def estimate_hands(hand_path, target_times, camera_to_source, sides):
    from agent_retarget.rgbd.hand_target_completion import complete
    hand = json.loads(Path(hand_path).read_text())
    if (hand.get('source') != 'estimated' or hand.get('mano_or_mocap_truth_loaded') is not False
            or hand.get('object_truth_loaded') is not False):
        raise ValueError('Use a real visual hand estimate without original hand labels')
    clock = np.asarray([f['source_time_s'] for f in hand['frames']])
    T = np.asarray(camera_to_source, dtype=float)
    if T.shape != (4,4) or not np.allclose(T[:3,:3].T@T[:3,:3], np.eye(3), atol=1e-6):
        raise ValueError('An explicit rigid calibrated camera-to-source transform is required')
    motion, geometry, reports = {}, {}, {}
    for side in sides:
        positions, rotations, valid = [], [], []
        for frame in hand['frames']:
            hits = [h for h in frame['hands'] if h['side_estimate'] == side]
            ok = len(hits) == 1 and hits[0]['wrist_valid'] and hits[0]['quality']['state'] != 'optimizer_unconverged'
            valid.append(ok)
            if not ok:
                positions.append(np.full((21,3), np.nan)); rotations.append(np.full((3,3), np.nan)); continue
            h = hits[0]
            positions.append(np.asarray(h['joints_camera_m'])@T[:3,:3].T + T[:3,3])
            rot = np.asarray(h['mano_parameters']['global_orient']).reshape(3,3)
            if side == 'left':
                mirror = np.diag([-1.,1.,1.]); rot = mirror@rot@mirror
            rotations.append(T[:3,:3]@rot)
        positions, rotations, report = complete(clock, np.asarray(positions), np.asarray(rotations), valid,
            dict(interpolation='linear', outside_observed_span='hold_nearest_observed',
                 reason='Complete only missing visual hand estimates; preserve all observed anchors and the full original object clock. No original hand labels.'))
        query = np.clip(target_times, clock[0], clock[-1])
        joints = np.stack([np.interp(query, clock, positions[:,j,c]) for j in range(21) for c in range(3)],axis=-1).reshape(-1,21,3)
        motion[side+'_wrist_positions'] = joints[:,0]
        motion[side+'_wrist_rotations'] = Slerp(clock, Rotation.from_matrix(rotations))(query).as_matrix()
        geometry[side+'_joints'] = joints
        reports[side] = dict(report, source_observation_frames=len(clock), output_frames=len(query),
            edge_hold_frames=int(np.count_nonzero(query != target_times)), raw_estimates_unchanged=True)
    for side in {'left','right'}-set(sides):
        geometry[side+'_joints'] = np.full((len(target_times),21,3), np.nan)
    return motion, geometry, reports


def export(original_preparation, hand_path, output, *, active_hands=('left','right')):
    import mujoco
    from agent_retarget.scene_init.pipeline import initialize, Settings
    from agent_retarget.retarget.conditioning import _robot_channels
    from agent_retarget.retarget.execution import restore_integration_state
    original_preparation, hand_path, output = map(lambda x:Path(x).resolve(),(original_preparation,hand_path,output))
    record = json.loads(original_preparation.read_text())
    if record.get('schema') != 'dex-original-preparation-v1': raise ValueError('Original object preparation required')
    root = Path(record['storage'])/'data/oakink2/sequences'/record['source_id']
    raw_motion = root/'motion.npz'
    motion = project_objects(raw_motion); clock = source_times(motion)
    hand = json.loads(hand_path.read_text())
    if hand['sequence_id'] != record['source_id']: raise ValueError('Hand estimate belongs to another recording')
    with np.load(root/'camera.npz',allow_pickle=False) as cameras:
        names=list(map(str,cameras['camera_names'])); primary=names.index('allocentric_top')
        camera_poses=cameras['extrinsics'][:,primary]
        if not np.allclose(camera_poses,camera_poses[0],atol=1e-8):
            raise ValueError('Moving camera requires timestamped extrinsics, not one transform')
        T=np.linalg.inv(camera_poses[0])
    if not np.allclose(T,hand['camera']['T_world_camera'],atol=1e-6):
        raise ValueError('Estimated hand and original calibrated camera differ')
    additions, geometry, completion = estimate_hands(hand_path, clock, T, list(active_hands))
    motion.update(additions)
    # Object arrays retain their exact bytes/axis and original source convention.
    output.mkdir(parents=True,exist_ok=False)
    atomic_npz(np.savez_compressed, output/'MOTION.npz', **motion)
    atomic_npz(np.savez_compressed, output/'GEOMETRY.npz', **geometry)
    dump(output/'HAND_COMPLETION.json', completion)
    context_path = root/'release_task_context.json'
    source_context = json.loads(context_path.read_text())
    # No original hand-object contact/stage assignment enters this ablation.
    context = dict(dataset='OakInk2', source_id=record['source_id'],
        objects=source_context['objects'], task_target=source_context.get('task_target'),
        split=source_context.get('split','evaluation'))
    dump(output/'CONTEXT.json', context)
    original_scene = Path(record['scene']); scene = output/'scene'; scene.mkdir()
    names = ('scene.xml','model.mjb','BINDINGS.json','BACKGROUND_BINDINGS.json','ASSETS.json',
             'ASSET_CAPABILITIES.json','SUPPORTS.json','RECONSTRUCTED_BACKGROUND.json',
             'COLLISION_PROVIDER.json','PREPARATION.json','ARENA_GROUND.json','CANONICAL_SOURCE.npz')
    for name in names:
        if (original_scene/name).is_file(): shutil.copy2(original_scene/name, scene/name)
    model = mujoco.MjModel.from_binary_path(str(scene/'model.mjb'))
    with np.load(original_scene/'INITIALIZATION.npz',allow_pickle=False) as z:
        source_state = z['source_initial_state'].copy()
    state = restore_integration_state(model, source_state)
    _,qa,va = _robot_channels(model)
    state.qpos[qa] = model.qpos0[qa]; state.qvel[va] = 0
    for side in ('left','right'):
        for axis,value in zip('xyz',[-.45 if side=='left' else .45,0.,.35]):
            jid=model.joint(side+'_pos_'+axis).id;state.qpos[model.jnt_qposadr[jid]]=value
    original_initialization=json.loads((original_scene/'INITIALIZATION.json').read_text())
    cfg=Settings(settling_s=original_initialization['settling_s'],verification_s=original_initialization['verification_s'])
    initialize(model,state.qpos.copy(),state.qvel.copy(),scene,cfg=cfg)
    # Never copy original GT-derived robot fits or solutions.
    dump(scene/'INPUT_ADMISSION.json',dict(input_condition='object_GT_with_estimated_hands',original_hand_GT_loaded=False,reference_requires_independent_inspection=True))
    dump(scene/'TARGET_HAND_PROPOSAL_PENDING.json',dict(owner='retarget', original_hand_GT_loaded=False,
        old_robot_IK_loaded=False, original_object_initial_state_before_settling_preserved=True))
    ids=list(map(str,motion['object_ids']));meshes={}
    for oid in ids:
        base=Path(record['storage'])/'data/oakink2/release_objects/object_repair/object_repair/align_ds'/oid
        p=base/'model.obj'
        if not p.exists():
            options=list(base.glob('*.obj'))+list(base.glob('*.ply'))
            if len(options)!=1:raise ValueError('Ambiguous native asset: '+oid)
            p=options[0]
        meshes[oid]=str(p.resolve())
    shutil.copy2(root/'camera.npz',output/'camera.npz')
    from .oakink2_observations import bind as bind_observations
    observations=bind_observations(Path(record['storage'])/'data/oakink2',record['source_id'],
        output/'camera.npz',output/'calibrated_observation_source.json')
    bound=[output/'camera.npz',output/'MOTION.npz',output/'GEOMETRY.npz',output/'CONTEXT.json',output/'HAND_COMPLETION.json',hand_path,
           observations,*map(Path,meshes.values()),*[p for p in scene.iterdir() if p.is_file()]]
    authority=dict(fields=dict(
        human_reference=dict(origin='attributed_estimate', source_read_only=True, source=str(hand_path),sha256=digest(hand_path)),
        object_reference=dict(origin='original_annotations',source_read_only=True,source=str(output/'MOTION.npz'),sha256=digest(output/'MOTION.npz'))))
    descriptor=dict(schema=SCHEMA,dataset='OakInk2',source_id=record['source_id'],
        key='oak_'+__import__('hashlib').sha256(record['source_id'].encode()).hexdigest()[:12],
        motion=str(output/'MOTION.npz'),geometry=str(output/'GEOMETRY.npz'),context=str(output/'CONTEXT.json'),
        scene=str(scene),meshes=meshes,active_hands=list(active_hands),reference_authority=authority,
        input_sha256={str(p):digest(p) for p in bound},
        input_condition='object_GT_with_estimated_hands',original_hand_GT_loaded=False,old_robot_IK_loaded=False,
        object_reference_unchanged=True,original_object_arrays_sha256=digest(raw_motion),
        additional_original_inputs={'calibrated_observation_source.json':str(observations)},
        original_model_sha256=digest(original_scene/'model.mjb'),visual_hand_source=str(hand_path))
    dump(output/'SOURCE_DESCRIPTOR.json',descriptor)
    return output/'SOURCE_DESCRIPTOR.json'


class HandAblatedSource(PreparedSource):
    def __init__(self, descriptor):
        self.manifest=Path(descriptor).resolve();r=json.loads(self.manifest.read_text())
        if r.get('schema')!=SCHEMA or r.get('original_hand_GT_loaded') is not False or r.get('old_robot_IK_loaded') is not False:
            raise ValueError('Explicit object-GT / estimated-hand preparation required')
        for p,h in r['input_sha256'].items():
            if digest(p)!=h:raise ValueError('Mixed reference source changed')
        self.manifest_sha256=digest(self.manifest);self.dataset=r['dataset'];self.key=r['key'];self.original_source_id=r['source_id']
        self.motion_path=Path(r['motion']);self.geometry_path=Path(r['geometry']);self.context_path=Path(r['context'])
        with np.load(self.motion_path,allow_pickle=False) as z:self.motion={k:z[k] for k in z.files}
        with np.load(self.geometry_path,allow_pickle=False) as z:self.geometry={k:z[k] for k in z.files}
        if set(self.motion)-set(OBJECT_FIELDS)-{s+k for s in ('left','right') for k in ('_wrist_positions','_wrist_rotations')}:
            raise ValueError('Unexpected original hand label or motion channel')
        self.context=json.loads(self.context_path.read_text());self.scene=Path(r['scene']);self.active_hands=r['active_hands']
        self.meshes={k:Path(p) for k,p in r['meshes'].items()};self.split=self.context['split']
        self.reference_authority=r['reference_authority'];self.input_condition=r['input_condition']
        self.label_provenance='Original object geometry and trajectories; visual-estimated human hands; no original hand/contact labels'
        self.official_semantics=False;self.screen=None;self.kinematic_parent=None;self.additional_original_inputs={'camera.npz':next(p for p in r['input_sha256'] if Path(p).name=='camera.npz')}
        for name,path in r.get('additional_original_inputs',{}).items():
            if r['input_sha256'].get(str(Path(path)))!=digest(path):
                raise ValueError('Additional original observation source is not bound')
            self.additional_original_inputs[name]=path
        self.selection=dict(task_target=self.context['task_target']);ids=list(self.meshes);duration=self.duration
        self.stages=[dict(segment_id=self.key+'#observed_interaction',annotation=dict(primitive='unlabeled_manipulation',
            primitive_lh='unlabeled_manipulation',primitive_rh='unlabeled_manipulation',obj_list=ids,
            obj_list_lh=ids if 'left' in self.active_hands else [],obj_list_rh=ids if 'right' in self.active_hands else []),
            source_start_s=0.,source_end_s=duration,role_intervals_source_s={s:([0.,duration] if s in self.active_hands else None) for s in ('left','right')},
            description=dict(seg_desc=self.context['task_target']),official_semantics=False,label_provenance=self.label_provenance)]
        self.scope=dict(kind='complete_parent',start_s=0.,end_s=duration,parent_duration_s=duration,
            segment_ids=[s['segment_id'] for s in self.stages],through_segment=None,whole_parent=True,
            all_objects_preserved=True,source_reset_count=0,official_semantics=False)
        self.admission=dict(task_results_consulted=False,input_condition=self.input_condition,original_hand_GT_loaded=False)
        self.admission_file=self.manifest
