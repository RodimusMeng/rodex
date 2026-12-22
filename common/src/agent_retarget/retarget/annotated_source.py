"""Original annotated recordings through the existing prepared-source interface.

Dataset loaders provide explicit clocks, frames and provenance. They do not
impersonate OakInk2 paths or a historical cohort. Scene construction, robot IK,
control proposals and full execution retain their existing implementations.
"""
from pathlib import Path
import json
import numpy as np

from agent_retarget.scene_init.assets import sha
from agent_retarget.scene_init.source import source_times, world_from_source, nominal_fps
from .source_bundle import PreparedSource


SCHEMA = 'dex-annotated-preparation-v1'


class AnnotatedPreparedSource(PreparedSource):
    def __init__(self, descriptor):
        self.manifest=Path(descriptor).resolve()
        self.manifest_sha256=sha(self.manifest)
        record=json.loads(self.manifest.read_text())
        required={'schema','dataset','source_id','key','motion','geometry','context',
                  'scene','meshes','active_hands','original_inputs','input_sha256'}
        if set(record)!=required or record['schema']!=SCHEMA:
            raise ValueError('Explicit original annotation/preparation descriptor required')
        if not all(isinstance(record[k],str) and record[k].strip() for k in ('dataset','source_id','key')):
            raise ValueError('Dataset, original sequence identity and named key are required')
        self.dataset=record['dataset'];self.original_source_id=record['source_id'];self.key=record['key']
        self.active_hands=record['active_hands']
        if (not self.active_hands or len(set(self.active_hands))!=len(self.active_hands)
                or not set(self.active_hands)<={'left','right'}):
            raise ValueError('Original hand scope is required; absent hands are not invented')
        self.motion_path=Path(record['motion']).resolve()
        self.geometry_path=Path(record['geometry']).resolve()
        self.context_path=Path(record['context']).resolve()
        self.scene=Path(record['scene']).resolve()
        self.admission_file=self.scene/'INPUT_ADMISSION.json'
        self.meshes={str(k):Path(v).resolve() for k,v in record['meshes'].items()}
        self.additional_original_inputs={str(k):str(Path(v).resolve()) for k,v in record['original_inputs'].items()}
        files=[self.motion_path,self.geometry_path,self.context_path,self.admission_file,*self.meshes.values()]
        files += [self.scene/name for name in ('model.mjb','scene.xml','INITIALIZATION.npz',
            'INITIALIZATION.json','BINDINGS.json',
            'ASSETS.json','SUPPORTS.json')]
        files += [self.scene/name for name in ('PREPARATION.json','COLLISION_PROVIDER.json','ASSET_CAPABILITIES.json',
            'RECONSTRUCTED_BACKGROUND.json','ARENA_GROUND.json') if (self.scene/name).is_file()]
        deferred = json.loads(self.admission_file.read_bytes()).get('target_hand_proposal_owner') == 'kinematics'
        if not deferred or (self.scene/'ROBOT_REFERENCE.npz').exists():
            files.append(self.scene/'ROBOT_REFERENCE.npz')
        files += [Path(v) for v in self.additional_original_inputs.values()]
        if not {p.resolve() for p in files} <= {Path(p).resolve() for p in record['input_sha256']}:
            raise ValueError('Original preparation omits required immutable inputs')
        for path,signature in record['input_sha256'].items():
            if sha(path)!=signature:raise ValueError('Original annotated input changed: '+path)
        with np.load(self.motion_path,allow_pickle=False) as z:self.motion={k:z[k] for k in z.files}
        with np.load(self.geometry_path,allow_pickle=False) as z:self.geometry={k:z[k] for k in z.files}
        if not {'source_time_s','source_nominal_fps','world_from_source','object_ids','object_transforms'}<=set(self.motion):
            raise ValueError('New dataset adapters require an explicit metric source frame and original clock')
        clock=source_times(self.motion);world_from_source(self.motion);nominal_fps(self.motion)
        ids=list(map(str,self.motion['object_ids']))
        if len(set(ids))!=len(ids) or set(ids)!=set(self.meshes):
            raise ValueError('Every original tracked object requires its own bound asset')
        transforms=self.motion['object_transforms']
        if transforms.shape!=(len(clock),len(ids),4,4) or not np.isfinite(transforms).all():
            raise ValueError('Complete original object transforms are required')
        rotations=transforms[...,:3,:3]
        if (not np.allclose(transforms[...,3,:],[0,0,0,1],atol=1e-7)
                or not np.allclose(np.swapaxes(rotations,-1,-2)@rotations,np.eye(3),atol=1e-5)
                or not np.allclose(np.linalg.det(rotations),1,atol=1e-5)):
            raise ValueError('Original object transformations must be rigid and metric')
        for side in ('left','right'):
            if self.geometry.get(side+'_joints',np.empty(0)).shape!=(len(clock),21,3):
                raise ValueError('Both named hand axes must be represented, with missing hands explicitly NaN')
            if side in self.active_hands:
                if not np.isfinite(self.geometry[side+'_joints']).all():
                    raise ValueError('An active original hand has missing joints')
            elif not np.isnan(self.geometry[side+'_joints']).all():
                raise ValueError('An unobserved hand must not become a fabricated human trajectory')
        self.context=json.loads(self.context_path.read_text())
        if self.context.get('source_id')!=self.original_source_id or self.context.get('dataset')!=self.dataset:
            raise ValueError('Original source context identity mismatch')
        if self.context.get('active_hands')!=self.active_hands:
            raise ValueError('Original hand role differs from the prepared hand scope')
        self.split=self.context['split'];self.label_provenance=self.context['label_provenance']
        self.official_semantics=self.context['official_semantics']
        if type(self.official_semantics) is not bool:raise ValueError('Declare original semantic availability')
        self.semantics_format='explicit_source_intervals'
        self.stages=self.context['stages'];self.scope=self.context['scope']
        if not self.stages or len({s['segment_id'] for s in self.stages})!=len(self.stages):
            raise ValueError('Explicit nonempty source intervals required')
        expected_scope=dict(kind='complete_parent',start_s=0.,end_s=float(clock[-1]),
            parent_duration_s=float(clock[-1]),segment_ids=[s['segment_id'] for s in self.stages],
            through_segment=None,whole_parent=True,all_objects_preserved=True,
            source_reset_count=0,official_semantics=self.official_semantics)
        if self.scope!=expected_scope:raise ValueError('Original source scope must preserve the entire recording')
        from .annotated_scope_projection import INPUT, check_scope_projection
        if projection := self.additional_original_inputs.get(INPUT):
            self.stages, self.physical_scope_projection = check_scope_projection(projection, self, record['input_sha256'])
            self.scope = dict(self.scope, all_objects_preserved=False,
                              physical_scope_projection=self.physical_scope_projection)
        # Official role annotations can name an instance absent from the original
        # release's tracked geometry (e.g. an annotated spare piece). Preserve
        # the original labels and explicitly expose the missing availability;
        # never infer an alias, make a motion track or silently drop its role.
        self.untracked_official_annotations = []
        for stage in self.stages:
            lo,hi=stage['source_start_s'],stage['source_end_s']
            # Original half-open annotation endpoints may extend past the last
            # sampled instant. Retain them, but require actual source overlap.
            if not np.isfinite([lo,hi]).all() or not max(0.,lo)<min(float(clock[-1]),hi):
                raise ValueError('Source interval does not overlap the original recording')
            for side,interval in stage['role_intervals_source_s'].items():
                if side not in {'left','right'}:raise ValueError('Unknown source hand role')
                if interval is not None and (side not in self.active_hands or not lo<=interval[0]<interval[1]<=hi):
                    raise ValueError('Source hand interval contradicts source scope')
            annotation=stage['annotation']
            missing = {key: sorted(set(annotation.get(key) or []) - set(ids))
                       for key in ('obj_list','obj_list_lh','obj_list_rh')}
            missing = {key: values for key, values in missing.items() if values}
            if missing:
                released = self.additional_original_inputs.get('ORIGINAL_SOURCE.json')
                original_gt = self.additional_original_inputs.get('ORIGINAL_GT.json')
                raw_segments = {item['segment_id']: item for item in self.context.get('segments', [])}
                segment = raw_segments.get(stage['segment_id'], {})
                absent = {oid for values in missing.values() for oid in values}
                if (self.dataset != 'OakInk2' or not self.official_semantics or not released
                        or not original_gt or segment.get('annotation') != annotation
                        or absent & set(self.context.get('objects', {}))):
                    raise ValueError('Source interval refers to an absent object')
                release_receipt = json.loads(Path(released).read_bytes())
                gt_receipt = json.loads(Path(original_gt).read_bytes())
                if (release_receipt.get('schema') != 'oakink2-remote-source-v1'
                        or release_receipt.get('source') != self.original_source_id
                        or gt_receipt.get('source') != self.original_source_id
                        or not self.context.get('raw_sha256')
                        or release_receipt.get('annotation_sha256') != self.context['raw_sha256']
                        or gt_receipt.get('sha256') != self.context['raw_sha256']):
                    raise ValueError('Missing official annotation identity has no bound original source')
                self.untracked_official_annotations.append({
                    'segment_id': stage['segment_id'], 'missing_tracked_identities': missing,
                    'authority': 'Original official role; physical track unavailable; no alias or motion inferred',
                })
        self.selection=dict(task_target=self.context['task_target'],official_split=self.split)
        self.screen=None;self.kinematic_parent=None;self.kinematic_files=[]
        self.admission=json.loads(self.admission_file.read_text())
        # Legacy robot initialization/temporal screening is preserved evidence,
        # not geometry qualification. Exact source/asset/state bindings follow;
        # common publication separately inspects source kinematics.
        if self.admission.get('task_results_consulted') is not False:
            raise ValueError('Original scene preparation must remain independent of task outcomes')
        expected={'source_motion_sha256':self.motion_path,'human_geometry_sha256':self.geometry_path,
            'source_context_sha256':self.context_path,'physical_model_sha256':self.scene/'model.mjb',
            'initial_state_sha256':self.scene/'INITIALIZATION.npz'}
        if any(self.admission.get(k)!=sha(p) for k,p in expected.items()):
            raise ValueError('Source or physical preparation changed after initialization')
        if self.admission.get('source_meshes_sha256')!={k:sha(p) for k,p in self.meshes.items()}:
            raise ValueError('Prepared object geometry differs from its original asset binding')
        self.information_inventory=dict(
            basis='Actual bound files and numeric arrays, not dataset name',
            original_object_motion=dict(available=True,objects=ids,frames=len(clock),
                source=str(self.motion_path),sha256=sha(self.motion_path)),
            original_hand_geometry=dict(available=True,active_hands=self.active_hands,
                source=str(self.geometry_path),sha256=sha(self.geometry_path)),
            original_mano_parameters={side:all({'left':'lh','right':'rh'}[side]+suffix in self.motion
                for suffix in ('__pose_coeffs','__betas','__tsl')) for side in self.active_hands},
            original_camera_calibration=dict(available='camera.npz' in self.additional_original_inputs,
                source=self.additional_original_inputs.get('camera.npz')),
            source_clock=dict(explicit=True,nominal_fps=nominal_fps(self.motion),
                duration_s=float(clock[-1]),world_transform_explicit=True),
            original_assets=dict(available=True,object_ids=ids),
            prepared_geometry_ik=dict(available=True,scene=str(self.scene),physical_execution_verified=False),
            source_semantics=dict(available=self.official_semantics,provenance=self.label_provenance,
                **({'untracked_official_annotations': self.untracked_official_annotations}
                   if self.untracked_official_annotations else {})),
            observation_media_checked_by='The common stage_source observation manifest binding')
