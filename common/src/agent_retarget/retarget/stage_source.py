"""Typed stage inputs: provided human reference or attributed visual estimates.

Provided data uses the existing dataset/scene adapter, never an invented RGB-D
bundle. Only the host supplies paths. Numerical outputs and evaluator answers
are not accepted as human-reference inputs.
"""
from pathlib import Path
import json
import numpy as np

from agent_retarget.common import digest, dump, verified_digest
from .source_bundle import PreparedSource, open_provided_source, tracked_scene_bindings


SCHEMA = 'dex-provided-stage-source-v1'
INTENT = 'dex-provided-source-intent-v1'
SCENE_FILES = ('CANONICAL_SOURCE.npz','scene.xml', 'model.mjb', 'INITIALIZATION.npz', 'INITIALIZATION.json',
    'BINDINGS.json', 'BACKGROUND_BINDINGS.json', 'ASSETS.json', 'ASSET_CAPABILITIES.json', 'SUPPORTS.json',
    'RECONSTRUCTED_BACKGROUND.json', 'COLLISION_PROVIDER.json', 'ROBOT_REFERENCE.npz',
    'PREPARATION.json', 'ARENA_GROUND.json')


def receipt(folder):
    folder = Path(folder)
    paths = [folder/name for name in ('SOURCE.json', 'BUNDLE.json') if (folder/name).is_file()]
    if len(paths) != 1:
        raise ValueError('One explicit source type is required, without mixed source receipts')
    return paths[0], json.loads(paths[0].read_text())


def bind_provided(spec, output, manifest, *, camera_handoff=None, publish_camera=False):
    if 'active_hands' not in spec:
        raise ValueError('Provided input needs the exact frozen source, screening and permitted hand set')
    sides = spec['active_hands']
    if not sides or len(set(sides)) != len(sides) or not set(sides) <= {'left', 'right'}:
        raise ValueError('Invalid provided hand scope')
    source = open_provided_source({k:v for k,v in spec.items() if k!='active_hands'})
    if hasattr(source,'active_hands') and source.active_hands != sides:
        raise ValueError('Provided hand scope must preserve the original annotated hand set')
    sample = source.sample()
    for side in sides:
        joints = sample['hand_joints_world_m'][:, ['left', 'right'].index(side)]
        if not np.isfinite(joints).all():
            raise ValueError('Provided hand reference is incomplete; do not invent missing observations')
    from agent_retarget.rgbd.observations import load as load_observations
    manifest = Path(manifest).resolve()
    observed = load_observations(manifest)
    if observed['sequence_id'] not in {source.key, source.original_source_id}:
        raise ValueError('Original video must explicitly identify the same provided source')
    clock = np.asarray([r['source_time_s'] for r in observed['frames']])
    interval=observed.get('source_interval_s',clock[[0,-1]])
    if not np.allclose(interval, sample['source_time_s'][[0, -1]], atol=1e-7, rtol=0):
        raise ValueError('Original video and provided reference must cover the same complete source interval')
    paths = [source.manifest, source.motion_path, source.geometry_path, source.context_path,
             source.admission_file, manifest]
    if 'time_results' in spec:paths.append(Path(spec['time_results'])/'COHORT.json')
    paths += list(source.meshes.values())
    paths += [source.scene/name for name in SCENE_FILES if (source.scene/name).is_file()]
    paths += getattr(source,'kinematic_files',[])
    extra = dict(getattr(source,'additional_original_inputs',{}))
    paths += [Path(path) for path in extra.values()]
    if source.dataset == 'OakInk2':
        for name in ('camera.npz', 'camera.json', 'HAND_GEOMETRY_AUDIT.json', 'AUDIT.json', 'primitives.json'):
            path = source.motion_path.parent/name
            if path.is_file():
                paths.append(path); extra[name] = str(path.resolve())
    rgb_provenance = manifest.parent/'SOURCE_RGB.json'
    if rgb_provenance.is_file():
        original_rgb = json.loads(rgb_provenance.read_text())
        if (original_rgb.get('source_id') != source.original_source_id or
                original_rgb.get('manifest_sha256') != digest(manifest) or
                original_rgb.get('original_rgb') is not True):
            raise ValueError('Original RGB provenance belongs to another provided source')
        for path, signature in original_rgb['input_sha256'].items():
            if digest(path) != signature:
                raise ValueError('Original RGB/calibration input changed')
        paths += [rgb_provenance] + [Path(p) for p in original_rgb['input_sha256']]
    record = dict(schema=SCHEMA, source_kind='provided_human_reference', provider=spec,
        active_hands=sides, source_manifest=str(manifest), scene=str(source.scene.resolve()),
        label_provenance=source.label_provenance, official_semantics=source.official_semantics,
        object_ids=sample['object_ids'], source_duration_s=source.duration,
        observed_rgb_interval_s=clock[[0,-1]].tolist(),
        source_frame_count=len(sample['source_time_s']),
        additional_original_inputs=extra,
        hand_reference_origin='Dataset hand geometry; original motion and MANO/FK provenance remain bound',
        hand_reference_used_for=['Original robot IK reference', 'Source fingertip-to-object objective'],
        generation_inputs='Protocol-provided human motion, object geometry and frozen scene/initialization',
        evaluation_truth_loaded=False, solved_robot_controls_loaded=False,
        input_sha256={str(Path(p).resolve()): digest(p) for p in paths})
    if hasattr(source,'information_inventory'):
        record['information_inventory']=source.information_inventory
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    if camera_handoff or publish_camera:
        from .camera_handoff import publish, verify
        if camera_handoff is None:
            camera_handoff = publish(source, manifest, extra, output/'CALIBRATED_CAMERA.json')
        if camera_handoff:
            descriptor, evidence = verify(camera_handoff, source, manifest, extra)
            extra['remote_camera_binding.json'] = str(descriptor)
            record['calibrated_camera_handoff'] = camera_handoff
            record['input_sha256'].update(evidence['input_sha256'])
            record['input_sha256'][str(descriptor)] = camera_handoff['sha256']
    dump(output/'SOURCE.json', record)
    return load(output)


class ProvidedSource(PreparedSource):
    def __init__(self, folder):
        self.bundle = Path(folder).resolve()
        record = json.loads((self.bundle/'SOURCE.json').read_text())
        if (record.get('schema') != SCHEMA or record.get('source_kind') != 'provided_human_reference'
                or record.get('evaluation_truth_loaded') is not False
                or record.get('solved_robot_controls_loaded') is not False):
            raise ValueError('Only explicitly permitted original human references are accepted')
        self.record = record
        self.verify_inputs()
        spec = record['provider']
        source=open_provided_source({k:v for k,v in spec.items() if k!='active_hands'})
        self.__dict__.update(source.__dict__)
        self.active_hands = list(record['active_hands'])
        if self.scene.resolve(strict=True) != Path(record['scene']).resolve(strict=True) or list(map(str, self.motion['object_ids'])) != record['object_ids']:
            raise ValueError('Provided reference scene or object scope changed')

    def verify_inputs(self):
        for path, signature in self.record['input_sha256'].items():
            if verified_digest(path) != signature:
                raise ValueError('Provided source or frozen physical input changed')

    def bind_intent(self, output):
        """Expose permitted source annotations without inventing a model session."""
        self.verify_inputs()
        source=self.bundle/'SOURCE.json';manifest=Path(self.record['source_manifest'])
        output=Path(output).resolve()
        if output.exists():raise ValueError('Provided intent is an immutable stage input')
        dump(output,dict(schema=INTENT,stage='reference.provided_semantics',status='source_bound',
            source_receipt=str(source),source_receipt_sha256=digest(source),
            source_manifest=str(manifest),source_manifest_sha256=digest(manifest),
            source_kind='provided_human_reference',model_calls=0,original_images_inspected=False,
            label_provenance=self.label_provenance,official_semantics=self.official_semantics,
            value=_provided_intent_value(self),
            input_sha256={**self.record['input_sha256'],str(source):digest(source)}))
        return output

    def open_original_dataset(self):
        """Resolve the registered original RGB, annotations and assets beyond preview frames."""
        from agent_retarget.oakink2_handoff import open_original
        path=self.record['additional_original_inputs'].get('ORIGINAL_SOURCE.json')
        if not path or digest(path)!=self.record['input_sha256'].get(path):
            raise ValueError('No verified portable dataset binding in this source handoff')
        binding=json.loads(Path(path).read_text())
        if (self.dataset!='OakInk2' or binding['source']!=self.original_source_id or
                binding['split']!=self.context['split'] or binding['source_frames']!=len(self.motion['frame_ids'])):
            raise ValueError('Portable original source and provided demonstration disagree')
        return open_original(binding)

    def inspect_reference(self, indices):
        """Expose permitted original demonstration data, separate from robot IK."""
        self.verify_inputs()
        sample = self.sample(); count = len(sample['source_time_s'])
        if (not indices or len(indices)>8 or len(indices)!=len(set(indices)) or
                any(type(i) is not int or not 0<=i<count for i in indices)):
            raise ValueError('Request at most eight distinct original motion array indices')
        camera = None
        camera_path = Path(self.record['additional_original_inputs'].get('camera.npz',self.motion_path.parent/'camera.npz'))
        if camera_path.is_file() and (self.dataset == 'OakInk2' or 'camera.npz' in self.record['additional_original_inputs']):
            with np.load(camera_path, allow_pickle=False) as z:
                camera = {k:z[k].copy() for k in z.files}
        per_frame_camera = camera is not None and 'motion_array_indices' not in camera
        if per_frame_camera:
            # OakInk-Image records the actually available camera at every
            # annotated frame, rather than OakInk2's sparse multi-view rows.
            # Match the original identities/clock; never interpolate a camera
            # or silently interpret one archive layout as the other.
            required = {'frame_ids', 'source_time_s', 'camera_ids', 'intrinsics', 'world_to_camera'}
            if self.dataset != 'OakInk1-Image-v2.1' or not required <= set(camera):
                raise ValueError('Unsupported original camera archive layout')
            from .oakink1 import CAMERAS
            if (not np.array_equal(camera['frame_ids'], self.motion['frame_ids'])
                    or not np.array_equal(camera['source_time_s'], sample['source_time_s'])
                    or camera['camera_ids'].shape != (count,)
                    or camera['camera_ids'].dtype.kind not in 'iu'
                    or np.any(camera['camera_ids'] < 0) or np.any(camera['camera_ids'] >= len(CAMERAS))
                    or camera['intrinsics'].shape != (count, 3, 3)
                    or camera['world_to_camera'].shape != (count, 4, 4)
                    or not np.isfinite(camera['intrinsics']).all()
                    or not np.isfinite(camera['world_to_camera']).all()):
                raise ValueError('Original per-frame camera and motion indexing differ')
        rows = []
        for i in indices:
            row = dict(motion_array_index=i,
                source_frame_id=int(self.motion['frame_ids'][i]) if 'frame_ids' in self.motion else None,
                source_time_s=float(sample['source_time_s'][i]),
                hand_joints_original_world_m={s:sample['hand_joints_world_m'][i,['left','right'].index(s)].tolist()
                    for s in self.active_hands},
                object_transforms_original_world={oid:sample['object_transforms'][i,j].tolist()
                    for j,oid in enumerate(sample['object_ids'])},
                original_camera_at_exact_motion_frame=None)
            if per_frame_camera:
                name = CAMERAS[int(camera['camera_ids'][i])]
                row['original_camera_at_exact_motion_frame'] = {name: dict(
                    intrinsics=camera['intrinsics'][i].tolist(),
                    extrinsics_original_dataset=camera['world_to_camera'][i].tolist())}
            elif camera is not None:
                match=np.flatnonzero(camera['motion_array_indices']==i)
                if len(match):
                    j=int(match[0])
                    row['original_camera_at_exact_motion_frame']={str(name):dict(
                        intrinsics=camera['intrinsics'][j,k].tolist(),
                        extrinsics_original_dataset=camera['extrinsics'][j,k].tolist())
                        for k,name in enumerate(camera['camera_names'])}
            rows.append(row)
        from agent_retarget.scene_init.source import world_from_source
        return dict(reference_kind='Immutable protocol-provided human demonstration',
            original_motion_frames=count, samples=rows,
            coordinates='Original dataset world, metres; the supplied rigid transform is applied once for simulation',
            simulation_world_from_original_world=world_from_source(self.motion).tolist(),
            camera_time_policy=('Original annotated-frame camera, including actual camera changes; no interpolation'
                if per_frame_camera else 'Original sparse image frames only; missing exact-frame calibration is not synthesized'),
            original_mano_parameters_preserved=all({'left':'lh','right':'rh'}[s]+'__pose_coeffs' in self.motion for s in self.active_hands),
            robot_ik_is_not_human_ground_truth=True, execution_or_evaluator_data=False)

    def prepare_parent(self, folder):
        self.verify_inputs()
        parent = super().prepare_parent(folder)
        # Native assets may list their base before their moving component;
        # source motion has its own immutable object-axis order. Keep body
        # identities and model unchanged and align metadata to that source axis.
        bindings_path = parent/'BINDINGS.json'
        original_bindings = json.loads(bindings_path.read_text())
        ids = self.record['object_ids']
        ordered,background = tracked_scene_bindings(parent,original_bindings,ids)
        original_hash = digest(bindings_path)
        dump(bindings_path, ordered)
        if background:dump(parent/'BACKGROUND_BINDINGS.json',background)
        from agent_retarget.scene_init.bindings import verify_binding_projection
        projection = verify_binding_projection(self.scene, parent, ids)
        dump(parent/'BINDING_ORDER.json', dict(binding_projection=projection,
            original_scene_bindings_sha256=original_hash,
            source_order=ids, original_scene_order=[b['object_id'] for b in original_bindings],
            registered_background_order=[b['object_id'] for b in background],
            background_is_evaluation_target=False,
            bindings_sha256=digest(bindings_path), physical_model_modified=False,
            named_body_bindings_modified=False))
        self.verify_prepared(parent)
        p = parent/'protocol.json'; record = json.loads(p.read_text())
        record.update(input_condition='provided_human_reference',
            evaluation_reference_kind='immutable_original_human_reference',
            bindings_sha256=digest(bindings_path),
            original_scene_bindings_sha256=original_hash,
            stage_source_sha256=digest(self.bundle/'SOURCE.json'))
        dump(p, record)
        return parent

    def verify_prepared(self, parent):
        self.verify_inputs(); parent = Path(parent)
        if digest(parent/'model.mjb') != digest(self.scene/'model.mjb'):
            raise ValueError('Provided physical model changed')
        if not (parent/'reference.npz').is_file():
            return dict(source_receipt_sha256=digest(self.bundle/'SOURCE.json'),
                original_reference_reused=True,robot_proposal_owner='retarget',robot_proposal_available=False)
        with np.load(parent/'reference.npz', allow_pickle=False) as z:
            raw = {k: z[k] for k in z.files}
        return self.validate_truth(raw, json.loads((parent/'BINDINGS.json').read_text()),
            json.loads((parent/'stages.json').read_text()), json.loads((parent/'source_scope.json').read_text()))


def _provided_intent_value(source):
    """A lossless annotation projection, separate from observed image evidence.

    Intervals are intersected with the complete recording domain, not used to
    crop the task. Original boundaries and annotations remain attached.
    Contact-only labels never acquire invented functional semantics.
    """
    duration=source.duration
    intervals=[]
    if source.official_semantics:
        for stage in source.stages:
            lo,hi=float(stage['source_start_s']),float(stage['source_end_s'])
            start,end=max(0.,lo),min(duration,hi)
            if not (np.isfinite([lo,hi]).all() and hi>lo and end>start):
                raise ValueError('Original semantic stage lies outside its complete source recording')
            description=stage.get('description',{}).get('seg_desc') or stage['annotation'].get('primitive')
            if not isinstance(description,str) or not description.strip():
                raise ValueError('Original semantic stage has no supplied description')
            roles=stage.get('role_intervals_source_s',{})
            intervals.append(dict(start_s=start,end_s=end,description=description,
                hands=[side for side in source.active_hands if roles.get(side) is not None],
                segment_id=stage['segment_id'],original_annotation=stage['annotation'],
                original_interval_s=[lo,hi],role_intervals_source_s=roles,
                evidence_origin='Protocol-provided original annotation; not a model image finding'))
    else:
        # HOT3D contact labels still condition the numerical reference through
        # the original adapter. They are not a list of functional operations.
        intervals=[dict(start_s=0.,end_s=duration,
            description=source.selection.get('task_target') or 'Reproduce the original interaction; functional semantics unavailable.',
            hands=list(source.active_hands),
            evidence_origin='Supplied task prompt over the full recording; operation semantics unverified')]
    if not intervals:raise ValueError('Provided input has no declared task interval')
    return dict(intervals=intervals,
        objects=[dict(object_id=str(uid),origin='Protocol-provided original object identity; no estimated image box')
            for uid in source.motion['object_ids']],
        source_interval_s=[0.,duration],original_images_inspected=False,
        official_semantics=source.official_semantics,label_provenance=source.label_provenance,
        unresolved=[] if source.official_semantics else ['Functional operation semantics are not supplied.'],
        next_perception_steps=[])


def read_intent(manifest, observation, *, provided_source=None):
    """Admit a real visual session or source-bound provided annotation input.

    Native annotations are available only on the explicit rich-input route.
    Their presence never certifies visible fidelity or physical/task success.
    """
    manifest,observation=Path(manifest).resolve(),Path(observation).resolve()
    original=json.loads(observation.read_text())
    hashes={str(manifest):digest(manifest),str(observation):digest(observation)}
    if original.get('schema')==INTENT:
        if provided_source is None:raise ValueError('Provided annotations require explicit original-reference inputs')
        source=load(provided_source)
        if not isinstance(source,ProvidedSource):raise ValueError('Estimated trajectories cannot supply original annotations')
        if (original.get('stage')!='reference.provided_semantics' or original.get('status')!='source_bound'
                or original.get('source_kind')!='provided_human_reference' or original.get('model_calls')!=0
                or original.get('original_images_inspected') is not False
                or original.get('official_semantics')!=source.official_semantics
                or original.get('label_provenance')!=source.label_provenance
                or original['source_receipt_sha256']!=digest(source.bundle/'SOURCE.json')
                or original['source_manifest_sha256']!=digest(manifest)
                or source.record['source_manifest']!=str(manifest)
                or original['value']!=_provided_intent_value(source)):
            raise ValueError('Provided intent differs from its original source or claims an invented observation')
        required={str(Path(original['source_receipt']).resolve())}|set(source.record['input_sha256'])
        if not required<=set(original['input_sha256']):raise ValueError('Provided intent omits original input bindings')
        if original['input_sha256'][str(Path(original['source_receipt']).resolve())]!=original['source_receipt_sha256']:
            raise ValueError('Provided intent receipt differs from its bound original source')
        hashes.update(original['input_sha256'])
        kind='provided_annotations'
    else:
        if original.get('stage')!='reference.observation' or original.get('status')!='stage_complete':
            raise ValueError('A real completed observation session is required for visual hypotheses')
        binding=observation.parent.parent/'tools/INPUT_BINDING.json'
        if json.loads(binding.read_text())['manifest_sha256']!=digest(manifest):
            raise ValueError('Source observation belongs to another video')
        hashes[str(binding)]=digest(binding)
        kind='visual_observation_hypothesis'
    if any(digest(p)!=h for p,h in hashes.items()):raise ValueError('Read-only source intent inputs changed')
    return dict(original,intent_kind=kind,evidence_input_sha256=hashes)


def load(folder):
    folder = Path(folder)
    if folder.name in ('SOURCE.json', 'BUNDLE.json') and folder.is_file():
        folder = folder.parent
    path, _ = receipt(folder)
    if path.name == 'SOURCE.json':
        return ProvidedSource(folder)
    from agent_retarget.rgbd.estimated_sim_source import EstimatedSimSource
    return EstimatedSimSource(folder)



def inspect_source_reference(adapter, indices):
    """Read the published source fields without turning estimates into GT."""
    if hasattr(adapter,'inspect_reference'):
        return adapter.inspect_reference(indices)
    sample=adapter.sample();clock=sample['source_time_s'];count=len(clock)
    if (not indices or len(indices)>8 or len(indices)!=len(set(indices))
            or any(type(i) is not int or not 0<=i<count for i in indices)):
        raise ValueError('Request at most eight valid source reference indices')
    return dict(reference_kind='Attributed estimated generation reference, not GT',
        source_receipt_sha256=digest(adapter.bundle/'BUNDLE.json'),source_frames=count,
        read_only_published_reference=True,robot_ik_is_not_human_ground_truth=True,
        samples=[dict(source_array_index=i,source_time_s=float(clock[i]),
            hand_joints_world_m={side:sample['hand_joints_world_m'][i,['left','right'].index(side)].tolist()
                for side in adapter.active_hands},
            object_transforms_world={oid:sample['object_transforms'][i,j].tolist()
                for j,oid in enumerate(sample['object_ids'])}) for i in indices])


def verify_scene(folder, scene, parent=None):
    path, record = receipt(folder)
    if record.get('given_original_initialization'):
        from agent_retarget.rgbd.estimated_sim_source import EstimatedSimSource
        from agent_retarget.rua.original_initialization import verify
        source=EstimatedSimSource(folder)
        if Path(scene).resolve()!=source.observed_scene.resolve():
            raise ValueError('Given original initialized scene identity changed')
        supplied=verify(record['given_original_initialization']['path'])
        target=Path(parent) if parent is not None else source.scene
        for name in ('model.mjb','INITIALIZATION.npz'):
            if digest(target/name)!=supplied['files'][name]:
                raise ValueError('Given original initialized scene changed: '+name)
        return
    if path.name == 'SOURCE.json':
        source = ProvidedSource(folder)
        if Path(scene).resolve() != source.scene.resolve():
            raise ValueError('Provided scene identity changed')
        if parent is not None:
            source.verify_prepared(parent)
        return
    from agent_retarget.rgbd.scene_geometry import validate_scene
    validate_scene(scene)
    if json.loads(Path(scene).read_text()).get('geometry_family') == 'measured_planar_patches':
        from agent_retarget.rgbd.scene_geometry import verify_plane_use
        if not verify_plane_use(scene):
            raise ValueError('A measured patch requires a source-bound horizontal support decision or a completed functional structure')
