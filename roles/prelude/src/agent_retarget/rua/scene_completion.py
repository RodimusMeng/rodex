"""RUA1 scene completion through existing observed/numerical stage tools.

Review remains read-only. A separate builder context may create estimated
passive context and publish a new upstream identity; it cannot edit supplied
object targets, robot controls, physics, thresholds, or the released library.
"""
from pathlib import Path
from .prelude_scene_scope import AUXILIARY_REFINEMENT
import hashlib,json,re,time
import numpy as np
from agent_retarget.common import digest,dump,verified_digest
from .program import Tool,ToolFeedbackError
from .observe import obj
from .perception import run_provider,provider_files
from agent_retarget.rgbd.observation_tools import ObservationTools


def model_allocation(config):
    """Declared task allocation; independent reviews retain their own cap four.

    The legacy four-call workflow is unchanged unless a host explicitly binds
    a new startup allocation. A directory or continuation grants no allowance.
    """
    roles=config.get('model_allocation')
    if roles is None:return None
    caps=dict(initial_review=4,builder=8,revised_review=4)
    if set(roles)!=set(caps) or any(type(roles[k]) is not int or not 1<=roles[k]<=caps[k] for k in caps):
        raise ValueError('Explicit initial-review/builder/revised-review allocation must fit 4/8/4')
    total=sum(roles.values())
    if config.get('model_call_limit',total)!=total:raise ValueError('Workflow call limit must equal its declared role allocations')
    return dict(roles)


def numerical_request(config,fixed,operation,arguments,folder,*,vision=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);request=folder/'REQUEST.json'
    dump(request,dict(operation=operation,arguments=arguments))
    return run_provider('scene_numeric',dict(python=config['vision_python'] if vision else config['numerical_python']),folder,
        'agent_retarget.scene_init.context_tools',['--request',request],{**fixed,str(request):digest(request)},timeout_s=config['limits']['provider_wall_s'])


def geometry_audit(source_bundle,config,prepared,folder,fixed,*,plan=None):
    profile=config.get('collision_fidelity_profile')
    if profile is None:raise ToolFeedbackError('Bind the source-fidelity engineering profile before numerical reconstruction acceptance')
    folder=Path(folder)
    prepared = Path(prepared).resolve(strict=True)
    compiled_files = {str(prepared/name):digest(prepared/name)
                      for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json')}
    arguments = dict(source_bundle=str(source_bundle), profile=profile, output=str(folder),
                     prepared=str(prepared), compiled_files=compiled_files)
    fixed = {**fixed, **compiled_files}
    if plan and plan.get('source_task_card'):
        card = plan['source_task_card']
        manifest = plan['manifest']
        arguments.update(source_task_card=card, manifest=manifest)
        fixed = {**fixed, card['path']: card['sha256'], manifest: plan['input_sha256'][manifest]}
    from .scene_geometry_checkpoint import measured_geometry
    return measured_geometry(config, fixed, arguments, folder, numerical_request)


def _verified_scene_delivery(work,handle,*,require_numeric=False):
    """Read actual bound delivery evidence; never synthesize a model verdict."""
    work.verify();row=work.scenes.get(handle)
    if row is None or row.get('review') is None:return None
    review_path=Path(row['review']);revision_path=Path(row['revision'])
    if digest(review_path)!=row['review_sha256'] or digest(revision_path)!=row['sha256']:
        raise ValueError('Completed scene/review identity changed')
    review=json.loads(review_path.read_text())
    if review.get('status')!='stage_complete' or review.get('passed') is not True:return None
    revision=json.loads(revision_path.read_text());handoff=Path(revision['handoff'])
    from agent_retarget.retarget.upstream import load
    record,_=load(handoff);prepared=Path(record['prepared'])
    if record.get('scene_review')!=str(review_path) or record.get('scene_coverage_passed') is not True:
        raise ValueError('Completed scene handoff does not bind its actual independent review')
    bound=review['input_sha256']
    names = ['model.mjb','INITIALIZATION.npz','BINDINGS.json','protocol.json']
    if (prepared/'reference.npz').is_file():
        names.append('reference.npz')
    for name in names:
        path=prepared/name
        if bound.get(str(path))!=digest(path):raise ValueError('Independent scene review belongs to another prepared input')
    reviewed_plan=Path(row['reviewed_reference_plan']);plan=json.loads(reviewed_plan.read_text())
    expected=dict(path=str(review_path),sha256=digest(review_path))
    if plan.get('scene_review',{}).get('cached_review')!=expected or plan['input_sha256'].get(str(review_path))!=expected['sha256']:
        raise ValueError('Reviewed reference plan does not bind the actual positive review')
    from .prelude_scene_owner import KIND, verify_decision
    if review.get('scene_acceptance_kind') == KIND:
        verify_decision(review,prepared=prepared,manifest=record['manifest'],
                        source_card=record.get('source_task_card'))
        return dict(handoff=str(handoff),reference_plan=str(reviewed_plan),review=str(review_path),scene_handle=handle)
    if require_numeric:
        if review.get('inventory_complete') is not True:return None
        if review.get('scene_acceptance_kind') != 'prelude_owner_functional_acceptance':
            session=review_path.parent/'session/SESSION.json'
            if digest(session)!=review['session_sha256'] or json.loads(session.read_text()).get('status')!='stage_complete':
                raise ValueError('Historical scene review session changed or did not complete')
        ref=review.get('numerical_geometry_evidence')
        if not ref:return None
        path=Path(ref['path'])
        if digest(path)!=ref['sha256'] or bound.get(str(path))!=ref['sha256']:
            raise ValueError('Completed numerical geometry evidence changed')
        numeric=json.loads(path.read_text())
        from .scene_review import numerical_geometry_findings
        if numeric.get('dexagent'):
            from agent_retarget.scene_init.dexagent_admission import validate_installed_inputs
            validate_installed_inputs(numeric, prepared)
        if numeric.get('model_sha256')!=digest(prepared/'model.mjb'):return None
        findings = numerical_geometry_findings(numeric)
        from .prelude_functional_verifier import verify_review_delivery
        operation = None
        if review.get('functional_verifier_evidence'):
            from .prelude_semantic_handoff import SourceOperation
            operation = SourceOperation(record['source_task_card'], record['manifest'])
        if not verify_review_delivery(review, prepared, operation, numeric, findings, work.source.original_source_id):
            return None
    return dict(handoff=str(handoff),reference_plan=str(reviewed_plan),review=str(review_path),scene_handle=handle)


def _owner_request_matches(review, request):
    """Only a verdict issued for this model input can implicitly select a scene."""
    ref = review.get('owner')
    if not isinstance(ref,dict) or not ref.get('path') or not ref.get('sha256'):
        return False
    path = Path(request).resolve()
    return ref['path'] == str(path) and ref['sha256'] == digest(path)


def _scene_terminal_result(work):
    # A negative/unfinished audit is not a complete geometry delivery. This
    # callback only consumes the one actual scene the existing workbench owns.
    if not work.scenes:return None
    if work.plan.get('prelude_raw_origin'):
        request=None
        for handle in reversed(work.scenes):
            row=work.scenes[handle]
            if not row.get('review'):
                continue
            from .prelude_delivery import read
            review=read(dict(path=row['review'],sha256=row['review_sha256']))
            if review.get('passed') is not True or not review.get('owner_signoff'):
                continue
            if request is None:request=work.model_request()
            if _owner_request_matches(review,request) and _verified_scene_delivery(work,handle):
                return dict(state='ready',scene_handle=handle,explanation='Read the original owner decision and exact bound delivery.')
        return None
    if len(work.scenes)>1 and not (work.cfg.get('functional_pair_order') or work.functional_continuation):return None
    handle=next(reversed(work.scenes))
    if _verified_scene_delivery(work,handle,require_numeric=True) is None:return None
    return dict(state='ready',scene_handle=handle,explanation='Host terminal result from the actual numerically qualified scene and bound independent positive review; not a new model answer or task-success claim.')


def scene_geometry_inputs(provided, prepared, source_card=None):
    from .case_workbench import compiled_inputs
    inputs = compiled_inputs(provided, prepared=prepared)
    current = {name: value for name, value in inputs.items()
               if name.startswith('object_') or name in ('compiled_model.mjb', 'compiled_INITIALIZATION.npz', 'geometry.npz')}
    bindings = Path(prepared)/'BINDINGS.json'
    if bindings.is_file():
        current['BINDINGS.json'] = bindings
    for name in ('CANONICAL_SOURCE.npz', 'ASSETS.json'):
        candidate = Path(prepared)/name
        if candidate.is_file():
            current[name] = candidate
    if source_card is not None:
        from .prelude_delivery import read

        current['task_card.json'] = source_card
        motion = read(source_card).get('source',{}).get('object_motion_gt')
        if isinstance(motion,dict) and motion.get('sha256') and motion.get('path'):
            from .prelude_delivery import bind
            if bind(motion['path'])=={k:motion[k] for k in ('path','sha256')}:
                current['motion.npz'] = {k:motion[k] for k in ('path','sha256')}
    return current


def scene_workbench_inputs(work, scene_handle):
    from .prelude_delivery import bind, read
    from .prelude_functional_verifier import TASK_INPUTS
    from .prelude_semantic_handoff import SourceOperation

    _, publication = work.current_installed_candidate(scene_handle)
    if publication is None:
        raise ToolFeedbackError('Choose a candidate with a compiled handoff.')
    prepared = Path(publication['prepared'])
    inputs = {}
    for name in (*TASK_INPUTS, 'ASSETS.json', 'SUPPORTS.json', 'INITIALIZATION.json', 'CANONICAL_SOURCE.npz', 'BACKGROUND_BINDINGS.json'):
        path = str((prepared/name).resolve())
        signature = publication['input_sha256'].get(path)
        if signature is not None:
            inputs[name] = dict(path=path, sha256=signature)
        elif name in TASK_INPUTS:
            raise ToolFeedbackError(f'The selected candidate has no sealed {name}.')
    operation = SourceOperation(publication['source_task_card'],publication['manifest'])
    inputs['task_card.json'] = operation.binding
    if bind(operation.binding['path']) != operation.binding:
        raise ToolFeedbackError('The selected candidate’s source task card changed.')
    source_motion = inputs.get('CANONICAL_SOURCE.npz')
    if source_motion is None:
        source = read(operation.binding).get('source', {}).get('object_motion_gt')
        if isinstance(source, dict) and source.get('path') and source.get('sha256'):
            expected = {key: source[key] for key in ('path', 'sha256')}
            if bind(expected['path']) == expected:
                source_motion = expected
    if source_motion is not None:
        inputs['prelude_source_motion.npz'] = source_motion
    # Canonical object motion stores world poses. Keep the raw source clock
    # and transform alongside the independently sealed human geometry.
    # The signed source card chooses the raw motion, not a filename guess.
    raw_motion = read(operation.binding).get('source', {}).get('object_motion_gt')
    if (isinstance(raw_motion, dict) and raw_motion.get('path') and raw_motion.get('sha256')
            and publication['input_sha256'].get(raw_motion['path']) == raw_motion['sha256']):
        motion = Path(raw_motion['path']).resolve()
        hand = str(motion.with_name('hand_geometry.npz'))
        if hand in publication['input_sha256']:
            inputs['prelude_source_hand_clock.npz'] = {k:raw_motion[k] for k in ('path','sha256')}
            inputs['prelude_source_hand_geometry.npz'] = dict(path=hand,sha256=publication['input_sha256'][hand])
    return inputs


def scene_reset_comparison(publication):
    """Read all three bound initialization states, without integrating."""
    from .prelude_delivery import bind, read
    import mujoco as mj
    from scipy.spatial.transform import Rotation
    from agent_retarget.retarget.reference_execution import initial_object_alignment
    from agent_retarget.scene_init.bindings import source_pose_observations
    from agent_retarget.scene_init.pipeline import transform_source
    prepared=Path(publication['prepared'])
    files={}
    for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json'):
        path=prepared/name
        witness=bind(path)
        if publication['input_sha256'].get(witness['path'])!=witness['sha256']:
            raise ToolFeedbackError('The selected scene reset evidence changed: '+name)
        files[name]=witness
    table=read(files['BINDINGS.json'])
    bindings=table if isinstance(table,list) else table['objects']
    bindings=[b for b in bindings if b.get('body_id') is not None and
              b.get('reference_scope')=='released_motion_track']
    if not bindings:
        return dict(status='no_reliable_tracked_body',model=files['model.mjb'],initialization=files['INITIALIZATION.npz'])
    m=mj.MjModel.from_binary_path(files['model.mjb']['path'])
    d=mj.MjData(m);states=('source_initial_state','settled_state','episode_initial_state')
    card=read(publication['source_task_card']) if publication.get('source_task_card') else {}
    source=card.get('source',{}).get('object_motion_gt')
    authority='compiled_source_reset'
    desired=None
    if isinstance(source,dict) and source.get('path') and source.get('sha256'):
        expected={k:source[k] for k in ('path','sha256')}
        if bind(source['path'])!=expected:
            raise ToolFeedbackError('The selected original object GT changed.')
        with np.load(source['path'],allow_pickle=False) as motion:
            if {'object_transforms','object_ids'}<=set(motion.files):
                _,poses=transform_source(motion)
                columns={str(oid):i for i,oid in enumerate(motion['object_ids'])}
                bindings=[row for row in bindings if row['object_id'] in columns]
                if bindings:
                    target=poses[0,[columns[b['object_id']]for b in bindings]]
                    quat=Rotation.from_matrix(target[:,:3,:3]).as_quat()
                    desired=np.column_stack((target[:,:3,3],quat[:,[3,0,1,2]]))
                    authority='original_released_object_gt'
    if not bindings:
        return dict(status='no_reliable_tracked_body',model=files['model.mjb'],initialization=files['INITIALIZATION.npz'])
    body_ids=[row['body_id']for row in bindings]
    rows={}
    with np.load(files['INITIALIZATION.npz']['path'],allow_pickle=False) as data:
        if not all(key in data for key in states):
            return dict(status='initialization_states_unavailable',model=files['model.mjb'],initialization=files['INITIALIZATION.npz'])
        for state in states:
            mj.mj_setState(m,d,data[state],mj.mjtState.mjSTATE_INTEGRATION)
            mj.mj_fwdPosition(m,d)
            if desired is None:
                desired=source_pose_observations(np.column_stack((d.xpos[body_ids],d.xquat[body_ids])),bindings)
            for item in initial_object_alignment(d,bindings,desired):
                rows.setdefault(item['object_id'],{})[state]=dict(
                    position_error_mm=round(item['position_error_m']*1000,4),
                    rotation_error_deg=round(float(np.degrees(item['rotation_error_rad'])),4))
    from .library_prelude_choices import measured_names
    return dict(status='measured',reference_authority=authority,model=files['model.mjb'],
                initialization=files['INITIALIZATION.npz'],objects=rows,
                model_names=measured_names(m,bindings))


def scene_reset_feedback(publication):
    try:
        return scene_reset_comparison(publication)
    except (OSError, KeyError, ValueError, ToolFeedbackError) as exc:
        # A diagnostic readout is not an additional scene installation gate.
        return dict(status='unavailable',reason=str(exc))


def scene_candidate_workbench_tool(work, receipt_file):
    """Mount a case-owned compiled snapshot on request using its publication digests."""
    from .prelude_delivery import dump, read
    from .scene_asset_patch import installed_author_source

    def mounted():
        return json.loads(receipt_file.read_bytes()) if receipt_file.is_file() else {}

    reset_cache={}

    def bind_candidate(scene_handle=None):
        if scene_handle is None:
            return dict(installed_scenes=list(work.scenes), returned_scene=getattr(work,'returned_scene_parent',None))
        handle, publication = work.current_installed_candidate(scene_handle)
        if publication is None:
            raise ToolFeedbackError('Choose a candidate with a compiled handoff.')
        prepared = Path(publication['prepared'])
        files = {}
        for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json','ASSETS.json','SUPPORTS.json','INITIALIZATION.json','CANONICAL_SOURCE.npz'):
            path = str((prepared/name).resolve())
            signature = publication['input_sha256'].get(path)
            if signature is not None:
                files[f'candidate_{handle}_{name}'] = dict(path=path,sha256=signature)
        author_code = []
        assets = files.get(f'candidate_{handle}_ASSETS.json')
        if assets:
            for index, (asset_id, asset) in enumerate(read(assets).items()):
                try:
                    code = installed_author_source(asset.get('asset_provenance', {}))
                except (KeyError, OSError, ValueError):
                    # A legacy code artifact may be absent. The compiled
                    # scene in the same mount remains available.
                    continue
                if code is not None:
                    name = f'candidate_{handle}_author_{index:03d}.py'
                    files[name] = code
                    author_code.append(dict(asset_id=asset_id, handle=name))
        previous = mounted()
        if any(previous.get(key) != row for key, row in files.items()):
            receipt_file.parent.mkdir(parents=True,exist_ok=True)
            dump(receipt_file, previous | files)
        key=tuple(files[f'candidate_{handle}_{name}']['sha256'] for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json'))
        if key not in reset_cache:
            if len(reset_cache)>=8:reset_cache.pop(next(iter(reset_cache)))
            reset_cache[key]=scene_reset_feedback(publication)
        return dict(scene_handle=handle, inputs=[dict(handle=key,mount_path='/inputs/'+key,sha256=row['sha256'])
                                               for key,row in files.items()], author_source=author_code,
                    reset_comparison=reset_cache[key])

    schema = obj({})
    schema['properties']['scene_handle'] = dict(type='string')
    return Tool('mount_scene_candidate', 'List previously installed candidates or bind the selected candidate’s exact '
        'MuJoCo model, reset and bindings in your workbench by scene_handle. Keep multiple candidates for direct '
        'comparison. The receipt includes source, settled and delivery pose differences for tracked objects. Use the returned handles in run_case_command and /inputs paths in the script.',
        bind_candidate,schema,dict(type='object')), mounted


class SceneCompletionTools:
    def __init__(self,plan_path,provided,initial_review,output,model_request,*,prior_model_calls=None,state_restoration=None,initial_review_source=None,owner_author_transport=False):
        self.plan_path=Path(plan_path).resolve();self.plan=json.loads(self.plan_path.read_text());self.cfg=self.plan['scene_completion'];self.source=provided
        self.root=Path(output).resolve();self.model_request=model_request
        self.owner_author_transport=owner_author_transport
        restoration=None
        if state_restoration is not None:
            restoration_path=Path(state_restoration).resolve();restoration=json.loads(restoration_path.read_text())
            if (restoration.get('kind')!='scene_completion_engineering_restoration'
                    or restoration.get('workspace')!=str(self.root)
                    or restoration.get('source_id')!=provided.original_source_id
                    or restoration.get('completed_tools_replayed') is not False
                    or restoration.get('original_answers_redrawn') is not False):
                raise ValueError('Explicit same-source, same-workspace engineering restoration required')
            for name,signature in restoration['input_sha256'].items():
                if digest(name)!=signature:raise ValueError('Immutable restoration input changed')
            snapshot=Path(restoration['snapshot'])
            if restoration['input_sha256'].get(str(snapshot))!=digest(snapshot):raise ValueError('Bind the immutable restored state snapshot')
            restoration=json.loads(snapshot.read_text())
            if not self.root.is_dir():raise ValueError('Restore the existing builder workspace; do not replay its tools')
        else:self.root.mkdir(parents=True,exist_ok=False)
        # Bind the existing exact camera to the source clock signed by this plan.
        from agent_retarget.retarget.source_observations import _camera_inputs
        extra=_camera_inputs(provided)
        clock=Path(self.plan['manifest']).parent/'SOURCE_CLOCK_RECEIPT.json'
        if not extra.get('remote_camera_binding.json') and extra.get('camera.npz') and str(clock) in self.plan.get('input_sha256',{}):
            camera=Path(extra['camera.npz'])
            if digest(clock)!=self.plan['input_sha256'][str(clock)]:
                raise ValueError('Changed source clock')
            proof=json.loads(clock.read_text())
            if proof['source']!=provided.original_source_id or proof['manifest_sha256']!=digest(self.plan['manifest']):
                raise ValueError('Scene camera belongs to a different source clock')
            binding=self.root/'REMOTE_CAMERA.json'
            fixed={str(camera):digest(camera),str(clock):digest(clock)}
            metadata=extra.get('camera.json')
            if metadata:
                metadata=str(Path(metadata).resolve())
                declared=provided.record.get('input_sha256',{}).get(metadata)
                if declared!=digest(metadata):
                    raise ValueError('Original local camera metadata is not bound to this source')
                fixed[metadata]=declared
            dump(binding,dict(source=provided.original_source_id,camera=str(camera),clock=str(clock),
                              camera_metadata=metadata,input_sha256=fixed))
            provided.additional_original_inputs={**extra,'remote_camera_binding.json':str(binding)}
        scene_only = getattr(provided,'admission',{}).get('scene_model_scope') == 'objects_only'
        required={'sam','numerical_python','vision_python','cache','read_only_caches','limits','input_sha256'}
        if not scene_only:
            required.add('robot_template')
        if not required<=set(self.cfg):raise ValueError('Explicit host scene-completion providers and budgets required')
        self.fixed={str(self.plan_path):digest(self.plan_path),**self.cfg['input_sha256']}
        if self.cfg.get('usdcraft_generation'):
            launcher=Path(self.cfg['usdcraft_generation']['command'][0]).resolve()
            if self.fixed.get(str(launcher))!=digest(launcher):
                raise ValueError('Bind the configured USDCraft launcher in scene-completion inputs')
            if owner_author_transport and __import__('os').environ.get('RODEX_PROFILE_DIR'):
                from agent_retarget.astra_client import formal_responses, load_config

                live_target=load_config().target()
                if not formal_responses(live_target):
                    raise ValueError('Owner asset authoring requires its admitted Responses route')
                release=Path(__file__).resolve().parents[3]
                replacement=release/'usdcraft_pair_provider'
                signature=digest(replacement)
                manifest=json.loads((release/'RELEASE_MANIFEST.json').read_bytes())
                if manifest['files'][replacement.name]['sha256']!=signature:
                    raise ValueError('The current released author launcher changed')
                author=dict(self.cfg['usdcraft_generation'],command=[str(replacement)],model=live_target['model'])
                self.cfg=dict(self.cfg,usdcraft_generation=author,
                              input_sha256={**self.cfg['input_sha256'],str(replacement):signature})
                self.plan['scene_completion']=self.cfg
                self.fixed[str(replacement)]=signature
        if not scene_only:
            template=str(Path(self.cfg['robot_template']).resolve())
            if not any(str(Path(p).resolve())==template and h==digest(template) for p,h in self.cfg['input_sha256'].items()):raise ValueError('Explicitly bind the original robot-only template content')
        # The immutable plan declares SAM. Its implementation and weights are
        # consumed by segmentation only, independently of object geometry or GT.
        sam=self.cfg['sam']
        for path in self.fixed.keys() & sam['input_sha256'].keys():
            if self.fixed[path]!=sam['input_sha256'][path]:
                raise ValueError(f'Conflicting scene and segmentation input: {path}')
        store=self.cfg.get('observation_store')
        if store is not None:
            if set(store)!={'identity','central_directory','cache'}:raise ValueError('Explicit original image store metadata/cache required')
            for key in ('identity','central_directory'):
                path=str(Path(store[key]).resolve())
                if self.fixed.get(path)!=digest(path):raise ValueError('Bind pinned original image store metadata in provider inputs')
        for key in ('numerical_python','vision_python') if scene_only else ('numerical_python','vision_python','robot_template'):
            if not Path(self.cfg[key]).is_file():raise ValueError('Installed declared provider/template required')
        self.limits=self.cfg['limits'];names={'images','view_requests','sam','registrations','scene_candidates','asset_queries','provider_wall_s'}
        if set(self.limits)!=names or any(type(v) is not int or v<1 for v in self.limits.values()):raise ValueError('Positive fixed host completion budgets required')
        self.counts=dict.fromkeys(names,0);self.views={};self.assets={};self.masks={};self.rims={};self.registrations={};self.scenes={};self.images={}
        self.collision_candidates={}
        self.collision_generation_attempts={}
        self.appearances={}
        appearance_model=digest(Path(provided.scene)/'model.mjb')
        for row in self.cfg.get('retained_appearance_orders',[]):
            path=str(Path(row['path']).resolve())
            if self.plan['input_sha256'].get(path)!=row['sha256'] or digest(path)!=row['sha256']:
                raise ValueError('Changed retained original author evidence')
            packet=json.loads(Path(path).read_text())
            if (packet['source_id']!=provided.original_source_id or packet['parent_model_sha256']!=appearance_model
                    or any(digest(name)!=value for name,value in packet['input_sha256'].items())):
                raise ValueError('Retained material order belongs to another native model or original source')
            handle=f'appearance_{len(self.appearances):03d}'
            self.appearances[handle]=dict(path=path,sha256=row['sha256'])
        self.initial_geometry_audit=initial_review.get('numerical_geometry_evidence')
        self.finish_notes_by_body={}
        for row in initial_review.get('review',{}).get('member_checks',[]):
            checks=row.get('results',{})
            finish=checks.get('visible_finish',{}) if isinstance(checks,dict) else {}
            if isinstance(finish,dict) and finish.get('status')=='revise':
                for b in row.get('model_bodies',[]):
                    self.finish_notes_by_body[b]=row['entity_id']
        for i,row in enumerate(self.cfg.get('collision_candidates',[])):
            path=str(Path(row['path']).resolve())
            if self.cfg['input_sha256'].get(path)!=row['sha256'] or digest(path)!=row['sha256']:raise ValueError('Bind each declared collision candidate content')
            if row['object_id'] not in provided.meshes:raise ValueError('Collision candidate must name an actual source object')
            self.collision_candidates[f'collision_{i:03d}']=dict(row,path=path)
        self.role_limits=model_allocation(self.cfg)
        self.builder_round_grants=[]
        self.builder_progress_baseline=[]
        self.functional_continuation = bool(self.cfg.get('functional_prelude_driver_v2')
            and self.plan.get('prelude_raw_origin') and self.role_limits
            and not self.cfg.get('tool_checkpoint'))
        if self.role_limits is not None and self.limits['scene_candidates'] != 1:
            order = self.cfg.get('functional_pair_order')
            if (self.limits['scene_candidates'] != 2 or not order or
                    self.fixed.get(order['path']) != order['sha256'] or digest(order['path']) != order['sha256']):
                raise ValueError('A second scene candidate requires a host-bound functional-pair counterexample')
            orders=json.loads(Path(order['path']).read_bytes())['jobs']
            if not any(job['case']==provided.original_source_id for job in orders):
                raise ValueError('Functional-pair order belongs to another source')
        self.model_limit=sum(self.role_limits.values()) if self.role_limits else self.cfg.get('model_call_limit',4)
        self.model_calls_used=max(self.cfg.get('prior_model_calls',0),0 if prior_model_calls is None else prior_model_calls)
        if type(self.model_limit) is not int or not 1<=self.model_limit<=(16 if self.role_limits else 4) or type(self.model_calls_used) is not int or not 0<=self.model_calls_used<=self.model_limit:raise ValueError('Explicit completion/reviewer shared model budget exceeded')
        if self.role_limits and self.model_calls_used>self.role_limits['initial_review']:raise ValueError('Inherited initial review exceeds its declared allocation; cannot reset it')
        self.role_calls=dict(initial_review=self.model_calls_used,builder=0,revised_review=0)
        self.source_frame_limit=24;self.source_frames={r['frame_index'] for r in initial_review.get('images',[]) if 'frame_index' in r}
        if not self.raw_scene_owner() and len(self.source_frames)>self.source_frame_limit:raise ValueError('Inherited review exceeded the shared source-frame budget')
        self.entities={f'entity_{i:03d}':row for i,row in enumerate(initial_review['reconstruction_requests'])};self.initial_entities=json.loads(json.dumps(self.entities))
        self.initial_findings_path=self.root/'INITIAL_REVIEW_FINDINGS.json'
        source_path=Path(initial_review_source).resolve() if initial_review_source is not None else None
        if source_path is not None and json.loads(source_path.read_text())!=initial_review:
            raise ValueError('Original review findings differ from their immutable source')
        findings=dict(source_review_status=initial_review.get('status'),source_review_passed=initial_review.get('passed'),
            source_review_session_sha256=initial_review.get('session_sha256'),source_review_path=str(source_path) if source_path else None,
            source_review_sha256=digest(source_path) if source_path else None,entities=self.initial_entities,
            authority='Retained original review findings, not a new review or ground truth')
        if source_path is not None:self.fixed[str(source_path)]=digest(source_path)
        if self.initial_findings_path.exists():
            if json.loads(self.initial_findings_path.read_text())!=findings:raise ValueError('Original review findings changed')
        elif restoration is None:dump(self.initial_findings_path,findings)
        if self.initial_findings_path.exists():self.fixed[str(self.initial_findings_path)]=digest(self.initial_findings_path)
        self.scene_work_order_routes = None
        if self.cfg.get('scene_work_orders_v1') and self.plan.get('source_task_card'):
            from .prelude_semantic_handoff import SourceOperation
            from .scene_work_order_routes import order_routes, retained_routes_compatible
            operation = SourceOperation(self.plan['source_task_card'], Path(self.plan['manifest']))
            bindings = json.loads((Path(self.source.scene)/'BINDINGS.json').read_text())
            self.scene_work_order_routes = order_routes(operation, self.initial_entities, bindings, self.source.meshes,
                                                       usdcraft_geometry_only=bool(self.cfg.get('usdcraft_geometry_only')))
            order_path = self.root/'SCENE_WORK_ORDER_ROUTES.json'
            if order_path.exists():
                if not retained_routes_compatible(json.loads(order_path.read_text()), self.scene_work_order_routes):
                    raise ValueError('Retained scene work orders changed')
            else:
                dump(order_path, self.scene_work_order_routes)
            self.fixed[str(order_path)] = digest(order_path)
        checkpoint=self.cfg.get('tool_checkpoint')
        if checkpoint and restoration is None:
            import shutil
            state_path=Path(checkpoint['path'])
            for key in ('session','prior_plan'):
                if digest(checkpoint[key])!=checkpoint[key+'_sha256']:
                    raise ValueError('Changed builder checkpoint '+key)
            prior=json.loads(Path(checkpoint['prior_plan']).read_text())
            if 'initial_review' not in prior['scene_completion']:
                findings=json.loads((state_path.parent/'INITIAL_REVIEW_FINDINGS.json').read_text())
                prior['scene_completion']['initial_review']=dict(path=findings['source_review_path'],sha256=findings['source_review_sha256'])
            if (digest(state_path)!=checkpoint['sha256'] or any(
                    prior.get(k)!=self.plan.get(k) for k in ('manifest','provided_source','source_task_card')) or
                    any(prior['scene_completion'].get(k)!=self.cfg.get(k) for k in ('sam','robot_template','limits','model_allocation','initial_review'))):
                raise ValueError('Builder source, review, assets or limits changed')
            from .scene_checkpoint_inputs import carry_prelude_receipts
            carried = carry_prelude_receipts(self.plan['input_sha256'], prior['input_sha256'], checkpoint['prior_plan'])
            if carried:
                self.fixed.update(carried)
                receipt = self.root/'INHERITED_PRELUDE_RECEIPTS.json'
                dump(receipt, dict(inputs=carried, prior_plan=checkpoint['prior_plan'],
                                   prior_plan_sha256=checkpoint['prior_plan_sha256']))
                self.fixed[str(receipt)] = digest(receipt)
            restoration=json.loads(state_path.read_text())
            old_root=state_path.parent
            if not self.initial_findings_path.exists() or json.loads((old_root/'INITIAL_REVIEW_FINDINGS.json').read_text())['entities']!=self.initial_entities:
                raise ValueError('Builder initial findings changed')
            for folder in ('observations','functional_relevance'):
                if (old_root/folder).is_dir():shutil.copytree(old_root/folder,self.root/folder)
            dump(self.root/'TOOL_CHECKPOINT.json',checkpoint)
        observation_policy=self.root/'observations/TOOL_POLICY.json'
        observation_frames=(json.loads(observation_policy.read_text())['limits']['max_frames'] if restoration is not None else self.limits['images'])
        self.observations=ObservationTools(self.plan['manifest'],self.root/'observations',prompt=self.plan['prompt'],max_queries=3,max_frames=observation_frames,resume=restoration is not None,extend_for_new_queries=self.raw_scene_owner())
        # The observation provider already validated this exact source manifest.
        self.sensor=self.observations._data
        self.catalogue=None
        if self.cfg.get('catalogue'):
            p=Path(self.cfg['catalogue']);self.catalogue=json.loads(p.read_text());self.fixed[str(p)]=digest(p)
        else:
            from agent_retarget.retarget.source_observations import export_asset_catalogue
            try:
                p=self.root/'CATALOGUE.json'
                if not p.is_file():p=export_asset_catalogue(provided,p)
                self.catalogue=json.loads(p.read_text())
            except ValueError:self.catalogue={'rows':[]}
        if restoration is not None:
            self.restore_state(restoration)
            for ref in self.cfg.get('retained_generation_results',[]):
                from .prelude_usdcraft import retained_generation
                handle,name,frame,stamp,result=retained_generation(self.cfg['tool_checkpoint'],ref,self.plan)
                if handle not in self.assets:
                    if not self.image_room():
                        raise ValueError('No remaining scene preview slot for the recovered asset')
                    self._register_generated_asset(handle,name,frame,stamp,result,reused=True)
        if self.cfg.get('early_orders'):
            self._register_early_orders()
        self.verify();dump(self.root/('ENGINEERING_POLICY.json' if restoration is not None else 'POLICY.json'),dict(input_sha256=self.fixed,sam_on_demand_input_sha256=sam['input_sha256'],limits=self.limits,mutable='New estimated passive scene context in new versions only',read_only='All supplied targets/assets/time/robot/physics; reviewer input and released library',capabilities=['calibrated_source_views','point_prompted_SAM','metric_asset_lookup','template_geometry_registration','original_scene_preparation','independent_scene_review']))
        if self.functional_continuation and restoration is None:
            from .scene_builder_progress import evidence
            self.builder_progress_baseline = [list(key) for key in sorted(evidence(self))]
        self.save()

    def restore_state(self,snapshot):
        """Restore saved capabilities and expenditure, without executing tools."""
        if (snapshot['model_call_limit']!=self.model_limit or snapshot['model_allocation']!=self.role_limits
                or snapshot['shared_source_frame_limit']!=self.source_frame_limit):
            raise ValueError('Engineering restoration cannot change model or source-frame authorization')
        grants=snapshot.get('builder_round_grants',[])
        self.builder_progress_baseline=snapshot.get('builder_progress_baseline', [])
        if grants:
            # The immutable checkpoint is the authority for already consumed
            # builder calls. The compatibility path grants no further rounds.
            if (not (self.cfg.get('functional_prelude_driver_v2') or self.owner_author_transport)
                    or not self.plan.get('prelude_raw_origin')
                    or not self.role_limits or any(row['rounds'] != min(self.cfg.get('max_rounds',4),self.role_limits['builder'])
                                                  or not row['progress'] for row in grants)):
                raise ValueError('Invalid inherited scene-builder progress allowance')
            all_keys=[tuple(key) for key in self.builder_progress_baseline]
            all_keys.extend(tuple(key) for row in grants for key in row['progress'])
            if len(all_keys)!=len(set(all_keys)):
                raise ValueError('A scene-builder progress receipt was already spent')
            self.builder_round_grants=list(grants)
        calls=snapshot['model_calls_by_role']
        if (set(calls)!=set(self.role_calls) or any(type(v) is not int or v<0 for v in calls.values())
                or sum(calls.values())!=snapshot['model_calls_used']
                or any(calls[k]>self.role_limits[k]+(self.builder_extra_rounds if k=='builder' else 0)
                       for k in calls if not (self.raw_scene_owner() and k=='builder'))
                or (not self.raw_scene_owner() and sum(calls.values())>self.model_limit+self.builder_extra_rounds)):
            raise ValueError('Invalid inherited actual model-call expenditure')
        counts=snapshot['counts']
        scene_successors=self.cfg.get('functional_prelude_driver_v2') and self.plan.get('prelude_raw_origin')
        if set(counts)!=set(self.counts) or any(type(v) is not int or v<0 or
                (v>self.limits[k] and not (k=='scene_candidates' and scene_successors)
                 and not self.unlimited_scene_evidence(k))
                for k,v in counts.items()):
            raise ValueError('Saved deterministic expenditure exceeds declared engineering limits')
        failed_reservation=False
        if replay:=self.cfg.get('failed_collision_request'):
            cp=self.cfg['tool_checkpoint']
            old_root=Path(cp['path']).parent
            provider=old_root/'scene_000/provider'
            failed=json.loads((provider/'EXECUTION.json').read_text())
            req=json.loads((provider/'REQUEST.json').read_text())
            result_path=Path(cp['session']).parent/replay['round']/'program/RESULT.json'
            if digest(result_path)!=replay['result_sha256']:
                raise ValueError('Changed failed reservation')
            call=json.loads(result_path.read_text())['tool_calls'][replay['call_index']]
            candidates=snapshot['collision_candidates']
            selected=[candidates[h] for h in call['kwargs']['candidate_handles']]
            bindings={r['object_id']:dict(path=r['path'],sha256=r['sha256']) for r in selected}
            failed_reservation=(call['name']=='prepare_collision_revision' and not call['feedback']['ok']
                and req['operation']=='replace_source_collisions' and req['arguments']['providers']==bindings
                and failed['returncode']!=0 and not (old_root/'scene_000/revision/REVISION.json').exists()
                and counts['scene_candidates']==1 and not snapshot['scenes'])
        installed_candidates = set(snapshot['scenes']) - {'source_scene'}
        if counts['scene_candidates']!=len(installed_candidates) and not failed_reservation:
            raise ValueError('Reconcile failed preconditions explicitly before immutable state restoration')
        if 'entities' in snapshot:
            if any(snapshot['entities'].get(k)!=v for k,v in self.initial_entities.items()):raise ValueError('Original independent review requests cannot be rewritten')
            self.entities=dict(snapshot['entities'])
        self.appearances=dict(snapshot.get('appearances',{}))
        if any(digest(row['path'])!=row['sha256'] for row in self.appearances.values()):
            raise ValueError('Restored appearance record changed')
        declared=self.collision_candidates
        self.counts=dict(counts);self.role_calls=dict(calls);self.model_calls_used=sum(calls.values())
        self.source_frames=set(snapshot['shared_source_frame_indices'])
        if not self.raw_scene_owner() and len(self.source_frames)>self.source_frame_limit:raise ValueError('Inherited source-frame budget exceeded')
        for name in ('views','assets','masks','rims','registrations','scenes','images','collision_candidates','collision_generation_attempts'):
            setattr(self,name,dict(snapshot[name]))
        for key,row in declared.items():
            if key in self.collision_candidates and self.collision_candidates[key]!=row:
                raise ValueError('A restored collision handle cannot silently change identity')
            self.collision_candidates[key]=row
        for row in self.images.values():
            if digest(row['path'])!=row['record']['image_sha256']:raise ValueError('Restored image bytes changed')
        for name in ('views','registrations','rims','collision_candidates'):
            for row in getattr(self,name).values():
                if digest(row['path'])!=row['sha256']:raise ValueError('Restored capability artifact changed: '+name)

    def verify(self):
        from .program import record_tool_time
        started=time.monotonic()
        for path,expected in self.fixed.items():
            actual=verified_digest(path)
            if actual!=expected:
                raise ValueError(f'Bound completion source/provider changed at {path}: expected {expected}, observed {actual}')
        self.source.verify_inputs()
        record_tool_time('bound_input_verification',time.monotonic()-started)

    @property
    def builder_extra_rounds(self):
        return sum(row['rounds'] for row in self.builder_round_grants)

    def save(self):
        self.counts['images']=len(self.images)+len(self.observations.image_records())
        dump(self.root/'STATE.json',dict(entities=self.entities,appearances=self.appearances,shared_source_frame_limit=self.source_frame_limit,shared_source_frame_indices=sorted(self.source_frames),counts=self.counts,model_calls_used=self.model_calls_used,model_call_limit=self.model_limit,model_allocation=self.role_limits,model_calls_by_role=self.role_calls,collision_candidates=self.collision_candidates,collision_generation_attempts=self.collision_generation_attempts,views=self.views,assets=self.assets,masks=self.masks,rims=self.rims,registrations=self.registrations,scenes=self.scenes,images=self.images,
            **(dict(builder_round_grants=self.builder_round_grants,builder_progress_baseline=self.builder_progress_baseline)
               if self.functional_continuation or self.builder_round_grants else {})))

    def reserve_source_frames(self,indices):
        candidate=self.source_frames|set(indices)
        if not self.raw_scene_owner() and len(candidate)>self.source_frame_limit:raise ToolFeedbackError('Shared review/builder source-frame authorization exhausted')
        self.source_frames=candidate;self.save()

    def remaining_calls(self,role):
        if self.raw_scene_owner():
            if role=='builder':
                # This is a session checkpoint interval. The original builder
                # continues with the same saved state and actual request count.
                return self.cfg.get('max_rounds',4)
            if self.role_limits is not None:
                return max(0,self.role_limits[role]-self.role_calls[role])
        remaining=self.model_limit+self.builder_extra_rounds-self.model_calls_used
        if self.role_limits is None:return remaining
        allowance=self.builder_extra_rounds if role=='builder' else 0
        available=min(remaining,self.role_limits[role]+allowance-self.role_calls[role])
        if role=='builder':available=min(available,remaining-(self.role_limits['revised_review']-self.role_calls['revised_review']))
        return max(0,available)

    def model_call(self,role='builder'):
        if not self.raw_scene_owner() and self.model_calls_used>=self.model_limit+self.builder_extra_rounds:
            raise ToolFeedbackError('Shared builder/reviewer model-call authorization exhausted')
        if role not in self.role_calls or self.remaining_calls(role)<=0:
            raise ToolFeedbackError('Declared '+role+' allocation exhausted; preserve the independent recheck reservation')
        self.model_calls_used+=1;self.role_calls[role]+=1;self.save()

    def next_slot(self, kind, *, geometry_signature=None):
        """Validate a new candidate without spending a slot before compilation."""
        continuation = kind=='scene_candidates' and self.functional_continuation and self.counts[kind]
        if continuation:
            if not geometry_signature or any(row.get('geometry_signature') == geometry_signature for row in self.scenes.values()):
                raise ToolFeedbackError('Reuse the installed model. A successor needs an actual new placement or collision/visual asset.')
        # In the mainline role, review qualifies delivery. It does not have
        # to run between localized builds on an already bound physical parent.
        legacy_sequential_review = not (continuation and self.cfg.get('prelude_mainline_v1'))
        if (legacy_sequential_review and kind=='scene_candidates' and self.counts[kind]
                and (self.cfg.get('functional_pair_order') or continuation)):
            previous=next(reversed(self.scenes.values()), None) if continuation else self.scenes.get(
                f'scene_{self.counts[kind]-1:03d}')
            if not previous or not previous.get('review') or digest(previous['review'])!=previous.get('review_sha256'):
                raise ToolFeedbackError('Verify the prior installed scene and bind its findings before building a successor')
            verdict=json.loads(Path(previous['review']).read_bytes())
            if verdict.get('passed') is not False or not verdict.get('reconstruction_requests'):
                raise ToolFeedbackError('The next scene candidate requires a specific failed installed-scene finding')
        if self.counts[kind]>=self.limits[kind] and not (continuation or self.unlimited_scene_evidence(kind)):
            raise ToolFeedbackError('Declared '+kind+' budget exhausted')
        return self.counts[kind]

    def reserve(self, kind):
        serial = self.next_slot(kind)
        self.counts[kind] += 1
        self.save()
        return serial

    def seen(self):
        request=json.loads(Path(self.model_request()).read_text());return {r['image_handle'] for r in request.get('attached_images',request.get('context',{}).get('attached_images',[]))}

    def received_originals(self, original):
        request = Path(self.model_request())
        session = request.parents[2]
        current = request.parent.parent
        if json.loads((session/'CONTEXT.json').read_text())['source_id'] != self.source.original_source_id:
            raise ValueError('Changed builder source')
        seen = set()
        from .session_continuation import local_rounds
        rounds = [folder for folder in local_rounds(session) if int(folder.name[6:]) <= int(current.name[6:])]
        visited = {session.resolve()}
        ancestor = session
        while (ancestor.parent/'TOOL_CHECKPOINT.json').is_file():
            checkpoint = json.loads((ancestor.parent/'TOOL_CHECKPOINT.json').read_text())
            parent_file = Path(checkpoint['session'])
            parent = parent_file.parent
            if (digest(parent_file) != checkpoint['session_sha256']
                    or json.loads(parent_file.read_text())['stage'] != 'reference.scene_completion'
                    or json.loads((parent/'CONTEXT.json').read_text())['source_id'] != self.source.original_source_id
                    or parent.resolve() in visited):
                raise ValueError('Invalid same-role image history')
            visited.add(parent.resolve())
            rounds.extend(local_rounds(parent))
            ancestor = parent
        for folder in rounds:
            model = folder/'model'
            receipt_path = model/'RECEIVED_IMAGES.json'
            if not receipt_path.exists():
                continue
            receipt = json.loads(receipt_path.read_text())
            attached = model/'ATTACHED_IMAGES.json'
            if (not receipt['successful_model_response'] or digest(attached) != receipt['attachment_sha256']
                    or digest(model/'call.json') != receipt['call_sha256']):
                raise ValueError('Changed builder delivery receipt')
            for item in json.loads(attached.read_text())['images']:
                record = item['record']
                handle = record['image_handle']
                if handle in receipt['image_handles'] and original.get(handle) == record:
                    if digest(item['path']) != record['image_sha256']:
                        raise ValueError('Changed received source image')
                    seen.add(handle)
        return seen

    def entity_handle(self, handle):
        if handle in self.entities:
            return handle
        matches=[key for key,row in self.entities.items() if row.get('card_entity')==handle]
        if len(matches)==1:
            return matches[0]
        raise ToolFeedbackError('Select one reviewed entity handle. Matching semantic entities: '
                                + str(matches or {key:row.get('card_entity') for key,row in self.entities.items()}))

    def entity(self,handle):
        return self.entities[self.entity_handle(handle)]

    def current_installed_candidate(self, scene_handle=None):
        from .prelude_delivery import read, bind
        if scene_handle is None:
            if not self.scenes:
                return None, None
            scene_handle=next(reversed(self.scenes))
        row=self.scenes.get(scene_handle)
        if row is None:
            raise ToolFeedbackError('Choose an installed candidate from this case.')
        revision=read(dict(path=row['revision'],sha256=row['sha256']))
        handoff=revision.get('handoff')
        if not handoff:
            return None, None
        publication=read(bind(handoff))
        model=bind(Path(publication['prepared'])/'model.mjb')
        if (publication.get('source_task_card')!=self.plan.get('source_task_card')
                or publication['input_sha256'].get(model['path'])!=model['sha256']):
            raise ValueError('Selected installed candidate does not bind the actual model and source.')
        return scene_handle, publication

    def assess_scene_relevance(self,entity,role,relations,evidence_handles,reason,model_bodies,review_entity_handle,requested_action,work_plane_candidate,support_geometry=None,scene_handle=None):
        from .scene_relevance import assess,protected_findings
        self.verify()
        if review_entity_handle is not None and review_entity_handle not in self.entities:
            raise ToolFeedbackError('Unknown original review entity handle')
        protected=protected_findings(self.initial_entities).get(review_entity_handle)
        original={r['image_handle']:r for r in self.observations.image_records()}
        original.update({k:v['record'] for k,v in self.images.items() if v['record'].get('kind')=='original_calibrated_scene_view'})
        seen=self.seen() | self.received_originals(original)
        original={k:v for k,v in original.items() if k in seen}
        missing=sorted(set(evidence_handles)-original.keys())
        if not evidence_handles or missing:
            catalogue=', '.join(f"{h} (frame {row['frame_index']})" for h,row in sorted(original.items()))
            raise ToolFeedbackError('Cite original source observations actually attached to this request or previously received '
                f'by the same builder in this session or a verified parent. Unknown or unreceived handles: {missing}. '
                f'Available original images: {catalogue or "none"}. '
                'Choose evidence that shows the relation or request the missing source frames.')
        geometry=[]
        selected=None
        prepared=Path(self.source.scene)
        if self.plan.get('prelude_raw_origin'):
            selected, publication=self.current_installed_candidate(scene_handle)
            if publication:
                prepared=Path(publication['prepared'])
        if model_bodies:
            import mujoco
            model=mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
            for name in model_bodies:
                body=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,name)
                if body<0:raise ToolFeedbackError(f'{name!r} is absent from installed candidate {selected or "source"}; use its BINDINGS.json or select another scene_handle.')
                ids=[int(g) for g in np.flatnonzero(model.geom_bodyid==body) if model.geom_contype[g] or model.geom_conaffinity[g]]
                geometry.append(dict(body=name,collision_geometry_count=len(ids),geometries=[dict(type=int(model.geom_type[g]),size_m=model.geom_size[g].tolist(),position_body_m=model.geom_pos[g].tolist(),quaternion_body_wxyz=model.geom_quat[g].tolist()) for g in ids[:8]],representative_only=len(ids)>8))
        result=assess(entity,role,relations,evidence_handles,reason,requested_action,work_plane_candidate,support_geometry=support_geometry,observed=original,
            tracked_object_ids=self.source.meshes.keys(),compiled_geometry=geometry,
            protected_entity=protected,review_entity_handle=review_entity_handle)
        wants_plane = work_plane_candidate or support_geometry == 'reuse_installed_face'
        if wants_plane and (model_bodies or self.cfg.get('prelude_mainline_v1')):
            from .scene_support_planes import installed_support_faces

            result['installed_support_faces'] = installed_support_faces(prepared, model_bodies or ['world'])
            if not model_bodies:
                result['support_next_check'] = (
                    'Compare the existing level face and actual named initial contacts with the source '
                    'bearing height and working extent. Reuse a matching face for a coplanar mat. '
                    'Measure a separate surface only for an observed height, coverage or path difference.')
        if support_geometry == 'reuse_installed_face' and not any(
                face['world_welded'] and face['angle_to_up_rad'] < np.deg2rad(5)
                for face in result.get('installed_support_faces',{}).get('faces',())):
            raise ToolFeedbackError('Bind the existing level support body. If its height, coverage or functional edge is deficient, describe the difference observed at the object instead.')

        evidence_paths=self.image_paths(evidence_handles)
        folder=self.root/'functional_relevance';folder.mkdir(exist_ok=True)
        path=folder/f'decision_{len(list(folder.glob("decision_*.json"))):03d}.json'
        dump(path,dict(result,host_evidence_files={str(Path(p).resolve()):digest(p) for p in evidence_paths}))
        from .scene_relevance import prior_findings
        recorded = {json.loads(p.read_bytes())['review_entity_handle']
                    for p in folder.glob('decision_*.json')}
        pending = {key: row['entity'] for key, row in prior_findings(self.initial_entities).items()
                   if key not in recorded}
        return dict(result, decision_handle=path.stem, pending_prior_findings=pending)

    def check_geometry_work(self,handle):
        if self.raw_scene_owner() or not getattr(self,'functional_scope_active',False):
            return
        finding=self.entity(handle)
        prior=finding.get('functional_relations') or {}
        def needs_separate_surface(rel):
            return rel.get('support')=='yes' and all(rel.get(k)=='no' for k in ('manipulated','initial_or_final_container'))
        rows=sorted((self.root/'functional_relevance').glob('decision_*.json'),reverse=True)
        for path in rows:
            row=json.loads(path.read_bytes())
            if row.get('review_entity_handle') != handle:
                continue
            if row.get('support_geometry')=='reuse_installed_face':
                raise ToolFeedbackError('This support is already represented by the measured installed face. Reuse it. If the task uses another level, edge, opening or movable support, reassess that specific difference on original views.')
            if (needs_separate_surface(prior) or needs_separate_surface(row.get('relations',{}))) and row.get('support_geometry') not in ('level_or_extent','edge_or_opening','independent_motion'):
                raise ToolFeedbackError('Use the existing support or identify the distinct observed height, footprint, opening, edge or motion needed at the target object.')
            return
        if needs_separate_surface(prior):
            raise ToolFeedbackError('Assess this support on the installed scene before spending an asset or registration query. State whether the object uses a distinct edge, height, recess or movable support.')

    def propose_entity(self,description,role,geometry_function,evidence_image_handles,reason):
        """An observed missing-entity hypothesis grants no geometry acceptance."""
        original={r['image_handle']:r for r in self.observations.image_records()}
        original.update({k:v['record'] for k,v in self.images.items() if v['record'].get('kind')=='original_calibrated_scene_view'})
        if not evidence_image_handles or not set(evidence_image_handles)<=set(original):
            raise ToolFeedbackError('New hypotheses require original source images.')
        if not set(evidence_image_handles)<=self.seen() | self.received_originals(original):
            raise ToolFeedbackError('Cite original source images received by this scene owner.')
        if not self.unlimited_scene_evidence('asset_queries') and len(self.entities)-len(self.initial_entities)>=self.limits['asset_queries']:
            raise ToolFeedbackError('Declared source-grounded entity-hypothesis allowance exhausted')
        handle=f'entity_{len(self.entities):03d}'
        self.entities[handle]=dict(entity=description,role=role,geometry_function=geometry_function,
            evidence_frames=sorted({original[h]['frame_index'] for h in evidence_image_handles}),
            hypothesis_origin='Builder source-observation hypothesis, not original GT or geometry acceptance',
            source_image_evidence=[dict(image_handle=h,image_sha256=original[h]['image_sha256']) for h in evidence_image_handles],reason=reason)
        self.save()
        finding = dict(entity_handle=handle,hypothesis=self.entities[handle],geometry_passed=False)
        if self.cfg.get('prelude_mainline_v1'):
            return dict(finding,next_step='Use original evidence and the existing compiled scene to check this hypothesis. Build only if the required function is absent.')
        return dict(finding,requires_numerical_reconstruction_and_independent_review=True)

    def reconstruct_surface(self,entity_handle,view_bundle,mask_handles,support_registration_handles,stationary_evidence_frames,reason,corner_observations=None,bearing_anchors=None,visible_surface_polygons=None,measured_bearing_box=None):
        entity_handle=self.entity_handle(entity_handle)
        self.check_geometry_work(entity_handle)
        self.verify();self.entity(entity_handle)
        originals={r['image_handle']:r for r in self.records() if r.get('kind') in (None,'original_calibrated_scene_view')}
        observed={originals[h]['frame_index'] for h in self.received_originals(originals)}
        if len(set(stationary_evidence_frames))<2 or not set(stationary_evidence_frames)<=observed:
            missing=sorted(set(stationary_evidence_frames)-observed)
            raise ToolFeedbackError('Static environment assumptions require at least two actually observed source frames. '
                f'Unreceived frames: {missing}. Original frames received by this builder: {sorted(observed)}. '
                'Use frames that show the support relation or request those missing.')
        if measured_bearing_box is not None:
            if not self.raw_scene_owner() or any((mask_handles,support_registration_handles,corner_observations,bearing_anchors,visible_surface_polygons)):
                raise ToolFeedbackError('Choose the measured simple bearing box alone on an installed scene.')
            from .prelude_measured_support import register
            return register(self,entity_handle,reason=reason,**measured_bearing_box)
        if visible_surface_polygons is not None and bearing_anchors is None:
            raise ToolFeedbackError('Use visible surface polygons with an actual source bearing anchor.')
        if bearing_anchors is not None:
            if corner_observations is not None or support_registration_handles:
                raise ToolFeedbackError('Choose the source-anchored mask estimate alone for this patch.')
            serial=self.reserve('registrations');folder=self.root/f'registration_{serial:03d}';folder.mkdir()
            if visible_surface_polygons is None:
                manifest,masks=self.mask_manifest(entity_handle,view_bundle,mask_handles,folder)
            else:
                if mask_handles:
                    raise ToolFeedbackError('Choose attributed visible polygons or existing SAM masks for this patch.')
                packet=self.views.get(view_bundle)
                if packet is None:raise ToolFeedbackError('Select an actual calibrated view bundle.')
                manifest=Path(packet['path']);views=json.loads(manifest.read_text())['views']
                from agent_retarget.scene_init.multiview_surfaces import attributed_support_masks
                selected={}
                received=set(self.received_originals(originals))
                for item in visible_surface_polygons:
                    image=item['image_handle']
                    if image not in packet['image_handles'] or image not in received or image in selected:
                        raise ToolFeedbackError('Use distinct received calibrated images of this same observed support.')
                    selected[image]=item['polygon_normalized']
                masks=attributed_support_masks(manifest,packet['image_handles'],selected,folder/'INSTANCE_MASKS.json',
                    object_id='context_'+entity_handle)
            from agent_retarget.scene_init.multiview_surfaces import reconstruct_anchored_support
            import mujoco
            model=mujoco.MjModel.from_binary_path(str(self.source.scene/'model.mjb'))
            row=reconstruct_anchored_support(manifest,masks,folder/'fit',source=self.source,
                 source_card=self.plan['source_task_card'],anchors=bearing_anchors,gravity_world=model.opt.gravity.tolist(),
                 stationary_evidence=dict(source_frames=stationary_evidence_frames,reason=reason))
            path=folder/'fit/REGISTRATION.json'
            self.registrations[folder.name]=dict(path=str(path),sha256=digest(path),entity_handle=entity_handle);self.save()
            surface=json.loads((folder/'fit/SURFACE_ESTIMATE.json').read_text())
            return dict(registration_handle=folder.name,selected=0,estimate=surface['estimate'],
                        depth_measured=False,absolute_depth_certified=False,physical_task_success=None,
                        next_tool='prepare_completed_scene')
        if corner_observations is not None:
            if mask_handles or support_registration_handles:
                raise ToolFeedbackError('Choose calibrated corners or mask/common-support fitting for this one patch.')
            packet=self.views.get(view_bundle)
            if packet is None:
                raise ToolFeedbackError('Select the actual calibrated source view bundle.')
            manifest=Path(packet['path']);views=json.loads(manifest.read_text())['views']
            current={}
            for item in corner_observations:
                image=item['image_handle']
                points=np.asarray(item['corners_normalized'],float)
                if (image not in packet['image_handles'] or image not in self.received_originals(originals)
                        or points.shape!=(4,2) or not np.isfinite(points).all()
                        or np.any((points<0)|(points>1))):
                    raise ToolFeedbackError('Use four normalized boundary corners in each received calibrated source image.')
                view=views[packet['image_handles'].index(image)]
                if view['view_id'] in current:
                    raise ToolFeedbackError('Select distinct calibrated views for the same support boundary.')
                current[view['view_id']]=points.tolist()
            if not 2<=len(current)<=4:
                raise ToolFeedbackError('Use two to four actual calibrated views of the same finite boundary.')
            serial=self.reserve('registrations');folder=self.root/f'registration_{serial:03d}';folder.mkdir()
            observation=folder/'OBSERVED_CORNERS.json'
            dump(observation,dict(source_manifest_sha256=digest(manifest),provenance=reason,
                 surfaces=[dict(surface_id='context_'+entity_handle,role='bearing_top',views=current)]))
            from agent_retarget.scene_init.multiview_surfaces import reconstruct_boundary_support
            row=reconstruct_boundary_support(manifest,observation,folder/'fit',
                 stationary_evidence=dict(source_frames=stationary_evidence_frames,reason=reason))
            path=folder/'fit/REGISTRATION.json'
            self.registrations[folder.name]=dict(path=str(path),sha256=digest(path),entity_handle=entity_handle)
            self.save()
            surface=json.loads((folder/'fit/SURFACE_ESTIMATE.json').read_text())
            return dict(registration_handle=folder.name,selected=0,estimate=surface['estimate'],
                        depth_measured=False,absolute_depth_certified=False,physical_task_success=None,
                        next_tool='prepare_completed_scene')
        paths=[]
        for handle in support_registration_handles:
            if handle not in self.registrations:raise ToolFeedbackError('Choose actual estimated support registrations')
            row=self.registrations[handle];packet=json.loads(Path(row['path']).read_text())
            if packet['selected'] is None or packet['objects'][packet['selected']]['object_id'] in self.source.meshes:
                raise ToolFeedbackError('Working-surface relations may use qualified estimated context, never tracked source GT')
            paths.append(row['path'])
        if not paths:raise ToolFeedbackError('The common-support estimator needs an attributed observed support relation')
        serial=self.reserve('registrations');folder=self.root/f'registration_{serial:03d}';folder.mkdir();manifest,masks=self.mask_manifest(entity_handle,view_bundle,mask_handles,folder)
        import mujoco
        from agent_retarget.retarget.physics_scene import ScenePhysics
        profile=ScenePhysics().packet()
        if profile['maximum_surface_error_m']!=self.cfg['collision_fidelity_profile']['maximum_surface_error_m']:raise ToolFeedbackError('Retain the original collision engineering profile')
        model_path=self.source.scene/'model.mjb';model=mujoco.MjModel.from_binary_path(str(model_path))
        args=dict(manifest=str(manifest),mask_manifest=str(masks),support_registrations=paths,
            gravity_world=model.opt.gravity.tolist(),gravity_provenance=dict(model_sha256=digest(model_path),scope='Declared orientation initialization, not a measured tabletop'),profile=profile,
            stationary_evidence=dict(source_frames=stationary_evidence_frames,reason=reason,authority='Explicit source-observed stationary environment hypothesis, not GT motion'),output=str(folder/'fit'))
        self.numerical('observed_surface',args,folder/'provider',vision=True)
        path=folder/'fit/REGISTRATION.json';packet=json.loads(path.read_text());self.registrations[folder.name]=dict(path=str(path),sha256=digest(path),entity_handle=entity_handle);self.save()
        surface=json.loads((folder/'fit/SURFACE_ESTIMATE.json').read_text())
        return dict(registration_handle=folder.name,selected=packet['selected'],estimate=surface['estimate'],
            relation_contact_within_existing_profile=surface['relation_contact_within_existing_profile'],depth_measured=False,absolute_depth_certified=False,
            scene_geometry_role='Static finite observed working surface',independent_scene_review_required=True)

    def inspect_frames(self,indices,reason):
        from agent_retarget.rgbd.observations import depth_info
        existing={r['frame_index'] for r in self.observations.image_records()};new=[i for i in indices if i not in existing]
        needed=sum(1+bool(depth_info(self.sensor,i)) for i in new)
        if not self.image_room(needed):raise ToolFeedbackError('Declared combined source-image budget exhausted')
        self.reserve_source_frames(indices)
        return self.observations.inspect_frames(indices,reason)

    def inspect_calibrated_views(self,frame_index,reason):
        self.verify();self.reserve_source_frames([frame_index]);serial=self.reserve('view_requests')
        from .camera_lifetime import calibrated_packet
        path=calibrated_packet(self,self.root/f'views_{serial:03d}',frame_index)
        data=json.loads(path.read_text())
        if not self.image_room(len(data['views'])):raise ToolFeedbackError('Declared combined source-image budget exhausted')
        handle=f'views_{serial:03d}';rows=[]
        for i,v in enumerate(data['views']):
            key=f'context_rgb_{serial:03d}_{i:03d}';record=dict(image_handle=key,image_sha256=v['image_sha256'],frame_index=frame_index,source_time_s=v['source_time_s'],kind='original_calibrated_scene_view',view_id=v['view_id'])
            self.images[key]=dict(path=v['image'],record=record)
            rows.append(dict(image=record,image_handle=key,image_sha256=record['image_sha256'],
                             intrinsics=v['intrinsics'],camera_from_world=v['camera_from_world'],image_size=v['image_size']))
        self.views[handle]=dict(path=str(path),sha256=digest(path),image_handles=[r['image']['image_handle'] for r in rows]);self.save()
        return dict(view_bundle=handle,views=rows,depth_available=data['depth_available'],calibration_estimated=data['estimated_camera'],
            available_view_count=len(rows),released_view_count=data.get('released_view_count',len(rows)),availability=[{k:r[k] for k in ('view_id','camera_name','status','fetch_available','error_type','calibration_status','wall_s') if k in r} for r in data.get('availability',[])],
            pose_is_not_inferred_from_semantic_text=True)

    def query_assets(self,query,limit=12):
        self.reserve('asset_queries');tokens=set(re.findall(r'\w+',query.lower()));matches=[]
        from .prelude_component_library import published_templates
        seen_catalogue=set()
        for row in [*self.catalogue['rows'], *published_templates()]:
            identity=(row['asset_id'],row['mesh_sha256'],(row.get('usdcraft_native') or {}).get('sha256'))
            if identity in seen_catalogue:continue
            seen_catalogue.add(identity)
            text=json.dumps(row.get('description',row['asset_id']),ensure_ascii=False);hits=tokens&set(re.findall(r'\w+',text.lower()))
            if query.strip() in (row['asset_id'],row['mesh_sha256']):
                matches.append((len(tokens)+1,row))
            elif hits:matches.append((len(hits),row))
        matches.sort(key=lambda v:(-v[0],v[1]['asset_id']));public=[]
        import trimesh
        from agent_retarget.scene_init.multiview_registration import collision_input_topology
        unavailable=[]
        presented=set()
        for _,row in matches:
            if len(public)>=limit:break
            sig=row['mesh_sha256']
            if sig in presented and query.strip()!=sig:continue
            try:valid=digest(row['mesh_path'])==row['mesh_sha256'] and row['units_to_m']==1.
            except (OSError,ValueError):valid=False
            if not valid:
                unavailable.append(row['asset_id']);continue
            if native:=row.get('usdcraft_native'):
                try:
                    deps={**native.get('input_sha256',{}),native['path']:native['sha256']}
                    if any(digest(p)!=h for p,h in deps.items()):
                        unavailable.append(row['asset_id']);continue
                except (OSError,ValueError,KeyError):
                    unavailable.append(row['asset_id']);continue
            presented.add(sig)
            handle=next((key for key,value in self.assets.items() if value==row),None)
            if handle is None:
                handle='asset_'+str(len(self.assets)).zfill(3);self.assets[handle]=row
            geometry_cache=self.__dict__.setdefault('_catalogue_geometry_cache',{})
            sig=row['mesh_sha256']
            if sig not in geometry_cache:
                mesh=trimesh.load(row['mesh_path'],force='mesh',process=False,skip_materials=True)
                geometry_cache[sig]=dict(extent_m=np.ptp(mesh.vertices,axis=0).tolist(),collision_input_topology=collision_input_topology(mesh))
            if not row.get('asset_source_dataset'):raise ValueError('A catalogue mesh requires its actual dataset/namespace provenance')
            public.append(dict(asset_handle=handle,catalogue_id=row['asset_id'],mesh_sha256=sig,asset_source_dataset=row['asset_source_dataset'],description=row.get('description'),**geometry_cache[sig],identity_is_not_confirmed=True,registered_as_template_only=True))
        self.save()
        result = dict(candidates=public,query_is_lexical_only=True,source_identity_or_dimensions_not_assumed=True)
        if unavailable:result['unavailable_templates']=unavailable[:12]
        if self.cfg.get('prelude_mainline_v1'):
            from .prelude_component_library import scene_components

            from .prelude_delivery import read
            task=self.plan.get('source_task_card')
            card=read(task).get('card') if task else None
            result['verified_components_for_this_source'] = scene_components(self,card,query=query)
        return result

    def _register_early_orders(self):
        from .prelude_construction import matches_scoped_order
        from .prelude_delivery import bind
        from .prelude_early_scene_orders import load_compiled, matches_scene_order
        from .prelude_semantic_handoff import SourceOperation, asset_requirements

        manifest = bind(self.plan['manifest'])
        operation = SourceOperation(self.plan['source_task_card'], manifest['path'])
        installed = []
        for job in self.cfg['early_orders']:
            entity_id = job['entity_id']
            handle = 'usdcraft_early_'+job['key']
            if handle in self.assets or not self.image_room():
                continue
            requirements = asset_requirements(operation.card, entity_id)
            if requirements is None or entity_id in self.source.meshes or not matches_scene_order(job, requirements, manifest):
                continue
            scoped = any(row.get('card_entity') == entity_id
                         and row.get('source_task_card') == operation.binding
                         and matches_scoped_order(row.get('construction_order'),requirements)
                         for row in self.initial_entities.values())
            if requirements['entity']['disposition'] != 'generate' and not scoped:
                continue
            result = load_compiled(job)
            view = job['reference_view']
            self._register_generated_asset(handle,job['name'],view['frame_index'],
                view['source_time_s'],result,reused=True,entity_id=entity_id)
            self.assets[handle]['scene_overview_candidate'] = job
            installed.append(dict(entity_id=entity_id,handle=handle,brief=job['brief'],compiled=job['compiled']))
        if installed:
            dump(self.root/'EARLY_SCENE_ASSETS.json',dict(source_task_card=operation.binding,assets=installed))

    def _generation_request(self,entity_handle,card_entity,frame_index,box_xyxy,reference_outlines,scale_limitations,extra_images=0):
        """Use the existing source-bound USDCraft worker for a missing rigid scene part."""
        self.check_geometry_work(entity_handle)
        from .prelude_asset_context import POLICY,bind,reference_image,scale_context
        from .prelude_semantic_handoff import SourceOperation,asset_requirements
        from agent_retarget.rgbd import observations
        from agent_retarget.rgbd.rgbd_contract import relative_file

        self.verify()
        finding=self.entity(entity_handle)
        manifest=Path(self.plan['manifest'])
        operation=SourceOperation(self.plan['source_task_card'],manifest)
        requirements=asset_requirements(operation.card,card_entity)
        from .prelude_material_scope import stock_origin

        if origin := stock_origin(requirements):
            raise ToolFeedbackError(f'{card_entity} is loose material from {origin["reference"]}. '
                                    'Record the observed material action. Only build relevant rigid donor, receiver and tool surfaces.')
        from .prelude_construction import matches_scoped_order
        bound_id = finding.get('card_entity')
        scoped = (bound_id == card_entity and finding.get('source_task_card') == operation.binding
                  and matches_scoped_order(finding.get('construction_order'),requirements))
        source_disposition = requirements['entity']['disposition'] if requirements else None
        source_observed = (bound_id == card_entity and finding.get('source_task_card') == operation.binding
                           or bound_id is None and bool(finding.get('source_image_evidence')))
        author_repair = (self.raw_scene_owner() and source_observed
                         and source_disposition in ('query', 'proxy'))
        witnessed = (self.raw_scene_owner() and requirements is None and bound_id is None
                     and source_observed and bool(finding.get('geometry_function')))
        observed_order = witnessed and card_entity == entity_handle
        if observed_order:
            requirements = dict(entity=dict(id=entity_handle,name=finding['entity'],
                                participation=dict(statement=finding['geometry_function'])),
                                briefs=[],parts=[],scene_context=dict(relations=[]))
        elif (requirements is None or requirements['entity']['id'] != card_entity or card_entity in self.source.meshes
                or (bound_id is not None and not (scoped or author_repair))
                or (source_disposition != 'generate' and not (scoped or author_repair))):
            if witnessed:
                raise ToolFeedbackError(f'For this witnessed scene finding, pass card_entity={entity_handle}. '
                                        'The original task card remains unchanged.')
            raise ToolFeedbackError('Choose an untracked source-card entity or a witnessed finding. Released meshes use Reconstruction.')
        for handle,row in self.assets.items():
            if not author_repair and row.get('entity_id') == card_entity and row.get('scene_overview_candidate'):
                if digest(row['mesh_path']) != row['mesh_sha256']:
                    raise ValueError('Compiled candidate from the scene overview changed')
                return dict(asset_handle=handle,image_handle=handle+'_preview',
                    compiled_sha256=row['compiled_sha256'],reused=True), None
        required = {frame_index, *(row['frame_index'] for row in reference_outlines)}
        seen = self._generation_frames(required)
        x0,y0,x1,y1=box_xyxy
        if not (0<=x0<x1<=1 and 0<=y0<y1<=1):
            raise ToolFeedbackError('Choose a valid full-entity crop in normalized source pixels')
        original=observations.load(manifest)['frames'][frame_index]
        selection=dict(frame_index=frame_index,box_xyxy=box_xyxy,
            source_time_s=original['source_time_s'],rgb=bind(relative_file(manifest.parent,original['rgb'])),
            received_image_sha256=seen[frame_index]['image_sha256'],reason='Complete visible task entity')
        packet=json.loads(Path(operation.binding['path']).read_text())
        rotation=packet['source']['rotation']
        context=scale_context(manifest,manifest,[selection],reference_outlines,scale_limitations,rotation)
        import trimesh

        anchors={row['label'] for row in reference_outlines}
        if observed_order:
            anchors.update(label.split(maxsplit=1)[0] for label in tuple(anchors) if label.strip())
        for object_id in sorted(anchors & self.source.meshes.keys()):
            path=self.source.meshes[object_id]
            mesh=trimesh.load(path,force='mesh',process=False,skip_materials=True)
            if np.isfinite(mesh.extents).all() and np.all(mesh.extents>0):
                context['known_mesh_extents'].append(dict(object_id=object_id,
                    authority='Identity-bound provided metric mesh',extents_m=mesh.extents.tolist(),mesh=bind(path)))
        if context['known_mesh_extents']:
            context['metric_scale_status']='requires anchored fit'
        entity=dict(entity=requirements['entity']['name'],
            requirements=[finding.get('geometry_function') or finding.get('required_change') or finding['entity']],
            validation=['Compare source silhouette, scale, finish and functional relations after native compilation.',
                        'Measure actual fitted support and assembly interfaces before publication.'])
        specification=dict(entity=entity,source_task_card=operation.binding,operation_requirements=requirements,
            selections=[selection],scale_context=context,image_policy=POLICY,
            reference_view=dict(frame_index=frame_index,source_time_s=selection['source_time_s'],
                                raw_box_xyxy=box_xyxy,display_clockwise_degrees=rotation,reason=selection['reason']))
        if observed_order:
            specification['observed_owner_finding'] = dict(handle=entity_handle, role=finding['role'],
                frames=finding['evidence_frames'], evidence=finding['source_image_evidence'],
                reason=finding['reason'], authority='Observed scene member without a released trajectory.')
        if author_repair:
            specification['scene_owner_requested_authoring'] = dict(previous_disposition=source_disposition,
                finding=finding['entity'],source_entity=card_entity,source_manifest_unchanged=True)
        if self.cfg.get('normalized_functional_orders_v1'):
            from .prelude_order_contract import order
            counterparts = [{k:row[k] for k in ('object_id','extents_m','mesh') if k in row}
                            for row in context['known_mesh_extents']]
            specification['functional_work_order']=order(operation.binding,requirements,
                source_view=dict(specification['reference_view'],rgb=selection['rgb']) if
                    self.cfg.get('functional_prelude_driver_v2') else specification['reference_view'],
                scale_context=context,preserved=sorted(self.source.meshes),
                functional=bool(self.cfg.get('functional_prelude_driver_v2')),counterparts=counterparts)
        if observed_order and 'functional_work_order' in specification:
            work_order = specification['functional_work_order']
            work_order['observed_owner_finding'] = specification['observed_owner_finding']
            work_order.pop('evidence_gap',None)
        if scoped or self.cfg.get('functional_prelude_driver_v2'):
            from .source_interface_brief import generation_references
            specification['measured_working_partners']=generation_references(requirements,self.source.meshes)
        if self.cfg.get('usdcraft_compiled_opening_feedback_v1'):
            from .usdcraft_opening_probe import is_applicable
            if is_applicable(specification):
                specification['author_opening_probe_v1'] = True
        key=hashlib.sha256(json.dumps(specification,sort_keys=True).encode()).hexdigest()[:20]
        handle='usdcraft_'+key
        if handle in self.assets:
            row=self.assets[handle]
            if digest(row['mesh_path'])!=row['mesh_sha256']:raise ValueError('Generated candidate changed')
            return dict(asset_handle=handle,compiled_sha256=row['compiled_sha256'],reused=True), None
        folder=self.root/'usdcraft'/key
        if not self.image_room(extra_images + 1):
            raise ToolFeedbackError('Reserve room for the compiled preview and any new placement overlay')
        if not (folder/'BRIEF.json').exists():
            self.reserve('asset_queries')
            folder.mkdir(parents=True,exist_ok=True)
            image=folder/'FULL_CONTEXT.png'
            reference_image([selection],context).save(image)
            dump(folder/'BRIEF.json',dict(specification,image=bind(image),status='prepared'))
        return None, (folder, handle, entity['entity'], frame_index, selection['source_time_s'], card_entity)

    def _generation_frames(self, required):
        # Crops and scale outlines refer to the source manifest's primary RGB grid.
        originals = {r['image_handle']: r for r in self.observations.image_records()
                     if r['frame_index'] in required}
        seen = self.seen() & originals.keys()
        if {originals[h]['frame_index'] for h in seen} != required:
            seen |= self.received_originals(originals)
        frames = {originals[h]['frame_index']: originals[h] for h in seen}
        if frames.keys() != required:
            missing = sorted(required - frames.keys())
            raise ToolFeedbackError(f'Receive primary source RGB via inspect_frames for frames {missing}. '
                                    'Author crops and scale outlines on those frames. Other camera grids are distinct.')
        return frames

    def _publish_generation(self, request, result):
        folder, handle, name, frame, stamp, card_entity = request
        return self._register_generated_asset(handle, name, frame, stamp, result,
            reused=(folder/'generation/GENERATION_REUSE.json').is_file(), entity_id=card_entity)

    def generate_scene_asset(self,entity_handle,card_entity,frame_index,box_xyxy,reference_outlines,scale_limitations):
        entity_handle=self.entity_handle(entity_handle)
        from .prelude_usdcraft import USDCraftGeneration
        existing, request = self._generation_request(entity_handle, card_entity, frame_index,
            box_xyxy, reference_outlines, scale_limitations)
        if existing is not None:
            return existing
        folder = request[0]
        result = USDCraftGeneration(**self.cfg['usdcraft_generation'])(folder/'BRIEF.json',folder/'generation')
        return self._publish_generation(request, result)

    def generate_with_placement(self, entity_handle, card_entity, frame_index, box_xyxy,
                                reference_outlines, scale_limitations, placement):
        from concurrent.futures import ThreadPoolExecutor
        from contextvars import copy_context
        from .prelude_usdcraft import USDCraftGeneration

        entity_handle=self.entity_handle(entity_handle)
        mask = self._prepare_mask(entity_handle, **placement)
        existing, request = self._generation_request(entity_handle, card_entity, frame_index, box_xyxy,
            reference_outlines, scale_limitations, extra_images=int(mask['existing'] is None))
        if existing is not None:
            return dict(asset=existing, placement=self._finish_mask_for_asset(mask))
        folder = request[0]
        # SAM's lease changes process-wide CUDA settings. Snapshot the author's child
        # environment before SAM starts. Only the calling thread writes role state.
        author = USDCraftGeneration(**self.cfg['usdcraft_generation']).for_background_job()
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='scene-author') as pool:
            future = pool.submit(copy_context().run, author, folder/'BRIEF.json', folder/'generation')
            try:
                placed = self._finish_mask_for_asset(mask)
            finally:
                # Preserve a successful asset on a placement failure. The existing
                # author claim, receipts and compile recovery survive a host restart.
                asset = self._publish_generation(request, future.result())
        return dict(asset=asset, placement=placed)

    def _finish_mask_for_asset(self, mask):
        try:
            return self._finish_mask(mask)
        except ToolFeedbackError as exc:
            # The authored asset is a useful independent result. Preserve
            # its handle even when the source placement needs another view.
            return dict(status='placement_unresolved', error=str(exc),
                        next_tool='segment_scene_view')

    def _register_generated_asset(self,handle,name,frame_index,time_s,result,*,reused,entity_id=None):
        from agent_retarget.scene_init.usdcraft_native import materialize
        native = materialize(result['compiled'],{str(p):digest(p) for p in result['dependencies']},
                             Path(result['binding']).parent/'native')
        mesh=Path(result['mesh'])
        preview=Path(result['preview'])
        image_handle=handle+'_preview'
        self.images[image_handle]=dict(path=str(preview),record=dict(image_handle=image_handle,
            image_sha256=digest(preview),kind='compiled_usdcraft_geometry',frame_index=frame_index,
            source_time_s=time_s))
        self.assets[handle]=dict(asset_id=handle,asset_source_dataset='USDCraft Generation',
            description=name,mesh_path=str(mesh),mesh_sha256=digest(mesh),units_to_m=1.,
            compiled_sha256=digest(result['compiled']),usdcraft_native=native,entity_id=entity_id)
        self.save()
        return dict(asset_handle=handle,image_handle=image_handle,compiled_sha256=self.assets[handle]['compiled_sha256'],reused=reused,
                    qualification='Fit the generated mesh on original calibrated views, then recheck the compiled scene.')

    def inspect_asset_geometry(self,asset_handle):
        import trimesh
        if asset_handle not in self.assets:raise ToolFeedbackError('Unknown asset handle')
        from .scene_asset_patch import visual_fitting_asset

        row=visual_fitting_asset(self, asset_handle);mesh=trimesh.load(row['mesh_path'],force='mesh',process=False,skip_materials=True);bounds=mesh.bounds;centre=bounds.mean(0);span=np.ptp(mesh.vertices,axis=0);grid=np.array(np.meshgrid(*[[-.1,0,.1]]*2)).reshape(2,-1).T;features=[]
        for axis in range(3):
            other=[i for i in range(3) if i!=axis]
            for sign in [-1,1]:
                origins=np.tile(centre,(9,1));origins[:,other]+=grid*span[other];origins[:,axis]=bounds[int(sign==1),axis]+sign*.001;directions=np.zeros_like(origins);directions[:,axis]=-sign
                locations,rays,_=mesh.ray.intersects_location(origins,directions,multiple_hits=True);depth=[]
                for i in range(9):
                    hits=locations[rays==i];depth.append(None if not len(hits) else float(np.min(abs(hits[:,axis]-origins[i,axis]))-.001))
                features.append(dict(axis=axis,side_sign=sign,central_ray_material_depth_m=depth))
        return dict(asset_handle=asset_handle,bounds_m=bounds.tolist(),watertight=bool(mesh.is_watertight),face_depths=features,scope='Actual CAD surface geometry, not identification of the source object or dynamic certification')

    def segment_view(self,entity_handle,image_handle,box_xyxy,point_prompts,reason):
        entity_handle=self.entity_handle(entity_handle)
        return self._finish_mask(self._prepare_mask(entity_handle,image_handle,box_xyxy,point_prompts,reason))

    def _prepare_mask(self,entity_handle,image_handle,box_xyxy,point_prompts,reason):
        self.entity(entity_handle)
        image = self.images.get(image_handle)
        if image is None or image['record'].get('kind') != 'original_calibrated_scene_view':
            raise ToolFeedbackError('Select an original calibrated RGB view for placement')
        if image_handle not in self.seen() and image_handle not in self.received_originals({image_handle: image['record']}):
            raise ToolFeedbackError('Observe the calibrated source image before prompting SAM')
        from agent_retarget.rgbd.segmentation import sam_prompts
        image=self.images[image_handle];path=Path(image['path'])
        from PIL import Image
        with Image.open(path) as im:size=list(im.size)
        sam_prompts(dict(box_xyxy=box_xyxy,point_prompts=point_prompts),*size)
        sam=self.cfg['sam']
        if {str(p) for p in provider_files('sam',sam)}!=set(sam['input_sha256']) or not Path(sam['python']).is_file():
            raise ValueError('Bind the installed SAM interpreter, source and exact checkpoint for segmentation')
        for filename,expected in sam['input_sha256'].items():
            if verified_digest(filename)!=expected:
                raise ValueError(f'Changed bound SAM input: {filename}')
        if verified_digest(path) != image['record']['image_sha256']:
            raise ValueError('Source RGB changed since observation')
        existing = self._matching_mask(entity_handle, image_handle, box_xyxy, point_prompts)
        if existing is not None:
            return dict(existing=existing)
        identity = dict(entity_handle=entity_handle, image_handle=image_handle,
                        image_sha256=image['record']['image_sha256'], box_xyxy=box_xyxy,
                        point_prompts=point_prompts, provider=sam['input_sha256'])
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        pending = None
        for folder in sorted(self.root.glob('sam_[0-9][0-9][0-9]'), reverse=True):
            resource, request = folder/'RESOURCE.json', folder/'MASK_REQUEST.json'
            if resource.is_file() and request.is_file():
                if (json.loads(resource.read_bytes()).get('state') == 'deferred_no_gpu'
                        and json.loads(request.read_bytes()) == identity):
                    pending = folder
                    break
        if not self.image_room():
            raise ToolFeedbackError('This stage has no room for another overlay.')
        if pending is None and self.counts['sam'] >= self.limits['sam'] and not self.unlimited_scene_evidence('sam'):
            raise ToolFeedbackError('Declared SAM attempt budget exhausted.')
        return dict(existing=None, entity_handle=entity_handle, image_handle=image_handle, box_xyxy=box_xyxy,
                    point_prompts=point_prompts, reason=reason, size=size, pending=pending, identity=identity, key=key)

    def _matching_mask(self, entity_handle, image_handle, box, points):
        from importlib.util import find_spec
        image = self.images[image_handle]['record']
        sam = self.cfg['sam']
        for handle, saved in self.masks.items():
            if (saved['entity_handle'], saved['image_handle']) != (entity_handle, image_handle):
                continue
            seeds = json.loads(Path(saved['seeds']).read_bytes())
            seed, = seeds['objects']
            if seed['box_xyxy'] != box or seed['point_prompts'] != points:
                continue
            manifest = Path(saved['masks'])
            op = manifest.parent.parent
            result = json.loads(manifest.read_bytes())
            row, = result['objects']
            origin_path, policy_path = op/'PROVIDER_ORIGIN.json', op.parent/'POLICY.json'
            if not origin_path.is_file() or not policy_path.is_file():
                continue  # Unattributed legacy masks cannot serve an exact-repeat call.
            origin = json.loads(origin_path.read_bytes())
            module = 'agent_retarget.rgbd.segmentation'
            policy = json.loads(policy_path.read_bytes())
            if (policy.get('sam_on_demand_input_sha256') != sam['input_sha256']
                    or result['provider_version'] != sam['version']
                    or any(origin['verified_modules'].get(name, {}).get('sha256') != verified_digest(find_spec(name).origin)
                           for name in ('agent_retarget', 'agent_retarget.rgbd', module))):
                continue
            overlay = self.images[handle + '_overlay']
            run = json.loads((op/'EXECUTION.json').read_bytes())
            if (run.get('state') != 'complete' or run.get('returncode') != 0
                    or run['command'][0] != sam['python'] or origin['module'] != module
                    or result['provider'] != 'official.sam3' or result['ground_truth_mask_used'] is not False
                    or seeds['original_image_handle'] != image_handle or seeds['source_manifest_sha256'] != verified_digest(self.plan['manifest'])
                    or seed['rgb_sha256'] != image['image_sha256'] or seed['frame_index'] != image['frame_index']
                    or overlay['record'].get('kind') != 'estimated_scene_segmentation_not_GT'
                    or (overlay['record'].get('view_id'), overlay['record'].get('frame_index')) != (image['view_id'], image['frame_index'])
                    or result['seeds_sha256'] != verified_digest(saved['seeds'])
                    or any(row[k] != seed[k] for k in ('handle','rgb_sha256','frame_index','box_xyxy','point_prompts'))
                    or result['checkpoint_sha256'] != sam['input_sha256'][sam['checkpoint']]
                    or result['bpe_sha256'] != sam['input_sha256'][sam['bpe']]
                    or row['mask_pixels'] <= 0 or row['mask_sha256'] != saved['sha256']
                    or manifest.parent/row['mask'] != Path(saved['path']) or verified_digest(saved['path']) != saved['sha256']
                    or verified_digest(overlay['path']) != overlay['record']['image_sha256']):
                raise ValueError('Stored scene SAM evidence no longer matches its inputs and output')
            return dict(mask_handle=handle, mask_pixels=row['mask_pixels'], overlay=overlay['record'],
                        estimated_only=True, reused=True)
        return None

    def _finish_mask(self, request):
        if request['existing'] is not None:
            return request['existing']
        entity_handle, image_handle = request['entity_handle'], request['image_handle']
        box_xyxy, point_prompts = request['box_xyxy'], request['point_prompts']
        reason, size = request['reason'], request['size']
        image = self.images[image_handle]
        path, sam = Path(image['path']), self.cfg['sam']
        from agent_retarget.rgbd.stage_gpu import GpuAdmissionDeferred

        folder = request['pending']
        if folder is None:
            serial = self.reserve('sam')
            folder = self.root/f'sam_{serial:03d}'
            seed = folder/'seed'
            seed.mkdir(parents=True)
            import shutil
            shutil.copyfile(path, seed/'source.png')
            item = dict(handle='object_0', frame_index=image['record']['frame_index'], image='source.png',
                        rgb_sha256=digest(path), box_xyxy=box_xyxy, point_prompts=point_prompts,
                        prompt_origin='rua_scene_completion', reason=reason)
            dump(seed/'SEEDS.json', dict(schema='dex-observed-object-seeds-v1', image_size=size, objects=[item],
                 source_manifest_sha256=digest(self.plan['manifest']), original_image_handle=image_handle))
            dump(folder/'MASK_REQUEST.json', request['identity'])
        else:
            serial = int(folder.name.rsplit('_', 1)[1])
            seed = folder/'seed'
        arguments = ['segment', '--seeds', seed/'SEEDS.json', '--checkpoint', sam['checkpoint'],
                     '--source', sam['source'], '--bpe', sam['bpe'], '--output', folder/'mask']
        try:
            run_provider('sam', sam, folder, 'agent_retarget.rgbd.segmentation', arguments,
                         {**self.fixed, **sam['input_sha256'], str(path): digest(path)},
                         timeout_s=self.limits['provider_wall_s'], gpu_wait_timeout_s=35)
        except GpuAdmissionDeferred as deferred:
            return dict(state='gpu_deferred', request_id=request['key'], gpu_wait_s=deferred.wait_s,
                        cached_seed=True, mask_available=False,
                        next_action='Use bound meshes, calibrated RGB and installed physical evidence wherever sufficient. Continue independent work. Retry these exact prompts when the missing mask still determines a specific registration; no mask has been produced.')
        result=json.loads((folder/'mask/MASKS.json').read_text());row=result['objects'][0];handle=f'mask_{serial:03d}';overlay=folder/'mask/object_0_overlay.jpg';overlay_handle=handle+'_overlay'
        self.masks[handle]=dict(entity_handle=entity_handle,image_handle=image_handle,path=str(folder/'mask'/row['mask']),sha256=row['mask_sha256'],seeds=str(seed/'SEEDS.json'),masks=str(folder/'mask/MASKS.json'))
        record=dict(image['record'],image_handle=overlay_handle,image_sha256=digest(overlay),kind='estimated_scene_segmentation_not_GT');self.images[overlay_handle]=dict(path=str(overlay),record=record);self.save()
        return dict(mask_handle=handle,mask_pixels=row['mask_pixels'],overlay=record,estimated_only=True)

    def mask_manifest(self,entity_handle,view_bundle,mask_handles,folder,*,instance_key=None):
        entity_handle=self.entity_handle(entity_handle)
        self.entity(entity_handle)
        if view_bundle not in self.views:raise ToolFeedbackError('Unknown calibrated views')
        packet=self.views[view_bundle];manifest=Path(packet['path']);views=json.loads(manifest.read_text())['views'];rows=[]
        for handle in mask_handles:
            if handle not in self.masks:raise ToolFeedbackError('Unknown actual SAM mask')
            mask=self.masks[handle]
            if mask['entity_handle']!=entity_handle or mask['image_handle'] not in packet['image_handles']:raise ToolFeedbackError('Masks must observe the same entity at the supplied simultaneous views')
            v=views[packet['image_handles'].index(mask['image_handle'])]
            rows.append(dict(view_id=v['view_id'],mask=mask['path'],mask_sha256=mask['sha256'],rgb_sha256=v['image_sha256'],provenance=dict(provider='rua_scene_completion_SAM',seeds_sha256=digest(mask['seeds']),masks_sha256=digest(mask['masks']))))
        if len(rows)<2 or len({r['view_id'] for r in rows})!=len(rows):raise ToolFeedbackError('At least two distinct verified calibrated views are required; inspect returned release/cache/fetch availability instead of treating missing cached PNGs as absent cameras')
        ident='context_'+entity_handle
        instance={}
        if instance_key is not None:
            finding=self.entity(entity_handle)
            if (finding.get('role') not in ('tracked_target','passive_dynamic')
                    or not finding.get('construction_order') or finding.get('source_task_card')!=self.plan.get('source_task_card')):
                raise ToolFeedbackError('An instance key requires a source-bound movable construction order')
            member=dict(card=finding['source_task_card'],entity_id=finding['card_entity'],instance_key=instance_key)
            ident='context_instance_'+hashlib.sha256(json.dumps(
                [member['card']['sha256'],member['entity_id'],instance_key],ensure_ascii=False).encode()).hexdigest()[:24]
            instance['construction_instance']=member
        masks = dict(source_manifest_sha256=digest(manifest), object_id=ident, views=rows, **instance)
        if folder is None:
            return manifest, masks
        path=folder/'INSTANCE_MASKS.json'
        dump(path,masks)
        return manifest,path

    def create_template(self,entity_handle,view_bundle,mask_handles,primitive,reason):
        entity_handle=self.entity_handle(entity_handle)
        """Use mature solid primitive geometry for an unknown environment asset."""
        self.check_geometry_work(entity_handle)
        if self.cfg.get('prelude_mainline_v1') and primitive not in ('box','box_from_mask_bounds'):
            raise ToolFeedbackError('Use a calibrated box for simple bearing support. USDCraft is available for authored geometry.')
        import trimesh
        from agent_retarget.scene_init.multiview_registration import triangulate_centres
        from PIL import Image
        serial = self.reserve('asset_queries')
        folder = self.root/f'template_query_{serial:03d}'
        folder.mkdir()
        manifest,masks = self.mask_manifest(entity_handle,view_bundle,mask_handles,folder)
        original=json.loads(manifest.read_text());mask_rows=json.loads(masks.read_text())['views'];by={v['view_id']:v for v in original['views']};views=[]
        for row in mask_rows:views.append(dict(by[row['view_id']],mask=np.asarray(Image.open(row['mask']).convert('L'))>0))
        centre,_=triangulate_centres(views);sizes=[]
        for view in views:
            yx=np.argwhere(view['mask']);span=yx.max(0)-yx.min(0);e=np.asarray(view['camera_from_world']);depth=float((e@np.r_[centre,1.])[2]);sizes.append(float(span.max()*depth/np.mean(np.diag(np.asarray(view['intrinsics']))[:2])))
        diameter=float(np.median(sizes))
        if not np.isfinite(diameter) or diameter<=0:raise ToolFeedbackError('Calibrated mask extent is degenerate')
        seed = {}
        if primitive == 'box_from_mask_bounds':
            from agent_retarget.scene_init.multiview_registration import common_mask_spans
            try:
                extents = common_mask_spans(views)
            except ValueError as exc:
                raise ToolFeedbackError(str(exc)) from exc
            mesh = trimesh.creation.box(extents=extents)
            seed = dict(initial_world_axis_extents_m=extents,
                        extent_scope='Shared convex visible-mask cone spans. Occlusion may truncate them. Registration seed only.')
        elif primitive=='box':mesh=trimesh.creation.box(extents=[diameter]*3)
        elif primitive=='solid_cylinder':mesh=trimesh.creation.cylinder(radius=diameter/2,height=diameter,sections=32)
        else:raise ToolFeedbackError('Only explicit solid primitive templates are registered; a container is not a filled solid')
        path=folder/'model.obj';mesh.export(path);handle='asset_'+str(len(self.assets)).zfill(3)
        self.assets[handle]=dict(asset_id=folder.name,asset_source_dataset='parametric_geometry',asset_namespace='trimesh.creation',current_source_dataset=self.source.dataset,current_source_id=self.source.original_source_id,description=dict(kind=primitive,origin='Initial metric extent from calibrated instance rays; dimensions remain estimated'),mesh_path=str(path),mesh_sha256=digest(path),units_to_m=1.)
        dump(folder/'TEMPLATE.json',dict(self.assets[handle],reason=reason,source_manifest_sha256=digest(manifest),mask_manifest_sha256=digest(masks),initial_extent_m=diameter,**seed,actual_object_identity_known=False));self.save()
        return dict(asset_handle=handle,primitive=primitive,initial_extent_m=diameter,**seed,requires_visual_dimension_estimation=True,source_gt_modified=False)

    def _registration_guidance(self, handle):
        """Offer tentative image coordinates only for a failed fit on the original calibrated inputs."""
        from PIL import Image
        from agent_retarget.scene_init.multiview_registration import silhouette
        from scipy.ndimage import distance_transform_edt
        import trimesh

        row = self.registrations[handle]
        packet = json.loads(Path(row['path']).read_bytes())
        if packet.get('selected') is not None or not packet.get('objects'):
            return
        candidate = packet['objects'][0]
        if candidate.get('registration_accepted') is not False or not candidate.get('multi_view_silhouette_iou'):
            return
        ev = candidate['evidence']
        if 'mask_manifest' not in ev or digest(row['path']) != row['sha256']:
            return
        entity = row['entity_handle']
        card = self.entities[entity].get('source_task_card')
        if not card or card != self.plan.get('source_task_card') or digest(card['path']) != card['sha256']:
            return
        if any(digest(ev[key]) != ev[key+'_sha256'] for key in ('source_manifest','mask_manifest')):
            return
        source = json.loads(Path(ev['source_manifest']).read_bytes())
        labels = json.loads(Path(ev['mask_manifest']).read_bytes())
        if (labels['source_manifest_sha256'] != ev['source_manifest_sha256']
                or source['source_id'] != self.source.original_source_id
                or labels['object_id'] != candidate['object_id']
                or labels.get('construction_instance') != row.get('construction_instance')):
            return
        instance = row.get('construction_instance')
        if instance and (instance.get('card') != card or instance.get('entity_id') != self.entities[entity].get('card_entity')):
            return
        view_rows = [v for v in self.views.values() if v['sha256']==ev['source_manifest_sha256'] and v['path']==ev['source_manifest']]
        if len(view_rows) != 1:
            return
        views = {v['view_id']:(v,h) for v,h in zip(source['views'],view_rows[0]['image_handles'],strict=True)}
        scores = {r['view_id']:r['iou'] for r in candidate['multi_view_silhouette_iou']}
        if (len(views) != len(source['views']) or len(scores) != len(candidate['multi_view_silhouette_iou'])
                or len(labels['views']) != len(scores) or set(scores) != {r['view_id'] for r in labels['views']}):
            return
        if digest(candidate['mesh_path']) != candidate['mesh_sha256']:
            return
        mesh = trimesh.load(candidate['mesh_path'], force='mesh', process=False, skip_materials=True)
        pose = np.asarray(candidate['initial_transform_world'])
        offers = []
        for m in labels['views']:
            vid=m['view_id']
            if scores[vid] >= candidate['settings']['minimum_mean_iou']:
                continue
            view,image_handle = views[vid]
            image = self.images[image_handle]['record']
            if (image.get('kind')!='original_calibrated_scene_view' or image['view_id']!=vid
                    or image['image_handle']!=image_handle or image['image_sha256']!=view['image_sha256']
                    or self.images[image_handle]['path'] != view['image']
                    or image['frame_index']!=view['source_frame_index'] or view['image_sha256']!=m['rgb_sha256']
                    or digest(view['image'])!=m['rgb_sha256'] or digest(m['mask'])!=m['mask_sha256']):
                return
            originals = [h for h,v in self.masks.items() if v['path']==m['mask'] and v['sha256']==m['mask_sha256']
                         and v['image_handle']==image_handle and v['entity_handle']==entity]
            if len(originals)!=1:
                return
            with Image.open(m['mask']) as inp:
                if list(inp.size)!=view['image_size']:
                    return
                original = np.asarray(inp.convert('L'))>0
            pixels = silhouette(mesh.vertices,mesh.faces,pose,dict(view,mask=original),exact=True)
            if not pixels.any():
                continue
            height,width = original.shape
            # Use an actual point inside the projected silhouette, even for a hollow asset.
            distance = distance_transform_edt(np.pad(pixels,1))[1:-1,1:-1]
            y,x = np.unravel_index(np.argmax(distance),distance.shape)
            ys,xs = np.nonzero(pixels)
            box = [int(xs.min())/width,int(ys.min())/height,int(xs.max()+1)/width,int(ys.max()+1)/height]
            offers.append(dict(view=vid,frame=image['frame_index'],mask=originals[0],
                fit_iou=round(scores[vid],5),point_in_previous_mask=bool(original[y,x]),
                segment_scene_view=dict(entity_handle=entity,image_handle=image_handle,
                    box_xyxy=[round(n,6)for n in box],point_prompts=[
                        dict(xy=[round((int(x)+.5)/width,6),round((int(y)+.5)/height,6)],label=1)],
                    reason='Recheck the attributed object against an original calibrated view after a rejected mask fit.')))
        if offers:
            return dict(registration=handle,asset_id=candidate['asset_id'],registration_sha256=row['sha256'],
                mesh_sha256=candidate['mesh_sha256'],card_sha256=card['sha256'],views=offers,
                scope='Rejected fit only. Check its projected point and box in the original RGB, edit or discard as needed. '
                      'Only actual observations and a newly accepted registration may be used for installation.')

    def _with_registration_guidance(self, result, handle):
        # Optional diagnostics cannot replace the registration or alter admission.
        try:
            if hint := self._registration_guidance(handle):
                result['rejected_fit_projection'] = hint
        except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, ImportError) as error:
            result['projection_unavailable'] = type(error).__name__
        return result


    def inspect_registration(self,registration_handle,reason):
        from PIL import Image
        from agent_retarget.scene_init.multiview_registration import silhouette
        import trimesh

        if registration_handle not in self.registrations:
            raise ToolFeedbackError('Unknown registration')
        item = self.registrations[registration_handle]
        path = Path(item['path'])
        if digest(path) != item['sha256']:
            raise ToolFeedbackError('Bound registration receipt changed')
        packet = json.loads(path.read_text())
        selected, candidates = packet['selected'], packet['objects']
        if not candidates:
            return dict(registration_handle=registration_handle, status='no_candidates', images=[])
        candidate = candidates[selected if selected is not None else 0]
        admitted = selected is not None and candidate['registration_accepted'] is True
        if selected is not None and not admitted:
            raise ToolFeedbackError('Registration selected an unqualified candidate')
        fields = ('asset_id', 'mean_silhouette_iou', 'minimum_silhouette_iou',
                  'multi_view_silhouette_iou', 'mean_mask_reprojection_iou',
                  'minimum_mask_reprojection_iou', 'mask_reprojection_iou',
                  'collision_input_topology')
        diagnostic = {key: candidate[key] for key in fields if key in candidate}
        settings = candidate.get('settings', {})
        diagnostic.update(registration_handle=registration_handle, selected=selected,
                          registration_accepted=admitted,
                          thresholds={key: value for key, value in settings.items()
                                      if key.startswith('minimum_') and 'iou' in key},
                          reason=reason)
        status = 'accepted_visual_candidate' if admitted else 'rejected_candidate_diagnostic'
        scope = ('Estimated projection of selected geometry. Inspect opening, shape and pose before scene review.'
                 if admitted else
                 'Rejected fit. Use discrepancies to revise masks, viewpoints or template. This fit cannot be installed.')
        evidence = candidate['evidence']
        manifest = Path(evidence['source_manifest'])
        if digest(manifest) != evidence['source_manifest_sha256']:
            raise ToolFeedbackError('Bound source view manifest changed')
        views = json.loads(manifest.read_text())['views']
        if 'mask_manifest' in evidence:
            masks = Path(evidence['mask_manifest'])
            if digest(masks) != evidence['mask_manifest_sha256']:
                raise ToolFeedbackError('Bound instance mask manifest changed')
            labels = json.loads(masks.read_text())
            if labels['source_manifest_sha256'] != evidence['source_manifest_sha256']:
                raise ToolFeedbackError('Masks belong to different calibrated views')
            mask_by_view = {row['view_id']: row for row in labels['views']}
        elif 'surface_estimate' in evidence:
            surface = Path(evidence['surface_estimate'])
            if digest(surface) != evidence['surface_estimate_sha256']:
                raise ToolFeedbackError('Bound observed surface estimate changed')
            for name, signature in packet.get('input_sha256', {}).items():
                if digest(name) != signature:
                    raise ToolFeedbackError('Bound observed surface input changed')
            estimate = json.loads(surface.read_text())
            diagnostic['surface_estimate'] = estimate['estimate']
            diagnostic['local_support'] = candidate.get('local_support')
            scope = 'Projection of the bound observed surface against its calibrated source views. Its measured corners and fit are available; no instance mask overlap is claimed.'
            mask_by_view = {}
        else:
            raise ToolFeedbackError('Registration has no bound mask or observed surface evidence.')
        if not admitted:
            self._with_registration_guidance(diagnostic,registration_handle)
        names = [f'{registration_handle}_overlay_{i}' for i in range(len(views))]
        if all(name in self.images for name in names):
            return dict(diagnostic,status=status,scope=scope,images=[self.images[name]['record'] for name in names])
        if not self.image_room(len(views)):
            return dict(diagnostic,status=status,scope=scope,images=[],observation='No image budget remains for registration overlays')
        if digest(candidate['mesh_path']) != candidate['mesh_sha256']:
            raise ToolFeedbackError('Bound registration mesh changed')
        mesh = trimesh.load(candidate['mesh_path'],force='mesh',process=False,skip_materials=True)
        pose = np.asarray(candidate['initial_transform_world'])
        rows = []
        for name, view in zip(names, views, strict=True):
            if digest(view['image']) != view['image_sha256']:
                raise ToolFeedbackError('Bound registration RGB changed')
            image = np.asarray(Image.open(view['image']).convert('RGB'))
            projected = silhouette(mesh.vertices,mesh.faces,pose,dict(view,mask=np.zeros(image.shape[:2],bool)),exact=True)
            overlay = image.copy()
            target = mask_by_view.get(view['view_id'])
            regions = [(projected,[0,220,255])]
            if target is not None:
                if digest(target['mask']) != target['mask_sha256']:
                    raise ToolFeedbackError('Bound registration mask changed')
                observed = np.asarray(Image.open(target['mask']).convert('L')) > 0
                regions = [(projected & observed,[0,220,255]), (projected & ~observed,[255,64,96]),
                           (observed & ~projected,[255,197,55])]
            for region, color in regions:
                overlay[region] = (image[region]*.6+np.asarray(color)*.4).astype(np.uint8)
            image_path = path.parent/(name+'.png')
            Image.fromarray(overlay).save(image_path)
            kind = 'estimated_geometry_projection_not_GT' if admitted else 'rejected_registration_projection_not_GT'
            record = dict(image_handle=name,image_sha256=digest(image_path),
                          frame_index=view.get('source_frame_index',0),source_time_s=view['source_time_s'],
                          kind=kind,view_id=view['view_id'])
            self.images[name] = dict(path=str(image_path),record=record)
            rows.append(record)
        self.save()
        return dict(diagnostic,status=status,scope=scope,images=rows,
                    overlay_colors=(dict(overlap='cyan',projection_only='red',mask_only='yellow') if mask_by_view else dict(projection='cyan')))

    def numerical(self,operation,arguments,folder,*,vision=False):
        return numerical_request(self.cfg,self.fixed,operation,arguments,folder,vision=vision)

    def inspect_collision_candidate(self,candidate_handle):
        if candidate_handle not in self.collision_candidates:raise ToolFeedbackError('Unknown host-bound collision candidate')
        from agent_retarget.scene_init.collision_migration import collision_provider_receipt
        row=self.collision_candidates[candidate_handle];path=Path(row['path'])
        if digest(path)!=row['sha256']:raise ValueError('Collision candidate changed')
        raw=json.loads(path.read_text());raw['production_audit']=dict(path=str(path),sha256=row['sha256'])
        value=collision_provider_receipt(raw,self.source.meshes[row['object_id']]);surface=json.loads(Path(value['production_admission']['measurements']['surface']['path']).read_text())
        return dict(candidate_handle=candidate_handle,object_id=row['object_id'],hulls=value['hulls'],
            source_sha256=value['source_sha256'],measurements={k:surface[k] for k in ('geometry_error_bound_m','maximum_source_to_collision_distance_m','maximum_collision_to_source_distance_m')},
            scope='Qualified source-local collision approximation only; independent native-frame scene compilation/recheck remains required')

    def rebuild_source_collision(self,object_id,reason):
        self.verify()
        if object_id not in self.source.meshes:raise ToolFeedbackError('Choose an actual bound source object')
        if object_id in self.collision_generation_attempts:raise ToolFeedbackError('Retain the deterministic generation result; do not repeat identical geometry work')
        profile=self.cfg.get('collision_fidelity_profile')
        if profile is None:raise ToolFeedbackError('An explicit frozen collision-fidelity profile is required')
        serial=self.reserve('asset_queries');folder=self.root/f'source_collision_{serial:03d}'
        self.collision_generation_attempts[object_id]=dict(output=str(folder),status='started');self.save()
        try:
            self.numerical('source_collision_candidate',dict(source_bundle=str(self.source.bundle),object_id=object_id,profile=profile,
                cache=self.cfg['cache'],read_only_caches=self.cfg['read_only_caches'],output=str(folder)),folder.parent/(folder.name+'_provider'))
        except Exception:
            self.collision_generation_attempts[object_id]['status']='failed';self.save();raise
        path=folder/'RESULT.json';handle=f'collision_{len(self.collision_candidates):03d}'
        self.collision_candidates[handle]=dict(object_id=object_id,path=str(path),sha256=digest(path))
        self.collision_generation_attempts[object_id]['status']='measured_candidate';self.save()
        return dict(self.inspect_collision_candidate(handle),reason=reason,new_geometry_cost_recorded=True,physics_steps=0)

    def audit_scene_geometry(self,reason):
        self.verify()
        if self.initial_geometry_audit:
            ref=self.initial_geometry_audit;path=Path(ref['path'])
            if digest(path)!=ref['sha256']:raise ValueError('Initial numerical geometry evidence changed')
        else:
            path=self.root/'geometry_audit/GEOMETRY_AUDIT.json'
            if not path.exists() or self.plan.get('source_task_card'):
                path=geometry_audit(self.source.bundle,self.cfg,self.source.scene,path.parent,self.fixed,plan=self.plan)
        report=json.loads(path.read_text())
        if report['model_sha256']!=digest(self.source.scene/'model.mjb'):raise ValueError('Numerical geometry evidence belongs to another model')
        if report.get('dexagent'):
            from agent_retarget.scene_init.dexagent_admission import contact_evidence
            identity = report['dexagent']['identity']
            if identity['card'] != self.plan.get('source_task_card') or report['source_task_card'] != identity['card']:
                raise ValueError('Installed contact measurements belong to another source card')
            for name, signature in identity['inputs'].items():
                if verified_digest(self.source.scene/name) != signature:
                    raise ValueError('Installed contact measurement input changed: ' + name)
            return dict(reason=reason, policy=identity['policy'], complete=report['complete'],
                        source_task_card=identity['card'], model_sha256=report['model_sha256'],
                        objects={uid:contact_evidence(report, uid) for uid in report['dexagent']['objects']})
        return dict(reason=reason,profile=report['profile'],complete=report['complete'],objects={uid:dict(
            body=row['body'],source_import_equivalent=row['source_import_equivalent'],
            compiled_visual_source_bidirectional_max_nn_m=row['compiled_visual_source_bidirectional_max_nn_m'],
            compiled_visual_surface_scores=row.get('compiled_visual_surface_scores'),
            source_import_numerical_tolerance_m=row['source_import_numerical_tolerance_m'],
            maximum_source_to_collision_distance_m=row.get('surface',{}).get('maximum_source_to_collision_distance_m'),
            maximum_collision_to_source_distance_m=row.get('surface',{}).get('maximum_collision_to_source_distance_m'),
            trusted_void_occupied_count=row.get('free_space',{}).get('trusted_void_occupied_count'),
            missing=row.get('missing'),complete=row.get('complete')) for uid,row in report['objects'].items()},
            scope='Actual source/compiled geometry checker, reused by code/skills; no trajectory or dynamics criterion')

    def prepare_collision_revision(self,candidate_handles,reason):
        providers={}
        for handle in candidate_handles:
            self.inspect_collision_candidate(handle);row=self.collision_candidates[handle]
            if row['object_id'] in providers:raise ToolFeedbackError('Choose one qualified collision provider per source object')
            providers[row['object_id']]=dict(path=row['path'],sha256=row['sha256'])
        if not providers:raise ToolFeedbackError('Choose at least one bound collision provider')
        self.verify()
        request = dict(source_bundle=str(self.source.bundle), source_plan=str(self.plan_path), providers=providers)
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        for handle, saved in self.scenes.items():
            if saved.get('collision_request_sha256') == key:
                if digest(saved['revision']) != saved['sha256']:
                    raise ValueError('Installed collision revision changed')
                value = json.loads(Path(saved['revision']).read_bytes())
                return dict(scene_handle=handle, status=value['status'], source_gt_unchanged=True, physics_steps=0,
                            original_native_frame_and_mechanics_verified=True, reason=reason,
                            independent_recheck_required=saved.get('review') is None)
        geometry_signature=hashlib.sha256(json.dumps(
            {'collisions':{name:row['sha256'] for name,row in providers.items()}},sort_keys=True).encode()).hexdigest()
        serial = self.next_slot('scene_candidates',geometry_signature=geometry_signature)
        handle = f'scene_{serial:03d}'
        # A failed provider has not produced a candidate. Preserve its request and allow a corrected
        # selection to use the same logical slot. Publish a finished revision before charging the slot.
        folder = self.root / (handle + '_collisions_' + key[:20])
        folder.mkdir(exist_ok=True)
        attempts = sorted(folder.glob('work_*'))
        finished = [d for d in attempts if (d/'revision/REVISION.json').is_file()
                    and (d/'provider/EXECUTION.json').is_file()
                    and json.loads((d/'provider/EXECUTION.json').read_bytes()).get('returncode') == 0]
        if finished:
            dest = finished[-1]
            previous = json.loads((dest/'provider/REQUEST.json').read_bytes())
            if previous != dict(operation='replace_source_collisions',
                                arguments=dict(request, output=str(dest/'revision'))):
                raise ValueError('Collision revision does not match the selected request')
            from .perception import verify_provider_origin
            verify_provider_origin(dest/'provider', 'agent_retarget.scene_init.context_tools')
        else:
            dest = folder/f'work_{len(attempts):03d}'
            dest.mkdir()
            self.numerical('replace_source_collisions', dict(request, output=str(dest/'revision')), dest/'provider')
        revision = dest/'revision/REVISION.json'
        value = json.loads(revision.read_bytes())
        self.scenes[handle] = dict(revision=str(revision), sha256=digest(revision), review=None,
                                  collision_request_sha256=key,geometry_signature=geometry_signature)
        self.counts['scene_candidates'] = serial + 1
        self.save()
        return dict(scene_handle=handle,status=value['status'],source_gt_unchanged=True,physics_steps=0,
            original_native_frame_and_mechanics_verified=True,reason=reason,independent_recheck_required=True)

    def estimate_visible_rim(self,view_bundle,points_by_image,point_uncertainty_px,reason):
        if view_bundle not in self.views:raise ToolFeedbackError('Unknown calibrated views')
        packet=self.views[view_bundle];v=json.loads(Path(packet['path']).read_text());observed={}
        for handle,points in points_by_image.items():
            if handle not in packet['image_handles'] or handle not in self.seen():raise ToolFeedbackError('Rim points require images attached to this model round')
            observed[v['views'][packet['image_handles'].index(handle)]['view_id']]=points
        folder=self.root/f'rim_{len(self.rims):03d}';folder.mkdir();path=folder/'OBSERVATIONS.json'
        dump(path,dict(source_manifest_sha256=digest(packet['path']),provenance=dict(provider='rua_scene_completion',reason=reason,open_interior_visually_observed=True),point_uncertainty_px=point_uncertainty_px,views=observed))
        self.numerical('rim',dict(manifest=packet['path'],observations=str(path),output=str(folder/'estimate')),folder/'provider',vision=True)
        result=json.loads((folder/'estimate/CIRCLE.json').read_text());handle=folder.name;self.rims[handle]=dict(path=str(folder/'estimate/CIRCLE.json'),sha256=digest(folder/'estimate/CIRCLE.json'),view_bundle=view_bundle);self.save()
        return dict(rim_handle=handle,**{k:result[k] for k in ('centre_world_m','radius_m','normal_world','normal_sensitivity_angle_deg','normalized_curve_residual_rms')},scope='Calibrated RGB estimate, not GT or measured Depth')

    @staticmethod
    def _registration_inputs(args, masks):
        # A description of the same derived shape has no effect on the numerical fit.
        values = {key: value for key, value in args.items() if key not in ('masks', 'output')}
        if shape := values.get('template_shape'):
            values['template_shape'] = {key: value for key, value in shape.items() if key != 'provenance'}
        return dict(arguments=values, masks=masks)

    def _retained_registration(self, inputs, solver):
        from agent_retarget.scene_init import multiview_registration

        for folder in sorted(self.root.glob('registration_*'), reverse=True):
            request = folder/'REGISTRATION_REQUEST.json'
            provider = folder/'provider'
            if request.is_file():
                if json.loads(request.read_bytes()) != dict(input=inputs, solver_sha256=solver):
                    continue
            else:
                # Archived attempts used only the provider's request. Only carry
                # forward the same implementation, files and numerical inputs.
                origin, prior = provider/'PROVIDER_ORIGIN.json', provider/'REQUEST.json'
                if not origin.is_file() or not prior.is_file():
                    continue
                source = Path(json.loads(origin.read_bytes())['source_root'])
                previous_solver = source/'agent_retarget/scene_init'/Path(multiview_registration.__file__).name
                if not previous_solver.is_file() or digest(previous_solver) != solver:
                    continue
                archived = json.loads(prior.read_bytes())
                if archived.get('operation') != 'registration':
                    continue
                old = archived['arguments']
                if self._registration_inputs(old, json.loads(Path(old['masks']).read_bytes())) != inputs:
                    continue
            result = folder/'fit/REGISTRATION.json'
            if result.is_file():
                recorded = json.loads(result.read_bytes())
                if recorded.get('program_sha256') == solver and all(
                        digest(path) == signature for path, signature in recorded['input_sha256'].items()):
                    return folder
                raise ValueError('Retained registration result or its bound inputs changed')
            execution = provider/'EXECUTION.json'
            if execution.is_file() and json.loads(execution.read_bytes()).get('timed_out') is True:
                raise ToolFeedbackError(f'The same registration {folder.name} already timed out. '
                                        'Reuse its asset and masks. Change a fitting input for another attempt, '
                                        'or resume with the corrected registration solver.')
        return None

    def register_background(self,entity_handle,view_bundle,mask_handles,asset_handles,template_shape,opening_direction_local,rim_handle,reason,instance_key=None,retain_visual_registration=None):
        entity_handle=self.entity_handle(entity_handle)
        self.check_geometry_work(entity_handle)
        if retain_visual_registration is not None and self.cfg.get('prelude_mainline_v1'):
            from .scene_asset_patch import retain_registration

            self.verify()
            return retain_registration(self, entity_handle, retain_visual_registration, asset_handles)
        if not view_bundle or not mask_handles:
            raise ToolFeedbackError('Supply calibrated views and masks, or the verified retained visual registration for a collision-only patch.')
        if not asset_handles or len(set(asset_handles))!=len(asset_handles) or len(asset_handles)>7 or any(h not in self.assets for h in asset_handles):raise ToolFeedbackError('Choose up to seven actual catalogue/template handles')
        if template_shape and len(asset_handles)!=1:raise ToolFeedbackError('Dimension estimation uses one explicitly chosen geometry template')
        from .scene_asset_patch import visual_fitting_asset

        self.verify()
        manifest, masks = self.mask_manifest(entity_handle, view_bundle, mask_handles, None,
                                             instance_key=instance_key)
        candidates = [visual_fitting_asset(self, handle) for handle in asset_handles]
        orientation = None
        # A released USDCraft model already has metric collision geometry and inertia.
        # Fit its rigid pose to the masks that will be used to place it.
        if len(candidates) == 1 and candidates[0].get('usdcraft_native'):
            template_shape = None
        if rim_handle is not None:
            if rim_handle not in self.rims or self.rims[rim_handle]['view_bundle']!=view_bundle:raise ToolFeedbackError('Rim estimate must belong to these source views')
            path=Path(self.rims[rim_handle]['path']);rim=json.loads(path.read_text());angle=rim['normal_sensitivity_angle_deg']
            if not 0<angle<90:raise ToolFeedbackError('Rim direction unresolved; inspect source evidence')
            orientation=dict(direction_local=opening_direction_local,direction_world=rim['normal_world'],minimum_cosine=float(np.cos(np.deg2rad(angle))),provenance=dict(rim_estimate_sha256=digest(path),source='Observed opening and actual template geometry, not category default'))
        import mujoco
        model=mujoco.MjModel.from_binary_path(str(self.source.scene/'model.mjb'));floor=model.geom('floor');rotation=np.empty(9);mujoco.mju_quat2Mat(rotation,floor.quat);normal=rotation.reshape(3,3)[:,2]
        plane=dict(normal_world=normal.tolist(),offset_world_m=float(normal@floor.pos),provenance=dict(kind='Inherited collision arena prior, not measured tabletop',model_sha256=digest(self.source.scene/'model.mjb')))
        from agent_retarget.scene_init import multiview_registration
        settings=multiview_registration.RegistrationSettings(mask_roi=True).__dict__
        if template_shape is not None and set(template_shape)!={'axes_local','scale_groups'}:raise ToolFeedbackError('Only template axes/groups are agent-writable; numerical bounds and acceptance stay host-owned')
        shape=None if template_shape is None else dict(template_shape,minimum_scales=[.4]*len(template_shape['scale_groups']),maximum_scales=[1.6]*len(template_shape['scale_groups']),provenance=dict(provider='rua_scene_completion',reason=reason,tracked_source_assets_unchanged=True))
        args = dict(manifest=str(manifest), candidates=candidates, settings=settings, support_plane=plane,
                    orientation_constraint=orientation, template_shape=shape)
        inputs = self._registration_inputs(args, masks)
        solver = digest(multiview_registration.__file__)
        folder = self._retained_registration(inputs, solver)
        if folder is None:
            serial = self.reserve('registrations')
            folder = self.root/f'registration_{serial:03d}'
            folder.mkdir()
            mask_path = folder/'INSTANCE_MASKS.json'
            dump(mask_path, masks)
            args.update(masks=str(mask_path), output=str(folder/'fit'))
            dump(folder/'REGISTRATION_REQUEST.json', dict(input=inputs, solver_sha256=solver))
            self.numerical('registration', args, folder/'provider')
        registration = folder/'fit/REGISTRATION.json'
        result = json.loads(registration.read_bytes())
        handle = folder.name
        self.registrations[handle] = dict(path=str(registration), sha256=digest(registration), entity_handle=entity_handle)
        if instance_key is not None:
            self.registrations[handle]['construction_instance'] = masks['construction_instance']
        self.save()
        diagnostic = dict(registration_handle=handle,entity_handle=entity_handle,entity=self.entities[entity_handle]['entity'],selected=result['selected'],candidates=[{k:r[k] for k in ('asset_id','registration_accepted','mean_silhouette_iou','minimum_silhouette_iou','initial_transform_world','template_shape_estimate','collision_input_topology') if k in r} for r in result['objects']],physical_task_success=None)
        return self._with_registration_guidance(diagnostic,handle) if result['selected'] is None else diagnostic

    def select_support_replacement(self,object_id,inferred_geom,reason):
        """Only a prior appended estimated body and a named inferred disk can be replaced."""
        condition=self.plan.get('scene_condition',{})
        from agent_retarget.retarget.stage_source import bind_provided
        inheritance=json.loads((self.source.scene/'NATIVE_CONTEXT_INHERITANCE.json').read_text())
        seen=set()
        while condition:
            parent=Path(condition['parent_plan']).resolve()
            if parent in seen or digest(parent)!=condition['parent_plan_sha256']:
                raise ValueError('Parent scene plan changed or lineage is cyclic')
            seen.add(parent)
            plan=json.loads(parent.read_text())
            prior=bind_provided(plan['provided_source'],self.root/f'replacement_parent_{len(seen)}',plan['manifest'], camera_handoff=plan.get('calibrated_camera_handoff'))
            if digest(prior.scene/'model.mjb')==inheritance['original_model_sha256']:
                break
            condition=plan.get('scene_condition')
        else:
            raise ToolFeedbackError('Cannot bind the actual native parent of this appended registration')
        if (digest(prior.scene/'scene.xml')!=inheritance['original_native_scene_xml_sha256']
                or inheritance['appended_context_ids']!=[object_id]):
            raise ToolFeedbackError('The selected identity must match the single appended native registration')
        removed=inheritance['removed_inferred_support_geoms']
        if removed and removed!=[inferred_geom]:
            raise ToolFeedbackError('Replacing this estimate must retain its previously verified disk supersession')
        rows=lambda s:json.loads((s.scene/'RECONSTRUCTED_BACKGROUND.json').read_text())['objects']
        if rows(self.source)[:-1]!=rows(prior) or rows(self.source)[-1]['object_id']!=object_id:
            raise ToolFeedbackError('Choose the sole appended estimated registration')
        if object_id in self.source.meshes or not inferred_geom.startswith('support_inferred_'):
            raise ToolFeedbackError('Only an estimated appended prop and an inferred support may be replaced')
        import mujoco
        m=mujoco.MjModel.from_binary_path(str(prior.scene/'model.mjb'))
        g=m.geom(inferred_geom)
        if g.bodyid[0]!=0 or int(g.type[0])!=int(mujoco.mjtGeom.mjGEOM_CYLINDER):raise ValueError('Expected world inferred disk')
        from copy import copy
        self.replacement_source=copy(prior)
        self.replacement_source.superseded_support=inferred_geom
        self.replacement_object=object_id
        dump(self.root/'SUPPORT_REPLACEMENT_REQUEST.json',dict(object_id=object_id,inferred_geom=inferred_geom,reason=reason,parent_plan=str(parent)))
        return dict(selected=object_id,inferred_geom=inferred_geom,geometry_prepared=False)

    def inspect_scene_materials(self, reason):
        from .scene_appearance import bound_visuals
        self.verify()
        return dict(objects=bound_visuals(self.source.scene,self.source.meshes),
                    source_id=self.source.original_source_id,
                    limits='Existing named noncolliding visual geoms. Full source task evidence is still required.')

    def material_witness(self, image_handle, evidence):
        """Resolve an exact consumed primary RGB to its received original camera."""
        from PIL import Image
        from agent_retarget.retarget.source_observations import export_calibrated_views,_camera_inputs
        folder=next((r for r in self.views.values() if image_handle in r['image_handles']),None)
        if folder:
            if digest(folder['path'])!=folder['sha256']:
                raise ValueError('Calibrated view receipt changed')
            for view in json.loads(Path(folder['path']).read_text())['views']:
                if view['image_sha256']==evidence['image_sha256'] and view['view_id']==evidence['view_id']:
                    return view, {folder['path']:folder['sha256']}
            raise ValueError('Selected calibrated view does not match received RGB')
        camera=_camera_inputs(self.source).get('remote_camera_binding.json')
        if not camera:
            raise ValueError('Use an actually received calibrated RGB handle for the selected frame')
        clock=Path(json.loads(Path(camera).read_text())['clock'])
        original=json.loads(clock.read_text());frame=evidence['frame_index']
        receiver=Path(self.image_paths([image_handle])[0])
        with Image.open(receiver) as pic:
            import numpy as np
            accepted=np.array(pic.convert('RGB'),dtype=np.int16)
        cache=self.root/'appearance'/(image_handle+'_calibration')
        packet=cache/'VIEWS.json'
        if not packet.is_file():
            cache.parent.mkdir(parents=True,exist_ok=True)
            packet=export_calibrated_views(self.source,cache,frame,camera_names=[original['view']],
                                           image_store=self.cfg.get('observation_store'))
        view,=json.loads(packet.read_text())['views']
        if (view['archive_encoded_sha256']!=original['frames'][frame]['original_sha256']
                or digest(view['image'])!=view['image_sha256']):
            raise ValueError('Primary original RGB and exact camera clock disagree')
        with Image.open(view['image']) as pic:
            archival=np.array(pic.convert('RGB'),dtype=np.int16)
        if (accepted.shape!=archival.shape or np.mean(np.abs(accepted-archival))>8):
            raise ValueError('RGB received by this model differs from the frame on the calibrated image clock')
        return view,{str(packet):digest(packet),str(receiver):digest(receiver),str(clock):digest(clock)}

    def bind_material_projection_evidence(self, reference):
        """Upload engineering counterexamples as actual diagnostics, never completed observations."""
        path=Path(reference['path']).resolve()
        if self.plan['input_sha256'].get(str(path))!=reference['sha256'] or digest(path)!=reference['sha256']:
            raise ValueError('Changed signed material projection evidence')
        packet=json.loads(path.read_text())
        if (packet.get('schema')!='dex-issued-scene-projection-review-v1'
                or packet['source']!=self.source.original_source_id
                or packet['actual_model_sha256']!=digest(Path(self.source.scene)/'model.mjb')
                or packet['scene_changed'] or packet['physics_changed']):
            raise ValueError('Material evidence belongs to another case or compiled model')
        output=[]
        for i,row in enumerate(packet['observations']):
            view_ref=row['source_camera_packet']
            if digest(view_ref['path'])!=view_ref['sha256']:
                raise ValueError('Changed original calibrated camera packet')
            data=json.loads(Path(view_ref['path']).read_text())
            if data['source_id']!=self.source.original_source_id:
                raise ValueError('Projection evidence carries a foreign source camera')
            view=next(v for v in data['views'] if v['view_id']==row['view'])
            if (view['source_frame_index']!=row['frame'] or digest(view['image'])!=view['image_sha256']):
                raise ValueError('Projection evidence differs from original camera timing or pixels')
            source_handle=f'material_witness_original_{i:02d}'
            original_record=dict(image_handle=source_handle,image_sha256=view['image_sha256'],frame_index=row['frame'],
                    source_time_s=view['source_time_s'],kind='original_calibrated_scene_view',view_id=row['view'])
            self.images[source_handle]=dict(record=original_record,path=view['image'])
            self.views[f'from_material_witness_{i:02d}']=dict(path=view_ref['path'],sha256=view_ref['sha256'],
                image_handles=[source_handle])
            paired=None
            if projection:=row.get('image'):
                if digest(projection['path'])!=projection['sha256']:
                    raise ValueError('Changed measured paired silhouette')
                paired=f'material_witness_projection_{i:02d}'
                self.images[paired]=dict(path=projection['path'],record=dict(image_handle=paired,image_sha256=projection['sha256'],
                    kind='actual_scene_visual_projection',frame_index=row['frame'],view_id=row['view'],object_id=row['object_id']))
            self.reserve_source_frames([row['frame']])
            output.append(dict(object_id=row['object_id'],source_frame=row['frame'],view=row['view'],
                original_rgb_handle=source_handle,geometry_overlay_handle=paired,
                actual_normalized_bbox=row.get('projection',{}).get('actual_normalized_bbox'),
                earlier_bad_polygon=row['prior_rejected_roi'],unusable_for_projection=row.get('error')))
        if not self.image_room(0):
            raise ValueError('Signed counterexamples exceed the combined image budget')
        self.save()
        return output

    def inspect_material_projection(self, requests, reason):
        from .scene_rgb_projection import planar_visual_uv,project_initial_rgb,released_body_pose
        self.verify()
        candidates=self.inspect_scene_materials(reason)['objects']
        original={r['image_handle']:r for r in self.observations.image_records()
                  if r.get('kind') not in ('depth','original_depth')}
        original.update({key:value['record'] for key,value in self.images.items()
                         if value['record'].get('kind')=='original_calibrated_scene_view'})
        known=self.seen() | self.received_originals(original)
        results=[]
        for row in requests:
            image=row['image_handle']; member=candidates.get(row['object_id'])
            picked=next((g for g in member['visuals'] if g['geom']==row['geom']),None) if member else None
            if image not in original or image not in known or not picked:
                results.append(dict(row,error='Select an actually received original RGB and a bound named visible geom.'))
                continue
            if not self.image_room():
                results.append(dict(row,error='Combined scene image budget exhausted.'))
                continue
            serial=len(self.images);handle=f'material_projection_{serial:03d}'
            output=self.root/'appearance'/(handle+'.png')
            evidence=original[image]
            try:
                view,inputs=self.material_witness(image,evidence)
                pose,proof=released_body_pose(self.source,row['object_id'],view)
                projection=project_initial_rgb(self.source.scene,row['geom'],view,None,output,
                    original_body_pose=pose,pose_receipt=proof,preview_only=True)
            except ValueError as error:
                results.append(dict(row,error=str(error)));continue
            record=dict(image_handle=handle,image_sha256=digest(output),frame_index=evidence['frame_index'],
                        kind='actual_scene_visual_projection',object_id=row['object_id'],view_id=view['view_id'])
            self.images[handle]=dict(record=record,path=str(output))
            results.append(dict(row,projection=projection,image=record,source_input_sha256=inputs))
        self.save()
        return dict(projections=results,objects_are_not_modified=True)

    def author_scene_appearance(self, object_id, geom, image_handle, method, polygon, reason, additional_witnesses=None):
        from .scene_appearance import sample_rgb
        self.verify()
        original={r['image_handle']:r for r in self.observations.image_records()
                  if r.get('kind') not in ('depth','original_depth')}
        original.update({k:v['record'] for k,v in self.images.items()
                         if v['record'].get('kind')=='original_calibrated_scene_view'})
        if image_handle not in original or image_handle not in (self.seen() | self.received_originals(original)):
            raise ToolFeedbackError('Use an original RGB image actually received by this builder.')
        evidence=original[image_handle]
        path=Path(self.image_paths([image_handle])[0]).resolve()
        if evidence['image_sha256']!=digest(path):
            raise ToolFeedbackError('Changed material evidence image')
        member=self.inspect_scene_materials(reason)['objects'].get(object_id)
        visual=next((r for r in member['visuals'] if r['geom']==geom),None) if member else None
        if visual is None:
            raise ToolFeedbackError('Choose the stable object ID and one of its actual visible, noncolliding geoms.')
        fixed={str(path):digest(path)}
        record=dict(schema='dex-scene-appearance-order-v1',source_id=self.source.original_source_id,
                    parent_model_sha256=digest(Path(self.source.scene)/'model.mjb'),object_id=object_id,
                    body=member['body'],geom=geom,method=method,evidence=evidence,
                    reason=reason,source_image=str(path),input_sha256=fixed)
        if additional_witnesses and method!='source_rgb_projected':
            raise ToolFeedbackError('Additional calibrated witnesses are only for projected texture authoring.')
        if method=='released_uv':
            if polygon is not None:
                raise ToolFeedbackError('Set polygon to null for exact released UV. Use RGB ROI for authoring an observed color.')
            texture=member['released_uv_texture']
            if not texture or not visual['uv_count']:
                raise ToolFeedbackError('This actual source and compiled asset have no compatible released UV texture.')
            if not texture['varying_visible_texture']:
                raise ToolFeedbackError('The released atlas is only a flat placeholder. Use source_rgb_roi or a calibrated source_rgb_projected witness.')
            record['texture']=texture['texture'];fixed.update(texture['input_sha256'])
        elif method=='source_rgb_roi':
            if polygon is None:
                raise ToolFeedbackError('Trace a normalized polygon inside a visible clean region of this entity.')
            try:
                from .scene_rgb_projection import inspect_source_roi
                view,refs=self.material_witness(image_handle,evidence)
                serial=len(self.appearances)
                # Diagnostic image and measurement remain available on rejected authoring:
                # do not silently sample another member or invent a texture.
                diagnostic=self.root/'appearance'/f'roi_{serial:03d}_{len(self.images):03d}.png'
                check=inspect_source_roi(self.source,self.source.scene,object_id,geom,view,polygon,diagnostic)
                measurement=check['measurement']
                if not check['qualified_for_color_sampling']:
                    handle=f'material_roi_counterexample_{len(self.images):03d}'
                    if self.image_room():
                        self.images[handle]=dict(path=str(diagnostic),record=dict(
                            image_handle=handle,image_sha256=digest(diagnostic),
                            frame_index=evidence['frame_index'],kind='actual_scene_visual_projection',
                            object_id=object_id,view_id=view['view_id']))
                        self.save()
                    else:
                        handle='combined photo allowance exhausted'
                    raise ValueError(f"Only {measurement['roi_on_projected_visual_fraction']:.1%} of the selected original ROI lies on the actual projected visual. {check['note']} Counterexample: {handle}")
                record['sample']=check['color_sample']
                fixed.update(refs);fixed[str(diagnostic)]=digest(diagnostic);fixed[str(Path(view['image']))]=view['image_sha256']
                record['roi_projection_evidence']={**measurement,'comparison_image':str(diagnostic)}
                if proof:=measurement.get('source_pose'):
                    if isinstance(proof,dict):fixed[proof['motion_path']]=proof['motion_sha256']
            except ValueError as error:
                raise ToolFeedbackError(str(error)) from error
        elif method=='source_rgb_projected':
            from .scene_rgb_projection import planar_visual_uv,project_initial_rgb,released_body_pose
            use=[dict(image_handle=image_handle,polygon=polygon),*(additional_witnesses or [])]
            if len(use)>4:
                raise ToolFeedbackError('Use at most four calibrated original witnesses for one visual.')
            seen=self.seen() | self.received_originals(original)
            current_atlas=None;projections=[];compiled=None;failed_witnesses=[]
            serial=len(self.appearances)
            try:
                if not visual['uv_count']:
                    mapping,compiled=planar_visual_uv(self.source.scene,geom,
                        self.root/'appearance'/f'planar_uv_{serial:03d}.obj')
                    record['derived_planar_uv']=mapping;fixed.update(mapping['input_sha256'])
                for i,witness in enumerate(use):
                    h=witness['image_handle']; e=original.get(h)
                    if not e or h not in seen or witness['polygon'] is None:
                        raise ValueError('Projection needs a polygon and a calibrated original RGB actually received by this builder.')
                    view,refs=self.material_witness(h,e)
                    pose,pose_receipt=released_body_pose(self.source,object_id,view)
                    projection=self.root/'appearance'/f'original_projected_{serial:03d}_{i:02d}.png'
                    try:
                        result=project_initial_rgb(self.source.scene,geom,view,witness['polygon'],projection,
                                                   base_atlas=current_atlas,compiled=compiled,original_body_pose=pose,
                                                   pose_receipt=pose_receipt)
                    except ValueError as error:
                        failed_witnesses.append(dict(image_handle=h,error=str(error)))
                        continue
                    if pose_receipt:
                        fixed[pose_receipt['motion_path']]=pose_receipt['motion_sha256']
                    fixed.update(refs)
                    current_atlas=result['texture']
                    projections.append({k:v for k,v in result.items() if k not in ('texture','input_sha256')})
                    fixed.update(result['input_sha256'])
                    fixed[view['image']]=view['image_sha256']
            except ValueError as error:
                raise ToolFeedbackError(str(error)) from error
            if not projections:
                raise ToolFeedbackError(f'No authored RGB witness qualified. Use inspect_scene_material_projection. {failed_witnesses}')
            record['texture']=current_atlas;record['projection']=projections
            record['rejected_projection_witnesses']=failed_witnesses
        else:
            raise ToolFeedbackError('Choose a supported appearance authoring method')
        serial=len(self.appearances);handle=f'appearance_{serial:03d}'
        if not self.unlimited_scene_evidence('asset_queries') and serial>=self.limits['asset_queries']:
            raise ToolFeedbackError('Appearance work order limit reached')
        folder=self.root/'appearance';folder.mkdir(exist_ok=True)
        output=folder/f'{handle}.json';dump(output,record)
        self.appearances[handle]=dict(path=str(output),sha256=digest(output));self.save()
        return dict(appearance_handle=handle,object_id=object_id,body=member['body'],geom=geom,method=method,
                    source_frame=evidence['frame_index'],sample=record.get('sample'),projection=record.get('projection'),rejected_projection_witnesses=record.get('rejected_projection_witnesses'),independent_review_pending=True)

    def prepare_appearance_revision(self, appearance_handles, registration_handles,
                                    stationary_evidence_frames, collision_candidate_handles, reason):
        return self.prepare_scene(registration_handles,stationary_evidence_frames,reason,
                                  collision_candidate_handles,appearance_handles)

    def prepare_scene(self,registration_handles,stationary_evidence_frames,reason,collision_candidate_handles=None,
                      appearance_handles=None,fixed_registration_handles=None,parent_scene_handle=None,
                      supersede_inferred_support=None,refresh_initialization=False,authored_physics_recovery=None,
                      episode_initialization=None,passive_joint_friction=None):
        self.verify()
        source=getattr(self,'replacement_source',self.source)
        source_plan=self.plan_path
        if parent_scene_handle is None and source is self.source:
            parent_scene_handle = getattr(self,'returned_scene_parent',None)
        if parent_scene_handle:
            from agent_retarget.retarget.stage_source import load

            if not self.raw_scene_owner() or source is not self.source:
                raise ToolFeedbackError('Choose a Scene Owner parent without a legacy replacement in progress.')
            _,publication=self.current_installed_candidate(parent_scene_handle)
            if publication is None:
                raise ToolFeedbackError('The selected parent has no installed scene.')
            source=load(publication['bundle'])
            prepared=Path(publication['prepared'])
            artifacts=('model.mjb','INITIALIZATION.npz')
            if (source.original_source_id!=self.source.original_source_id
                    or publication['manifest']!=self.plan['manifest']
                    or any(verified_digest(source.scene/name)!=verified_digest(prepared/name)
                           for name in artifacts)):
                raise ValueError('The selected parent does not bind this source and scene.')
            source_plan=Path(json.loads(Path(self.scenes[parent_scene_handle]['revision']).read_text())['reference_plan'])
        if episode_initialization is not None:
            if not parent_scene_handle or any((registration_handles,stationary_evidence_frames,
                    fixed_registration_handles,collision_candidate_handles,appearance_handles,
                    supersede_inferred_support,refresh_initialization,authored_physics_recovery,passive_joint_friction)):
                raise ToolFeedbackError('Select the installed parent and the sealed reset job alone.')
            from .prelude_functional_verifier import measure_command
            from .prelude_delivery import bind
            from .prelude_semantic_handoff import SourceOperation

            operation = SourceOperation(publication['source_task_card'], publication['manifest'])
            actual = {name:bind(prepared/name) for name in ('model.mjb','INITIALIZATION.npz')}
            actual['task_card.json'] = operation.binding
            workspace = Path(self.model_request()).resolve(strict=True).parents[2]
            measured = measure_command(workspace, episode_initialization['job'],
                                       episode_initialization['artifact'], actual)
            return self._refresh_initialization(parent_scene_handle,source,source_plan,replacement=measured)
        if passive_joint_friction is not None:
            if not parent_scene_handle or any((registration_handles,stationary_evidence_frames,
                    fixed_registration_handles,collision_candidate_handles,appearance_handles,
                    supersede_inferred_support,refresh_initialization,authored_physics_recovery)):
                raise ToolFeedbackError('Select the installed parent and its measured passive joint parameters alone.')
            from .prelude_functional_verifier import measure_command,compiled_receipt
            from .prelude_semantic_handoff import SourceOperation

            operation=SourceOperation(publication['source_task_card'],publication['manifest'])
            workspace=Path(self.model_request()).resolve(strict=True).parents[2]
            measured=measure_command(workspace,passive_joint_friction['job'],
                                     passive_joint_friction['artifact'],compiled_receipt(prepared,operation))
            revision=dict(parameters={key:passive_joint_friction[key] for key in ('object_id','joints')},
                          measurement=measured['measurements'],command=measured['command'])
            return self._refresh_initialization(parent_scene_handle,source,source_plan,passive_friction=revision)
        if authored_physics_recovery is not None:
            if any((registration_handles,collision_candidate_handles,appearance_handles,
                    fixed_registration_handles,supersede_inferred_support,refresh_initialization)):
                raise ToolFeedbackError('Select only the existing authored physics revision here.')
            if 'inherit_contact_from' in authored_physics_recovery:
                from agent_retarget.scene_init.context_revision import retained_contact_request
                if not parent_scene_handle or stationary_evidence_frames:
                    raise ToolFeedbackError('Choose the physical successor and its direct prior contact estimate.')
                request = retained_contact_request(self,parent_scene_handle,authored_physics_recovery)
                return self._refresh_initialization(parent_scene_handle,source,source_plan,retained_contact=request)
            from .scene_native_physics_recovery import recover
            return recover(self,source,source_plan,parent_scene_handle,authored_physics_recovery)
        if refresh_initialization:
            if not parent_scene_handle or any((registration_handles, collision_candidate_handles,
                                               appearance_handles, supersede_inferred_support)):
                raise ToolFeedbackError('Select the installed parent to refresh its passive reset, with no new geometry inputs.')
            return self._refresh_initialization(parent_scene_handle,source,source_plan)
        if supersede_inferred_support:
            retained_fixed = False
            if (parent_scene_handle and not any((registration_handles, fixed_registration_handles,
                     collision_candidate_handles, appearance_handles, stationary_evidence_frames))):
                installed=Path(publication['prepared'])/'RECONSTRUCTED_BACKGROUND.json'
                expected=publication.get('input_sha256',{}).get(str(installed))
                if expected and verified_digest(installed)==expected:
                    rows=json.loads(installed.read_bytes())['objects']
                    retained_fixed=any(row.get('registration_accepted') is True and
                        row.get('owner_fixed_placement') is True for row in rows)
            if not self.raw_scene_owner() or not (fixed_registration_handles or retained_fixed):
                raise ToolFeedbackError('Select a registered fixed replacement for the inferred support.')
            from copy import copy
            source=copy(source)
            source.superseded_support=supersede_inferred_support
        decisions=[]
        pending_findings = {}
        scoped = bool(self.plan.get('prelude_raw_origin') and self.scene_work_order_routes)
        if getattr(self,'functional_scope_active',False):
            from .scene_relevance import prior_findings,protected_findings
            available={r['image_handle']:r for r in self.records()}
            for p in sorted((self.root/'functional_relevance').glob('decision_*.json')):
                row=json.loads(p.read_text())
                if any(e['image_handle'] not in available or available[e['image_handle']]['image_sha256']!=e['image_sha256'] for e in row['evidence']):
                    raise ToolFeedbackError('Functional decision source evidence changed')
                if any(digest(p)!=h for p,h in row['host_evidence_files'].items()):
                    raise ToolFeedbackError('Functional decision original image bytes changed')
                decisions.append(dict(path=str(p),sha256=digest(p),entity=row['entity'],review_entity_handle=row['review_entity_handle'],decision=row['decision']))
            unresolved=set(prior_findings(self.initial_entities))-{d['review_entity_handle'] for d in decisions}
            pending_findings = {key: self.initial_entities[key]['entity'] for key in sorted(unresolved)}
            if unresolved and not scoped and not self.raw_scene_owner():
                raise ToolFeedbackError(f'Assess these original findings with their review_entity_handle: {pending_findings}. '
                                        'A decision with a null handle covers only a new finding.')
            if not self.raw_scene_owner():
                for handle in registration_handles:
                    if handle not in self.registrations:raise ToolFeedbackError('Unknown registration')
                    bound_entity=self.registrations[handle]['entity_handle']
                    matches=[d for d in decisions if d['review_entity_handle']==bound_entity]
                    requested = self.initial_entities.get(bound_entity, {})
                    signed_request = (scoped and bound_entity in prior_findings(self.initial_entities)
                                      and requested.get('status') in ('missing', 'incorrect', 'uncertain'))
                    if scoped and matches and matches[-1]['decision'] != 'retain':
                        raise ToolFeedbackError('The selected placement conflicts with its latest recorded relevance decision.')
                    if not matches and signed_request:
                        # The original source-bound work order already asks for this repair.
                        # Selected registration and support geometry are checked below.
                        continue
                    if not matches:
                        label=self.entities.get(bound_entity,{}).get('entity',bound_entity)
                        raise ToolFeedbackError('Assess the registered entity handle against actual source evidence before scene preparation. '
                            f'{handle} binds {bound_entity} ({label}). Call assess_scene_relevance with this exact '
                            f'review_entity_handle; prior accepted decision handles: {sorted({d["review_entity_handle"] for d in decisions if d["review_entity_handle"]})}.')
                    if bound_entity in protected_findings(self.initial_entities) and not any(d['decision']=='retain' for d in matches):
                        raise ToolFeedbackError('Original source-confirmed required entity must be retained')
        available = {r['image_handle']:r for r in self.records()}
        session = Path(self.model_request()).parents[2]
        if json.loads((session/'SESSION.json').read_text())['stage'] != 'reference.scene_completion':
            raise ValueError('Wrong builder role for stationary evidence')
        observed = set()
        sessions=[session]
        if cp:=self.cfg.get('tool_checkpoint'):
            prior=Path(cp['session'])
            if digest(prior)!=cp['session_sha256'] or json.loads(prior.read_text())['stage']!='reference.scene_completion':raise ValueError('Invalid parent builder')
            sessions.append(prior.parent)
        for receipt_path in (f for parent in sessions for f in parent.glob('round_*/model/RECEIVED_IMAGES.json')):
            receipt = json.loads(receipt_path.read_text())
            attached = receipt_path.with_name('ATTACHED_IMAGES.json')
            call = receipt_path.with_name('call.json')
            if (not receipt['successful_model_response'] or digest(attached)!=receipt['attachment_sha256']
                    or digest(call)!=receipt['call_sha256']):
                continue
            for item in json.loads(attached.read_text())['images']:
                record=item['record']
                if (record['image_handle'] in receipt['image_handles'] and record==available.get(record['image_handle'])
                        and record.get('kind') in (None,'original_calibrated_scene_view')
                        and digest(item['path'])==record['image_sha256']):
                    observed.add(record['frame_index'])
        fixed_placements = set(fixed_registration_handles or ())
        if fixed_placements and (not stationary_evidence_frames or not fixed_placements.issubset(registration_handles)):
            raise ToolFeedbackError('Select fixed placements from the registered supports and cite received stationary frames.')
        if not set(stationary_evidence_frames)<=observed:
            missing=sorted(set(stationary_evidence_frames)-observed)
            raise ToolFeedbackError('Stationary hypotheses require actually observed source frames. '
                f'Unreceived frames: {missing}. Verified original frames: {sorted(observed)}.')
        for handle in registration_handles:
            if handle not in self.registrations:raise ToolFeedbackError('Unknown registration')
            row=self.registrations[handle]
            if digest(row['path']) != row['sha256']:
                raise ValueError('Selected scene registration changed')
            packet=json.loads(Path(row['path']).read_text())
            if packet['selected'] is None:raise ToolFeedbackError('A visual registration failed the unchanged host profile; no scene candidate consumed')
        if any(self.registrations[h].get('construction_instance') for h in registration_handles):
            from .prelude_construction import verify_distinct_placements
            old=Path(self.source.scene)/'RECONSTRUCTED_BACKGROUND.json'
            previous=json.loads(old.read_bytes())['objects'] if old.is_file() else []
            verify_distinct_placements(previous,[self.registrations[h] for h in registration_handles],self.entities)
        providers={}
        for candidate in collision_candidate_handles or []:
            self.inspect_collision_candidate(candidate);row=self.collision_candidates[candidate]
            if row['object_id'] in providers:raise ToolFeedbackError('Choose one collision provider per tracked source object')
            providers[row['object_id']]=dict(path=row['path'],sha256=row['sha256'])
        appearance=[];seen_geoms=set()
        parent_model=digest(Path(source.scene)/'model.mjb')
        for handle in appearance_handles or []:
            capability=self.appearances.get(handle)
            if not capability or digest(capability['path'])!=capability['sha256']:
                raise ToolFeedbackError('Select an unchanged authored appearance handle')
            order=json.loads(Path(capability['path']).read_text())
            if (order['source_id']!=self.source.original_source_id
                    or order['parent_model_sha256']!=parent_model or order['geom'] in seen_geoms):
                raise ToolFeedbackError('Bind one appearance order per visual in the exact same original compiled scene')
            order['input_sha256'][capability['path']]=capability['sha256']
            seen_geoms.add(order['geom']);appearance.append(order)
        if not registration_handles and not providers and not appearance and not supersede_inferred_support:
            raise ToolFeedbackError('A scene revision requires a registered background, qualified collision provider, or authored appearance correction')
        from .scene_author_handoff import construction_workspace
        from .session import implementation_identity
        request = dict(plan=verified_digest(source_plan), model=parent_model,
                       source=str(getattr(self,'replacement_object','')), code=implementation_identity(),
                       placements=[dict(handle=k,sha256=self.registrations[k]['sha256']) for k in registration_handles],
                       stationary_frames=stationary_evidence_frames,
                       stationary_observation=reason if stationary_evidence_frames else None,
                       collisions=providers, appearances=[self.appearances[k]['sha256'] for k in appearance_handles or ()],
                       decisions=[d['sha256'] for d in decisions])
        if fixed_placements:
            request['fixed_placements'] = sorted(fixed_placements)
        if parent_scene_handle or supersede_inferred_support:
            request.update(parent_scene_handle=parent_scene_handle,
                parent_initialization=verified_digest(source.scene/'INITIALIZATION.npz'),
                supersede_inferred_support=supersede_inferred_support)
        key=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
        for handle,row in self.scenes.items():
            if row.get('construction_request_sha256') == key:
                if verified_digest(row['revision'])!=row['sha256']:
                    raise ValueError('Stored scene revision changed')
                return self._prepared_summary(handle, json.loads(Path(row['revision']).read_bytes()))
        geometry_signature = None
        if self.functional_continuation:
            from .scene_builder_progress import placement_identity
            placements = [
                ('fixed', placement_identity(self, self.registrations[handle])) if handle in fixed_placements
                else placement_identity(self, self.registrations[handle])
                for handle in registration_handles
            ]
            geometry_signature = hashlib.sha256(json.dumps(dict(
                placements=sorted(json.dumps(identity) for identity in placements),
                collisions={name:row['sha256'] for name,row in providers.items()},
                appearances=sorted(request['appearances']),
                parent_model=parent_model if parent_scene_handle else None,
                supersede_inferred_support=supersede_inferred_support),sort_keys=True).encode()).hexdigest()
        serial = self.next_slot('scene_candidates',geometry_signature=geometry_signature)
        handle = f'scene_{serial:03d}'
        folder, revision = construction_workspace(self.root, handle, request)
        if revision is None:
            revision = self._construct_scene(folder, registration_handles, stationary_evidence_frames,
                                             reason, providers, appearance,fixed_placements=fixed_placements,
                                             source=source,source_plan=source_plan,
                                             retain_parent_state=bool(parent_scene_handle))
        result = json.loads(revision.read_bytes())
        if getattr(self,'functional_scope_active',False):
            decisions_path=folder/'FUNCTIONAL_SCENE_DECISIONS.json'
            dump(decisions_path,dict(pending_prior_findings=pending_findings,original_findings_sha256=digest(self.initial_findings_path),decisions=decisions,registered_entities=[self.entities[self.registrations[h]['entity_handle']]['entity'] for h in registration_handles],
                unknown_is_not_omission=True,geometry_acceptance='Actual provider and independent scene review; decisions do not certify geometry'))
            if result.get('handoff'):
                handoff=Path(result['handoff']);record=json.loads(handoff.read_text())
                record['functional_scene_decisions']=str(decisions_path)
                record['input_sha256'][str(decisions_path)]=digest(decisions_path)
                for decision in decisions:
                    record['input_sha256'][decision['path']]=decision['sha256']
                    for name,signature in json.loads(Path(decision['path']).read_text())['host_evidence_files'].items():
                        record['input_sha256'][name]=signature
                dump(handoff,record)
        self.scenes[handle]=dict(revision=str(revision),sha256=digest(revision),review=None,
                                construction_request_sha256=key,geometry_signature=geometry_signature)
        self.counts['scene_candidates'] = serial + 1
        self.save()
        return self._prepared_summary(handle, result)

    def _refresh_initialization(self,parent_handle,source,source_plan,*,replacement=None,passive_friction=None,retained_contact=None):
        from .scene_author_handoff import construction_workspace
        from agent_retarget.scene_init.context_revision import refresh_installed_initialization

        request=dict(parent_scene_handle=parent_handle, model=digest(source.scene/'model.mjb'),
                     previous_reset=digest(source.scene/'INITIALIZATION.npz'), action='refresh_passive_initialization')
        if replacement is not None:
            request.update(action='install_measured_episode_initialization',
                           workbench_command=replacement['command'],
                           episode_initialization=replacement['measurements'])
        if retained_contact is not None:
            request.update(action='retain_owner_contact_on_unchanged_surface',retained_contact=retained_contact)
        if passive_friction is not None:
            request.update(action='install_measured_passive_joint_friction',passive_friction=passive_friction)
        key=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
        for name,row in self.scenes.items():
            if row.get('construction_request_sha256')==key:
                if digest(row['revision'])!=row['sha256']:
                    raise ValueError('Retained initialization revision changed.')
                value=json.loads(Path(row['revision']).read_bytes())
                return self._prepared_summary(name,value)
        serial = self.next_slot('scene_candidates',geometry_signature=key)
        name=f'scene_{serial:03d}'
        folder, revision = construction_workspace(self.root,name,request)
        if revision is None:
            revision=refresh_installed_initialization(source,source_plan,folder/'revision',replacement=replacement,passive_friction=passive_friction,retained_contact=retained_contact)
        value=json.loads(revision.read_bytes())
        self.scenes[name]=dict(revision=str(revision),sha256=digest(revision),review=None,
                               construction_request_sha256=key,geometry_signature=key)
        self.counts['scene_candidates']=serial+1
        self.save()
        return self._prepared_summary(name,value)

    @staticmethod
    def _prepared_summary(handle, result):
        public_admission={k:result.get('admission',{})[k] for k in ('status','eligible','reasons','source_features','thresholds') if k in result.get('admission',{})}
        public=dict(scene_handle=handle,status=result['status'],admission=public_admission,
                    source_gt_unchanged=True,new_environment_identity=True,full_task_physics_executed=False)
        if 'settling_steps' in result:
            public['initialization_refresh'] = {k:result[k] for k in ('settling_steps',
                'model_sha256','old_initialization_sha256','new_initialization_sha256','recompiled')}
        if result.get('installed_episode_initialization'):
            public['installed_episode_initialization'] = result['installed_episode_initialization']
        if result.get('restored_contact'):
            public['restored_contact'] = result['restored_contact']['installed']
        if result.get('installed_passive_joint_friction'):
            public['installed_passive_joint_friction'] = result['installed_passive_joint_friction']
        if result.get('handoff'):
            from .prelude_delivery import bind, read
            public['reset_comparison']=scene_reset_feedback(read(bind(result['handoff'])))
        return public

    def _construct_scene(self, folder, registration_handles, stationary_evidence_frames, reason,
                         providers, appearance, *, fixed_placements=(),source=None,source_plan=None,
                         retain_parent_state=False):
        source=source if source is not None else getattr(self,'replacement_source',self.source)
        props=[]
        for i,handle in enumerate(registration_handles):
            if handle not in self.registrations:raise ToolFeedbackError('Unknown registration')
            r=self.registrations[handle];self.check_geometry_work(r['entity_handle']);packet=json.loads(Path(r['path']).read_text())
            if packet['selected'] is None:raise ToolFeedbackError('A visual registration failed the unchanged host profile')
            if r.get('source_stock'):
                if handle in fixed_placements:
                    raise ToolFeedbackError('Retain the separately movable instances of this source material.')
                from .prelude_delivery import bind, read
                population = read(packet['population'])
                if packet['schema'] != 'dex-prelude-stock-registration-v1':
                    raise ToolFeedbackError('Choose a loose-stock placement from this scene.')
                from .prelude_material_scope import require_stock_parent

                require_stock_parent(population, source.scene)
                props.extend(packet['objects'])
                continue
            fitted = packet['objects'][packet['selected']]
            fixed_placement = handle in fixed_placements
            handle = fitted.get('asset_provenance',{}).get('original_asset_id')
            native = self.assets.get(handle,{}).get('usdcraft_native')
            if r.get('calibrated_bearing_box'):
                from .prelude_measured_support import verified_record
                supersede=verified_record(fitted,source.scene)
                if supersede is not None and supersede!=getattr(source,'superseded_support',None):
                    raise ToolFeedbackError('Use the originally selected inferred-support replacement.')
                if not stationary_evidence_frames:
                    raise ToolFeedbackError('Cite the actual stationary source frames for this fixed bearing.')
                prop=dict(fitted)
                fixed_placement=True
            elif native:
                if fitted.get('template_shape_estimate') or fitted['mesh_sha256'] != self.assets[handle]['mesh_sha256']:
                    raise ToolFeedbackError('Register the authored asset at its actual metric scale.')
                from .prelude_semantic_handoff import SourceOperation
                from .prelude_scene_scope import scope_by_id
                card=SourceOperation(self.plan['source_task_card'],self.plan['manifest']).card
                entity_id=self.assets[handle]['entity_id']
                fixed=scope_by_id(card).get(entity_id,{}).get('relevance')=='fixed_physical'
                prop = dict(fitted,usdcraft_native=native,usdcraft_registered_fixed=fixed,
                            native_placement_source=dict(card=self.plan['source_task_card'],entity_id=entity_id),
                            collision_paths=[native['path']],
                            collision_sha256={native['path']:native['sha256']},
                            evidence=dict(registration=r['path'],registration_sha256=r['sha256']),
                            parameter_status='Original promoted native asset in calibrated registration')
                if reuse := packet.get('collision_only_reuse'):
                    prop['collision_only_reuse'] = reuse
            else:
                self.numerical('collisions',dict(registration=r['path'],index=packet['selected'],cache=self.cfg['cache'],read_only_caches=self.cfg['read_only_caches'],output=str(folder/f'asset_{i:03d}')),folder/f'collision_provider_{i:03d}')
                prop=json.loads((folder/f'asset_{i:03d}/REGISTERED.json').read_text())
            finding = self.entities[r['entity_handle']]
            if finding.get('card_entity') and finding.get('source_task_card') == self.plan.get('source_task_card'):
                prop['evidence']['construction_member'] = dict(card=finding['source_task_card'],entity_id=finding['card_entity'])
            if instance:=r.get('construction_instance'):
                prop['evidence']['construction_instance']=instance
            prop['evidence']['scene_review_entity']=finding['entity']
            if getattr(self,'functional_scope_active',False):prop['evidence']['scene_review_entity_handle']=r['entity_handle']
            if stationary_evidence_frames:prop['support_reference']=dict(kind='stationary_observation',evidence=[dict(provider='rua_scene_completion',source_frames=stationary_evidence_frames,reason=reason,measured_full_pose_track=False)])
            if fixed_placement:
                prop['owner_fixed_placement'] = True
            props.append(prop)
        from agent_retarget.scene_init.context_revision import prepare
        if getattr(self,'replacement_source',None) is not None and [r['object_id'] for r in props]!=[self.replacement_object]:
            raise ToolFeedbackError('Choose the registration of the exact same estimated object')
        return prepare(source,source_plan or self.plan_path,props,self.cfg.get('robot_template'),folder/'revision',
                       collision_providers=providers or None,appearance_orders=appearance,
                       _preserve_initialization=True,retain_parent_state=retain_parent_state)

    def _owner_check_directory(self, scene_handle, signature):
        # A signed successor can point at a prior owner-check REVISION.json.
        # Always anchor new evidence to the case and stable scene handle, not
        # the path of the most recent signature. Never recurse into old checks.
        if scene_handle not in self.scenes:
            raise ValueError('Unknown scene owner scope')
        scope = hashlib.sha256(scene_handle.encode()).hexdigest()[:20]
        return self.root/'owner_checks'/scope/signature

    def _retained_diagnostic_arguments(self, workspace, handle, checks):
        """Return usable generic arguments only for verified, untyped physical diagnostics."""
        from .prelude_delivery import read
        from .prelude_functional_verifier import TASK_INPUTS, measure_command
        from .prelude_scene_owner import compiled_files
        row = self.scenes[handle]
        revision = read(dict(path=row['revision'], sha256=row['sha256']))
        handoff = json.loads(Path(revision['handoff']).read_bytes())
        card = handoff.get('source_task_card')
        if card != self.plan.get('source_task_card'):
            return
        files = compiled_files(handoff['prepared'])
        mounted = {name: files[name] for name in TASK_INPUTS}
        if card:
            mounted['task_card.json'] = card
        if any(handoff['input_sha256'].get(r['path']) != r['sha256'] for r in mounted.values()):
            return
        if card:
            read(card)
        args, windows = [], []
        for item in checks:
            if not item.get('relation_ids'):
                continue
            target = item['object_id']
            proof = measure_command(workspace, item['job'], item['artifact'], mounted)
            request = Path(proof['workspace'])/'workbench'/'jobs'/proof['job']/'REQUEST.json'
            if read(dict(path=str(request), sha256=proof['files'][str(request)])).get('scene_handle') != handle:
                continue
            report = read(proof['measurements'])
            if not isinstance(report, dict) or 'schema' in report:
                continue
            if report.get('kind') == 'object_only_actual_mujoco' and report.get('solver_status') == 'measured':
                objects = report.get('request', {}).get('objects', [])
                window = [report.get('initial_source_time_s'), report.get('goal_source_time_s')]
            elif report.get('kind') == 'source_gt_geometry_zero_integration':
                objects = report.get('objects', {})
                window = report.get('actual_window_s')
            else:
                continue
            if (not isinstance(objects, (list, dict)) or target not in objects
                    or not isinstance(window, list) or len(window) != 2
                    or not all(type(t) in (float, int) and np.isfinite(t) for t in window)
                    or window[0] > window[1]):
                continue
            args.append(dict(job=proof['job'], artifact=proof['artifact'], object_id=target))
            windows.append(dict(job=proof['job'], measured_source_s=window, kind=report['kind']))
        if args:
            return dict(scene_handle=handle, functional_checks=args, measured_windows=windows,
                        scope='These are sealed diagnostics for this scene only. They have no source-relation '
                              'certificate. You may cite them when retaining a negative assessment. '
                              'Keep the measured limitations and revise the actual scene as needed.')

    def _owner_diagnostic_hint(self, workspace, handle, checks):
        try:
            return self._retained_diagnostic_arguments(workspace, handle, checks)
        except (OSError, ValueError, KeyError, LookupError, TypeError, RuntimeError, ToolFeedbackError):
            return None


    def _raw_owner_decision(self, scene_handle, reason, functional_checks=None, *, scene_ready=False):
        from .prelude_scene_owner import sign, verify_decision
        from .prelude_delivery import bind, read
        from .scene_review import verify_live_provided_scene

        if scene_handle not in self.scenes:
            raise ToolFeedbackError('Choose an installed scene from this case.')
        row = self.scenes[scene_handle]
        revision = read(dict(path=row['revision'], sha256=row['sha256']))
        if not revision.get('handoff'):
            raise ToolFeedbackError('The selected scene has no installed model and initial state.')
        handoff = Path(revision['handoff'])
        record = read(bind(handoff))
        if scene_ready and row.get('review'):
            previous = read(dict(path=row['review'],sha256=row['review_sha256']))
            if previous.get('passed') is True:
                verify_live_provided_scene(record)
                return dict(scene_handle=scene_handle,passed=True,reused_review_sha256=row['review_sha256'],
                            review=previous.get('review',{}),reconstruction_requests=[],model_calls=0)
        request = Path(self.model_request())
        signature = hashlib.sha256(json.dumps(dict(reason=reason,checks=functional_checks,
            scene_ready=scene_ready,request=digest(request)),sort_keys=True).encode()).hexdigest()[:20]
        verdict = self._owner_check_directory(scene_handle, signature)/'SCENE_REVIEW.json'
        try:
            result = sign(dict(record,source_id=self.source.original_source_id),verdict,owner_request=request,
                          reason=reason,checks=functional_checks or (),scene_ready=scene_ready)
        except (ValueError, ToolFeedbackError) as error:
            if scene_ready is False and functional_checks:
                hint = self._owner_diagnostic_hint(request.parents[2], scene_handle, functional_checks)
                if hint:
                    raise ToolFeedbackError(str(error) + ' ' + json.dumps(hint, separators=(',',':'))) from error
            raise
        if not result['passed']:
            summary = dict(scene_handle=scene_handle,status=result['status'],passed=False,
                           model_calls=0,reconstruction_requests=[],next_action=result['next_action'])
            if verdict.is_file():
                summary['owner_assessment_receipt'] = bind(verdict)
            return summary
        verify_decision(result,prepared=record['prepared'],manifest=record['manifest'],
                        source_card=record.get('source_task_card'))
        signed = bind(verdict)
        previous_handoff_signed = bool(record.get('scene_review'))
        record.update(scene_review=signed['path'],scene_coverage_passed=True)
        record['input_sha256'][signed['path']] = signed['sha256']
        if previous_handoff_signed or row.get('prior_partial_review'):
            # The previous handoff is still bound to existing downstream checkpoints.
            handoff = verdict.parent/'HANDOFF.json'
            replacement = verdict.parent/'REVISION.json'
            dump(replacement,dict(revision,handoff=str(handoff)))
            row.update(revision=str(replacement),sha256=digest(replacement))
        dump(handoff,record)
        reviewed_plan = json.loads(Path(revision['reference_plan']).read_text())
        reviewed_plan['scene_review']=dict(cached_review=signed)
        reviewed_plan['input_sha256'][signed['path']]=signed['sha256']
        published = verdict.parent/'REVIEWED_REFERENCE_PLAN.json'
        dump(published,reviewed_plan)
        row.update(review=signed['path'],review_sha256=signed['sha256'],reviewed_reference_plan=str(published))
        self.save()
        return dict(scene_handle=scene_handle,passed=True,review=result['review'],model_calls=0,
                    reconstruction_requests=[],scene_receipt=signed,physical_task_success=None)

    def review_scene(self,scene_handle,reason,functional_checks=None,scene_ready=None):
        if self.plan.get('prelude_raw_origin') or (scene_ready is not None and self.cfg.get('prelude_mainline_v1')):
            return self._raw_owner_decision(scene_handle,reason,functional_checks,
                                            scene_ready=False if scene_ready is None else scene_ready)
        owner_signoff = reason.removeprefix('Sign off:').strip() if reason.startswith('Sign off:') else ''
        if scene_handle not in self.scenes:raise ToolFeedbackError('Unknown actual prepared scene')
        row=self.scenes[scene_handle]
        prior_review = None
        if row['review'] is not None:
            if digest(row['review']) != row.get('review_sha256'):
                raise ValueError('Recorded independent scene verdict changed')
            verdict = json.loads(Path(row['review']).read_bytes())
            prior_review = verdict
            if verdict['passed'] or (not functional_checks and not owner_signoff):
                return dict(scene_handle=scene_handle, passed=verdict['passed'], review=verdict.get('review', {}),
                            reconstruction_requests=verdict['reconstruction_requests'], model_calls=0,
                            reused_review_sha256=row['review_sha256'], physical_task_success=None)
        revision=json.loads(Path(row['revision']).read_text())
        if not revision['handoff']:raise ToolFeedbackError('Original scene initialization/admission has not passed')
        handoff=Path(revision['handoff']);prepared=Path(json.loads(handoff.read_text())['prepared'])
        record=json.loads(handoff.read_text());numeric=None
        directory = Path(row['revision']).parent
        if digest(row['revision']) != row['sha256']:
            raise ValueError('Selected scene revision changed')
        review_dir = directory/'scene_review'
        if functional_checks or owner_signoff:
            import hashlib
            requested = json.dumps(dict(checks=functional_checks, owner_signoff=owner_signoff,
                request=digest(self.model_request()) if owner_signoff else None), sort_keys=True).encode()
            evidence_id = hashlib.sha256(requested).hexdigest()[:20]
            review_dir = self._owner_check_directory(scene_handle, evidence_id)
        verdict_path = review_dir/'SCENE_REVIEW.json'
        raw = bool(self.plan.get('prelude_raw_origin'))
        bound = record.get('input_sha256', {}).get(str(verdict_path))
        pending = None
        if raw and bound:
            old = json.loads(verdict_path.read_bytes())
            if old.get('status') == 'construction_required':
                from .prelude_construction import retained_construction
                retained_construction(old, verdict_path, bound)
            else:
                from .scene_review_checkpoint import retained_review
                retained_review(review_dir, bound)
            pending = old, verdict_path
        elif raw and not functional_checks and not owner_signoff and not (review_dir/'session').exists():
            pending = dispatch_missing_members(self.plan, directory, handoff)
        admission = prepared/'INPUT_ADMISSION.json'
        if pending is not None:
            result, _ = pending
        elif admission.is_file() and json.loads(admission.read_bytes()).get('scene_model_scope') == 'objects_only':
            from .scene_owner_acceptance import accept, mating_receipt, verify_owner_record
            from .prelude_delivery import bind, read

            retained_pair = None
            if owner_signoff and prior_review and verify_owner_record(prior_review):
                previous = prior_review['numerical_geometry_evidence']
                if read(previous)['profile'] == self.cfg.get('collision_fidelity_profile'):
                    numeric = previous['path']
                    retained_pair = mating_receipt(prior_review)
            if numeric is None:
                numeric=geometry_audit(record['bundle'],self.cfg,prepared,directory/'geometry_audit',self.fixed,plan=self.plan)
            owner = bind(self.model_request())
            checked = list(self.plan.get('scene_functional_verifiers',{}).get(digest(prepared/'model.mjb'),()))
            if functional_checks:
                from .prelude_functional_verifier import seal
                from .prelude_semantic_handoff import SourceOperation

                operation = SourceOperation(record['source_task_card'],record['manifest'])
                workspace = Path(owner['path']).parents[2]
                seals = review_dir/'owner_workbench_seals'
                seals.mkdir(parents=True,exist_ok=True)
                for index, check in enumerate(functional_checks):
                    checked.append(seal(seals/f'check_{index:03d}.json',workspace,check['job'],check['artifact'],
                        prepared,operation,self.source.original_source_id,check['object_id'],
                        check['relation_ids'],check['source_frames']))
            result=accept(record,numeric,review_dir,owner=owner,functional_verifiers=checked,
                          check_source_interfaces=self.cfg.get('prelude_mainline_v1',False),
                          owner_signoff=owner_signoff if raw else None,retained_pair=retained_pair)
        else:
            if self.plan.get('reconstruction_audit_required'):
                numeric=geometry_audit(record['bundle'],self.cfg,prepared,Path(row['revision']).parent/'geometry_audit',self.fixed,plan=self.plan)
            from .scene_review import review
            remaining=self.remaining_calls('revised_review')
            restore = raw and review_dir.is_dir()
            protocol = review_dir/'REVIEW_PROTOCOL.json'
            if restore and protocol.is_file():
                remaining = json.loads(protocol.read_bytes())['maximum_new_model_calls']
            elif remaining<1:
                raise ToolFeedbackError('No model-call budget remains for independent scene review')
            elif self.cfg.get('functional_pair_order') and len(self.scenes)<self.limits['scene_candidates']:
                remaining=max(1,remaining//(1+self.limits['scene_candidates']-len(self.scenes)))
            result=review(self.plan['manifest'],prepared,review_dir,source_task_card=self.plan.get('source_task_card'),quality_order=self.plan.get('source_scene_quality'),max_rounds=min(4,remaining),before_model_call=lambda:self.model_call('revised_review'),preload_overview=True,max_frames=self.cfg.get('review_max_frames',8),reserve_source_frames=self.reserve_source_frames,source_bundle=record.get('bundle'),geometry_audit_path=numeric,require_numeric_geometry=bool(self.plan.get('reconstruction_audit_required')),
                prior_findings_path=(self.initial_findings_path if getattr(self,'functional_scope_active',False) else None),
                functional_pair_order=self.cfg.get('functional_pair_order'),construction_first=raw,
                functional_verifiers=self.plan.get('scene_functional_verifiers', {}).get(digest(prepared/'model.mjb'), ()),

                checkpoint_review=raw, resume_checkpoint=restore)
        path=verdict_path
        row['review']=str(path)
        row['review_sha256']=digest(path)
        record=json.loads(handoff.read_text());record.update(scene_review=str(path),scene_coverage_passed=result['passed']);record['input_sha256'][str(path)]=digest(path);dump(handoff,record)
        if result['passed']:
            # Publish a new task plan, never forge a cache for the old missing
            # scene or silently rewrite the already-bound parent plan.
            reviewed_plan=json.loads(Path(revision['reference_plan']).read_text())
            reviewed_plan['scene_review']=dict(cached_review=dict(path=str(path),sha256=digest(path)))
            reviewed_plan['input_sha256'][str(path)]=digest(path)
            published=Path(row['revision']).parent/'REVIEWED_REFERENCE_PLAN.json';dump(published,reviewed_plan)
            row['reviewed_reference_plan']=str(published)
        self.save()
        return dict(scene_handle=scene_handle,passed=result['passed'],review=result['review'],reconstruction_requests=result['reconstruction_requests'],model_calls=result['model_calls'],physical_task_success=None)

    def raw_scene_owner(self):
        return bool(self.plan.get('prelude_raw_origin') and self.cfg.get('prelude_mainline_v1'))

    def unlimited_scene_evidence(self, kind):
        return self.raw_scene_owner() and kind in ('images', 'asset_queries', 'registrations', 'view_requests', 'sam')

    def image_room(self, added=1):
        # ImageDelivery bounds each request independently of the evidence archive.
        return self.unlimited_scene_evidence('images') or len(self.records()) + added <= self.limits['images']

    def records(self):return self.observations.image_records()+[r['record'] for r in self.images.values()]
    def image_paths(self,handles):
        result=[]
        for h in handles:
            if h in self.images:
                row=self.images[h]
                if digest(row['path'])!=row['record']['image_sha256']:raise ValueError('Observed image changed')
                result.append(row['path'])
            else:result.extend(self.observations.broker_images([h]))
        return result

    def reuse_verified_scene_asset(self, reuse_asset_id, scene_handle, reason):
        from .prelude_component_library import exact_components,component_scope
        from .prelude_semantic_handoff import SourceOperation
        from .prelude_oakink_raw import repair_reviewed_asset
        self.verify()
        row = next((r for r in exact_components(self.source.meshes)
                    if r['reuse_asset_id'] == reuse_asset_id and r['kind'] in ('native_asset','native_collision_only')), None)
        if row is None:
            raise ToolFeedbackError('Use a native reuse_asset_id returned by query_scene_assets for this exact source.')
        operation = SourceOperation(self.plan['source_task_card'], Path(self.plan['manifest']))
        parts = row.get('component_ids') or [row['object_id']]
        member = next((e for e in operation.card['entities'] if e['id'] in parts), None)
        # Part-tree components may be present in the source but represented by
        # their group rather than as individual semantic-card entities.
        object_id = member['id'] if member is not None else parts[0]
        finding = dict(entity=member['name'] if member else row['family'],
                       card_entity=object_id, status='incorrect',
                       authority='Prelude owner selected an already authored exact source-local model',
                       required_change=reason, geometry_function=reason)
        result=repair_reviewed_asset(self,operation,object_id,finding,None,None,None,reason,
                                     scene_handle=scene_handle,retained_component=row,
                                     repair_scope='collision_only' if row['kind']=='native_collision_only' else None)
        result['functional_scope']=component_scope(row,operation.card)
        return result

    def reconstruct_scene_asset(self, object_id, finding_handle, image_handle, up_axis, front_axis, reason,
                                parent_registration=None, scene_handle=None, repair_scope=None, measurement=None):
        from .prelude_functional_verifier import repair_measurement
        evidence=repair_measurement(self, scene_handle, measurement)
        # For a tracked installed component the object ID identifies the body,
        # not a fitted stationary-asset registration. Use the existing scene
        # repair route, which verifies the exact installed component and evidence.
        if (parent_registration == object_id and parent_registration not in self.registrations
                and scene_handle is not None and finding_handle is None
                and self.plan.get('prelude_raw_origin') and self.cfg.get('prelude_mainline_v1')
                and object_id in self.source.meshes):
            parent_registration = None
        if parent_registration is not None and self.cfg.get('prelude_mainline_v1'):
            from .scene_asset_patch import request_patch

            return request_patch(self, object_id, parent_registration, image_handle, up_axis, front_axis, reason,
                                 repair_scope=repair_scope, measurement=evidence)
        from .scene_work_order_routes import reconstruct_from_review
        if (scene_handle is None and finding_handle is None and self.plan.get('prelude_raw_origin')
                and self.cfg.get('prelude_mainline_v1') and object_id in self.source.meshes):
            scene_handle, _=self.current_installed_candidate()
        return reconstruct_from_review(self, object_id, finding_handle, image_handle, up_axis, front_axis, reason,
                                       scene_handle=scene_handle, repair_scope=repair_scope, measurement=evidence)

    def tools(self,*,functional_relevance=True,retained_tool_table=None):
        # Recreate archived public bytes only on a retained tool contract. A fresh
        # owner epoch uses independent field descriptions even with earlier jobs.
        original_help = False
        if retained_tool_table is not None:
            archived = json.loads(Path(retained_tool_table).read_bytes())
            review = next((t for t in archived if t['name']=='review_completed_scene'), None)
            if review:
                old = review['arguments']['properties']
                relations = old.get('functional_checks',{}).get('items',{}).get('properties',{}).get('relation_ids')
                original_help = (old['scene_handle'].get('description','').startswith('Use the exact source entity ID')
                                 or (relations is not None and 'description' not in relations['items']))
        text=dict(type='string',minLength=1);handle=dict(type='string');reason=text
        vector=dict(type='array',minItems=3,maxItems=3,items=dict(type='number'))
        # Raw owners already accepted empty handle lists. Keep that domain
        # explicit and independent of optional relation evidence.
        handles=dict(type='array',minItems=1,uniqueItems=True,items=handle)
        if self.plan.get('prelude_raw_origin') and getattr(self.source,'admission',{}).get('scene_model_scope')=='objects_only':
            handles.pop('minItems')
        points=dict(type='array',minItems=5,items=dict(type='array',minItems=2,maxItems=2,items=dict(type='number',minimum=0,maximum=1)))
        frame=dict(type='integer',minimum=0,maximum=len(self.sensor['frames'])-1)
        shape=obj(dict(axes_local=dict(type='array',minItems=3,maxItems=3,items=vector),scale_groups=dict(type='array',minItems=1,maxItems=3,items=dict(type='array',minItems=1,items=dict(type='integer',minimum=0,maximum=2)))))
        shape=dict(anyOf=[dict(type='null'),shape])
        review_schema = obj(dict(scene_handle=handle,reason=reason))
        review_guidance = (
            'Sign this Prelude candidate from executable evidence on its actual collision geometry, '
            'visuals and initialization. Bind any relevant completed workbench checks from this session. '
            'Passing enables the provided scene handoff.')
        if self.plan.get('prelude_raw_origin'):
            review_schema['properties']['scene_ready'] = dict(type='boolean')
            review_guidance = (
                'Set scene_ready=true when you decide this complete object-only scene and initialization '
                'are ready for handoff. Set scene_ready=false to record a component-only decision or '
                'an unresolved scene. Cite the checked evidence. Partial evidence stays with this owner.')
        if getattr(self.source,'admission',{}).get('scene_model_scope') == 'objects_only':
            from .prelude_functional_verifier import OUTPUT

            review_guidance += (
                ' Use run_case_command(scene_handle=...) to bind this installed candidate. '
                'Read task_card.json scene_setup.relations for the source object IDs, relation IDs and anchor frames. '
                'Call run_case_command without phase_id for these scene relations. Declare a JSON output with '
                f'schema={OUTPUT}, object_id, and checks. Each check contains relation_id, frame, '
                'status (pass, fail, or unresolved), and measurement with the empirical result. '
                'Use the returned scene_review_arguments for this measured scope, then choose your scene decision and reason.')
            relation_item=dict(type='string')
            if not original_help:
                relation_item['description']='Exact scene_setup.relations[].id for the measured object and source frames. Object IDs belong in object_id.'
            relation_ids=dict(type='array',minItems=1,uniqueItems=True,items=relation_item)
            review_schema['properties']['functional_checks'] = dict(type='array',maxItems=24,items=obj(dict(
                job=text,artifact=text,object_id=text,relation_ids=relation_ids,
                source_frames=dict(type='array',minItems=1,uniqueItems=True,items=frame))))
            if self.plan.get('prelude_raw_origin'):
                # Raw-owner verifier already supports generic sealed evidence.
                # Relation/frame attribution remains available for scoped checks.
                check=review_schema['properties']['functional_checks']['items']
                check['required']=['job','artifact','object_id']
                check['properties']['relation_ids'].pop('minItems',None)
                check['properties']['source_frames'].pop('minItems',None)
                diagnostic = (' Alternatively cite the original completed sealed measurement.json directly with job, artifact and object_id, without reformatting it; describe its scope in reason. '
                              if original_help else
                              ' For an ordinary sealed diagnostic, pass job, artifact (the actual JSON filename) and object_id. Omit relation_ids and describe its scope in reason. ')
                review_guidance += (diagnostic +
                    'Check relevant original, settled and delivered GT, actual functional material interfaces and the source passive interval; do not mistake a direct joint drive or any contact for functional support.')
        prepare_schema = obj(dict(registration_handles=handles,
            stationary_evidence_frames=dict(type='array',uniqueItems=True,items=frame),reason=reason,
            collision_candidate_handles=dict(anyOf=[dict(type='null'),dict(type='array',uniqueItems=True,items=handle)])))
        if self.raw_scene_owner():
            prepare_schema['properties']['registration_handles'] = dict(type='array',uniqueItems=True,items=handle)
            prepare_schema['properties']['refresh_initialization'] = dict(type='boolean',
                description='Refresh passive initialization on the selected already installed model from its unchanged source reset. '
                            'Supply parent_scene_handle and empty registration_handles. Review the new settled and episode states.')
            prepare_schema['properties']['episode_initialization'] = obj(dict(job=handle,artifact=text))
            prepare_schema['properties']['episode_initialization']['description'] = (
                'Install a declared initialization NPZ from a successful workbench job on the same exact '
                'parent model, initialization and source card. Only episode_initial_state may differ. '
                'Use parent_scene_handle and empty registration_handles and stationary_evidence_frames. '
                'Recheck the installed successor before signing.')
            friction_parameters=obj(dict(frictionloss=dict(type='number',minimum=0),
                solreffriction=dict(type='array',minItems=2,maxItems=2,items=dict(type='number')),
                solimpfriction=dict(type='array',minItems=5,maxItems=5,items=dict(type='number'))))
            prepare_schema['properties']['passive_joint_friction']=obj(dict(job=handle,artifact=text,object_id=handle,
                joints=dict(type='object',additionalProperties=friction_parameters)))
            prepare_schema['properties']['passive_joint_friction']['description']=(
                'Install owner-chosen frictionloss, solreffriction and solimpfriction on named existing internal passive joints '
                'of this object-only parent. Cite your actual same-parent measured workbench job and output. '
                'Preserves geometry, source reset and other physics; recomputes the usual passive initialization. '
                'No new author order. Select parent_scene_handle and empty registration_handles and stationary_evidence_frames; '
                'then use your original functional measurement on the new scene.')
            prepare_schema['properties']['fixed_registration_handles'] = dict(type='array',uniqueItems=True,items=handle,
                description='Optional subset of registered supports or fixed scene members. Fix their root in MuJoCo at the existing fit using cited stationary source frames.')
            prepare_schema['properties']['parent_scene_handle'] = dict(type='string',
                description='Exact installed parent to retain. On a named downstream return the original signed scene is the default. Choose a different scene here when intended. Pass new registrations or collision-only revisions of named fixed registrations.')
            physical_fields=dict(type='object',additionalProperties=dict(type='array',uniqueItems=True,
                items=dict(type='string',enum=['sliding','stiffness','springref','solreffriction','solimpfriction','damping','frictionloss'])))
            prepare_schema['properties']['authored_physics_recovery'] = obj(dict(object_id=handle))
            prepare_schema['properties']['authored_physics_recovery']['properties']['fields'] = obj(dict(geoms=physical_fields,joints=physical_fields))
            prepare_schema['properties']['authored_physics_recovery']['properties']['independent_placement']=dict(type='boolean',
                description='For two independently tracked members joined only by an unforced URDF floating placement, install both as world free roots on parent_scene_handle. Keep source poses, local frames, mass and actual contacts. Omit fields. Not for a hinge, spring or any physical joint.')
            if retained_tool_table is None or any(
                    'inherit_contact_from' in t.get('arguments',{}).get('properties',{}).get(
                        'authored_physics_recovery',{}).get('properties',{})
                    for t in archived if t.get('name')=='prepare_completed_scene'):
                prepare_schema['properties']['authored_physics_recovery']['properties']['inherit_contact_from']=dict(
                    type='string', description='For a physical-only USDCraft revision, retain the original owner’s '
                    'complete solref/solmix on unchanged working meshes from this exact prior scene handle. '
                    'Use the repaired member ID, omit all other options, then retest. No new values or solver changes.')
            prepare_schema['properties']['authored_physics_recovery']['description'] = (
                'Reuse an intact published USDCraft author from parent_scene_handle and export its declared native physics without a new author/model request. '
                'Use fields to retain only named authored properties when the original repair was explicitly scoped; omit to transfer all supported declarations. '
                'Names are native author geoms author_I_collision_J and native joint names, without the installed mechanism prefix. Review the actual successor model.')
            prepare_schema['properties']['supersede_inferred_support'] = dict(type='string',
                description='Remove only this inferred world cylinder when installing its fixed replacement, or select floor for the uncalibrated default infinite plane when a real fixed observed working surface is already installed. If the replacement is already registered and fixed on parent_scene_handle, use empty registration_handles and stationary_evidence_frames. Retest source clearance and passive support on the new installed scene.')
        result = [
            Tool('propose_scene_entity','Register a missing-source-entity hypothesis from original RGB image handles actually seen. This is an attributed estimate, never geometry pass/GT; supports incomplete initial inventories. Use the existing compiled scene to check the hypothesis; build a missing working surface only when the source evidence calls for one.',self.propose_entity,obj(dict(description=reason,role=reason,geometry_function=reason,evidence_image_handles=handles,reason=reason)),dict(type='object')),
            Tool('reconstruct_observed_surface','Estimate a finite stationary working surface from actual same-entity calibrated masks and qualified estimated background props observed on that common support. Reuses mask reprojection/common-support geometry; no source GT trajectory, fixed world height, invented legs or measured Depth. Reports assumptions/residuals and a static-environment registration requiring collision QA and independent review.',self.reconstruct_surface,obj(dict(entity_handle=handle,view_bundle=handle,mask_handles=handles,support_registration_handles=handles,stationary_evidence_frames=dict(type='array',minItems=2,uniqueItems=True,items=frame),reason=reason)),dict(type='object')),
            Tool('inspect_frames','Inspect original full-timeline RGB and available Depth. Newly requested images arrive next model round.',self.inspect_frames,obj(dict(indices=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,items=frame),reason=reason)),dict(type='object')),
            Tool('inspect_calibrated_views','Export actually supplied original RGB/calibration at an image-array index; one supplied camera remains one view. No depth/camera/pose is guessed. Returns image handles for the next model round.',self.inspect_calibrated_views,obj(dict(frame_index=frame,reason=reason)),dict(type='object')),
            Tool('query_scene_assets','Query CAD by description or asset ID. Use the exact component ID or template mesh SHA for variants. Verify dimensions and function in your scene. Reuse a successful test with reuse_job on the changed scene. Historical installation does not establish material contact, clearance along source motion or passive support from raw through settled and delivered poses. No filenames are exposed.',self.query_assets,obj(dict(query=text,limit=dict(type='integer',minimum=1,maximum=20))),dict(type='object')),
            Tool('inspect_asset_geometry','Measure the selected actual CAD bounds and six-face cavity-depth rays. Distinguish a real opening from an external bottom; no pose/affordance is inferred from an asset name.',self.inspect_asset_geometry,obj(dict(asset_handle=handle)),dict(type='object')),
            Tool('audit_scene_geometry','Read actual full source/compiled visual-frame and collision surface/free-space measurements with the frozen engineering profile. Reuses exact initial evidence or runs the fixed checker once; missing evidence stays missing. No motion/GT editing or dynamics.',self.audit_scene_geometry,obj(dict(reason=reason)),dict(type='object')),
            Tool('inspect_collision_candidate','Read a host-bound measured collision provider for an unchanged source asset. Reports actual surface bound/errors; no pose, GT or dynamics changes.',self.inspect_collision_candidate,obj(dict(candidate_handle=handle)),dict(type='object')),
            Tool('rebuild_source_collision','Generate and independently measure a collision candidate from an actual original metric source asset using the unchanged provider/profile. Original visual/GT/frame remains untouched. One deterministic generation per source object; failures and actual costs are retained. Returns a qualified handle only after measured admission.',self.rebuild_source_collision,obj(dict(object_id=handle,reason=reason)),dict(type='object')),
            Tool('prepare_collision_revision','Compile one new geometry condition with selected qualified collision providers using original native frames. Preserve source visual mesh/poses/GT, passive initial checkpoint, inertia and contact/physics settings; no target-hand solve or dynamics. Must independently recheck before publication.',self.prepare_collision_revision,obj(dict(candidate_handles=handles,reason=reason)),dict(type='object')),
            Tool('segment_scene_view','Run SAM3 on CUDA for a received original calibrated view, using normalized positive/negative points and optional box (use null if only points). Same entity in different cameras needs separate prompts. Returns actual mask and overlay.',self.segment_view,obj(dict(entity_handle=handle,image_handle=handle,box_xyxy=dict(type=['array','null'],minItems=4,maxItems=4,items=dict(type='number',minimum=0,maximum=1)),point_prompts=dict(type='array',items=obj(dict(xy=dict(type='array',minItems=2,maxItems=2,items=dict(type='number',minimum=0,maximum=1)),label=dict(type='integer',enum=[0,1])))),reason=reason)),dict(type='object')),
            Tool('create_scene_template','For support-only context first reuse a measured installed face if it covers the operation. If the missing support only establishes the initial resting elevation, use one calibrated finite box. Match its top to the observed underside and cover the needed contact area. Fit dimensions and placement before publishing. Use separate geometry only for a demonstrated distinct working edge, opening, or movement.',self.create_template,obj(dict(entity_handle=handle,view_bundle=handle,mask_handles=handles,primitive=dict(enum=['box','solid_cylinder','box_from_mask_bounds']),reason=reason)),dict(type='object')),
            Tool('estimate_visible_rim','Estimate a shared 3D circular rim from at least three currently observed calibrated views. Supply visible normalized rim contour points keyed by image handle, not guessed metric pose. Uses cv2.fitEllipse and existing projection; returns an estimated normal with measured sensitivity, not GT.',self.estimate_visible_rim,obj(dict(view_bundle=handle,points_by_image=dict(type='object',minProperties=3,additionalProperties=points),point_uncertainty_px=dict(type='number',minimum=.5,maximum=4),reason=reason)),dict(type='object')),
            Tool('register_scene_background','Fit real multi-view masks to up to seven declared assets. For one unknown template optionally supply axes/groups (host owns scale bounds, budget and IoU). For a visible circular opening use its measured rim handle and actual CAD opening axis; otherwise use null. Source GT assets/targets are read-only; inherited floor is an engineering prior.',self.register_background,obj(dict(entity_handle=handle,view_bundle=handle,mask_handles=handles,asset_handles=handles,template_shape=shape,opening_direction_local=dict(type=['array','null'],minItems=3,maxItems=3,items=dict(type='number')),rim_handle=dict(type=['string','null']),reason=reason)),dict(type='object')),
            Tool('inspect_scene_registration','Inspect a selected or failed fit against original calibrated cameras. Rejected fits remain unusable for scene construction. The overlay and per-view scores identify where to revise masks, views or geometry. Images arrive next round.',self.inspect_registration,obj(dict(registration_handle=handle,reason=reason)),dict(type='object')),
            Tool('prepare_completed_scene','Build one complete new geometry version from registered backgrounds and optional qualified tracked-collision handles in the same prepare call. Intermediate construction is not published or a second candidate; final native frames/mechanics and original state channels are preserved, with functional evidence signed by this Prelude role. Stationary frames are attributed observations, not GT motion. No target-hand solve or full dynamics.',self.prepare_scene,prepare_schema,dict(type='object')),
            Tool('review_completed_scene',review_guidance,self.review_scene,review_schema,dict(type='object'))]
        if self.cfg.get('prelude_mainline_v1'):
            surface = next(tool for tool in result if tool.name == 'reconstruct_observed_surface')
            surface.arguments['properties']['mask_handles']=dict(type='array',uniqueItems=True,items=handle)
            surface.arguments['properties']['support_registration_handles']=dict(type='array',uniqueItems=True,items=handle)
            surface.arguments['properties']['corner_observations']=dict(
                type='array',minItems=2,maxItems=4,items=obj(dict(image_handle=handle,
                corners_normalized=dict(type='array',minItems=4,maxItems=4,items=dict(type='array',
                   minItems=2,maxItems=2,items=dict(type='number',minimum=0,maximum=1))))))
            surface.arguments['properties']['corner_observations']['description']=(
                'Optional for a simple finite working patch with visible calibrated border corners. '
                'Use received images in view_bundle and four cyclically ordered normalized corners per view; '
                'leave mask_handles and support_registration_handles empty. The estimated top and residual '
                'are returned for direct installation and original-owner physical checking. Existing mask path is unchanged.')
            surface.arguments['properties']['bearing_anchors']=dict(
                type='array',minItems=1,items=obj(dict(object_id=handle,frame_index=frame)),
                description='Optional simple horizontal local surface from attributed visible masks and released rigid underside at observed stationary bearing frames. Select actual load-bearing objects and frames, pass mask_handles, leave support_registration_handles empty. The height is an estimated physics prior from source GT, not a depth measurement. Use the actual installed bearing and clearance to decide whether to retain it.')
            surface.arguments['properties']['visible_surface_polygons']=dict(
                type='array',minItems=2,maxItems=4,items=obj(dict(image_handle=handle,
                polygon_normalized=dict(type='array',minItems=3,items=dict(type='array',minItems=2,maxItems=2,
                    items=dict(type='number',minimum=0,maximum=1))))),
                description='Optional owner-attributed visible bearing surface outline in two received calibrated source views, with bearing_anchors. Leave mask_handles empty. Use only the visually supported region; the hidden footprint comes from the selected rigid undersides. This uses the existing CPU geometry and no SAM request.')
            if self.raw_scene_owner():
                xyz=dict(type='array',minItems=3,maxItems=3,items=dict(type='number'))
                xy=dict(type='array',minItems=2,maxItems=2,items=dict(type='number',exclusiveMinimum=0))
                surface.arguments['properties']['measured_bearing_box']=obj(dict(scene_handle=handle,loaded_object_ids=handles,
                    source_images=handles,base_geom=handle,top_centre_world_m=xyz,footprint_xy_m=xy))
                surface.arguments['properties']['measured_bearing_box']['description']=(
                    'For a simple stationary support already measured from source observations and actual installed geometry, '
                    'choose its exact parent, named horizontal base, loaded object IDs, received source images, top centre and needed XY footprint in metres. '
                    'Leaves masks and other fitting inputs empty. Returns the ordinary registration handle; use prepare_completed_scene on this parent and check its actual bearing and clearance.')
                surface.arguments['properties']['view_bundle']=dict(type=['string','null'])
            from dataclasses import replace
            result[result.index(surface)] = replace(surface, description=surface.description + ' If calibrated border corners are occluded, bearing_anchors or the owner-measured finite bearing box can use the actual source support relation.')
            registration = next(tool for tool in result if tool.name == 'register_scene_background')
            registration.arguments['properties']['retain_visual_registration'] = dict(
                type='string', minLength=1,
                description='For one USDCraft collision-only repair, supply the verified old registration handle. Pass null for view_bundle, empty mask_handles and null for geometric fitting options. Keeps the registered placement and visual exactly, then use the ordinary scene installation and functional checks.')
            registration.arguments['properties']['view_bundle'] = dict(type=['string', 'null'])
            registration.arguments['properties']['mask_handles'] = dict(type='array', uniqueItems=True, items=handle)
        if any(row.get('construction_order') for row in self.entities.values()):
            registration=next(tool for tool in result if tool.name=='register_scene_background')
            registration.arguments['properties']['instance_key']=dict(type='string',minLength=1,maxLength=80,
                description='For separately visible movable pieces of one work order, use one stable key per piece. Fit each piece on its own masks from simultaneous views; reuse its key on revision. Leave omitted for a single object.')
        if functional_relevance:
            from .scene_relevance import arguments, prior_findings
            relevance_args = arguments()
            relevance_args['properties']['scene_handle']=dict(type=['string','null'],
                description='Optional compiled scene handle; defaults to the current installed candidate in the workbench.')
            labels = {key: row['entity'] for key, row in prior_findings(self.initial_entities).items()}
            relevance_args['properties']['review_entity_handle']['description'] = (
                'For a finding in the original independent review, pass its entity handle. '
                'Use null for a newly observed finding. Original findings in this source: '
                + json.dumps(labels, ensure_ascii=False))
            result.append(Tool('assess_scene_relevance','Assess retain, conditional omission or unknown with source evidence; omission never certifies clearance. Follow with existing measured scene tools and independent review.',self.assess_scene_relevance,relevance_args,dict(type='object')))
        if self.cfg.get('usdcraft_generation') and self.plan.get('source_task_card'):
            coordinate=dict(type='number',minimum=0,maximum=1)
            xy=dict(type='array',minItems=2,maxItems=2,items=coordinate)
            outline=obj(dict(frame_index=frame,label=text,role=text,
                             polygon=dict(type='array',minItems=3,maxItems=48,items=xy)))
            arguments=obj(dict(entity_handle=handle,card_entity=dict(handle),frame_index=frame,
                               box_xyxy=dict(type='array',minItems=4,maxItems=4,items=coordinate),
                               reference_outlines=dict(type='array',items=outline),scale_limitations=text))
            arguments['properties']['card_entity']['description'] = (
                'Use the exact source entity ID, or the entity_handle returned by propose_scene_entity '
                'for a witnessed rigid scene member absent from the original card.')
            if original_help:
                # Matching a previous table does not grant a new object or relation.
                handle['description']=arguments['properties']['card_entity']['description']
                if 'functional_checks' in review_schema['properties']:
                    relation_item['description']=handle['description']
            result.append(Tool('generate_scene_usdcraft_asset',
                'Generate one missing rigid entity using the source work order or an observed owner finding, '
                'full source context and calibrated scale references. Fit and check the result in this scene.',
                self.generate_scene_asset,arguments,dict(type='object')))
            segmentation = next(tool for tool in result if tool.name == 'segment_scene_view')
            placement = obj({k: v for k,v in segmentation.arguments['properties'].items() if k != 'entity_handle'})
            paired = obj(dict(arguments['properties'], placement=placement))
            result.append(Tool('generate_scene_asset_with_placement',
                'For a missing entity needing both authoring and calibrated placement, overlap USDCraft with '
                'one SAM view. Crop and scale outlines use the primary inspect_frames RGB. The placement prompt '
                'uses its own calibrated camera. Returns separate handles for subsequent multiview fitting.',
                self.generate_with_placement,paired,dict(type='object')))
        if (self.plan.get('source_scene_quality')
                or getattr(self.source,'admission',{}).get('scene_model_scope') == 'objects_only'):
            color_point=dict(type='array',minItems=2,maxItems=2,items=dict(type='number',minimum=0,maximum=1))
            polygon=dict(anyOf=[dict(type='null'),dict(type='array',minItems=3,maxItems=48,items=color_point)])
            optional_handles=dict(type='array',uniqueItems=True,items=handle)
            witnesses=dict(type='array',maxItems=3,items=obj(dict(image_handle=handle,polygon=polygon)))
            result.extend([
                Tool('inspect_scene_material_projection','Draw clean source plus exact actual model outline; output normalized coordinate bounds and rendered witness. Use before authoring an RGB polygon. No scene changes.',
                     self.inspect_material_projection,obj(dict(requests=dict(type='array',minItems=1,maxItems=6,items=obj(dict(object_id=handle,geom=handle,image_handle=handle))),reason=reason)),dict(type='object')),
                Tool('inspect_scene_materials','Inspect actual compiled visible materials, body bindings and exact released UV candidates.',self.inspect_scene_materials,obj(dict(reason=reason)),dict(type='object')),
                Tool('author_scene_appearance','Bind a measured appearance correction to one actual visible geom and an original RGB witness received by this role. Choose released_uv with null polygon when an official compatible texture exists; choose source_rgb_roi with a clean interior normalized polygon for a source-observed base color. For a visible pattern use source_rgb_projected with a clean calibrated original polygon. Tracked bodies may use any source frame with exact released pose; stationary background projection uses F0. Near-planar OBJ visuals can receive UVs without changing metric geometry. Add more witnessed camera polygons in additional_witnesses or supply an empty list. This cannot edit shapes, fixtures or physical parameters.',
                     self.author_scene_appearance,obj(dict(object_id=handle,geom=handle,image_handle=handle,method=dict(enum=['released_uv','source_rgb_roi','source_rgb_projected']),polygon=polygon,reason=reason,additional_witnesses=witnesses)),dict(type='object')),
                Tool('prepare_appearance_revision','Compile one candidate from grounded appearance orders and optional standard geometry revisions. Empty registration/collision arrays are valid for appearance-only. Existing scene support, shape and collision checks and independent source-camera review still apply.',
                     self.prepare_appearance_revision,obj(dict(appearance_handles=handles,registration_handles=optional_handles,collision_candidate_handles=optional_handles,stationary_evidence_frames=dict(type='array',uniqueItems=True,items=frame),reason=reason)),dict(type='object')),
            ])
        if ((self.scene_work_order_routes and self.cfg.get('scene_work_orders_v1'))
                or (self.cfg.get('prelude_mainline_v1') and self.cfg.get('usdcraft_generation'))):
            axis = ['+X', '-X', '+Y', '-Y', '+Z', '-Z']
            reconstruct_args = obj(dict(object_id=handle, finding_handle=handle, image_handle=handle,
                up_axis=dict(enum=axis), front_axis=dict(enum=[None, *axis]), reason=text))
            reconstruction = ('Compile a functional candidate from the exact released mesh and received source image. '
                              'Use the existing finding handle for tracked source assets.')
            if self.cfg.get('prelude_mainline_v1'):
                reconstruct_args['properties']['parent_registration'] = dict(type='string', minLength=1)
                reconstruct_args['properties']['scene_handle'] = dict(
                    type='string', minLength=1,
                    description='Optional retained installed scene to build on for tracked object repair. Defaults to the latest installed candidate in this case.')
                reconstruct_args['properties']['finding_handle'] = dict(type=['string', 'null'])
                reconstruct_args['properties']['measurement'] = obj(dict(job=handle,artifact=handle))
                reconstruct_args['properties']['measurement']['description'] = (
                    'Optional existing successful workbench job and declared JSON/text output on this exact scene/card/reset. '
                    'The artifact is passed directly to the USDCraft author; no transcription or duplicate test.')
                reconstruct_args['properties']['repair_scope'] = dict(
                    enum=['collision_only','physical_properties_only','fixed_fixture_installation'],
                    description='For tracked repairs on a selected installed scene. Use collision_only to retain inertia, '
                                'or physical_properties_only to attach existing compiled collision shapes while USDCraft revises an unmeasured physical estimate. '
                                'Use fixed_fixture_installation to place the selected existing single rigid fixture at its registered source pose without a free root or another author request. '
                                'Cite observed stationarity and confirm its function on the resulting candidate.')
                reconstruction += (' For an already registered USDCraft asset, give its parent_registration, the source-card '
                                   'object_id, and null finding_handle. For a released component installed in a selected scene, leave parent_registration null (the exact object ID is also accepted). Describe the affected function, source frames or '
                                   'measurements, and what to preserve. This returns the author repair as an asset handle.')
            result.append(Tool('reconstruct_scene_usdcraft_asset', reconstruction,
                self.reconstruct_scene_asset, reconstruct_args, dict(type='object')))
            if self.plan.get('prelude_raw_origin') and self.cfg.get('prelude_mainline_v1'):
                result.append(Tool('reuse_verified_scene_asset',
                    'Install a native reuse_asset_id from query_scene_assets in your selected scene. '
                    'The source-local authored geometry is reused without USDCraft or a new model request. '
                    'The ordinary installer preserves other objects; inspect function and reset in this destination.',
                    self.reuse_verified_scene_asset,obj(dict(reuse_asset_id=handle,scene_handle=handle,reason=reason)),dict(type='object')))
        if ((self.cfg.get('functional_pair_order') and self.cfg.get('scene_work_orders_v1'))
                or (self.cfg.get('prelude_mainline_v1') and self.cfg.get('usdcraft_generation'))):
            from .scene_work_order_routes import resume_from_work_order
            result.append(Tool('resume_interrupted_scene_author',
                'Continue the exact validated author handle after a Gateway interruption, with the remaining original turn budget; the new revision must still compile and be independently checked.',
                lambda author_handle,reason:resume_from_work_order(self,author_handle,reason),
                obj(dict(author_handle=handle,reason=text)),dict(type='object')))
        if self.plan.get('scene_condition'):
            result.append(Tool('select_support_replacement','Select the previous estimated object ID and the named inferred disk you independently determined are duplicate. Call before preparing its same-ID measured replacement. Preserves all other source geometry; requires independent recheck.',self.select_support_replacement,obj(dict(object_id=handle,inferred_geom=handle,reason=reason)),dict(type='object')))
        if self.cfg.get('usdcraft_geometry_only'):
            excluded = {'create_scene_template', 'reconstruct_observed_surface', 'rebuild_source_collision',
                        'prepare_collision_revision', 'author_scene_appearance', 'prepare_appearance_revision'}
            if self.cfg.get('prelude_mainline_v1'):
                excluded.difference_update({'create_scene_template','reconstruct_observed_surface','author_scene_appearance',
                                            'prepare_appearance_revision'})
            result = [tool for tool in result if tool.name not in excluded]
        return result


def source_revision_prior_owner_matches(source_revision, epoch, prior, verdict):
    from .prelude_delivery import read
    if Path(verdict['owner']['path']).parents[2] == Path(epoch['session']['path']).parent:
        return True
    recovery_ref=source_revision.get('host_selection_recovery')
    if not recovery_ref:
        return False
    recovery=read(recovery_ref)
    evidence=recovery['evidence']
    if (recovery['uid']!=source_revision['uid']
            or recovery['previous_external_acceptance']!=source_revision['acceptance']
            or evidence['new_owner_session']!=epoch['session']
            or recovery['incorrect_host_selection']!=prior['value']
            or not recovery['original_programs_preserved']
            or not recovery['no_new_kinematics_or_dynamics_dispatched']):
        return False
    predecessor=read(evidence['new_owner_epoch'])
    original_revision=read(predecessor['source_access_revision'])
    original_prior=read(predecessor['session'])
    actual=[step['execution']['value'] for step in prior['rounds']]
    return (predecessor['source']==source_revision['source']==original_revision['source']
            and original_revision['uid']==source_revision['uid']
            and original_revision['acceptance']==source_revision['acceptance']
            and original_revision['session']==predecessor['session']
            and Path(predecessor['workspace'])/predecessor['next_session']/'SESSION.json'==Path(epoch['session']['path'])
            and original_prior['stage']=='reference.scene_completion'
            and original_prior['status']=='stage_complete'
            and Path(verdict['owner']['path']).parents[2]==Path(predecessor['session']['path']).parent
            and actual==recovery['actual_round_values']
            and any(step.get('host_terminal_result')==prior['value']
                    and step['execution']['value']!=prior['value'] for step in prior['rounds']))


def complete(plan_path,provided,initial_review,output,*,experience=None,development=False,prior_model_calls=None,continuation_from=None,continuation_evidence=None,state_restoration=None,initial_review_source=None,initial_handoff=None,resume_owner=False,owner_epoch=None):
    """One bounded builder session. The existing reviewer is a separate context."""
    from .session import run
    output=Path(output).resolve()
    if owner_epoch:
        from .prelude_delivery import read
        epoch=read(owner_epoch)
        prior=read(epoch['session'])
        prior_partial = epoch.get('prior_partial_review')
        if prior_partial:
            old_decision = read(prior_partial)
            if (old_decision['source'] != provided.original_source_id
                    or Path(old_decision['owner']['path']).parents[2] != Path(epoch['session']['path']).parent
                    or digest(old_decision['owner']['path']) != old_decision['owner']['sha256']):
                raise ValueError('The partial assessment must bind the previous scene owner')
        scene_return = read(epoch['native_scene_return']) if epoch.get('native_scene_return') else None
        if scene_return:
            from .prelude_scene_owner import verify_decision
            verdict=read(scene_return['prior_verdict'])
            request=read(scene_return['owner_request'])
            if scene_return.get('kind') == 'kinematic_owner_scene_return_v1':
                source_card = scene_return['source_card']
                kinematic = read(scene_return['kinematic_owner_session'])
                program = read(scene_return['kinematic_committed_program'])
                if (request['session'] != scene_return['kinematic_owner_session']
                        or kinematic['stage'] != 'reference.kinematics'
                        or kinematic['status'] != 'stage_complete'
                        or kinematic['value'] != request['decision']
                        or request['decision']['state'] != 'return_to_prelude'
                        or not program['ok'] or program['value'] != request['decision']):
                    raise ValueError('The return must preserve the kinematics owner’s committed decision.')
            else:
                source_card = request['source_card']
                if (request['kind'] != 'native_agent_scene_repair_request_v1'
                        or request['state'] != 'requested_by_owner'):
                    raise ValueError('The return must preserve the dynamics owner’s request.')
            verify_decision(verdict, source_card=source_card)
            if (scene_return['source'] != provided.original_source_id
                    or scene_return['prior_session'] != epoch['session']
                    or Path(verdict['owner']['path']).parents[2] != Path(epoch['session']['path']).parent):
                raise ValueError('The return must bind the original Prelude owner and source.')
        source_revision = read(epoch['source_access_revision']) if epoch.get('source_access_revision') else None
        if source_revision:
            from .prelude_scene_owner import verify_decision
            if (source_revision['source'] != provided.original_source_id
                    or source_revision['session'] != epoch['session'] or prior['status']!='stage_complete'):
                raise ValueError('The revised scene must retain the original Prelude owner and source')
            previous=read(source_revision['acceptance'])
            verdict=read(previous['verdict'])
            if (previous['source']!=source_revision['source'] or previous['uid']!=source_revision['uid']
                    or not source_revision_prior_owner_matches(source_revision,epoch,prior,verdict)
                    or digest(verdict['owner']['path'])!=verdict['owner']['sha256']):
                raise ValueError('The prior signed scene must belong to this Prelude owner')
            verify_decision(verdict,source_card=previous['source_card'])
        if (resume_owner or continuation_from or continuation_evidence
                or prior['stage']!='reference.scene_completion' or (prior['status']=='stage_complete' and not (prior_partial or scene_return or source_revision))
                or epoch['workspace']!=str(output) or epoch['source']!=provided.original_source_id
                or epoch['restoration']['path']!=str(Path(state_restoration).resolve())):
            raise ValueError('Owner epoch must bind the stopped owner, exact workspace and source')
        read(epoch['restoration'])
        session_folder=output/epoch['next_session']
        if (session_folder.parent.parent!=output or session_folder.name!='session'
                or session_folder.exists()):
            raise ValueError('The selected owner epoch already exists or is outside this workspace')
        session_folder.parent.mkdir(exist_ok=True)
        # Use the same verified prior-session edge as received_originals(). New owner epochs
        # already authenticate this predecessor but used to drop the link to delivered images.
        dump(session_folder.parent/'TOOL_CHECKPOINT.json',
             dict(session=epoch['session']['path'],session_sha256=epoch['session']['sha256']))
    else:
        if bool(continuation_from)!=bool(continuation_evidence) or bool(continuation_from)!=bool(state_restoration):
            raise ValueError('Bind session history, host evidence and immutable STATE restoration together')
        session_folder=output/('session_engineering_continuation' if continuation_from else 'session')
    serial=0
    while continuation_from and session_folder.exists():
        serial+=1;session_folder=output/f'session_engineering_continuation_{serial:03d}'
    def request():
        from .session_continuation import local_round_files
        path=next(local_round_files(session_folder,'model/input.json',reverse=True),None)
        if not path:raise ToolFeedbackError('No actual model observation request exists')
        return path
    if resume_owner:
        from .prelude_delivery import bind
        state = bind(output/'STATE.json')
        folder = output/'owner_restore'
        folder.mkdir(exist_ok=True)
        snapshot=folder/(state['sha256']+'.json')
        if not snapshot.is_file():
            from agent_retarget.common import atomic_text
            atomic_text(snapshot,Path(state['path']).read_text())
        scope=folder/('resume_'+state['sha256']+'.json')
        dump(scope,dict(kind='scene_completion_engineering_restoration',workspace=str(output),
            source_id=provided.original_source_id,completed_tools_replayed=False,original_answers_redrawn=False,
            snapshot=str(snapshot),input_sha256={str(snapshot):state['sha256']}))
        state_restoration=scope
    work=SceneCompletionTools(plan_path,provided,initial_review,output,request,prior_model_calls=prior_model_calls,state_restoration=state_restoration,initial_review_source=initial_review_source,owner_author_transport=bool(owner_epoch))
    if owner_epoch and (parent_handle := epoch.get('returned_scene_parent')):
        if parent_handle not in work.scenes:
            raise ValueError('The returned scene must be retained in the original owner’s inventory.')
        work.returned_scene_parent = parent_handle
    if initial_handoff and not work.scenes:
        from .prelude_delivery import bind, read
        source_receipt = read(bind(initial_handoff))
        handle = 'source_scene'
        prepared = Path(source_receipt['prepared'])
        selected = work.root/'source_scene'
        selected.mkdir(exist_ok=True)
        candidate_input = selected/'INPUT.json'
        dump(candidate_input,source_receipt)
        revision = selected/'REVISION.json'
        dump(revision,dict(status='prepared',handoff=str(candidate_input),reference_plan=str(work.plan_path),
                           actual_model=bind(prepared/'model.mjb'),actual_initialization=bind(prepared/'INITIALIZATION.npz')))
        work.scenes[handle] = dict(revision=str(revision),sha256=digest(revision),review=None,
                                  geometry_signature=digest(prepared/'model.mjb'))
        work.save()
    if owner_epoch and work.remaining_calls('builder') < (min(work.cfg['max_rounds'],work.role_limits['builder']) if scene_return else 1):
        work.builder_round_grants.append(dict(rounds=min(work.cfg['max_rounds'],work.role_limits['builder']),
            progress=[['owner_runtime_update',owner_epoch['sha256']]]))
        work.save()
    remaining=work.remaining_calls('builder')
    builder_calls=remaining if work.role_limits else max(0,remaining-1)
    if replay := work.cfg.get('failed_collision_request'):
        original = Path(work.cfg['tool_checkpoint']['session']).parent
        folder = original / replay['round']
        evidence = folder / 'program/RESULT.json'
        if folder.parent != original or digest(evidence) != replay['result_sha256']:
            raise ValueError('Changed collision tool checkpoint')
        result = json.loads(evidence.read_text())
        program = (folder/'program/program.py').read_text()
        if (digest(folder/'program/program.py') != result['program_sha256'] or
                program != json.loads((folder/'model/decision.json').read_text())['program']):
            raise ValueError('Changed scene author program')
        call = result['tool_calls'][replay['call_index']]
        if (call['name'] != 'prepare_collision_revision' or call['feedback'].get('ok') is not False
                or work.scenes or work.counts['scene_candidates'] != 1 or work.role_calls['revised_review']):
            raise ValueError('Request does not match the failed reserved candidate')
        # The original failed operation reserved this single candidate before dispatch.
        work.counts['scene_candidates'] -= 1
        work.functional_scope_active='functional_scene_scope' in json.loads((original/'CONTEXT.json').read_text())
        work.model_request=lambda:folder/'model/input.json'
        scene = work.prepare_collision_revision(**call['kwargs'])
        handle = scene['scene_handle']
        import ast
        reasons = [k.value.value for node in ast.walk(ast.parse(program))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id=='review_completed_scene'
            for k in node.keywords if k.arg=='reason' and isinstance(k.value,ast.Constant) and isinstance(k.value.value,str)]
        if len(reasons)!=1:
            raise ValueError('Missing unique original independent review instruction')
        work.review_scene(handle,reasons[0])
        selected = _verified_scene_delivery(work,handle,require_numeric=bool(work.plan.get('reconstruction_audit_required')))
        report=dict(status='stage_complete' if selected else 'independent_review_incomplete',selected=selected,
            session=str(original/'SESSION.json'),provider_parent=str(evidence),model_calls=work.role_calls['revised_review'],
            workflow_model_calls_used=work.model_calls_used,model_calls_by_role=work.role_calls,model_allocation=work.role_limits)
        dump(output/'COMPLETION.json',report)
        return report
    if replay := work.cfg.get('failed_constructor_call'):
        original = Path(work.cfg['tool_checkpoint']['session']).parent
        folder = original / replay['round']
        evidence = folder/'program/RESULT.json'
        if folder.parent != original or digest(evidence) != replay['result_sha256']:
            raise ValueError('Constructor retry must match the sealed author result')
        result = json.loads(evidence.read_text())
        if digest(folder/'program/program.py') != result['program_sha256']:
            raise ValueError('Constructor retry program changed')
        call = result['tool_calls'][replay['call_index']]
        if (call['name'] != 'prepare_completed_scene' or call.get('args') or
                call['feedback'].get('ok') is not False or work.scenes or
                work.counts['scene_candidates'] or work.role_calls['revised_review']):
            raise ValueError('Only an unmaterialized original candidate can resume')
        work.model_request = lambda: folder/'model/input.json'
        work.functional_scope_active = 'functional_scene_scope' in json.loads((original/'CONTEXT.json').read_text())
        scene = work.prepare_scene(**call['kwargs'])
        handle = scene['scene_handle']
        work.review_scene(handle, 'Independent scene review after successful replay of the original author construction request.')
        selected = _verified_scene_delivery(work, handle, require_numeric=bool(work.plan.get('reconstruction_audit_required')))
        report = dict(status='stage_complete' if selected else 'independent_review_incomplete',
                      selected=selected, session=str(original/'SESSION.json'),
                      provider_parent=str(evidence), model_calls=work.role_calls['revised_review'],
                      workflow_model_calls_used=work.model_calls_used, model_calls_by_role=work.role_calls,
                      model_allocation=work.role_limits)
        dump(output/'COMPLETION.json', report)
        return report
    if replay := work.cfg.get('failed_builder_program'):
        from .program import execute
        folder=Path(replay['round'])
        original=Path(work.cfg['tool_checkpoint']['session']).parent
        from .session_continuation import local_rounds
        if folder.parent!=original or folder!=local_rounds(original)[-1]:
            raise ValueError('Replay must belong to the last restored builder round')
        program=(folder/'program/program.py').read_text()
        old=json.loads((folder/'program/RESULT.json').read_text())
        calls = old['tool_calls']
        stationary_failure = (len(calls) == 1 and calls[0]['feedback'].get('error') ==
            'ToolFeedbackError: Stationary hypotheses require actually observed source frames')
        delivery_failure = bool(calls) and all(call['name'] == 'assess_scene_relevance'
            and call['feedback'].get('error') == 'ToolFeedbackError: Cite original source observations actually attached to this request'
            for call in calls)
        if (program!=json.loads((folder/'model/decision.json').read_text())['program'] or
                digest(folder/'program/program.py')!=old['program_sha256'] or
                digest(folder/'program/RESULT.json')!=replay['result_sha256'] or
                not (stationary_failure or delivery_failure)):
            raise ValueError('Replay must bind original program and single failed precondition')
        work.model_request=lambda:folder/'model/input.json'
        work.functional_scope_active='functional_scene_scope' in json.loads((original/'CONTEXT.json').read_text())
        result=execute(program,json.loads((folder/'program/CONTEXT.json').read_text()),
            work.tools(functional_relevance=work.functional_scope_active,
                       retained_tool_table=folder/'program/TOOLS.json'),output/'recovered_program',
            output_schema=json.loads((folder/'program/OUTPUT_CONTRACT.json').read_text()),
            wall_s=work.cfg.get('program_wall_s',1200),max_tool_calls=16)
        terminal=_scene_terminal_result(work)
        selected=(_verified_scene_delivery(work,terminal['scene_handle'],require_numeric=bool(work.plan.get('reconstruction_audit_required'))) if terminal else None)
        report=dict(status='stage_complete' if selected else 'recovered_program_unqualified',selected=selected,
            program_result=str(output/'recovered_program/RESULT.json'),session=str(original/'SESSION.json'),
            model_calls=work.role_calls['revised_review'],workflow_model_calls_used=work.model_calls_used,
            model_calls_by_role=work.role_calls,model_allocation=work.role_limits)
        dump(output/'COMPLETION.json',report)
        return report
    if builder_calls<1 and not resume_owner:
        from .scene_author_handoff import finish_author
        parent_session = (Path(continuation_from) if continuation_from else
                          Path(work.cfg['tool_checkpoint']['session']).parent if work.cfg.get('tool_checkpoint')
                          else session_folder)
        before_finish = work.model_calls_used
        delivery = finish_author(work, parent_session)
        report=dict(status='stage_complete' if delivery else 'model_budget_unavailable',selected=delivery,
                    session=str(parent_session/'SESSION.json') if (parent_session/'SESSION.json').is_file() else None,
                    model_calls=work.model_calls_used-before_finish,
                    remaining_model_calls=remaining,original_gt_modified=False,
                    workflow_model_calls_used=work.model_calls_used,model_calls_by_role=work.role_calls,
                    model_allocation=work.role_limits)
        if report['session']:
            report['session_sha256'] = digest(report['session'])
        dump(output/'COMPLETION.json',report);return report
    from agent_retarget.retarget.source_observations import calibrated_view_kind
    calibration_kind=calibrated_view_kind(provided) if hasattr(provided,'motion_path') else None
    if not owner_epoch and continuation_from is None and not work.cfg.get('tool_checkpoint') and work.cfg.get('preload_views',True) and calibration_kind is not None:
        evidence=sorted({i for row in work.entities.values() for i in row['evidence_frames']})
        frame=work.cfg.get('initial_frame_index',evidence[len(evidence)//2] if evidence else 0)
        work.inspect_calibrated_views(frame,'Host-preloaded actual calibrated views from the reviewed gap evidence; not yet model-seen')
    context=dict(work.observations.context(),source_kind='provided_human_reference',source_id=provided.original_source_id,
        original_reference=dict(active_hands=provided.active_hands,object_ids=list(map(str,provided.motion['object_ids'])),duration_s=provided.duration,reuse_complete_original_kinematics=True),
        upstream_revision_requests=work.plan.get('previous_execution_evidence',[]),
        source_initialization_findings=initial_review.get('initialization_failures',[]),
        source_initialization_review=initial_review.get('initialization_review'),
        scene_requests=work.initial_entities,initial_inventory_complete=initial_review.get('inventory_complete',initial_review.get('status')=='stage_complete'),initial_inventory_scope=initial_review.get('inventory_scope','Completed original review findings' if initial_review.get('status')=='stage_complete' else 'Initial inventory unfinished; inspect actual source and add attributed hypotheses'),available_cad_rows=len(work.catalogue['rows']),
        calibrated_views_available=calibration_kind is not None,calibration_kind=calibration_kind,
        limits={key: value for key, value in work.limits.items()
                if not work.unlimited_scene_evidence(key)},
        model_allocation=work.role_limits,maximum_total_model_calls=work.model_limit,
        collision_candidates=[dict(candidate_handle=k,object_id=v['object_id']) for k,v in work.collision_candidates.items()],
        mutable_objects=['New estimated passive environment geometry, placement, and initialization in a new source version'],
        read_only=['Original human/object references and assets','Source video and calibration','Robot, physical parameters, time, thresholds and stock search budget','Released library'],
        output_contract='Publish a candidate scene actually compiled and qualified by existing tools and independently reviewed; the kinematic stage consumes the accepted scene before native dynamics',
        scope='Repair missing environment content; no object actuation, invented pose arrays, template identity assumption, or easier substitute action')
    if work.raw_scene_owner():
        # Builder tranches are host-side accounting, not a scientific or
        # task-completion quota. Showing the legacy allocation misstates the
        # continuously resumable raw role.
        context.pop('model_allocation', None)
        context.pop('maximum_total_model_calls', None)
        context['continuation'] = 'The original scene owner continues while there is actionable scene work; report blocked only for an actual unresolved dependency.'
    if continuation_from is None and not resume_owner and work.cfg.get('prelude_mainline_v1'):
        if task_ref:=work.plan.get('source_task_card'):
            from .prelude_delivery import read
            packet=read(task_ref)
            raw=packet.get('card',packet)
            context['source_task']=raw.get('activity') or raw.get('overview') or raw.get('summary') or raw.get('task') or raw.get('task_summary') or raw.get('operation_narrative') or {}
            context['source_task_card_sha256']=task_ref.get('sha256') if isinstance(task_ref,dict) else None
        from .prelude_component_library import scene_components, scene_entry
        card = raw if task_ref else None
        context.update(scene_entry(scene_components(work,card),card))
    if quality:=work.plan.get('source_scene_quality'):
        path=Path(quality['path'])
        if digest(path)!=quality['sha256']:
            raise ValueError('Original source scene quality order changed')
        order=json.loads(path.read_text())
        if order['source_id']!=provided.original_source_id:
            raise ValueError('Source scene quality order belongs to another source')
        context['source_scene_quality']=dict(work_order=quality,members=order['members'],
            requirements=order['requirements'],
            observed_finish_notes=work.finish_notes_by_body,
            reusable_author_orders=[dict(appearance_handle=h,object_id=row['object_id'],body=row['body'],method=row['method'])
                for h,ref in work.appearances.items() for row in [json.loads(Path(ref['path']).read_text())]],
            auxiliary_refinement=AUXILIARY_REFINEMENT,
            process='Use complete, recognizable objects and verify task geometry, seating, clearance and support in the compiled scene. Record small cosmetic differences as notes. Only request appearance work when needed to distinguish the task object or its working region. Preserve the original poses and inspect the existing paired views.')
        if previous:=work.cfg.get('previous_appearance_attempt'):
            prior=Path(previous['path'])
            if work.plan['input_sha256'].get(str(prior))!=previous['sha256'] or digest(prior)!=previous['sha256']:
                raise ValueError('Previous recorded appearance attempt changed')
            work_record=json.loads(prior.read_text())
            context['source_scene_quality']['previous_real_builder_rounds']=work_record.get('model_calls_by_role')
            context['source_scene_quality']['previous_bound_correction']=previous.get('scope')
        context['mutable_objects'].append('Observed visible materials on the exact bound visual members')
    if witness:=work.cfg.get('material_projection_evidence'):
        context['actual_material_counterexamples']=work.bind_material_projection_evidence(witness)
        context['material_counterexample_scope']=(
            'Each overlay shows the geometry of the unchanged physical model in the actual original camera. '
            'Its paired original RGB is the source handle for appearance authoring. '
            'Use visually supported inner polygons normalized to the original image. '
            'An unusable view is a negative observation and must never be used for projection. '
            'Use one meaningful source RGB per missing material first, then compose both retained viable orders. '
            'Stationary-frame hypotheses are optional when no new registration or placement is requested.')
    trial_templates=work.plan.get('prelude_project_skill_trial')
    if trial_templates and trial_templates['source']==provided.original_source_id:
        card=trial_templates['task_card']
        if digest(card['path'])!=card['sha256']:
            raise ValueError('Skill routing task card changed')
        context['project_skill_suggestions']=trial_templates['templates']
        context['project_skill_workflow']=('Prefer these project skill guides and combine relevant checklists. '
            'Read the current task card and use source nodes, GT and actual model. '
            'Consult upstream only for missing capabilities. Use verified case methods when valid. '
            'Record intended functional tests and preserve unrelated asset results. '
            'Treat differences under 1 mm as observations. When a small feature matters, write the functional outcome in the author order.')
    additional_inputs={}
    if owner_epoch:
        from .prelude_delivery import bind, read
        checkpoint=read(epoch['summary'])
        context['original_scene_owner_checkpoint']=dict(
            prior_rounds=len(prior['rounds']),prior_status=prior['status'],latest_visible=checkpoint['latest_visible'],
            installed_candidates=checkpoint['installed_candidates'],source=epoch['source'],
            disposition='Continue the existing case from the retained candidate and workbench evidence. Choose the scene and decide any needed fixes. Checkpoint files are mounted for inspection.')
        if work.registrations:
            work._with_registration_guidance(context['original_scene_owner_checkpoint'],next(reversed(work.registrations)))
        if prior.get('status') == 'owner_blocked' and prior.get('rounds'):
            previous = prior['rounds'][-1].get('execution', {})
            for call in reversed(previous.get('tool_calls', ())):
                kwargs = call.get('kwargs', {})
                if (call.get('name') == 'review_completed_scene' and call.get('feedback', {}).get('ok') is False
                        and kwargs.get('scene_ready') is False and kwargs.get('functional_checks')
                        and kwargs.get('scene_handle') == (prior.get('value') or {}).get('scene_handle')):
                    hint = work._owner_diagnostic_hint(Path(epoch['session']['path']).parent,
                                                       kwargs['scene_handle'], kwargs['functional_checks'])
                    if hint:
                        context['original_scene_owner_checkpoint']['verified_diagnostics'] = hint
                    break
        if prior.get('status') == 'owner_blocked' and (prior.get('value') or {}).get('scene_handle'):
            from agent_retarget.scene_init.context_revision import retained_contact_request
            try:
                binding = retained_contact_request(work,prior['value']['scene_handle'])
            except (ValueError, OSError, KeyError, TypeError, IndexError, ToolFeedbackError):
                pass
            else:
                context['original_scene_owner_checkpoint']['previous_surface_estimate'] = dict(
                    prepare_completed_scene=binding['prepare_completed_scene'],geoms=binding['estimate']['geoms'],
                    scope='Previous owner estimate, not GT. Installation rechecks the direct parent and working '
                          'meshes. Recheck the installed successor with the prior physical test if used.')
        additional_inputs.update({
            'prior_owner_session.json':epoch['session'],
            'prior_owner_checkpoint.json':epoch['summary'],
            'prior_owner_tool_state.json':bind(read(epoch['restoration'])['snapshot']),
        })
        if scene_return:
            if scene_return.get('kind') == 'kinematic_owner_scene_return_v1':
                evidence = scene_return['workbench_evidence']
                read(evidence)
                additional_inputs.update({'kinematics_scene_request.json': scene_return['owner_request'],
                                          'kinematics_scene_evidence.json': evidence})
                context['original_scene_owner_checkpoint']['returned_physical_problem']={
                    'owner_reason':read(scene_return['owner_request'])['decision']['reason'],
                    'evidence_kind':'kinematic_scene_return_no_dynamic_load_claim',
                    'workbench_inputs':{name:'/inputs/'+name for name in additional_inputs if name.startswith('kinematics_scene_')}}
            else:
                prior_request=read(scene_return['owner_request'])
                artifact=prior_request['artifact']
                if bind(artifact['path'])!=artifact:
                    raise ValueError('The measured Dynamics Agent workbench return changed.')
                additional_inputs.update({'dynamics_scene_request.json':scene_return['owner_request'],
                                          'dynamics_scene_measurements.txt':artifact,
                                          'dynamics_scene_witness.json':prior_request['replay']})
                for name,ref in prior_request.get('archives',{}).items():
                    if name not in ('poses.npz','contact_events.npz','execution.npz','DRAFT_RESPONSE.npz') or bind(ref['path'])!=ref:
                        raise ValueError('The returned measured numerical archive changed.')
                    additional_inputs['dynamics_scene_'+name]=ref
                context['original_scene_owner_checkpoint']['returned_physical_problem']={
                    'phase_id':prior_request['phase_id'],'owner_reason':prior_request['owner_reason'],
                    'evidence_kind':prior_request.get('evidence_kind','independent_replay'),
                    'workbench_inputs':{name:'/inputs/'+name for name in additional_inputs if name.startswith('dynamics_scene_')}}
    if trial_templates and trial_templates['source']==provided.original_source_id:
        additional_inputs['task_card.json']=Path(trial_templates['task_card']['path'])
    if packet_path:=work.cfg.get('gate_builder_packet'):
        packet=json.loads(Path(packet_path).read_text())
        if digest(packet_path)!=work.plan['input_sha256'][packet_path]:raise ValueError('Changed builder packet')
        for name,row in packet['files'].items():
            if digest(row['path'])!=row['sha256']:raise ValueError('Changed builder evidence '+name)
            additional_inputs[name]=Path(row['path'])
        additional_inputs['model.mjb']=Path(provided.scene)/'model.mjb'
        context['prior_same_builder']=packet['parent_builder_history']
        context['independent_measurements']=json.loads(additional_inputs['latest_independent_result'].read_text())['value']
        context['evidence_access']=list(additional_inputs)
        if 'source_first_world.json' in additional_inputs:
            context['initialization_input_fields']={
                'source_first_world.json':list(json.loads(additional_inputs['source_first_world.json'].read_text())),
                'pose_convention':'world_poses uses MuJoCo body names with xpos and xmat at the source-first state'}
        native_lineage=Path(provided.scene)/'NATIVE_CONTEXT_INHERITANCE.json'
        if work.plan.get('scene_condition') and native_lineage.is_file():
            context['current_compiled_lineage']=json.loads(native_lineage.read_text())
            context['same_identity_tool']='For refitting an already appended estimate, inspect its native lineage and explicitly choose select_support_replacement before prepare_completed_scene.'
        context['reconstruction_intake']='Use the retained registration and original source assets, new calibrated views and independent measurements. Determine whether the required geometries are measurable, using your own scripts and tools. Record any specific missing observation and its effect. All earlier negative evidence stands.'
    if checkpoint:=work.cfg.get('tool_checkpoint'):
        history=json.loads(Path(checkpoint['session']).read_text())
        context['same_role_continuation']=dict(prior_stage=history['stage'],prior_rounds=history['rounds'],
            restored_entities=work.entities,registrations=list(work.registrations),images=work.records(),
            generated_assets={k:v for k,v in work.assets.items() if v.get('asset_source_dataset')=='USDCraft Generation'},
            original_role_cost=work.role_calls,**({'builder_checkpoint_interval':builder_calls} if work.raw_scene_owner() else {'remaining_builder_calls':builder_calls}),
            obligation='Use the stable original review handles for all witnessed findings. Select your own action using the retained registrations and original evidence.')
    prior_audit = work.cfg.get('failed_component_audit')
    if prior_audit:
        path = Path(prior_audit['path'])
        report = json.loads(path.read_text())
        if (digest(path) != prior_audit['sha256'] or report['complete'] is not False
                or report['profile'] != work.cfg['collision_fidelity_profile']
                or set(report['objects']) != set(work.source.meshes)
                or report['model_sha256'] != digest(work.source.scene/'model.mjb')):
            raise ValueError('Failed geometry evidence does not match the current compiled source')
        work.initial_geometry_audit = prior_audit
        context['component_geometry_measurements'] = work.audit_scene_geometry('Restored numerical measurements of the compiled source components')
    functional_scope=(
            'Complete manipulated objects, source-established containers and supports, and obstacles that could materially affect the action. '
            'Omit unrelated items only with source/task evidence; unknown relevance remains uncertain. '
            'A common work plane can represent a table when its coordinates, scale, coverage and contacts are source-supported. '
            'Preserve actual steps, recesses and movable support; do not guess height or change physics. '
            'Do not invent a separate destination without source observation or task evidence. '
            'Investigate retained review findings rather than relabeling or changing the previous verdict.')
    if continuation_from is None:
        context['functional_scene_scope']=functional_scope
    else:
        original_context=json.loads((Path(continuation_from)/'CONTEXT.json').read_text())
        if 'functional_scene_scope' in original_context:
            if original_context['functional_scene_scope']!=functional_scope:raise ValueError('Original functional scene scope changed')
            context['functional_scene_scope']=functional_scope
    if continuation_from:
        context['execution_continuation']=dict(kind='host_engineering_continuation',
            evidence=str(Path(continuation_evidence).resolve()),evidence_sha256=digest(continuation_evidence),
            restored_model_calls_by_role=work.role_calls,**({'builder_checkpoint_interval':builder_calls} if work.raw_scene_owner() else {'remaining_builder_model_calls':builder_calls}),
            restored_tool_counts=work.counts,completed_tools_replayed=False,original_answers_redrawn=False)
        restored=[]
        for handle,row in work.registrations.items():
            packet=json.loads(Path(row['path']).read_text());index=packet['selected']
            chosen=packet['objects'][index if index is not None else 0] if packet['objects'] else {}
            restored.append(dict(registration_handle=handle,entity_handle=row['entity_handle'],
                registration_accepted=index is not None,mean_silhouette_iou=chosen.get('mean_silhouette_iou'),
                minimum_silhouette_iou=chosen.get('minimum_silhouette_iou')))
        context['execution_continuation']['restored_registrations']=restored
        context['execution_continuation']['restored_entity_hypotheses']={k:v for k,v in work.entities.items() if k not in work.initial_entities}
        context['execution_continuation']['restored_masks']=[dict(mask_handle=handle,
            entity_handle=row['entity_handle'],source_image_handle=row['image_handle'],
            view_id=work.images[row['image_handle']]['record'].get('view_id'),
            mask_pixels=json.loads(Path(row['masks']).read_text())['objects'][0]['mask_pixels'],
            authority='Attributed estimated mask capability, not original GT or a new model answer')
            for handle,row in work.masks.items()]
    if work.cfg.get('early_scene_overview_orders'):
        context['asset_verification_method'] = (
            'For a new verification question, look for an upstream DexAgent primitive with '
            'search_prelude_skills(scope="upstream",query=...). Open its skill or code and use it directly on the actual '
            'compiled model when its input and assumptions fit. If it only supports its own fixture, reuse the check '
            'with a minimal workbench adapter or choose an applicable project verifier. Reuse measurements already bound '
            'to this model and condition. Cite the actual test result in any USDCraft patch '
            'request. Select source RGB and object GT from the semantic overview and work order; detailed retargeting '
            'nodes give timing and functional constraints for verification. Use the relevant source interval '
            'and the actual delivery reset. Check source-to-settled drift, support until contact, required path '
            'or the physical load surface as applicable. Joint motion alone cannot prove handle contact. '
            'A stable but displaced object can still be wrong. Preserve unrelated objects. Fix the demonstrated '
            'cause locally and repeat the affected test on the revised candidate. '
            'Keep adaptations as case notes until the kinematic consumer has accepted the case.')
    if comparison := work.cfg.get('initial_order_installed_comparison'):
        from .prelude_delivery import read

        summary = read(comparison)
        if summary['source'] != work.plan['source_task_card']:
            raise ValueError('Draft reconciliation belongs to a different source card')
        reconciled = read(summary['join'])
        additional_inputs['initial_order_reconciliation.json'] = Path(summary['join']['path'])
        additional_inputs['initial_order_installed_comparison.json'] = Path(comparison['path'])
        context['initial_order_installed_comparison'] = dict(
            missing_working_members=summary['missing_working_members'],
            source_interfaces_to_verify=summary['source_interfaces_to_verify'],
            source_mechanisms=summary['source_mechanisms'],
            unbound_draft_entities=[row['entity'] for row in reconciled['unbound_author_order_hints']],
            instruction='Open the exact draft reconciliation in the workbench. Cross-check open items against the source and current compiled candidate.')
    if work.cfg.get('normalized_functional_orders_v1'):
        context['functional_work_order_guidance'] = (
            'Separate required physical behaviour, preserved members, units/coordinate authority and unknowns. '
            'Measure or reuse a source scale anchor before rigid placement; if no exact dimension is visible, send an '
            'explicit uncertainty rather than a guessed value. Relate each localized patch to a single measured '
            'failed fit, clearance, release or support. USDCraft authors geometry; the workbench verifies and registers.')
    if work.cfg.get('usdcraft_geometry_only'):
        context['geometry_authoring_role'] = (
            'Use the project workbench for observation, diagnosis and installed function checks. '
            'Read prelude/usdcraft-authoring/SKILL.md through read_prelude_skill when preparing or revising an author work order. '
            'USDCraft owns all new or revised geometry. Send concise evidence-backed work orders. '
            'Reuse existing qualified assets and registrations. Workbench outputs are diagnostics and cannot be installed as assets.')
    if work.scene_work_order_routes:
        context['scene_work_order_routes'] = work.scene_work_order_routes
        if work.plan.get('prelude_raw_origin') and (not continuation_from or 'construction_order_execution' in original_context):
            context['construction_order_execution'] = (
                'Build the selected source-witnessed working member directly. Other findings stay open for '
                'your check against the actual installed candidate. Record a new relevance decision when changing '
                'a role, proposing an omission or resolving an uncertain support. Reuse measured registrations.')
    if initial_handoff:
        from .prelude_scene_owner import DECISION_HELP
        context['initial_installed_scene']='source_scene'
        context['compiled_scene_decision']=DECISION_HELP
    work.functional_scope_active='functional_scene_scope' in context
    retained = (Path(continuation_from) if continuation_from else session_folder if resume_owner else None)
    tools=work.tools(functional_relevance=work.functional_scope_active,
                     retained_tool_table=retained/'TOOLS.json' if retained is not None else None)
    candidate_inputs = dict
    if work.raw_scene_owner():
        candidate_tool, candidate_inputs = scene_candidate_workbench_tool(
            work, session_folder/'workbench'/'SCENE_CANDIDATE_INPUTS.json')
        tools.append(candidate_tool)
    if experience:
        from .experience import retrieve,procedure_tool
        context['frozen_experience']=retrieve(experience,'reference',output,development=development)
        reusable=procedure_tool(context['frozen_experience'],context,tools,output/'experience_calls',wall_s=work.cfg.get('program_wall_s',1200))
        if reusable:tools.append(reusable)
    saved_output = session_folder/'OUTPUT_CONTRACT.json'
    new_scene_contract = work.raw_scene_owner() and (not resume_owner or (
        saved_output.is_file() and 'blocked' in json.loads(saved_output.read_bytes())['properties']['state']['enum']))
    states = ['working','ready','blocked'] if new_scene_contract else ['working','ready']
    schema=obj(dict(state=dict(enum=states),scene_handle=dict(type=['string','null']),explanation=dict(type='string')))
    selected={}
    def accept(value,seen):
        work.verify()
        if value['state']!='ready':return False,'Continue with observed evidence and actual numerical tools.'
        delivery=_verified_scene_delivery(work,value['scene_handle'],require_numeric=bool(work.plan.get('reconstruction_audit_required')))
        if delivery is None:return False,'Prepare a numerically qualified scene and sign its actual function and reset from this case.'
        selected.update(delivery)
        return True,'New complete provided-source scene/reference is ready for the kinematic stage; no full dynamics is claimed.'
    context['scene_model_scope'] = 'Build the smallest objects-only scene that supports the demonstrated rigid-body action.\nKeep manipulated rigid parts, functional counterpart surfaces, clearances and necessary support heights.\nUse one working surface for a flat setup. Model separate levels, mat thickness, compliant details or stationary props only when their geometry changes a named support, clearance, load-bearing contact or mechanism.\nFor granular, liquid, foam, powder, toothpaste and other untracked bulk media, record observed action, donor and receiver as semantics. Keep the container opening, cavity, countertop and rigid tool. Omit separate grains, fluid/deformation simulation, guessed fill/mass and material-effect tests.\nFor sheet paper, cloth, hair, thin coverings, deforming sponge, tether, plant and loose decorative details, use only the smallest necessary contact surface or simple proxy if the source action depends on it.\nKeep rigid tool/target geometry for cutting, writing, wiping, stapling and sealing. Leave fracture, marks, abrasion, adhesion and the deformation itself as observed semantics.\nModel real rigid toggles, doors, buttons, connectors and transmission surfaces. Heat, flame, electricity and electronics remain source observations.\nA discrete tracked cube, tablet, tool or other separately manipulated rigid piece keeps its own pose and collision geometry.'
    context['scene_model_scope'] += (
        '\nDeliver a usable hand-free scene once the requested rigid geometry, source scale and placement, '
        'actual support and mechanism interfaces are present. The demonstration tracks are the common reference; '
        'a source-pose intersection also needs comparison with the unchanged released mesh. If the released meshes '
        'already intersect at tracked poses yet the real parts and functional access are correct, retain the source '
        'poses and measured discrepancy for kinematics to repair through hand/object alignment. Do not reshape a '
        'correct material surface to reproduce a tracking error. A wrong support height, missing operating surface, '
        'blocked aperture or invalid initial resting arrangement is a scene repair: fix it using the actual compiled '
        'candidate. Use short hand-free holds or a small relevant functional bench test where necessary. '
        'Do not drive all objects along an entire demonstration or require the resulting unactuated motion to reproduce '
        'hand-caused transfers. Passive behavior during a demonstrated hand contact is not the downstream result. '
        'For a single flat workspace, use the existing correct plane; add a thin sheet or mat only if independent '
        'geometry or a distinct support height affects the operation. Untracked contents and material effects remain '
        'source semantics. The builder_checkpoint_interval is accounting. If a concrete next repair or existing '
        'tool is available, continue working and use it now; reserve blocked for a specific unresolved dependency.')
    context['source_clock_use'] = 'RGB frame IDs use task_card.json source.times_s. Use agent_retarget.rua.scene_source_clock.rgb_frame_to_motion(task_card, rgb_frames, motion_times_s) before matching motion rows.'
    def case_inputs():
        scene=Path(provided.scene)
        prepared=work.root.parent/'prepared'
        if work.scenes:
            last=next(reversed(work.scenes.values()))
            path=Path(last['revision'])
            if digest(path)!=last['sha256']:
                raise ValueError('Current scene revision changed before workbench inspection')
            revision=json.loads(path.read_bytes())
            if revision.get('handoff'):
                from agent_retarget.retarget.upstream import load
                handoff,_=load(revision['handoff'])
                prepared=Path(handoff['prepared'])
                scene=Path(handoff['scene'])
        return {**{name:scene/name for name in ('ASSETS.json','BINDINGS.json','SUPPORTS.json','INITIALIZATION.json')},
                **additional_inputs, 'scene_findings.json':work.initial_findings_path,
                **scene_geometry_inputs(provided, prepared, work.plan.get('source_task_card')),
                **candidate_inputs()}

    pending_scene_check = session_folder/'PENDING_SCENE_CHECK.json'

    def pending_scene_feedback():
        if not pending_scene_check.is_file():
            return None
        pending = json.loads(pending_scene_check.read_bytes())
        scene = work.scenes.get(pending['scene'])
        if scene and scene['sha256'] == pending['revision_sha256'] and scene.get('review') is None:
            from .responses_history import encoded, signature
            return [dict(receipt_id=signature(encoded(pending)),stage='compiled_scene_check', **pending)]
        return None

    def terminal_scene():
        if work.plan.get('prelude_raw_origin') or work.cfg.get('prelude_mainline_v1'):
            return _scene_terminal_result(work)
        return _scene_terminal_result(work)

    extra_rounds = None
    if work.functional_continuation and not work.raw_scene_owner() and not continuation_from:
        from .scene_builder_progress import grant,continue_owner
        batch_rounds = min(work.cfg.get('max_rounds',4),work.role_limits['builder'])
        def extra_rounds():
            return grant(work,batch_rounds) or continue_owner(work,session_folder,batch_rounds)

    restored_policy = {}
    if resume_owner:
        restored_policy = json.loads((session_folder/'SESSION_POLICY.json').read_text())
        context = json.loads((session_folder/'CONTEXT.json').read_text())
    def before_owner_call():
        if owner_epoch:
            import shutil
            previous=Path(epoch['session']['path']).parent
            old_bench=previous/'workbench'
            new_bench=session_folder/'workbench'
            if old_bench.is_dir() and not new_bench.exists():
                from .session_continuation import restore_scene_owner_workbench

                restore_scene_owner_workbench(old_bench,new_bench)
            for name in ('CASE_SKILLS.json',):
                old=previous/name
                new=session_folder/name
                if old.is_file() and not new.is_file():
                    shutil.copyfile(old,new)
        work.model_call()
    def retrospective_scene_delivery():
        delivery=selected
        if not delivery:
            value=terminal_scene()
            if value:delivery=_verified_scene_delivery(work,value['scene_handle'],require_numeric=bool(work.plan.get('reconstruction_audit_required'))) or {}
        if not delivery.get('handoff'):
            raise ValueError('Use the accepted scene handoff from this original owner.')
        return dict(prelude_delivery=Path(delivery['handoff']))
    result=run(stage='reference.scene_completion',context=context,tools=tools,output_schema=schema,
        case_inputs=case_inputs,
        scene_inputs=(lambda handle: scene_workbench_inputs(work,handle)) if new_scene_contract else None,
        instructions=(('Deliver the actual usable object-only scene and source semantics. Use calibrated source facts, '
            'existing assets, tool measurements and USDCraft for task-relevant construction or repair. '
            'The original owner decides when the selected compiled model can support the demonstrated task; '
            'prepare_completed_scene / review_completed_scene consume the evidence already available. '
            'No target hand control here. Avoid unnecessary physical modeling of irrelevant paper, soft or tiny items. '
            'Use the workbench or a suitable skill as needed. Preserve original measurements and unaffected geometry.')
            if work.raw_scene_owner() and not resume_owner and continuation_from is None else
            ('You are RUA1 completing task-relevant missing environment content. The supplied expert reference is reliable: reuse its human/object assets, complete motion and robot reference; do not reconstruct them again. '
            'Treat review findings as requests to investigate, not a metric pose. Acquire relevant original frames and calibrated multi-view evidence. New images must reach the next model round before you prompt SAM or mark them observed. '
            'Query existing assets and inspect their real geometry. Reuse the measured asset when justified. '
            + ('Use USDCraft for a missing or defective task member. Keep workbench geometry and code diagnostic. '
               if work.cfg.get('usdcraft_geometry_only') else
               'For a needed solid obstacle, create and fit a standard template if no suitable asset is present. Never replace a required cavity with an opaque solid. ')
            + 'For a released mesh with a known pose, use the geometry audit for collider or cavity findings. Use SAM when an image-space question needs a mask. '
            'When both a missing asset brief and its placement prompt are ready, use generate_scene_asset_with_placement if available before waiting on other SAM views. USDCraft alone can start as soon as the primary RGB crop and scale references are ready. '
            'Use actual masks and calibrated fitting, not semantic text or hand-filled object position arrays. Resolve pose symmetry with source-visible geometry; for an exposed circular opening estimate its rim normal and inspect the true CAD opening axis. '
            'Inspect registration projections and actual initialization. Check task function using the compiled scene. Preserve released meshes, source GT, source time, measured physical quantities and solver settings. An unmeasured mass distribution derived from an open scan is an estimate. If it contradicts a witnessed function, use the measured discrepancy in a scoped USDCraft reconstruction order. Preserve unaffected geometry and assets and require the author to state the evidence and uncertainty for any physical estimate. Use the existing workbench to compare actual behavior before deciding on the candidate. '
            'Call prepare_completed_scene then review_completed_scene to sign the actual candidate from this session. Bind real functional evidence and preserve the original reference. Target-hand controls and full dynamics belong downstream. '
            'Use library/code-style compositions of these measured tools. Record negative/failed candidates; do not repeatedly request an identical computation or judge answer. Non-task decoration is not automatically a reason to block a usable scene, but supports/containers/obstacles used by the task must exist.'
            + (' Read the actual USDCraft functional brief for required part states, counterpart ids, source evidence, '
               'and the recommended compiled check. Reuse the prior fitted assets when constructing a successor. '
               'A failed installed scene needs a material or placement change linked to its named failed relation. '
               'Use the earliest actionable flaw and the original author work order. ' if work.functional_continuation else '')
            + ('Before dispatch or accepting, compare the relevant overview relation and original image with the actual part and counterpart. '
               'For a mismatched check, open the relation source frames and use the current MJB/reset to locate its contact or free path. '
               'Source video/video-frame tools and the actual workbench are available in this same role; cite evidence in the existing tool call. '
               'Plain plane or bearing-only block is a host support task and needs only witnessed height, coverage and clearance. '
               'Containers need the working mouth, held load and continuity at working heights. '
               'Request a collision-only patch in the original visual frame when only colliders changed. '
               if work.cfg.get('prelude_mainline_v1') else '')
            + ((' Use assess_scene_relevance when it helps decide an entity’s task role.' if work.raw_scene_owner() else
                ' Call assess_scene_relevance for observed entities before choosing existing reconstruction tools. Follow functional_scene_scope; source-grounded omission is distinct from unexamined uncertainty.')
               if 'functional_scene_scope' in context else ''))
            + (' Use run_case_command(scene_handle=...) to bind the selected model, reset, bindings and source card together. '
               'Use the same job with reuse_job and a new scene_handle to rerun a decisive measurement on a repair. '
               'For source-window geometry, passive timing, material loading or containment, the asset-capability '
               'workbench methods apply directly to the installed scene. For a rest, holder, fixture or narrow working opening, '
               'prelude:source-support-access combines its passive bearing interval with the demonstrated approach or withdrawal clearance. '
               'Use the relevant source frames and actual collider names. A stable hold alone does not locate the footprint or provide access; '
               'compare the visible support boundaries as well. Use the measurement to guide the same scene revision. '
               'Return state=blocked only for an actual dependency you cannot resolve now, with the missing result '
               'and what to do when it becomes available. A blocked result never selects or delivers a scene.'
               if new_scene_contract and not resume_owner else '')),
        output=session_folder,accept=accept,terminal_result=(None if continuation_from else terminal_scene),image_records=work.records,image_paths=work.image_paths,
        max_rounds=(restored_policy['max_rounds'] if resume_owner else
                    min(work.cfg.get('max_rounds',4),work.role_limits['builder']) if continuation_from and work.role_limits
                    else min(work.cfg.get('max_rounds',4),builder_calls)),resume=resume_owner,
        program_wall_s=max(work.cfg.get('program_wall_s',1200), 2*work.cfg['usdcraft_generation'].get('timeout_s',1800)+60)
                        if work.cfg.get('usdcraft_generation') else work.cfg.get('program_wall_s',1200),
        before_model_call=before_owner_call,scene_progress_extension=extra_rounds,
        retrospective_delivery=retrospective_scene_delivery if work.plan.get('prelude_raw_origin') else None,
        pending_feedback=(lambda: pending_scene_feedback() or []) if work.functional_continuation else None,
        max_transport_retries=2 if trial_templates else 0,
        **(dict(continuation_from=continuation_from,continuation_evidence=continuation_evidence) if continuation_from else {}))
    if not work.plan.get('prelude_raw_origin') and not selected and result['status'] in ('budget_exhausted','no_actionable_progress'):
        from .scene_author_handoff import finish_author
        delivery = finish_author(work, session_folder)
        if delivery:
            selected.update(delivery)
    report=dict(status='stage_complete' if selected else result['status'],selected=selected or None,session=str(session_folder/'SESSION.json'),session_sha256=digest(session_folder/'SESSION.json'),
        full_task_physics_executed=False,original_gt_modified=False,new_environment_identity=bool(selected),
        model_calls=result.get('model_calls',0)+sum(json.loads(Path(r['review']).read_text())['model_calls'] for r in work.scenes.values() if r.get('review')),
        workflow_model_calls_used=work.model_calls_used,model_calls_by_role=work.role_calls,model_allocation=work.role_limits)
    if work.functional_continuation:
        report['builder_progress_extensions'] = work.builder_round_grants
    completion=output/'COMPLETION.json'
    dump(completion,report)
    if selected and selected.get('handoff'):
        from .prelude_skill_library import promote
        try:
            handoff=json.loads(Path(selected['handoff']).read_bytes())
            methods = promote(session_folder, provided.original_source_id, Path(handoff['prepared']),
                              source_card=handoff.get('source_task_card'))
        except (OSError,ValueError,KeyError,TypeError) as error:
            report['method_promotion_error']=f'{type(error).__name__}: {error}'
        else:
            if methods:
                report['verified_prelude_methods']=methods
        dump(completion,report)
    return report


def dispatch_missing_members(plan, output, handoff, *, owner_pending=False):
    """Read the installed membership and dispatch definite omissions before any scene review."""
    import mujoco
    from .prelude_construction import compiled_members, missing_member_orders, negative_receipt
    from .prelude_semantic_handoff import SourceOperation
    from agent_retarget.retarget.source_bundle import inspection_scene_context

    if not plan.get('prelude_raw_origin') or not plan.get('source_task_card'):
        return None
    record = json.loads(Path(handoff).read_bytes())
    if not record.get('bundle'):
        return None
    prepared = Path(record['prepared']).resolve()
    operation = SourceOperation(plan['source_task_card'], plan['manifest'])
    bindings, _ = inspection_scene_context(prepared)
    tracked = [r['object_id'] for r in bindings if r.get('reference_scope') != 'estimated_initial_environment_pose']
    model = mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    members = compiled_members(operation, prepared, model)
    findings = missing_member_orders(operation, prepared, tracked, compiled=members)
    if not findings and not owner_pending:
        return None
    sources = (prepared/'model.mjb', prepared/'INITIALIZATION.npz', prepared/'BINDINGS.json',
               prepared/'protocol.json', Path(plan['manifest']), Path(operation.binding['path']))
    frozen = {str(path.resolve()):digest(path) for path in sources}
    background = prepared/'RECONSTRUCTED_BACKGROUND.json'
    if background.is_file():
        frozen[str(background.resolve())] = digest(background)
    if owner_pending:
        report = dict(status='owner_signoff_pending',passed=False,reconstruction_requests=findings,
                      independent_review_executed=False,model_calls=0,images=[],input_sha256=frozen)
    else:
        report = negative_receipt(frozen, findings)
    report.update(compiled_construction_members=members, dense_geometry_audit_dispatched=False)
    review = Path(output)/('owner_input' if owner_pending else 'scene_review')/'SCENE_REVIEW.json'
    review.parent.mkdir(exist_ok=True)
    if review.is_file():
        from .prelude_construction import retained_construction

        saved = json.loads(review.read_bytes())
        if saved != report:
            raise ValueError('Retained initial construction order changed')
        if not owner_pending:
            retained_construction(saved, review, digest(review))
    else:
        dump(review, report)
    return report, review


def _raw_owner_handoff(plan_path, plan, output, handoff, *, experience, development):
    from agent_retarget.retarget.stage_source import load
    from .prelude_delivery import bind, read
    from .scene_review import verify_live_provided_scene

    record=read(bind(handoff))
    completion=output/'scene_completion/COMPLETION.json'
    chosen=read(bind(completion)).get('selected') if completion.is_file() else None
    if chosen:
        publication=read(bind(chosen['handoff']))
        if (record['manifest'] != publication['manifest']
                or record.get('source_task_card') != publication.get('source_task_card')):
            raise ValueError('Retained Prelude decision belongs to another source or card')
        verify_live_provided_scene(publication)
        return dict(chosen,scene_coverage_passed=True,scene_review=chosen['review'],model_calls=0,
                    new_environment_identity=chosen['scene_handle']!='source_scene',reconstruction_requests=[])
    if record.get('scene_coverage_passed') is True:
        verify_live_provided_scene(record)
        return dict(handoff=str(handoff),scene_review=record['scene_review'],scene_coverage_passed=True,
                    model_calls=0,new_environment_identity=False,reconstruction_requests=[])
    session=completion.parent/'session'
    resume_owner=False
    if (session/'SESSION.json').is_file():
        from .session import implementation_identity

        status=read(bind(session/'SESSION.json'))
        policy=read(bind(session/'SESSION_POLICY.json'))
        if (status.get('status') != 'infrastructure_or_transport_error'
                or policy.get('package_source_sha256') != implementation_identity()):
            raise ToolFeedbackError('Use the existing source-bound owner continuation for this checkpoint.')
        path=output/'owner_input/SCENE_REVIEW.json'
        initial=read(bind(path))
        for name, signature in initial['input_sha256'].items():
            read_binding = bind(name)
            if read_binding['sha256'] != signature or record['input_sha256'].get(name) != signature:
                raise ValueError('Owner input changed since the checkpoint: '+name)
        resume_owner=True
    else:
        initial,path=dispatch_missing_members(plan,output,handoff,owner_pending=True)
    builder=complete(plan_path,load(record['bundle']),initial,completion.parent,
                     experience=experience,development=development,prior_model_calls=0,
                     initial_review_source=path,initial_handoff=handoff,resume_owner=resume_owner)
    report=dict(handoff=str(handoff),scene_review=str(path),scene_coverage_passed=False,
                model_calls=builder['workflow_model_calls_used'],new_environment_identity=False,
                owner_status=builder['status'],reconstruction_requests=initial['reconstruction_requests'],
                scene_completion=str(completion))
    if chosen:=builder['selected']:
        report.update(handoff=chosen['handoff'],scene_review=chosen['review'],scene_coverage_passed=True,
                      new_environment_identity=chosen['scene_handle']!='source_scene',reference_plan=chosen['reference_plan'],
                      reconstruction_requests=[])
    return report


def review_and_complete(plan_path,output,handoff,*,experience=None,development=False,prior_review_output=None,builder_continuation=None,review_continuation_evidence=None,checkpoint_review=False):
    """Optional provided-source edge; absent configuration keeps legacy reuse."""
    plan_path,output,handoff=map(lambda p:Path(p).resolve(),(plan_path,output,handoff));plan=json.loads(plan_path.read_text())
    cfg=plan.get('scene_completion');review_cfg=plan.get('scene_review') or {}
    if cfg and plan.get('prelude_raw_origin') and builder_continuation is None:
        return _raw_owner_handoff(plan_path,plan,output,handoff,experience=experience,development=development)
    allocation=model_allocation(cfg or {})
    if not cfg and not review_cfg:
        if plan.get('reconstruction_audit_required') is True:
            raise ToolFeedbackError('This RUA1 acceptance plan requires an explicit scene audit; legacy unaudited reuse cannot count as acceptance')
        record=json.loads(handoff.read_text())
        if record.get('bundle'):
            from agent_retarget.retarget.stage_source import load as load_source
            from agent_retarget.retarget.source_observations import unresolved_support_inventory
            gap=unresolved_support_inventory(load_source(record['bundle']),output/'prepared')
            if gap is not None:
                return dict(handoff=str(handoff),scene_review=None,scene_coverage_passed=False,model_calls=0,new_environment_identity=False,
                    scene_audit_required=True,reconstruction_requests=[dict(entity='Unverified source support geometry',**gap)])
        return dict(handoff=str(handoff),scene_review=None,scene_coverage_passed=None,model_calls=0,new_environment_identity=False)
    from .scene_review import review
    initial=None;review_path=None;new_calls=0;inherited_calls=0
    prior=(cfg or {}).get('initial_review') or (review_cfg.get('cached_review') if isinstance(review_cfg,dict) else None)
    exact_review = checkpoint_review and prior_review_output is None and builder_continuation is None
    same_verdict = exact_review and (output/'scene_review/SCENE_REVIEW.json').is_file()
    if same_verdict:
        from .scene_review_checkpoint import Pending, retained_review
        local = output/'scene_review/SCENE_REVIEW.json'
        received = json.loads(handoff.read_bytes())
        signature = received.get('input_sha256',{}).get(str(local))
        if not signature and prior and Path(prior['path']).resolve()==local:
            signature = prior['sha256']
        local_record = json.loads(local.read_bytes())
        if local_record.get('status') == 'construction_required':
            if signature:
                from .prelude_construction import retained_construction
                prior = retained_construction(local_record,local,signature)
            else:
                # Writer stopped before handoff publication. Recompute from the pinned audit and card.
                prior = None
                same_verdict = False
        elif signature:
            prior = retained_review(local.parent,signature)
        elif (local.parent/'review_checkpoints/initial.json').is_file():
            # The writer stopped between publishing the verdict and binding the handoff.
            # Reconstruct the verdict from the original signed model/program history.
            prior = None
            same_verdict = False
        else:
            raise Pending('Legacy scene verdict has no signed handoff or host checkpoint; retain its reviewer')
    if builder_continuation is not None:
        if set(builder_continuation)!={'continuation_from','continuation_evidence','state_restoration'} or prior_review_output is not None:
            raise ValueError('Explicit engineering builder continuation inputs required')
        retained=output/'scene_review/SCENE_REVIEW.json'
        original=json.loads(retained.read_text())
        if original.get('status')=='construction_required':
            from .prelude_construction import retained_construction
            signature=json.loads(handoff.read_bytes())['input_sha256'].get(str(retained))
            retained_construction(original,retained,signature)
        elif original.get('status')!='stage_complete' or original['passed'] is not False:
            raise ValueError('Continue the existing negative completed initial review, never redraw it')
        prior=dict(path=str(retained),sha256=digest(retained))
    if prior and plan.get('source_scene_quality'):
        previous = Path(prior['path']).resolve()
        if digest(previous) != prior['sha256']:
            raise ValueError('Inherited scene review changed')
        original = json.loads(previous.read_bytes())
        if original.get('passed') and original.get('source_scene_quality') != plan['source_scene_quality']:
            dump(output/'PRIOR_REVIEW_WITHOUT_CURRENT_QUALITY.json',dict(prior_review=prior,
                reason='Current compiled member appearance and source cameras need a witnessed decision'))
            prior = None
    if prior:
        review_path=Path(prior['path']).resolve()
        if digest(review_path)!=prior['sha256']:raise ValueError('Inherited scene review changed')
        initial=json.loads(review_path.read_text());bound=initial.get('input_sha256',{})
        if not cfg and not initial.get('passed') and not same_verdict:raise ValueError('A reusable scene cache must be a genuine positive review')
        required=[Path(plan['manifest']),output/'prepared/model.mjb',output/'prepared/INITIALIZATION.npz']
        if any(digest(p) not in {h for name,h in bound.items() if Path(name).name==p.name} for p in required):raise ValueError('Inherited scene evidence belongs to another source/model/initialization')
        if initial.get('passed'):
            recorded_robot = {h for p,h in bound.items() if Path(p).name=='reference.npz'}
            robot = output/'prepared/reference.npz'
            if robot.is_file() and digest(robot) not in recorded_robot or not robot.is_file() and recorded_robot:
                raise ValueError('Inherited scene evidence used a different robot preview')
        if initial.get('passed'):
            from agent_retarget.retarget.stage_source import load as load_source
            from .pair_mating_evidence import installed_audit, review_gaps
            current = json.loads(handoff.read_bytes())
            card = plan.get('source_task_card') or current.get('source_task_card')
            from .prelude_semantic_handoff import SourceOperation
            operation = SourceOperation(card,plan['manifest']) if card else None
            pair_binding, pair_report = installed_audit(load_source(current['bundle']), current['prepared'],
                                                       output, (cfg or {}).get('collision_fidelity_profile'),operation)
            if pair_report and (pair_gaps := review_gaps(pair_report)):
                # The original reviewer judgement stays immutable. Feed the new measured negative
                # to the same scene author, with both the old review and the actual model in provenance.
                initial = dict(initial, passed=False, geometry_coverage_passed=False,
                               scene_revision_required=True, inherited_review=prior,
                               installed_mating_geometry=pair_binding,
                               reconstruction_requests=[*initial.get('reconstruction_requests',[]), *pair_gaps],
                               input_sha256={**bound, str(review_path):prior['sha256'],
                                             pair_binding['path']:pair_binding['sha256']})
                review_path = output/'INHERITED_SCENE_PAIR_COUNTEREXAMPLE.json'
                dump(review_path, initial)
        inherited_calls=initial['model_calls']
        dump(output/'INHERITED_SCENE_REVIEW.json',dict(source=str(review_path),sha256=digest(review_path),original_model_calls=inherited_calls,new_model_calls=0,reason='Read-only bound scene evidence, not a new model review'))
    elif (cfg and prior_review_output is None and not (output/'scene_review/session').exists()
          and not (output/'geometry_audit').exists()
          and (construction := dispatch_missing_members(plan, output, handoff)) is not None):
        initial,review_path=construction
    else:
        options=review_cfg if isinstance(review_cfg,dict) else {}
        initial_calls=allocation['initial_review'] if allocation else options.get('max_rounds',4)
        record=json.loads(handoff.read_text());numeric=None
        if plan.get('reconstruction_audit_required'):
            if not cfg or not record.get('bundle'):raise ToolFeedbackError('Acceptance needs a bound source adapter and numerical geometry tools')
            numeric=output/'geometry_audit/GEOMETRY_AUDIT.json'
            if prior_review_output is None and not (exact_review and (output/'scene_review').exists()):
                numeric=geometry_audit(record['bundle'],cfg,output/'prepared',numeric.parent,
                    {str(plan_path):digest(plan_path),str(handoff):digest(handoff)},plan=plan)
            else:
                from .scene_review_checkpoint import Pending
                failure = Pending if exact_review else ToolFeedbackError
                try:
                    saved_model = json.loads(numeric.read_bytes())['model_sha256']
                    current_model = digest(output/'prepared/model.mjb')
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise failure(f'Cannot restore the original geometry audit {numeric}: {exc}') from exc
                if saved_model != current_model:
                    raise failure(f'The original geometry audit {numeric} belongs to another compiled model')
        review_output=output/'scene_review'
        if prior_review_output is not None:
            previous=json.loads((Path(prior_review_output)/'session/SESSION.json').read_text())
            initial_calls-=previous['model_calls']
            if initial_calls<1:raise ToolFeedbackError('Original initial-review actual request allocation exhausted')
            review_output=output/'scene_review_representation_continuation'
        admission = output/'prepared/INPUT_ADMISSION.json'
        supplied_functions=plan.get('scene_functional_verifiers', {}).get(digest(output/'prepared/model.mjb'), ())
        if (admission.is_file() and json.loads(admission.read_bytes()).get('scene_model_scope')=='objects_only'
                and prior_review_output is None and not (review_output/'session').exists()):
            from .scene_owner_acceptance import accept
            initial=accept(record,numeric,review_output,functional_verifiers=supplied_functions,
                           check_source_interfaces=bool(plan.get('scene_completion',{}).get('prelude_mainline_v1')))
        else:
            initial=review(plan['manifest'],output/'prepared',review_output,source_task_card=plan.get('source_task_card'),max_rounds=initial_calls,quality_order=plan.get('source_scene_quality'),evidence_packet=options.get('evidence_packet'),prior_findings_path=options.get('prior_findings'),source_bundle=record.get('bundle'),
                geometry_audit_path=numeric,require_numeric_geometry=bool(plan.get('reconstruction_audit_required')),
                prior_review_output=prior_review_output,continuation_evidence=review_continuation_evidence or options.get('continuation_evidence'),preload_overview=bool(options.get('evidence_packet') or plan.get('reconstruction_audit_required')) or prior_review_output is not None,
                functional_pair_order=(cfg or {}).get('functional_pair_order'),
                checkpoint_review=exact_review,resume_checkpoint=exact_review and review_output.exists(),
                construction_first=bool(cfg and plan.get('prelude_raw_origin')),
                functional_verifiers=plan.get('scene_functional_verifiers', {}).get(digest(output/'prepared/model.mjb'), ()))
        review_path=review_output/'SCENE_REVIEW.json'
        new_calls=initial.get('continuation_model_calls',initial['model_calls']);inherited_calls=initial.get('prior_model_calls',0)
    record=json.loads(handoff.read_text());record.update(scene_review=str(review_path),scene_coverage_passed=initial['passed']);record['input_sha256'][str(review_path)]=digest(review_path);dump(handoff,record)
    report=dict(handoff=str(handoff),scene_review=str(review_path),scene_coverage_passed=initial['passed'],model_calls=new_calls,inherited_review_model_calls=inherited_calls,new_environment_identity=False,reconstruction_requests=initial['reconstruction_requests'])
    if initial['passed'] or not cfg:return report
    from agent_retarget.retarget.stage_source import load
    builder=complete(plan_path,load(output/'source'),initial,output/'scene_completion',experience=experience,development=development,prior_model_calls=new_calls+inherited_calls,initial_review_source=review_path,**(builder_continuation or {}));report['scene_completion']=str(output/'scene_completion/COMPLETION.json');report['model_calls']=(builder['workflow_model_calls_used'] if builder_continuation else report['model_calls']+builder['model_calls'])
    if builder['selected']:
        chosen=builder['selected'];report.update(handoff=chosen['handoff'],scene_review=chosen['review'],scene_coverage_passed=True,new_environment_identity=True,reference_plan=chosen['reference_plan'])
    return report
