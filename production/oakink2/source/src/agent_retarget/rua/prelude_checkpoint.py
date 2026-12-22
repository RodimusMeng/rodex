"""Source-grounded quality checks at the ordinary Prelude handoff."""
import json
import os
from pathlib import Path
import subprocess
import sys

from agent_retarget.common import dump
from .image_delivery import verify_received_images
from .observe import obj
from .prelude_delivery import bind, read, scene_scope_coverage
from .program import InfrastructureToolError, Tool, ToolFeedbackError
from .prelude_scene_scope import AUXILIARY_REFINEMENT, FIDELITY_FIELDS, scene_fidelity_requirements, validate_fidelity_findings

GROUPS = {
    'asset': 'Check full silhouette, size, visible color/material, and working geometry such as openings or movable parts.',
    'scene': 'Check complete regular support contours, levels, clearances, relevant fixtures, initial seating and display defaults.',
    'motion': 'Compare actor identity and coarse hand/object relation at meaningful source nodes. Identify jumps, wrong orientation and unsupported drift.',
    'inputs': 'Check source semantics, preparation route, exact source clock, selected mesh, scene, and hand/object input versions.',
}
KEYS=('source','metric','scene','scene_plan','source_task_card','hands','objects','observation','masks','seeds')
MOTION_FILES=('BUNDLE.json','MOTION.npz','GEOMETRY.npz','CONTEXT.json','WORLD_ALIGNMENT.json',
              'ESTIMATED_CLOCK_COMPLETION.json','HAND_TARGET_COMPLETION.json')
SCHEMA='dex-prelude-quality-checkpoint-v1'
TEXT=dict(type='string',minLength=1)


def selection(inputs, active_hands, assembly, hand_completion=None, object_completion=()):
    return dict(inputs={key:inputs[key] for key in KEYS if key in inputs},active_hands=active_hands,
                fixture_assembly=assembly,hand_completion=hand_completion,
                object_completion=list(object_completion))


def read_motion_draft(files, selected):
    required={'BUNDLE.json','MOTION.npz','GEOMETRY.npz'}
    if not required<=files.keys() or not files.keys()<=set(MOTION_FILES):
        raise ValueError('Seal the current bundle, motion and geometry together')
    for name,entry in files.items():
        if Path(entry['path']).name!=name or bind(entry['path'])!=entry:
            raise ValueError('Reviewed canonical coarse motion changed')
    bundle=read(files['BUNDLE.json'])
    inputs=selected['inputs']
    for role,field in (('source','source_manifest'),('scene','observed_scene'),('metric','metric_manifest'),
                       ('hands','hand_reference'),('objects','object_reference')):
        ref=inputs[role]
        if (Path(bundle[field]).resolve()!=Path(ref['path']).resolve()
                or bundle['input_sha256'].get(ref['path'])!=ref['sha256']):
            raise ValueError(f'Canonical coarse motion binds a different {role}')
    if bundle['active_hands']!=selected['active_hands']:
        raise ValueError('Canonical coarse motion uses different actors')
    return bundle


def fidelity_work_items(inputs):
    if inputs.get('source_task_card'):
        setup = read(inputs['source_task_card'])['card'].get('scene_setup') or {}
        if 'fidelity_requirements' in setup:
            return scene_fidelity_requirements(setup)
    return {}


def attachment_work_items(inputs):
    task = inputs.get('source_task_card')
    setup = (read(task)['card'].get('scene_setup') or {}) if task else {}
    return {row['id']:row for row in setup.get('attachment_sites',[])}


def validate_attachment_reports(requirements, reports, allowed_previews, *, require_ready):
    """A passage/assembly cannot pass by certifying just one joint."""
    rows = [read(report) for report in reports]
    verified = {row['site_id']:row for row in rows}
    if verified.keys() != requirements.keys() or len(rows) != len(verified):
        raise ValueError(f'Inspect each declared assembly connection once. Missing sites: {sorted(requirements.keys()-verified.keys())}.')
    checked = []
    blocked = []
    for row in rows:
        site = row['site_id']
        if ((row['preview']['sha256'],row['frame_index']) not in allowed_previews
                or row['site'] != requirements[site]):
            raise ValueError(f'{site}: measure the connection in the received current compiled comparison')
        expected_layers = {'visual','collision'} if requirements[site].get('collision_required') else {'visual'}
        if set(row['layers']) != expected_layers or row['layers']['visual']['status']=='requires_native_collision':
            raise ValueError(f'{site}: report each expected representation on the actual current preview')
        center = row['center_subject_m']
        pair = row['site']['subject'],row['site']['reference']
        radius = row.get('radius_m',0.)
        if any(pair == prior_pair and sum((x-y)**2 for x,y in zip(center,prior_center))
               <= max(radius,prior_radius,.0001)**2
               for prior_pair,prior_center,prior_radius in checked):
            raise ValueError(f'{site}: use separate local regions whose centers identify distinct connections')
        checked.append((pair,center,radius))
        defects = [f'{layer} {value["status"]}' for layer,value in row['layers'].items()
                   if value['status'] not in ('joined','requires_native_collision')]
        if defects:
            blocked.append(dict(site=site,defects=defects))
    if require_ready and blocked:
        raise ValueError(f'Connection checks need repair or a clearer actual surface measurement: {blocked}')
    return blocked


def verify_preview_model(preview, *, requires_measurement=False):
    model=preview['model']
    if model.get('storage') == 'render_only':
        # The exact compiler identity is inside the bound preview receipt;
        # source, frame pixels and model receipt still bind that observation.
        # Anything used by another geometry measurement must retain its MJB.
        signature=model.get('sha256','')
        if (requires_measurement or preview.get('attachment_sites') or
                set(model) != {'storage','sha256','bytes'} or
                not isinstance(signature,str) or len(signature)!=64 or
                any(c not in '0123456789abcdef' for c in signature) or
                type(model.get('bytes')) is not int or model['bytes']<=0):
            raise ValueError('Render-only model receipt cannot support the requested compiled measurement')
    elif bind(model['path']) != model:
        raise ValueError('The inspected coarse scene model changed')


def verify(binding, current, session, *, require_ready=True):
    checkpoint=read(binding)
    if (checkpoint.get('schema')!=SCHEMA or checkpoint.get('selection')!=current
            or checkpoint.get('physics_pass_claimed') is not False):
        raise ValueError('Prelude quality checkpoint is obsolete. Review the currently selected scene and estimates.')
    canonical=checkpoint.get('canonical')
    if current['inputs'].get('source_task_card'):
        if canonical is None:
            raise ValueError('Review the sealed canonical coarse arrays before handoff')
        read_motion_draft(canonical,current)
    proofs={}
    frames=set()
    allowed_previews=set()
    for item in checkpoint['comparisons']:
        preview=read(item['preview'])
        preview_selection={key:value for key,value in preview['request'].items() if key not in ('frames','canonical')}
        if (preview_selection!=current or preview['physics_steps']!=0
                or preview['request'].get('canonical')!=canonical):
            raise ValueError('Prelude scene preview has a different input selection or execution scope')
        verify_preview_model(preview,requires_measurement=bool(attachment_work_items(current['inputs'])))
        for row in item['images']:
            receipt=Path(row['receipt']['path']).resolve()
            if not receipt.is_relative_to(session) or bind(receipt)!=row['receipt']:
                raise ValueError('Receive each selected preview in this actual Prelude role')
            if receipt not in proofs:
                proofs[receipt]=verify_received_images(receipt)
            records=proofs[receipt]
            image=row['image']
            shown=next((frame for frame in preview['frames'] if frame['frame_index']==image['frame_index']),None)
            if (image not in records or not shown or shown['image']['sha256']!=image['image_sha256']
                    or bind(shown['image']['path'])!=shown['image']):
                raise ValueError('Checkpoint image differs from the actual pixels received in this role')
            frames.add(image['frame_index'])
            allowed_previews.add((item['preview']['sha256'],image['frame_index']))
    if sites := attachment_work_items(current['inputs']):
        validate_attachment_reports(sites,checkpoint.get('attachment_reports',[]),allowed_previews,
                                    require_ready=require_ready)
    if work_items := fidelity_work_items(current['inputs']):
        validate_fidelity_findings(work_items,checkpoint.get('member_checks',[]),frames,
                                   require_ready=require_ready)
    sections=checkpoint['checks']
    if len(sections)!=len(GROUPS) or {row['group'] for row in sections}!=GROUPS.keys():
        raise ValueError('Report each of the four Prelude checks once')
    for row in sections:
        if not row['finding'].strip() or not row['frames'] or not set(row['frames']) <= frames:
            raise ValueError(f'{row["group"]}: cite received current comparison frames and a specific finding')
        if require_ready and row['outcome']=='revise':
            raise ValueError(f'{row["group"]}: {row["finding"]} Next action: {row["next_action"]}')
        if row['outcome'] not in ('ready','revise','bounded_uncertainty'):
            raise ValueError('Unknown checkpoint outcome')
        if row['outcome']=='bounded_uncertainty' and not row['next_action'].strip():
            raise ValueError('A bounded uncertainty needs a concrete next observation or downstream repair')
    if current['inputs'].get('source_task_card'):
        from .prelude_semantic_handoff import SourceOperation
        from .terminal_evidence import terminal_frames
        inputs=current['inputs']
        operation=SourceOperation(inputs['source_task_card'],inputs['source']['path'])
        phases=operation.overview()['phases']
        required={0,len(operation.clock)-1}
        required.update(terminal_frames(phases,len(operation.clock)))
        if missing:=sorted(required-frames):
            raise ValueError(f'Compare the actual initialization and source ending. Missing preview frames {missing}.')
        motion=next(r for r in sections if r['group']=='motion')
        missing=[p['id'] for p in phases if not any(
            p['frame_range'][0]<=i<=p['frame_range'][1] for i in motion['frames'])]
        if missing:
            raise ValueError('Check coarse motion with a visible sample per source phase: '+', '.join(missing))
    return checkpoint


def tools(state):
    jobs=state.root/'quality_previews'

    def inputs(hand_handle, object_handle, active_hands, hand_completion, object_completion):
        metric=state.perception.metric_manifest()
        references=state.perception.resolve(hand_handle,object_handle)
        scene=state.scene_path()
        path=state.root/'SCENE_PLAN.json'
        if not path.is_file():
            raise ToolFeedbackError('Record the relevant scene members before previewing the selected assembly')
        plan=read(bind(path))
        allowed={'left','right'}
        if not active_hands or len(active_hands)!=len(set(active_hands)) or not set(active_hands)<=allowed:
            raise ToolFeedbackError('Choose only the acting hands established by the source task')
        return selection(dict(source=state.source,metric=bind(metric),scene=bind(scene),
            scene_plan=bind(state.root/f'scene_{plan["revision"]}.json'),
            source_task_card=state.task_card,observation=bind(state.perception.plan['observation']),
            **{key:bind(references[key]) for key in ('hands','objects','seeds','masks') if references.get(key)}),
            active_hands,state.scene_assembly(),hand_completion,object_completion)

    def sample_materials(samples):
        from agent_retarget.rgbd import observations
        from agent_retarget.rgbd.rgbd_contract import relative_file
        from agent_retarget.rgbd.scene_appearance import revise
        from agent_retarget.rgbd.scene_geometry import validate_scene

        if len({(row['role'], row['identity']) for row in samples}) != len(samples):
            raise ToolFeedbackError('Provide one representative finish sample for each selected identity')
        source=observations.load(state.manifest)
        asset_ids={row['object_id'] for row in observations.load(state.perception.metric_manifest())['object_assets']}
        marked=[]
        for row in samples:
            index=row['frame_index']
            if not 0<=index<len(source['frames']):
                raise ToolFeedbackError('Use an actual source frame')
            rgb=bind(relative_file(state.manifest.parent,source['frames'][index]['rgb']))
            if not any(item['frame_index']==index and item.get('rgb_sha256')==rgb['sha256']
                       for item in state.seen.values()):
                from agent_retarget.rgbd.segmentation import observed_seed_indices
                if not observed_seed_indices(state.seen.values(),{index:rgb['sha256']}):
                    raise ToolFeedbackError(f'Receive original frame F{index} before sampling its material')
            if row['role']=='tracked_object' and row['identity'] not in asset_ids:
                raise ToolFeedbackError('Choose a currently registered tracked object identity')
            marked.append(dict(row,rgb=rgb))
        parent=state.scene_path()
        key=state._record('prelude_scene_materials',dict(parent=bind(parent),samples=marked))
        folder=state.root/'support_appearance'/key
        folder.parent.mkdir(exist_ok=True)
        path=folder/'SCENE.json'
        try:
            if not path.is_file():
                revise(parent,marked,state.source,folder)
            scene=validate_scene(path)
        except ValueError as error:
            raise ToolFeedbackError(str(error)) from error
        dump(state.root/'CURRENT_SCENE.json',dict(scene=bind(path),reason='Source-observed material revision'))
        return dict(scene=bind(path),unchanged_collision_geometry=True,
            surface_colors={row['component_id']:row['appearance']['rgb']
                            for row in scene['supports'] if row.get('appearance')},
            tracked_colors={key:row['rgb'] for key,row in scene['tracked_asset_appearance'].items()})

    def inspect(hand_handle, object_handle, active_hands, frames, hand_completion=None, object_completion=()):
        from agent_retarget.rgbd.estimated_motion import convert

        selected=inputs(hand_handle,object_handle,active_hands,hand_completion,object_completion)
        clock=state.source_operation.clock
        if not frames or frames!=sorted(set(frames)) or frames[0]<0 or frames[-1]>=len(clock):
            raise ToolFeedbackError('Select unique increasing frames on the original source clock')
        try:
            coverage=scene_scope_coverage(selected['inputs'],selected['fixture_assembly'])
        except ValueError as error:
            raise ToolFeedbackError(str(error)) from error
        chosen=selected['inputs']
        draft=state.root/'coarse_drafts'/state._record('prelude_coarse_draft',selected)
        draft.parent.mkdir(exist_ok=True)
        if not (draft/'BUNDLE.json').is_file():
            if draft.exists():
                raise InfrastructureToolError('The selected coarse draft stopped before publication. Its files were retained.')
            try:
                convert(state.manifest,chosen['hands']['path'],chosen['objects']['path'],draft,
                        chosen['observation']['path'],chosen['scene']['path'],
                        seeds_path=chosen.get('seeds',{}).get('path'),masks_path=chosen.get('masks',{}).get('path'),
                        active_hands=active_hands,metric_manifest=chosen['metric']['path'],
                        diagnostic=False,hand_completion=hand_completion,object_completion=object_completion)
            except ValueError as error:
                raise ToolFeedbackError(str(error)) from error
        canonical={name:bind(draft/name) for name in MOTION_FILES if (draft/name).is_file()}
        read_motion_draft(canonical,selected)
        request=dict(selected,frames=frames,canonical=canonical)
        key=state._record('prelude_quality_preview',request)
        folder=jobs/key
        with_receipt=next((p for p in (folder/'PREVIEW.json',jobs/f'{key}.recovery/PREVIEW.json') if p.is_file()),None)
        if with_receipt is None:
            jobs.mkdir(exist_ok=True)
            private=jobs/f'{key}.request.json'
            dump(private,request)
            artifact=folder if not folder.exists() else jobs/f'{key}.recovery'
            if artifact.exists():
                raise InfrastructureToolError('The coarse scene preview did not compile. Inspect its retained worker log.')
            artifact.mkdir()
            src=Path(__file__).resolve().parents[2]
            bootstrap=('import runpy,sys;sys.path.insert(0,sys.argv.pop(1));'
                       'runpy.run_module("agent_retarget.rua.prelude_checkpoint_preview",run_name="__main__")')
            env=dict(os.environ,MUJOCO_GL='egl',PYTHONDONTWRITEBYTECODE='1')
            log=artifact/'worker.log'
            try:
                with log.open('wb') as stream:
                    subprocess.run([sys.executable,'-c',bootstrap,str(src),str(private),str(artifact)],
                                   env=env,stdout=stream,stderr=stream,check=True,timeout=180)
            except subprocess.CalledProcessError as error:
                last=log.read_text(errors='replace').splitlines()[-1:]
                raise ToolFeedbackError('Coarse scene preview could not compile. '+ ' '.join(last)) from error
            except subprocess.TimeoutExpired as error:
                raise InfrastructureToolError('Coarse scene preview timed out. The selected assets and estimates were retained.') from error
            with_receipt=artifact/'PREVIEW.json'
        preview=read(bind(with_receipt))
        evidence=[]
        for row in preview['frames']:
            image=dict(image_handle=f'prelude_quality_{key}_{row["frame_index"]}',kind='prelude_compiled_coarse_scene',
                       frame_index=row['frame_index'],source_time_s=row['source_time_s'],image_sha256=row['image']['sha256'])
            state._publish_image(row['image']['path'],image)
            evidence.append(image)
        return dict(preview=key,receipt=bind(with_receipt),images=evidence,assets=preview['assets'],
            measurements=[{k:v for k,v in row.items() if k not in ('image','attachment_state')} for row in preview['frames']],
            support_scope=coverage,compiled_supports=preview.get('compiled_support_checks',[]),
            reconstruction_work_items=fidelity_work_items(selected['inputs']),
            attachment_checks=preview['attachment_checks'],
            attachment_sites=preview.get('attachment_sites',[]),interface_geometry=preview.get('interface_geometry',{}),
            build_display=preview['build_display'],checks=GROUPS,physics_steps=0)

    def measure_interfaces(preview, frame_index, sites):
        import mujoco
        import numpy as np
        from .compiled_attachments import measure_attachment

        if len(preview)!=64 or set(preview)-set('0123456789abcdef'):
            raise ToolFeedbackError('Use an actual current coarse-scene preview handle')
        path=next((p for p in (jobs/preview/'PREVIEW.json',jobs/f'{preview}.recovery/PREVIEW.json') if p.is_file()),None)
        if path is None:
            raise ToolFeedbackError('Compile the active scene before measuring its connections')
        binding = bind(path)
        packet = read(binding)
        frame = next((row for row in packet['frames'] if row['frame_index']==frame_index),None)
        if (frame is None or 'attachment_state' not in frame
                or f'prelude_quality_{preview}_{frame_index}' not in state.receipt_proofs):
            raise ToolFeedbackError('Receive the same compiled comparison frame before measuring its connections')
        if bind(packet['model']['path']) != packet['model']:
            raise ToolFeedbackError('The inspected compiled preview model has changed')
        model=mujoco.MjModel.from_binary_path(packet['model']['path'])
        data=mujoco.MjData(model)
        for name,array in frame['attachment_state'].items():
            target = getattr(data,name)
            target[:] = np.asarray(array,dtype=float).reshape(target.shape)
        mujoco.mj_forward(model,data)
        requirements={r['id']:r for r in packet['attachment_sites']}
        groups=packet['interface_geometry']
        result=[]
        for request in sites:
            site_id=request['site_id']
            if site_id not in requirements:
                raise ToolFeedbackError('Use a connection ID from the provided work order')
            site=requirements[site_id]
            scope = [groups.get(site[key],[]) for key in ('subject','reference')]
            selected = {key:request[key] for key in ('center_world_m','radius_m','tolerance_m')}
            layers={}
            first_visual=None
            for layer in ('visual','collision'):
                if layer=='collision' and not site['collision_required']:
                    continue
                pools=[{g['name'] for g in members if (g['rgba'][3]>0 if layer=='visual' else g['collision'])}
                       for members in scope]
                if layer=='collision' and not all(pools):
                    layers[layer]=dict(status='requires_native_collision',
                        reason='This coarse preview does not compile the native collision representation for both sides.')
                    continue
                pair = request.get(layer,{})
                if any(pair.get(key) not in candidates for key,candidates in zip(
                        ('first_geometry','second_geometry'),pools,strict=True)):
                    raise ToolFeedbackError(f'{site_id}/{layer}: name the actual compiled geometry on each side. Options: {list(map(sorted,pools))}')
                try:
                    layers[layer]=measure_attachment(model,data,dict(site_id=site_id,**selected,**pair))
                except (ValueError,KeyError) as error:
                    raise ToolFeedbackError(str(error)) from error
                if layer=='visual':
                    first_visual=pair['first_geometry']
            body=int(model.geom_bodyid[model.geom(first_visual).id])
            center=(selected['center_world_m']-data.xpos[body]) @ data.xmat[body].reshape(3,3)
            row=dict(site_id=site_id,site=site,model=packet['model'],preview=binding,frame_index=frame_index,
                     center_subject_m=center.tolist(),radius_m=selected['radius_m'],layers=layers)
            key=state._record('prelude_attachment',row)
            dump(jobs/f'attachment_{key}.json',row)
            result.append(dict(handle=key,**row))
        return dict(reports=result)

    def record(hand_handle, object_handle, active_hands, previews, checks, hand_completion=None, object_completion=(),
               member_checks=(), attachment_reports=()):
        current=inputs(hand_handle,object_handle,active_hands,hand_completion,object_completion)
        comparisons=[]
        for key in previews:
            if len(key)!=64 or set(key)-set('0123456789abcdef'):
                raise ToolFeedbackError('Choose an actual coarse scene preview handle')
            path=next((p for p in (jobs/key/'PREVIEW.json',jobs/f'{key}.recovery/PREVIEW.json') if p.is_file()),None)
            if path is None:
                raise ToolFeedbackError('Compile the currently selected scene preview first')
            images=[]
            for row in read(bind(path))['frames']:
                image=dict(image_handle=f'prelude_quality_{key}_{row["frame_index"]}',
                    kind='prelude_compiled_coarse_scene',frame_index=row['frame_index'],
                    source_time_s=row['source_time_s'],image_sha256=row['image']['sha256'])
                proof=state.receipt_proofs.get(image['image_handle'])
                if proof is None:
                    raise ToolFeedbackError(f'Receive current preview frame F{row["frame_index"]} before using it')
                images.append(dict(image=image,receipt=proof))
            comparisons.append(dict(preview=bind(path),images=images))
        canonical=read(comparisons[0]['preview'])['request']['canonical']
        checkpoint=dict(schema=SCHEMA,selection=current,canonical=canonical,comparisons=comparisons,
                        checks=checks,physics_pass_claimed=False)
        if member_checks or fidelity_work_items(current['inputs']):
            checkpoint['member_checks']=list(member_checks)
        if attachment_work_items(current['inputs']):
            for handle in attachment_reports:
                if len(handle)!=64 or set(handle)-set('0123456789abcdef') or not (jobs/f'attachment_{handle}.json').is_file():
                    raise ToolFeedbackError('Use the exact attachment handles returned by the compiled measurement tool')
            checkpoint['attachment_reports']=[bind(jobs/f'attachment_{handle}.json') for handle in attachment_reports]
        key=state._record('prelude_quality_checkpoint',checkpoint)
        path=jobs/f'checkpoint_{key}.json'
        dump(path,checkpoint)
        binding=bind(path)
        try:
            verify(binding,current,state.session_root,require_ready=False)
        except ValueError as error:
            raise ToolFeedbackError(str(error)) from error
        dump(state.root/'CURRENT_QUALITY_CHECKPOINT.json',binding)
        repairs=[row for row in checks if row['outcome']=='revise']
        member_repairs=[row for row in member_checks if
                        any(key!='visible_finish' and item['status']=='revise' for key,item in row['results'].items())]
        join_repairs=validate_attachment_reports(attachment_work_items(current['inputs']),
            checkpoint.get('attachment_reports',[]),{(row['preview']['sha256'],image['image']['frame_index'])
                for row in comparisons for image in row['images']},require_ready=False)
        return dict(checkpoint=key,status='needs_revision' if repairs or member_repairs or join_repairs else 'ready',
                    checks=checks,repairs=repairs,member_repairs=member_repairs,attachment_repairs=join_repairs,
                    physical_acceptance=False)

    frame=dict(type='integer',minimum=0)
    unique=lambda items, count: dict(type='array',items=items,uniqueItems=True,minItems=1,maxItems=count)
    common=dict(hand_handle=TEXT,object_handle=TEXT,
                active_hands=unique(dict(enum=['left','right']),2))
    check=obj(dict(group=dict(enum=list(GROUPS)),outcome=dict(enum=['ready','revise','bounded_uncertainty']),
                     frames=unique(frame,24),finding=TEXT,next_action=dict(type='string')))
    criterion=obj(dict(status=dict(enum=['ready','revise','bounded_uncertainty']),
                       frames=unique(frame,12),observation=TEXT))
    member_check=obj(dict(entity_id=TEXT,frames=unique(frame,24),
        results=obj(dict.fromkeys(FIDELITY_FIELDS,criterion)),
        finding=TEXT,next_action=dict(type='string')))
    sample=obj(dict(role=dict(enum=['support','tracked_object']),identity=TEXT,frame_index=frame,
              box_xyxy=dict(type='array',minItems=4,maxItems=4,
                            items=dict(type='number',minimum=0,maximum=1)),
              finish=dict(enum=['plain','wood']),reason=TEXT))
    optional=dict(
        hand_completion=dict(anyOf=[dict(type='null'),obj(dict(interpolation=dict(enum=['linear','pchip']),
            outside_observed_span=dict(const='hold_nearest_observed'),reason=TEXT))]),
        object_completion=dict(type='array',items=obj(dict(object_id=TEXT,first_frame=frame,last_frame=frame,
            confidence=dict(const='low'),reason=TEXT,anchors=unique(frame,2),evidence_frames=unique(frame,24)))))
    def arguments(**fields):
        schema=obj(dict(common,**fields))
        schema['properties'].update(optional)
        return schema

    record_arguments=arguments(previews=unique(TEXT,8),checks=unique(check,4))
    record_arguments['properties']['member_checks']=dict(type='array',items=member_check)
    record_arguments['properties']['attachment_reports']=dict(type='array',items=TEXT,uniqueItems=True)
    xyz=dict(type='array',minItems=3,maxItems=3,items=dict(type='number'))
    pair=obj(dict(first_geometry=TEXT,second_geometry=TEXT))
    pair['properties']['side_points_world_m']=dict(type='array',items=xyz,minItems=2,maxItems=2)
    site=obj(dict(site_id=TEXT,center_world_m=xyz,radius_m=dict(type='number',exclusiveMinimum=0,maximum=.25),
                 tolerance_m=dict(type='number',exclusiveMinimum=0,maximum=.003),visual=pair))
    site['properties']['collision']=pair
    return [
        Tool('sample_prelude_materials','Use an original received RGB frame and a normalized interior crop '
             'of a known support or registered object to set a representative color. Wood supports can get '
             'simple source-colored grain. Keeps the validated shapes and placements. Check the new preview.',
             sample_materials,obj(dict(samples=unique(sample,8))),dict(type='object')),
        Tool('inspect_prelude_checkpoint','Compile the selected finite supports, registered assets and coarse poses on the normal display preset. Review actual source/preview views at the given source frames. Reports dimensions, initial placement, support gaps and the source clock. Runs no physics.',
             inspect,arguments(frames=unique(frame,12)),dict(type='object')),
        Tool('measure_prelude_attachments','Check each named join in a received current scene comparison. Use exact compiled geometry names from interface_geometry and a separate local world-space region at each join. For merged meshes select a material point on each side. Returns handles for the checkpoint.',
             measure_interfaces,obj(dict(preview=TEXT,frame_index=frame,sites=unique(site,24))),dict(type='object')),
        Tool('record_prelude_checkpoint',AUXILIARY_REFINEMENT+' Record asset, scene, coarse motion and preparation findings on the exact current source, scene and track versions. Cite received preview frames. Visible fundamental errors require revision and a recheck. Provide member_checks for itemized entities and attachment_reports for every declared local join.',
             record,record_arguments,dict(type='object')),
    ]
