"""Take ownership of an already compiled scene without opening a second review role."""
import hashlib
import json
from pathlib import Path

from agent_retarget.rgbd.observation_tools import ObservationTools
from .observe import obj
from .prelude_delivery import bind, read, dump
from .prelude_scene_owner import DECISION_HELP, HANDOFF_FILES, sign, verify_decision
from .program import Tool, ToolFeedbackError


def run_owner(publication, source, output):
    import fcntl
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.scene.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        return _run_owner(publication,source,root)


def owner_ready(state):
    """An intermediate sign tool call alone cannot commit an installed scene."""
    return (state.get('stage') == 'reference.scene_completion'
            and state.get('status') == 'stage_complete'
            and (state.get('value') or {}).get('state') == 'ready')


def _run_owner(publication, source, output):
    """Use the same role, tool workspace and receipts when a compiled input resumes."""
    from .prelude_skill_library import workflow_guidance
    from .session import run
    from agent_retarget.retarget.source_observations import _camera_inputs

    prepared = Path(publication['prepared'])
    manifest = Path(publication['manifest'])
    source_card = publication.get('source_task_card')
    publication = dict(publication, source_id=source.original_source_id)
    session = Path(output)/'session'
    saved = session/'SESSION.json'
    result_path = Path(output)/'SCENE_REVIEW.json'
    def verified_review():
        receipt = bind(result_path)
        review = read(receipt)
        verify_decision(review, prepared=prepared, manifest=manifest, source_card=source_card)
        if (Path(review['owner']['path']).resolve().parents[2] != session or
                review.get('source') != source.original_source_id):
            raise ValueError('The installed scene belongs to another owner or source')
        return receipt

    def stage_delivery():
        receipt = verified_review()
        chosen = output/'PRELUDE_HANDOFF.json'
        inputs = dict(publication.get('input_sha256', {}))
        inputs[receipt['path']] = receipt['sha256']
        payload = dict(publication, scene_review=receipt['path'], input_sha256=inputs)
        if not chosen.exists():
            dump(chosen, payload)
        if read(bind(chosen)) != payload:
            raise ValueError('The owner selected a different installed candidate')
        return dict(prelude_delivery=chosen)

    def completed(state):
        from . import library_closeout
        if not owner_ready(state):
            return False
        specs = read(bind(session/'TOOLS.json'))
        obligation = next((t for t in specs if t['name']=='record_case_retrospective'), None)
        if obligation and 'confirmed_use' in obligation['arguments']['properties']:
            if not library_closeout.check(session,state['value']):
                raise ValueError('The selected scene is missing its bound owner Library receipt')
        return True

    continuing = saved.is_file()
    if continuing:
        state = read(bind(saved))
        if completed(state):
            return dict(passed=True,status='stage_complete',receipt=verified_review(),model_calls=0)
        if state['status'] not in ('infrastructure_or_transport_error','running','owner_confirmation_pending'):
            return dict(status=state['status'],passed=False,model_calls=0,session=bind(saved),
                        reason=(state.get('value') or {}).get('reason'))
    elif result_path.is_file() or (session.exists() and any(session.glob('round_*'))):
        raise ValueError('Recover the original owner session before continuing this prepared input')
    card = read(source_card) if source_card else {}
    description = card.get('card',{}).get('activity',{}).get('statement')
    prompt = description or read(bind(manifest)).get('prompt') or 'Inspect the source task and the scene assembled for it.'
    observations = Path(output)/'observations'
    reader = ObservationTools(manifest,observations,prompt=prompt,resume=(observations/'TOOL_POLICY.json').is_file(),
                              extend_for_new_queries=True)
    inputs = {name: prepared/name for name in HANDOFF_FILES}
    inputs['source_manifest.json'] = manifest
    if source_card:
        inputs['task_card.json'] = source_card['path']
    inputs.update(_camera_inputs(source))
    for key,path in (('source_motion.npz', source.motion_path),('source_geometry.npz',source.geometry_path)):
        if Path(path).is_file():
            inputs[key] = path
    inputs.update({f'source_object_{index:03d}'+Path(path).suffix:path for index,path in enumerate(source.meshes.values())})
    source_objects = list(source.meshes)
    text = dict(type='string', minLength=1)
    frame = dict(type='integer',minimum=0)
    checks = dict(type='array',items=obj(dict(job=text,artifact=text,object_id=text,
                  relation_ids=dict(type='array',items=text),source_frames=dict(type='array',items=frame))))
    checks['items']['required']=['job','artifact']
    schema = obj(dict(scene_handle=dict(enum=['installed']), reason=text))
    schema['properties']['functional_checks'] = checks

    schema['properties']['scene_ready'] = dict(type='boolean')

    def sign_current(scene_handle, reason, functional_checks=None, scene_ready=False):
        if scene_handle != 'installed':
            raise ToolFeedbackError('Select the installed scene.')
        decisions = session.glob('round_*/model/decision.json')
        request = max(decisions,key=lambda p:int(p.parents[1].name.split('_')[-1])).with_name('input.json')
        if scene_ready and result_path.exists():
            return read(verified_review())
        identity = hashlib.sha256(json.dumps([bind(request),reason,functional_checks],sort_keys=True).encode()).hexdigest()
        target = result_path if scene_ready else output/'owner_checks'/identity/'SCENE_REVIEW.json'
        return sign(publication,target,owner_request=request,reason=reason,checks=functional_checks or (),scene_ready=scene_ready)

    def accept(value,_):
        if value['state']=='ready' and result_path.is_file():
            verify_decision(read(bind(result_path)),prepared=prepared,manifest=manifest,source_card=source_card)
            return True,'Passed from the same owner and installed scene.'
        return False,'Record the affected part and evidence or sign the actual compiled candidate.'

    def model():
        import mujoco
        return mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))

    def inspect_geometry(body_name, start, count):
        compiled=model()
        body=compiled.body(body_name)
        first=int(body.geomadr[0]); total=int(body.geomnum[0])
        rows=[]
        for index in range(first+start,min(first+total,first+start+count)):
            geom=compiled.geom(index)
            rows.append(dict(name=geom.name, type=int(geom.type[0]),
                collision_type=int(geom.contype[0]), collision_affinity=int(geom.conaffinity[0]),
                position=geom.pos.tolist(), quaternion=geom.quat.tolist(), size=geom.size.tolist()))
        return dict(body=body_name,geometries=rows,count=total,next_start=min(total,start+count))

    def inspect_materials():
        from .scene_appearance import bound_visuals
        return dict(objects=bound_visuals(prepared,source.meshes))

    def inspect_initialization(settling_s):
        from .scene_review import measure_initialization_hold
        from agent_retarget.retarget.source_bundle import inspection_scene_context

        bindings,_=inspection_scene_context(prepared)
        return measure_initialization_hold(model(),prepared,bindings,settling_s,maximum=True)

    def inspect_mating():
        from .pair_mating_evidence import installed_audit
        from .prelude_semantic_handoff import SourceOperation

        op=SourceOperation(source_card,manifest) if source_card else None
        receipt,measurements=installed_audit(source,prepared,Path(output),operation=op)
        return dict(receipt=receipt,measurements=measurements)

    tools = [
        Tool('inspect_geometry','Page through actual collision and visual geoms on a named installed body.',inspect_geometry,
             obj(dict(body_name=text,start=frame,count=dict(type='integer',minimum=1,maximum=32))),dict(type='object')),
        Tool('inspect_scene_materials','Read installed visual material, UV and texture bindings.',inspect_materials,obj({}),dict(type='object')),
        Tool('inspect_scene_initialization','Measure actual object settling on the chosen scene.',inspect_initialization,
             obj(dict(settling_s=dict(type='number',exclusiveMinimum=0))),dict(type='object')),
        Tool('inspect_scene_mating','Measure available source-pair geometry on the actual scene.',inspect_mating,obj({}),dict(type='object')),
        Tool('inspect_frames','Read original RGB and available depth from the source clock.',reader.inspect_frames,
             obj(dict(indices=dict(type='array',items=frame,minItems=1,maxItems=8),reason=text)),dict(type='object')),
        Tool('review_completed_scene',DECISION_HELP,sign_current,schema,dict(type='object')),
    ]
    context=dict(source_id=source.original_source_id,task=prompt,scene_handle='installed',
                 source_objects=source_objects,
                 compiled={name:bind(prepared/name) for name in HANDOFF_FILES},
                 prelude_skill_workflow=workflow_guidance())
    if continuing:
        context=read(bind(session/'CONTEXT.json'))
    def selected(handle):
        from .scene_completion import installed_scene_inputs
        if handle != 'installed':
            raise ToolFeedbackError('Select this installed candidate.')
        return installed_scene_inputs(publication)

    result=run(scene_inputs=selected if source_card else None, stage='reference.scene_completion',context=context,tools=tools,
        output_schema=obj(dict(state=dict(enum=['ready','working','blocked']),reason=text)),
        instructions=DECISION_HELP,output=session,accept=accept,
        image_records=reader.image_records,image_paths=reader.broker_images,
        case_inputs=lambda:inputs,program_wall_s=1800,resume=continuing,
        retrospective_delivery=stage_delivery)
    if completed(read(bind(saved))):
        return dict(passed=True,status='stage_complete',receipt=verified_review(),model_calls=result['model_calls'])
    return dict(passed=False,status=result['status'],session=bind(saved),
                reason=(result.get('value') or {}).get('reason'),model_calls=result.get('model_calls',0))
