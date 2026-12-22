"""Experimental scene order drafting from source evidence while semantics is authored."""
from pathlib import Path
from time import time

from agent_retarget.rgbd.observation_tools import ObservationTools

from .observe import Tool, obj
from .prelude_delivery import bind, dump, read

ROUTES = ['reuse','fixed_support','stock_proxy','generate','reconstruct','omit','needs_evidence']
NONEMPTY = dict(type='string',minLength=1)


def normalize_orders(value, released_ids, received_frames):
    """Retain draft ideas and grant authority only to supported bindings."""
    from collections import Counter

    ids = Counter(row['existing_source_id'] for row in value['orders'])
    resolved = []
    for row in value['orders']:
        proposed = row['existing_source_id']
        exact = proposed in released_ids and ids[proposed] == 1
        witnessed = [frame for frame in row['frames'] if frame in received_frames]
        pending = [frame for frame in row['frames'] if frame not in received_frames]
        counterparts = [name for name in row['counterpart_ids'] if name in released_ids]
        unmatched = [name for name in row['counterpart_ids'] if name not in released_ids]
        resolved.append(dict(row, existing_source_id=proposed if exact else None, frames=witnessed,
            proposed_source_id=proposed, counterpart_ids=counterparts, unbound_counterparts=unmatched,
            frames_to_confirm=pending, source_visual_witness=bool(witnessed)))
    unavailable = released_ids - {row['existing_source_id'] for row in resolved}
    return dict(orders=resolved, unaddressed_released_ids=sorted(unavailable))


def retained_proposal(stage, state):
    """Return a completed draft rejected by a former host publication rule."""
    if not state or state['status'] not in ('budget_exhausted','no_actionable_progress'):
        return None
    turns = state.get('rounds',())
    if not turns:
        return None
    last = turns[-1]
    if last['accepted_by_host']:
        return None
    actual = stage/f"round_{last['round']:03d}"
    execution = last['execution']
    proposal = execution.get('value')
    if not execution.get('ok') or not isinstance(proposal,dict) or 'orders' not in proposal:
        return None
    if proposal.get('state')!='draft_ready' and not ('state' not in proposal and proposal['orders']):
        return None
    program = bind(actual/'program/RESULT.json')
    if read(program) != execution:
        raise ValueError('The saved program result differs from the role history')
    call = read(bind(actual/'model/call.json'))
    if call['status'] != 'complete':
        return None
    return proposal,program


def preview_catalogue(catalogue):
    # A saved Prelude method can be opened by its exact ID before the final
    # scene exists. Provide code for the current workbench, never a donor scene.
    from .workbench_learning import promotion_methods, read_project_skill

    def lookup(name=None, start_line=1):
        key = (name or '').removeprefix('details:')
        if key.startswith('workbench:'):
            record = promotion_methods().get(key)
            if record and record[1].get('source_job', {}).get('stage') == 'reference.scene_completion':
                row = read_project_skill(key, start_line)
                if row.get('code'):
                    row['next_tool'] = 'run_case_command'
                    row['usage'] = 'Use code_mounts.code_files and adapt the arguments to the released_ preview. Final scene inputs can differ.'
                return row
        return catalogue.function(name=name, start_line=start_line)
    return lookup


def draft(plan, raw, root, *, overview=None):
    from .object_revision import _original_motion,source_object_samples
    from .prelude_semantics import source_frames
    from .session import run

    root = Path(root)
    done = root/'DRAFT.json'
    if done.is_file():
        result = read(bind(done))
        if result['source'] != plan['oakink2_raw'] or result['manifest'] != bind(plan['manifest']):
            raise ValueError('Retained draft belongs to another source')
        return bind(done)
    stage = root/'session'
    state_file = stage/'SESSION.json'
    initial = read(bind(state_file)) if state_file.is_file() else None
    if initial:
        source_context = read(bind(stage/'CONTEXT.json'))
        source_images = read(bind(root/'observations/INPUT_BINDING.json'))
        if (source_context['source_id'] != raw['source_id']
                or source_images['manifest_sha256'] != bind(plan['manifest'])['sha256']):
            raise ValueError('The saved draft role belongs to a different source or RGB clock')
    recovered = retained_proposal(stage,initial)
    exercised = any(
        call.get('name') == 'read_scene_object_gt' and call.get('feedback',{}).get('ok')
        for turn in (initial or {}).get('rounds',()) for call in turn['execution'].get('tool_calls',())
    )
    if recovered or (initial and initial['status']=='stage_complete'):
        value = recovered[0] if recovered else initial['value']
        return publish_draft(plan, raw, stage, value, exercised, done, recovered=recovered)

    frames = source_frames(Path(plan['manifest']))
    obs = ObservationTools(plan['manifest'],root/'observations',max_frames=16,
                           resume=(root/'observations').is_dir(), extend_for_new_queries=bool(overview))
    import numpy as np

    motion=raw['motion']
    clock, gt_ids, world = _original_motion(motion,raw['input_sha256'][motion])
    rgb_clock = np.asarray([frame['time_s'] for frame in frames])
    transitions = {}
    for column,uid in enumerate(gt_ids):
        positions = world[:,column,:3,3]
        movement = np.linalg.norm(positions-positions[0],axis=1)
        active = np.flatnonzero(movement>max(.012, .12*float(np.quantile(movement, .95))))
        if len(active):
            near = [max(0,active[0]-6), max(0,active[-1]-6)]
            transitions[uid] = sorted({int(np.argmin(abs(rgb_clock-clock[i]))) for i in near})
    if not obs.image_records():
        sample = sorted({i*(len(frames)-1)//7 for i in range(8)})
        obs.inspect_frames(sample,'Whole-clip context for the initial scene work order')
        nearby=sorted({i for rows in transitions.values() for i in rows}-set(sample))[:8]
        if nearby:
            obs.inspect_frames(nearby,'GT-selected views near departure and last visible motion for provided objects')
    source_context = read(bind(raw['context']))['objects']
    from .prelude_component_library import public_components, entry_components
    asset_handles = {uid: f'asset_{index:03d}{Path(path).suffix}'
                     for index, (uid, path) in enumerate(sorted(raw['meshes'].items()))}
    context = dict(obs.context(), source_id=raw['source_id'],
        released_objects={uid:dict(name=source_context.get(uid,{}).get('description',{}).get('obj_name'),
                                   mesh_handle=asset_handles[uid],
                                   motion_witness_frames=transitions.get(uid,[])) for uid in asset_handles},
        qualified_source_components=entry_components(public_components(raw['meshes'],draft=True)),
        draft_kind='One initial scene work order proposal, while source overview and detailed nodes are authored.')
    frame = dict(type='integer',minimum=0,maximum=len(frames)-1)
    selected = dict(type='array',minItems=1,maxItems=8,uniqueItems=True,items=frame)
    ids = dict(type='array',uniqueItems=True,items=NONEMPTY)
    row = obj(dict(entity=NONEMPTY, existing_source_id=dict(type=['string','null']),route=dict(enum=ROUTES),
        counterpart_ids=ids,frames=selected, observation=NONEMPTY, required_behavior=NONEMPTY,
        author_instruction=NONEMPTY, installed_check=NONEMPTY, uncertainty=dict(type='string')))
    schema = obj(dict(state=dict(enum=['observing','draft_ready']),orders=dict(type='array',items=row)))
    gt_read = exercised

    def ground(indices,reason):
        result = source_object_samples(raw,frames,indices)
        nonlocal gt_read
        gt_read = gt_read or bool(result['samples'])
        return result

    def accept(value,seen):
        if value['state'] == 'observing':
            return False, 'Use the observed evidence to prepare your draft when ready.'
        return True, 'Draft retained. Missing or ambiguous bindings will be annotated for the owner.'
    images = obs.broker_images
    resume = initial is not None and initial['status']=='infrastructure_or_transport_error'
    if initial is not None and not resume:
        return None
    instructions = (
        'Draft the first MuJoCo scene work order from original RGB and bound assets and GT. '
        'Use search_prelude_skills and read_prelude_skill to choose a fitting method. Read relevant original '
        'GT using read_scene_object_gt and inspect missing raw frames as needed. Your independent evidence '
        'does not depend on the ongoing semantic author. Use the source IDs, target and counterpart, visible '
        'mechanism or opening, source behavior and the smallest installed test. Record hidden mechanisms as unknown. '
        'For each released object state what it contacts or rests in at start and end and which asset role to keep. '
        'Inspect any receiver or support implicated by a tracked moving tool even when it has no GT track of its own. '
        'Omit untracked bulk contents and material-effect physics. Preserve independently manipulated rigid pieces and functional container geometry. '
        'Use source-supported functional relations for reconstruction. Reuse a qualified asset, merge a '
        'coplanar pad, use a fixed support block at the observed bearing height, and omit no-effect clutter. '
        'USDCraft authors complex geometry. Preserve original registration and unrelated surfaces. '
        'Use state=observing on intermediate evidence rounds and state=draft_ready when the initial '
        'observations are ready, even when no new construction is proposed. Return orders in every program. '
        'The task card will confirm completeness. This result is a draft, never scene acceptance.')
    source_tools = [
        Tool('inspect_frames','Retrieve original RGB and calibrated evidence',obs.inspect_frames,
             obj(dict(indices=selected,reason=NONEMPTY)),dict(type='object')),
        Tool('read_scene_object_gt','Measure original object poses at RGB evidence frames',ground,
             obj(dict(indices=selected,reason=NONEMPTY)),dict(type='object')),
    ]
    from os import environ
    from agent_retarget.runtime_entry import live_mode
    from .prelude_skill_library import tools as skill_tools

    if not resume and overview:
        scan = read(overview)['value']
        context['source_overview'] = {k:v for k,v in scan.items() if k!='questions'}
        context['overview_sha256'] = overview['sha256']
        context['draft_kind'] = ('Initial scene order alongside detailed key nodes. Use the shared overview as '
            'orientation. Verify source objects against RGB and GT. Keep working assets and request only missing '
            'functional geometry. No repetition of the overview or detailed node authoring. For an available '
            'released_ preview, use its model, BINDINGS and INITIALIZATION in one program as needed. Compare '
            'raw, settled and delivered poses before judging support, then measure relevant unattended drift, '
            'clearance along source GT or force at the actual material interface. Work in parallel with key nodes. '
            'A preview measurement is a lead, not acceptance of the final scene.')
    if resume:
        archived_context = read(bind(stage/'CONTEXT.json'))
        if 'source_overview' in archived_context:
            if overview:
                scan = read(overview)['value']
                if {k:v for k,v in scan.items() if k!='questions'} != archived_context['source_overview']:
                    raise ValueError('Cannot resume an order against a changed source overview')
            for k in ('draft_kind','source_overview','overview_sha256'):
                context[k] = archived_context[k]
        for key in ('released_objects','qualified_source_components'):
            if key in archived_context:
                context[key] = archived_context[key]
            else:
                context.pop(key, None)
        had_skill_search = any(row['name']=='search_prelude_skills'
                               for row in read(bind(stage/'TOOLS.json')))
    else:
        had_skill_search = True
    if had_skill_search and not live_mode(environ):
        source_tools.extend(skill_tools(stage,raw['source_id']))
    from .prelude_parallel_scene import mount_preview

    preview = root.parent/'parallel_released_scene'
    use_preview = archived_context.get('parallel_released_scene', False) if resume else True
    if use_preview:
        context['parallel_released_scene'] = True
        instructions += (' Inspect the current workbench inputs. The released_ model, reset, binding and asset files appear '
                         'when the independent geometry lane compiles. Use them for first-order functional checks.')
    result=run(stage='reference.prelude',context=context,output=stage,instructions=instructions,
        output_schema=schema,accept=accept,image_records=obs.image_records,image_paths=images,max_rounds=4,resume=resume,
        case_inputs=lambda:{'source_clock.json':plan['manifest'],'source_motion.npz':raw['motion'],
            **{handle:raw['meshes'][uid] for uid,handle in asset_handles.items()},
            **(mount_preview(preview) if context.get('parallel_released_scene') else {})},
        tools=source_tools)
    if result['status']!='stage_complete':
        return None
    value=result['value']
    return publish_draft(plan, raw, stage, value, gt_read, done)


def publish_draft(plan, raw, stage, value, gt_read, done, *, recovered=None):
    from .image_delivery import verify_received_images

    receipts = sorted(stage.glob('round_*/model/RECEIVED_IMAGES.json'))
    witnessed = {item['frame_index'] for receipt in receipts for item in verify_received_images(receipt)
                 if 'frame_index' in item}
    dump(done,dict(source=plan['oakink2_raw'],manifest=bind(plan['manifest']),session=bind(stage/'SESSION.json'),
        value=normalize_orders(value,set(raw['meshes']),witnessed),gt_read=bool(gt_read),
        recovered_program=recovered[1] if recovered else None,published_wall_s=time()))
    return bind(done)


def sourced_assembly_orders(draft_ref, plan, source, topology):
    """Select tracked assemblies whose owner's draft already supplies observed author inputs."""
    from agent_retarget.scene_init.assets import asset_inventory

    seed = read(draft_ref)
    if seed['source'] != plan['oakink2_raw'] or seed['manifest'] != bind(plan['manifest']):
        raise ValueError('Initial assembly order does not bind this raw source and clock')
    read(seed['session'])
    if not seed['gt_read']:
        return {}
    supported = {
        row['existing_source_id']: row for row in seed['value']['orders']
        if row['route'] == 'reconstruct' and row['existing_source_id']
        and row['source_visual_witness']
    }
    result = {}
    ids = list(map(str, source.motion['object_ids']))
    for group in asset_inventory(source.context, ids, topology):
        members = set(group['parts'])
        if group['ready'] or len(members) < 2 or not members <= supported.keys():
            continue
        rows = [supported[uid] for uid in group['parts']]
        if all((members - {row['existing_source_id']}) <= set(row['counterpart_ids']) for row in rows):
            result[group['asset_id']] = rows
    return result


def reconcile(draft_ref, operation, out):
    """Compare the two streams at the existing construction handoff."""
    from .prelude_construction import owned_missing_member
    from .prelude_semantic_handoff import scene_requirements

    seed=read(draft_ref) if draft_ref else None
    entries=seed['value']['orders'] if seed else []
    by_id={row['existing_source_id']:row for row in entries
           if row['existing_source_id'] and row.get('source_visual_witness')}
    scene=scene_requirements(operation.card)
    required={row['entity']['id']:row['entity']['name'] for row in scene['members']
              if owned_missing_member(row) or set(row['entity']['roles']) & {'manipulated','tool','receiver'}}
    effect_ids={uid for row in operation.card['effects'] for uid in row['entity_ids']}
    active=[row for row in scene['relations'] if row['kind'] in ('opening','containment','attachment','clearance')
            and {row['subject'],row['reference']} & effect_ids and row['requirement']['authority']!='unknown']
    checked={uid:by_id[uid] for uid in required.keys()&by_id.keys() if by_id[uid]['route'] not in ('omit','needs_evidence')}
    unconfirmed=[row for row in active if row['subject'] not in checked or row['reference'] not in checked]
    parts = {row['id']:row for row in operation.card['parts']}
    mechanisms = [dict(effect=effect['id'], required_state=effect.get('required_state'),
        visible_outcome=effect.get('visible_outcome'), parts=[parts[k] for k in effect.get('part_ids',()) if k in parts])
        for effect in operation.card['effects']
        if any(parts.get(key,{}).get('mobility') not in (None,'fixed','unknown')
               for key in effect.get('part_ids',()))]
    result=dict(source=operation.binding,draft=draft_ref,ready_hints=checked,required_members=required,
                source_required_mechanism_checks=mechanisms,
                unbound_author_order_hints=[r for r in entries if r['existing_source_id'] is None],
                required_members_needing_reconciliation={k:v for k,v in required.items() if k not in checked},
                required_interfaces=[row['id'] for row in active], unconfirmed_interfaces=unconfirmed,
                owner_action='Check these objects and interfaces against the compiled asset before signing. An early draft never changes source intent.')
    dump(out,result)
    return bind(out)

def reconcile_installed(join, operation, prepared, out):
    """Inventory the actual assembly while retaining source-specific function checks."""
    import mujoco
    from .prelude_construction import compiled_members

    joined=read(join)
    if joined['source']!=operation.binding:
        raise ValueError('The installed inventory must use the same source card as the draft')
    prepared=Path(prepared)
    model=mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    if model.nu:
        raise ValueError('Initial scene work orders end at the robot-free scene boundary')
    members=compiled_members(operation,prepared,model)
    geometry={}
    for uid in joined['required_members']:
        geometry[uid]=[dict(body=row['body_name'],geom_ranges=row['collision_geom_id_ranges'])
                       for row in members.get(uid,())]
    missing=[uid for uid,rows in geometry.items() if not any(row['geom_ranges'] for row in rows)]
    mechanisms=[]
    for effect in joined['source_required_mechanism_checks']:
        names={row['entity_id'] for row in effect['parts']}
        joint_ids=set()
        for uid in names:
            for item in members.get(uid,()):
                body=item['body_id']
                for child in range(1,model.nbody):
                    current=child
                    while current and current!=body:
                        current=int(model.body_parentid[current])
                    if current==body:
                        joint_ids.update(range(int(model.body_jntadr[child]),
                                               int(model.body_jntadr[child]+model.body_jntnum[child])))
        axes=[model.joint(i).name for i in sorted(joint_ids) if model.jnt_type[i] in (
            mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE)]
        mechanisms.append(dict(effect=effect,installed_hinge_and_slide_axes=axes,
            observe_in_model='Verify required motion and any source-supported causal coupling. An axis alone is not a completed test.'))
    dump(out,dict(source=operation.binding, join=join, model=bind(prepared/'model.mjb'),
        initial_state=bind(prepared/'INITIALIZATION.npz'), physical_members=geometry,
        missing_working_members=missing, source_mechanisms=mechanisms,
        source_interfaces_to_verify=joined['required_interfaces']))
    return bind(out)
