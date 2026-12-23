"""Use RUA's existing source, FK and workbench tools for initial kinematics and explicit returns."""
from agent_retarget.storage_pressure import atomic_npz
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np

from agent_retarget.common import dump, verified_digest
from agent_retarget.retarget.conditioning import _preserved
from agent_retarget.retarget.stage_source import load, inspect_source_reference
from .kinematic_retarget import read_prepared, read_effective_source
from .prelude_semantic_handoff import SourceOperation
from .program import Tool, ToolFeedbackError


def binding(path):
    path=Path(path).resolve(strict=True)
    return dict(path=str(path),sha256=verified_digest(path))


def load_npz(path):
    with np.load(path,allow_pickle=False) as value:
        return dict(value)


def validate_hand_candidate(base, candidate, model):
    """Only retargeted robot channels after initialization are writable."""
    base, candidate=map(load_npz,(base,candidate))
    if base.keys()!=candidate.keys() or any(base[k].dtype!=candidate[k].dtype for k in base):
        raise ToolFeedbackError('Retain every original reference field and dtype.')
    try:
        _preserved(model,base,candidate)
    except ValueError as error:
        raise ToolFeedbackError(str(error)) from error


def _hash_files(root):
    return {n:verified_digest(root/n) for n in ('model.mjb','INITIALIZATION.npz','reference.npz','protocol.json')}


def _read_hand_reset(path, key):
    receipt=json.loads((path/'HAND_RESET.json').read_bytes())
    if receipt['candidate']!=key or receipt['files']!=_hash_files(path):
        raise ToolFeedbackError('The staged hand reset changed.')
    return receipt


def _contact_witness(model, data, robot_joints):
    import mujoco

    hand=set(map(int,model.jnt_bodyid[robot_joints]))
    for i,parent in enumerate(model.body_parentid):
        if parent in hand:
            hand.add(i)
    mujoco.mj_forward(model,data)
    contacts=[]
    for contact in data.contact:
        a,b=int(contact.geom1),int(contact.geom2)
        if (int(model.geom_bodyid[a]) in hand)==(int(model.geom_bodyid[b]) in hand):
            continue
        if contact.dist<0:
            contacts.append(dict(geom1=model.geom(a).name,geom2=model.geom(b).name,
                                 penetration_m=float(-contact.dist)))
    contacts.sort(key=lambda row:row['penetration_m'],reverse=True)
    return dict(count=len(contacts),deepest=contacts[:20])


def stage_hand_reset(model, seed, guide_parent, candidates):
    """Bind the actor's chosen guide to a new hand-only zero-step episode reset."""
    from tempfile import TemporaryDirectory

    from agent_retarget.common import copy_frozen_model_artifact
    from agent_retarget.retarget.conditioning import _robot_channels
    from agent_retarget.retarget.execution import integration_state, restore_integration_state
    from .native_initial_boundary import command_targets

    seed,guide_parent,candidates=map(Path,(seed,guide_parent,candidates))
    source=guide_parent/'reference.npz'
    from .sealed_workbench import snapshot_before_validation
    source_time=snapshot_before_validation(source)
    source_sha=verified_digest(source)
    origin_sha=verified_digest(seed/'INITIALIZATION.npz')
    rebase_key=sha256(('hand-reset-v1 '+origin_sha+' '+source_sha).encode()).hexdigest()
    target=candidates/rebase_key
    if target.is_dir():
        return _read_hand_reset(target,rebase_key)
    raw=load_npz(seed/'INITIALIZATION.npz')
    guide=load_npz(source)
    robot,qa,va=_robot_channels(model)
    original=raw['episode_initial_state']
    initial=restore_integration_state(model,original)
    data=restore_integration_state(model,original)
    guide_start=guide['qpos'][0,qa]
    guide_velocity=guide['qvel'][0,va]
    if not (np.isfinite(guide_start).all() and np.isfinite(guide_velocity).all()):
        raise ToolFeedbackError('Choose a finite first hand sample.')
    ctrl=guide_start.copy()
    limited=model.actuator_ctrllimited.astype(bool)
    ctrl[limited]=np.clip(ctrl[limited],model.actuator_ctrlrange[limited,0],model.actuator_ctrlrange[limited,1])
    # Some older guides have a command stream and some only have hand poses.
    command_targets(model,guide['qpos'][:1],ctrl)
    data.qpos[qa]=guide_start
    data.qvel[va]=guide_velocity
    data.qacc_warmstart[va]=0.0
    data.ctrl[:]=ctrl
    raw['episode_initial_state']=integration_state(model,data)
    nonhand_q=np.setdiff1d(np.arange(model.nq),qa)
    nonhand_v=np.setdiff1d(np.arange(model.nv),va)
    if (not np.array_equal(initial.qpos[nonhand_q],data.qpos[nonhand_q])
            or not np.array_equal(initial.qvel[nonhand_v],data.qvel[nonhand_v])
            or not np.array_equal(initial.eq_active,data.eq_active)):
        raise ValueError('Hand reset changed a passive object or mechanism state.')
    if 'position_command_targets' in guide and not np.array_equal(guide['position_command_targets'][0],ctrl):
        # The first actuation should start from the staged hand state. Keep all
        # commands after row zero, including the overlap with the old approach.
        guide['position_command_targets'][0]=ctrl
    candidates.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=candidates,prefix='.hand_reset_') as temporary:
        out=Path(temporary)/'prepared'
        shutil.copytree(guide_parent,out,copy_function=copy_frozen_model_artifact)
        atomic_npz(np.savez_compressed, out/'INITIALIZATION.npz',**raw)
        if 'position_command_targets' in guide:
            atomic_npz(np.savez_compressed, out/'reference.npz',**guide)
        staged_time=snapshot_before_validation(out/'reference.npz')
        values={'initialization_sha256':verified_digest(out/'INITIALIZATION.npz'),
                'reference_sha256':verified_digest(out/'reference.npz')}
        if values['reference_sha256']==source_sha:
            from .sealed_workbench import share_reset_reference
            share_reset_reference(candidates,source,out/'reference.npz',source_sha,
                                  values['reference_sha256'],(source_time,staged_time))
        for name in ('protocol.json','INITIALIZATION.json'):
            old=json.loads((out/name).read_bytes())
            old['initialization_sha256']=values['initialization_sha256']
            if name=='protocol.json':
                old['reference_sha256']=values['reference_sha256']
            else:
                old.update(hand_reset_candidate=True,passive_initial_state_unchanged=True,
                           geometry_settling_not_reexecuted=True,simulation_steps=0)
            dump(out/name,old)
        before=_contact_witness(model,restore_integration_state(model,original),robot)
        after=_contact_witness(model,restore_integration_state(model,raw['episode_initial_state']),robot)
        report=dict(candidate=rebase_key,schema='dex-kinematic-hand-reset-v1',files=_hash_files(out),
            parent_initialization_sha256=origin_sha,selected_guide_sha256=source_sha,
            guide_start_time_s=float(guide['time_s'][0]),prior_penetrations=before,reset_penetrations=after,
            passive_object_state_unchanged=True,source_and_settled_states_unchanged=True,physics_steps=0)
        dump(out/'HAND_RESET.json',report)
        out.rename(target)
    return _read_hand_reset(target,rebase_key)


def run(reference, seed_receipt, output, *, case_return=None, before_model_call=None):
    from agent_retarget.rgbd.observation_tools import ObservationTools
    from .case_workbench import CaseWorkbench, relative_path
    from .kinematic_contact_evidence import clearance, inspect
    from .observe import obj
    from .operation_camera_panels import render
    from .session import run as run_session
    import mujoco

    seed=read_prepared(seed_receipt,reference)
    source=read_effective_source(json.loads(Path(seed_receipt['path']).read_bytes()),reference)
    adapter=load(source['bundle'])
    operation=SourceOperation(source['source_task_card'],source['manifest'])
    output=Path(output)
    owner=output/'session'
    finished=output/'OWNER_KINEMATIC_DELIVERY.json'
    if finished.is_file():
        result=binding(finished)
        read_prepared(result,reference)
        return result
    output.mkdir(parents=True,exist_ok=True)
    provider=ObservationTools(source['manifest'],output/'original_images',
        max_queries=16,max_frames=96,resume=(output/'original_images/CONTEXT.json').is_file(),
        extend_for_new_queries=True)
    motion=adapter.sample()
    panels={}
    def load_panels(cache):
        public=[]
        for frame,item in json.loads(cache.read_bytes()).items():
            path=Path(item['path'])
            if verified_digest(path)!=item['image_sha256']:
                raise ValueError('Retained paired view changed')
            handle=f'kinematic_pair_{cache.parent.name}_{frame}'
            evidence=dict(image_handle=handle,image_sha256=item['image_sha256'],
                          kind='source_camera_kinematic_pair',source_frame=int(frame),
                          state_basis='prepared_reference_FK')
            panels[handle]=(evidence,path)
            public.append(evidence)
        return public
    for cache in (output/'pairs').glob('*/PANELS.json'):
        load_panels(cache)
    model=mujoco.MjModel.from_binary_path(str(seed/'model.mjb'))
    bench=CaseWorkbench(owner,lambda:{},lambda:{},lambda:{})
    paths={'compiled_model.mjb':seed/'model.mjb','compiled_INITIALIZATION.npz':seed/'INITIALIZATION.npz',
           'compiled_reference.npz':seed/'reference.npz','compiled_BINDINGS.json':seed/'BINDINGS.json',
           'task_card.json':Path(source['source_task_card']['path']),'source_motion.npz':adapter.motion_path}
    if case_return is not None:
        paths['kinematic_return.json']=Path(case_return)

    def candidate(name='parent'):
        if name=='parent':
            return seed
        if len(name)!=64 or any(c not in '0123456789abcdef' for c in name):
            raise ToolFeedbackError('Use a staged workbench candidate ID.')
        target=output/'candidates'/name
        if (target/'HAND_RESET.json').is_file():
            _read_hand_reset(target,name)
        elif not (target/'reference.npz').is_file() or verified_digest(target/'reference.npz')!=name:
            raise ToolFeedbackError('The staged candidate is absent or changed.')
        return target

    def stage(job, artifact):
        folder=bench.job(job)
        info=bench.mount_artifact(job,artifact)
        item=relative_path(folder/'artifacts',artifact)
        validate_hand_candidate(seed/'reference.npz',item,model)
        key=verified_digest(item)
        from .sealed_workbench import stage_reference
        from agent_retarget.common import copy_frozen_model_artifact
        target=output/'candidates'/key
        target.mkdir(parents=True,exist_ok=True)
        for f in seed.iterdir():
            if f.name!='reference.npz' and f.is_file() and not (target/f.name).is_file():
                copy_frozen_model_artifact(f,target/f.name)
        if not (target/'reference.npz').is_file():
            stage_reference(bench,item,target/'reference.npz',key)
        if not verified_digest(target/'reference.npz')==key:
            raise ValueError('Staged trajectory changed while copying')
        return dict(candidate=key,artifact=info,physics_steps=0)

    def source_gt(phase_id, frames):
        phase=operation.phases[phase_id]
        if any(not phase['start']<=f<=phase['end'] for f in frames):
            raise ToolFeedbackError('Choose original frame IDs within the named node.')
        times=np.asarray(motion['source_time_s'])
        indices=[int(np.argmin(abs(times-operation.clock[f]))) for f in frames]
        return inspect_source_reference(adapter,indices)

    def observe(candidate_id, frames):
        directory=candidate(candidate_id)
        trajectory=load_npz(directory/'reference.npz')
        key=sha256(json.dumps([candidate_id,frames]).encode()).hexdigest()[:24]
        cache=output/'pairs'/key/'PANELS.json'
        if not cache.is_file():
            rows=render(adapter,directory/'model.mjb',trajectory['time_s'],trajectory['qpos'],
                        cache.parent,frames,fk=True)
            dump(cache,{frame:dict(row,image_sha256=verified_digest(row['path'])) for frame,row in rows.items()})
        return dict(candidate=candidate_id,images=load_panels(cache),physics_steps=0)


    def image_records():
        return provider.image_records()+[value for value,_ in panels.values()]

    def image_paths(handles):
        return [panels[h][1] if h in panels else provider.broker_images([h])[0] for h in handles]

    def accept(value, received):
        if value['state']=='return_to_prelude':
            return True,dict(status='owner_prepares_upstream_return')
        if value['state']!='ready':
            return False,dict(status=value['state'])
        directory=candidate(value['candidate'])
        return True,dict(reference_sha256=verified_digest(directory/'reference.npz'),observed_images=received)

    def publish(result):
        value=result['value']
        if value['state']=='return_to_prelude':
            dump(output/'OWNER_UPSTREAM_REQUEST.json',dict(decision=value,session=binding(owner/'SESSION.json')))
            return None
        directory=candidate(value['candidate'])
        report=json.loads(Path(seed_receipt['path']).read_bytes())
        report.update(prepared=str(directory),prepared_sha256={
            name:verified_digest(directory/name) for name in report['prepared_sha256']},
            kinematic_owner_decision=value,owner_session=binding(owner/'SESSION.json'),
            parent_kinematic_delivery=seed_receipt)
        if (directory/'HAND_RESET.json').is_file():
            report['kinematic_hand_reset']=binding(directory/'HAND_RESET.json')
        pending=finished.with_suffix('.pending')
        dump(pending,report)
        read_prepared(binding(pending),reference)
        pending.replace(finished)
        return binding(finished)


    string=dict(type='string',minLength=1)
    frames=dict(type='array',items=dict(type='integer',minimum=0),minItems=1,maxItems=5,uniqueItems=True)
    hands=dict(type='array',items=dict(enum=['right','left']),minItems=1,maxItems=2,uniqueItems=True)
    objects=dict(type='array',items=string,minItems=1,uniqueItems=True)
    stage_tools=operation.tools(('kinematics',),inspect=provider.inspect_frames)
    stage_tools.extend([
        Tool('read_binding_source_gt','Read immutable same-clock original hand GT and all tracked object poses at the selected node frames.',
             source_gt,obj(dict(phase_id=string,frames=frames)),dict(type='object')),
        Tool('inspect_kinematic_candidate','Produce paired original RGB and staged FK through the actual source camera.',
             observe,obj(dict(candidate_id=string,frames=frames)),dict(type='object')),
        Tool('inspect_kinematic_hand_object','Read the historical named finger, palm and material-surface geometry witness on any candidate.',
             lambda candidate_id,phase_id,object_ids,source_frames,hand_sides:
                 inspect(candidate(candidate_id),operation,phase_id,object_ids,source_frames,hand_sides),
             obj(dict(candidate_id=string,phase_id=string,object_ids=objects,source_frames=frames,hand_sides=hands)),dict(type='object')),
        Tool('sweep_kinematic_clearance','Read the historical dense hand-object clearance summary for the phase.',
             lambda candidate_id,phase_id,hand_sides:clearance(candidate(candidate_id),operation,phase_id,hand_sides),
             obj(dict(candidate_id=string,phase_id=string,hand_sides=hands)),dict(type='object')),
        Tool('stage_kinematic_candidate','Stage a complete reference.npz workbench artifact whose output changes only robot channels.',
             stage,obj(dict(job=string,artifact=string)),dict(type='object')),
        Tool('stage_kinematic_hand_reset','Stage the selected candidate with its first wrist and finger samples as the actual episode hand reset. Returns before/after zero-step named contacts.',
             lambda candidate_id:stage_hand_reset(model,seed,candidate(candidate_id),output/'candidates'),
             obj(dict(candidate_id=string)),dict(type='object')),
    ])
    contract=obj(dict(state=dict(enum=['working','ready','return_to_prelude']),candidate=string,reason=string))
    context=dict(source=operation.overview(),seed='parent',target_joints=[dict(name=model.joint(int(j)).name,
                     qpos=int(model.jnt_qposadr[j]),qvel=int(model.jnt_dofadr[j]))
                     for j in model.actuator_trnid[:,0]])
    if case_return is not None:
        context['return_record']=json.loads(Path(case_return).read_bytes())
        lead=('Own the hand-object kinematic repair on this returned source. '
              'Resolve the reason for return on the actual prepared trajectory. ')
    else:
        lead=('Own the initial hand-object kinematic handoff. Start with the prepared trajectory, '
              'checking task-defining approach, grasp, transfer and release on the source clock. '
              'Use the seed as delivered when it supports the demonstrated action. '
              'Inspect the sites, wrist, palm and individual fingers against the named object surfaces at uncertain nodes. ')
    state=run_session(stage='reference.kinematics',context=context,tools=stage_tools,output_schema=contract,
        instructions=(lead + 'Use the source semantic nodes, '
          'immutable same-clock hand/object GT, original footage, paired candidate images and named material surfaces. '
          'Treat each reliable object GT path, dwell and terminal pose as a fixed same-clock goal; account for neighboring objects that should stay. '
          'Work backward from arrival, release and unobstructed withdrawal to the approach and site-specific grasp, using same-clock hand GT. '
          'Functional completion alone does not replace the provided object path and final state. '
          'Use the case workbench to iterate hand-only wrist and finger motion, '
          'or justify a Prelude return from actual geometry. A candidate workbench NPZ retains all original fields and may only change target hand '
          'qpos and qvel after the initialization samples. Keep joint continuity, approach, hold and retreat. '
          'If archived reset contacts or a discrepancy between the mounted reset and the first guide sample explain a return, '
          'inspect the same-clock source frame and use stage_kinematic_hand_reset on your chosen guide when appropriate. '
          'It keeps the source and settled states and all passive geometry and object states. '
          'Choose the candidate yourself. This stage establishes kinematics and performs no physics steps.'),
        output=owner,accept=accept,image_records=image_records,image_paths=image_paths,
        max_rounds=10,program_wall_s=600,case_inputs=lambda:paths,
        resume=(owner/'SESSION.json').is_file(),before_model_call=before_model_call)
    return publish(state) if state['status']=='stage_complete' else None
