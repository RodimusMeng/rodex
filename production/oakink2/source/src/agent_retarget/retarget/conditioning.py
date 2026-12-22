"""Existing object priorities and v2 robot-reference/warm-start conditioning.

Robot reference proposals are versioned separately from immutable object truth;
neither compilation nor a warm start is a physical execution certificate.
"""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class ObjectConditioning:
    priorities: dict

    @classmethod
    def from_json(cls, payload, object_ids):
        if set(payload)!={'object_priorities'}:raise ValueError('Only implemented object_priorities may be conditioned')
        values=payload['object_priorities']
        if not isinstance(values,dict) or not set(values)<=set(object_ids):raise ValueError('Unknown object identity')
        result={}
        for key,value in values.items():
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not .25<=value<=4:
                raise ValueError('Priority must be finite within [0.25, 4]')
            result[key]=float(value)
        return cls(result)


def _robot_channels(model):
    """Scalar joint actuators are the only writable kinematic channels."""
    import mujoco
    import numpy as np
    if np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT):
        raise ValueError('Robot reference conditioning requires joint actuators')
    joints=np.asarray(model.actuator_trnid[:,0],dtype=int)
    if len(set(map(int,joints)))!=len(joints) or np.any(model.jnt_type[joints] < int(mujoco.mjtJoint.mjJNT_SLIDE)):
        raise ValueError('Robot reference conditioning requires unique scalar robot joints')
    return joints,np.asarray(model.jnt_qposadr[joints],dtype=int),np.asarray(model.jnt_dofadr[joints],dtype=int)


def robot_reference_array(model, values, *, velocity=False, actuator_order=False):
    """Read a full configuration or a legacy compact robot reference in actuator order."""
    import numpy as np

    _, qpos, qvel = _robot_channels(model)
    addresses, width = (qvel, model.nv) if velocity else (qpos, model.nq)
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError('Robot reference must be a frame-by-coordinate array')
    if actuator_order and values.shape[1] == model.nu:
        return values
    if not actuator_order:
        if values.shape[1] == width:
            return values[:, addresses]
        if values.shape[1] == model.nu:
            return values
    raise ValueError('Robot reference does not match compiled coordinates or compact actuator order')


def _hand_channels_only(model, original, conditioned):
    import numpy as np
    if set(original)!=set(conditioned):raise ValueError('Conditioning changed reference fields')
    _,qadr,vadr=_robot_channels(model)
    qother=np.setdiff1d(np.arange(model.nq),qadr)
    vother=np.setdiff1d(np.arange(model.nv),vadr)
    for name in original:
        a,b=original[name],conditioned[name]
        if a.shape!=b.shape:raise ValueError('Conditioning changed reference shape')
        if name not in ('qpos','qvel') and not np.array_equal(a,b,equal_nan=a.dtype.kind in 'fc'):
            raise ValueError('Conditioning changed immutable reference field: '+name)
    if (not np.array_equal(original['qpos'][:,qother],conditioned['qpos'][:,qother])
            or not np.array_equal(original['qvel'][:,vother],conditioned['qvel'][:,vother])):
        raise ValueError('Robot conditioning changed passive object motion')
    if not np.isfinite(conditioned['qpos']).all() or not np.isfinite(conditioned['qvel']).all():
        raise ValueError('Robot conditioning produced nonfinite reference')
    return qadr,vadr


def _preserved(model, original, conditioned):
    import numpy as np
    qadr,vadr=_hand_channels_only(model, original, conditioned)
    if (not np.array_equal(original['qpos'][:2],conditioned['qpos'][:2])
            or not np.array_equal(original['qvel'][:2],conditioned['qvel'][:2])):
        raise ValueError('Robot conditioning changed initialization samples')
    return qadr,vadr


def prepare_robot_reference(parent, stages, recipe, output, bindings=None):
    """Reuse v2 grasp refinement as a separately versioned robot-only input.

    This produces an unexecuted reference/proposal, never a ControlSeed or a
    successful physical trajectory. Original passive positions AND velocities
    stay byte-for-byte unchanged; only scalar robot channels may be replaced.
    """
    from pathlib import Path
    import json
    import numpy as np
    from .grasp_reference import refine,validate_grasp_recipe
    from .execution import integration_state
    from agent_retarget.scene_init.pipeline import restore
    from agent_retarget.rgbd.visual_evidence import digest,write
    parent,output=Path(parent).resolve(),Path(output).resolve()
    validate_grasp_recipe(recipe,stages)
    source=json.loads((parent/'protocol.json').read_text())
    for filename,field in [('model.mjb','physical_model_sha256'),('INITIALIZATION.npz','initialization_sha256'),
                           ('reference.npz','reference_sha256')]:
        if digest(parent/filename)!=source[field]:raise ValueError('Prepared source changed: '+filename)
    model,data=restore(parent)
    initial=integration_state(model,data)
    with np.load(parent/'reference.npz',allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    if bindings is None:bindings=json.loads((parent/'BINDINGS.json').read_text())
    joints,qadr,vadr=_robot_channels(model)
    if recipe:
        changed,details=refine(model,raw,stages,recipe,bindings=bindings)
        # v2 differentiates the whole reference. Keep its robot derivatives,
        # while restoring source passive velocity channels and initial frames.
        passive=np.setdiff1d(np.arange(model.nv),vadr)
        changed['qvel'][:,passive]=raw['qvel'][:,passive]
        changed['qvel'][:2]=raw['qvel'][:2]
    else:
        changed={k:v.copy() for k,v in raw.items()}
        details=dict(version='dex-robot-grasp-reference-v1',actions=[],object_reference_unchanged=True,
                     initial_state_unchanged=True,maximum_flexion_bias_rad=0.,maximum_wrist_ik_residual=0.)
    _preserved(model,raw,changed)
    if not np.array_equal(initial,integration_state(model,data)):raise ValueError('Refinement changed physical initial state')
    output.mkdir(parents=True,exist_ok=False)
    reference=output/'conditioned_reference.npz'
    np.savez_compressed(reference,**changed)
    write(output/'grasp_refinement.json',details)
    write(output/'recipe.json',recipe);write(output/'stages.json',stages)
    root=Path(__file__).resolve().parent
    inputs={str(parent/n):digest(parent/n) for n in ('model.mjb','INITIALIZATION.npz','reference.npz','BINDINGS.json')}
    outputs={str(p):digest(p) for p in (reference,output/'recipe.json',output/'stages.json',output/'grasp_refinement.json')}
    primitive={str(root/n):digest(root/n) for n in ('grasp_reference.py','kinematic.py','live_grasp.py')}
    record=dict(schema='dex-v2-robot-conditioning-v1',algorithm='stock+v2_conditioning',parent=str(parent),
        reference_path=str(reference),recipe_path=str(output/'recipe.json'),stages_path=str(output/'stages.json'),
        input_sha256=inputs,output_sha256=outputs,primitive_sha256=primitive,
        robot_qpos_addresses=qadr.tolist(),robot_dof_addresses=vadr.tolist(),
        robot_reference_changed=not np.array_equal(raw['qpos'],changed['qpos']),
        live_warmstart_requested=any(a.get('track_actual_object_pose',False) for a in recipe),
        passive_reference_unchanged=True,original_clock_unchanged=True,original_initial_state_unchanged=True,
        source_objects=list(map(str,raw['object_ids'])),source_frames=len(raw['time_s']),
        upstream_executed_controls_used=False,physical_execution_verified=False,task_success=None,
        original_source_is_gt=source.get('original_source_is_gt'),conditioned_robot_reference_is_gt=False,
        source_truth_attribution='Inherited from source protocol; unknown remains unknown',
        semantics='Existing v2 grasp-reference primitive; full stock search still produces actual controls')
    path=output/'CONDITIONING.json';write(path,record)
    return path


def load_robot_reference(path, *, parent=None):
    """Verify the host-created conditioning package before numerical use."""
    from pathlib import Path
    import json
    import numpy as np
    import mujoco
    from agent_retarget.rgbd.visual_evidence import digest
    path=Path(path).resolve();record=json.loads(path.read_text())
    if record.get('schema')!='dex-v2-robot-conditioning-v1':raise ValueError('Unknown robot-conditioning receipt')
    if parent is not None and Path(record['parent']).resolve()!=Path(parent).resolve():
        raise ValueError('Robot conditioning belongs to another prepared scene')
    for group in ('input_sha256','output_sha256','primitive_sha256'):
        if any(digest(p)!=h for p,h in record[group].items()):raise ValueError('Robot conditioning inputs or primitive changed')
    prepared=Path(record['parent']);model=mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    with np.load(prepared/'reference.npz',allow_pickle=False) as z:original={k:z[k].copy() for k in z.files}
    with np.load(record['reference_path'],allow_pickle=False) as z:conditioned={k:z[k].copy() for k in z.files}
    _preserved(model,original,conditioned)
    return record


class V2LiveGrasp:
    """v2 committed-object wrist warm start; original stock sampling is intact."""
    def __init__(self, receipt, reference, bindings):
        from pathlib import Path
        import json
        self.receipt=Path(receipt).resolve();self.record=load_robot_reference(self.receipt)
        self.stages=json.loads(Path(self.record['stages_path']).read_text())
        recipe=json.loads(Path(self.record['recipe_path']).read_text())
        ids=self.record['source_objects']
        self.recipe=[dict(action,_object_index=ids.index(action['anchor_object_id']))
                     for action in recipe if action.get('track_actual_object_pose',False)]
        self.reference,self.bindings=reference,bindings

    def apply(self,model,data,seed,start,controls):
        import numpy as np
        import torch
        from .execution import integration_state
        from .live_grasp import propose
        if not self.recipe:return controls,[]
        load_robot_reference(self.receipt)
        before=integration_state(model,data)
        q=self.reference[0];objects=self.reference[5]
        now=q[start].detach().cpu().numpy()
        future=q[start+1:start+1+len(controls)].detach().cpu().numpy()
        object_poses=objects[start].detach().cpu().numpy()  # MuJoCo xyz+wxyz throughout.
        proposals,events=propose(model,data.qpos.copy(),now,future,self.stages,self.recipe,
            float(seed.source_at(data.time)),bindings=self.bindings,source_object_poses_now=object_poses)
        changed=controls.clone()
        for event in events:
            names={event['hand']+'_'+name for name in ('pos_x','pos_y','pos_z','rot_x','rot_y','rot_z')}
            indices=[i for i,j in enumerate(model.actuator_trnid[:,0]) if model.joint(int(j)).name in names]
            mix=event['warmstart_mix']
            proposed=torch.as_tensor(proposals[:,indices],device=controls.device,dtype=controls.dtype)
            changed[:,indices]=(1-mix)*controls[:,indices]+mix*proposed
        if not np.array_equal(before,integration_state(model,data)):
            raise ValueError('Live conditioning changed authoritative physical state')
        if not torch.isfinite(changed).all():raise ValueError('Nonfinite live robot warm start')
        return changed,events


def prepare_offline_grasp_draft(upstream_input, stages, recipe, output, *, program_evidence=None):
    """Replace a failed attempt's robot conditioning using the retained v2 core.

    The proposed delta is computed against the solver target that produced the
    current full failed controls, including any earlier conditioning. This is
    replacement, not repeated addition of an old reference bias. Returned
    controls are an unverified draft and still require the existing complete
    draft execution, ControlSeed admission, full solve and independent replay.
    """
    from pathlib import Path
    import json
    import mujoco
    import numpy as np
    from .upstream import load
    from .control_seed import ControlSeed
    from .control_proposal import ControlProposal
    from .draft_seed import create_draft
    from .reference import resample
    from .timing import ReferenceTiming
    from agent_retarget.rgbd.visual_evidence import digest,write
    upstream_input,output=Path(upstream_input).resolve(),Path(output).resolve()
    source,parent=load(upstream_input)
    if not isinstance(parent,ControlSeed):
        raise ValueError('Offline v2 conditioning requires the current complete executed ControlSeed')
    prepared=Path(source['prepared']).resolve()
    problem=Path(source['solver_problem']).resolve()
    metadata=problem/'PROBLEM.json';record=json.loads(metadata.read_text())
    protocol=record['protocol'];parent.require_protocol(protocol)
    objective=problem/'objective.npz';schedule=problem/record['schedule_file']
    if digest(objective)!=record['objective_sha256'] or digest(schedule)!=record['schedule_sha256']:
        raise ValueError('Current failed solver targets or schedule changed')
    if parent.model_sha256!=record['model_sha256']:
        raise ValueError('Failed control seed belongs to another solver model')
    stage_source=prepared/'stages.json'
    if stage_source.is_file() and json.loads(stage_source.read_text())!=stages:
        raise ValueError('Offline recipe stages differ from the frozen source stages')
    previous=record.get('robot_reference_conditioning')
    old_conditioning=None;old_recipe=[]
    if previous:
        old_path=Path(previous['receipt']).resolve()
        if digest(old_path)!=previous['sha256']:
            raise ValueError('Previous robot conditioning receipt changed')
        old_conditioning=load_robot_reference(old_path,parent=prepared)
        if json.loads(Path(old_conditioning['stages_path']).read_text())!=stages:
            raise ValueError('Previous robot conditioning belongs to different source interaction stages')
        old_reference=Path(old_conditioning['reference_path'])
        if digest(old_reference)!=record['reference_sha256']:
            raise ValueError('Current solver reference does not match its previous conditioning')
        old_recipe=json.loads(Path(old_conditioning['recipe_path']).read_text())
    else:
        old_reference=prepared/'reference.npz'
        if digest(old_reference)!=record['reference_sha256']:
            raise ValueError('Cannot identify the current solver robot target without conditioning evidence')
    output.mkdir(parents=True,exist_ok=False)
    conditioning=prepare_robot_reference(prepared,stages,recipe,output/'conditioning')
    new_record=load_robot_reference(conditioning,parent=prepared)
    new_reference=Path(new_record['reference_path'])
    original_proposal=ControlProposal.from_reference(prepared,old_reference,protocol)
    revised_proposal=ControlProposal.from_reference(prepared,new_reference,protocol)
    for proposal in (original_proposal,revised_proposal):
        proposal.bind(parent.model_path,parent.initial_state,parent.integration_dt_s,parent.control_hold_s)
        if not np.array_equal(proposal.source_knots[[0,-1]],parent.source_knots[[0,-1]]):
            raise ValueError('Conditioning does not cover the complete original source clock')
    model=mujoco.MjModel.from_binary_path(str(parent.model_path))
    _,qadr,_=_robot_channels(model)
    bindings=json.loads((prepared/'BINDINGS.json').read_text())
    timing=ReferenceTiming(parent.source_knots,parent.execution_knots-parent.execution_knots[0])
    with np.load(objective,allow_pickle=False) as z:
        current_targets=z['control_reference'].copy();current_clock=z['source_time_s'].copy()
    proposals=[]
    for path in (old_reference,new_reference):
        with np.load(path,allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
        q,_,clock=resample(model,raw,bindings,parent.control_hold_s,0,timing=timing)
        if (not np.array_equal(clock,current_clock) or len(q)!=len(parent.controls)+1
                or len(parent.ticks)!=len(q)-1):
            raise ValueError('Offline conditioning changed the original failed control clock')
        targets=q[:,qadr].copy()
        if not proposals and not np.array_equal(targets,current_targets[:len(clock)]):
            raise ValueError('Previous robot reference does not reproduce the failed solver target')
        limited=model.actuator_ctrllimited.astype(bool)
        targets[:,limited]=np.clip(targets[:,limited],model.actuator_ctrlrange[limited,0],model.actuator_ctrlrange[limited,1])
        proposals.append(targets)
    old_targets,new_targets=proposals
    delta=new_targets[:-1]-old_targets[:-1]
    controls=np.asarray(parent.controls,dtype=np.float64)+delta
    static_changed=not np.array_equal(controls,parent.controls)
    def active_live(actions):
        return [a for a in actions if a.get('track_actual_object_pose',False)
                and a.get('warmstart_mix',1.)>0
                and stages[int(a['stage_id'].split('_')[1])]['role_intervals_source_s'][a['hand']][0]<parent.source_knots[-1]
                and stages[int(a['stage_id'].split('_')[1])]['role_intervals_source_s'][a['hand']][1]+a['release_tail_s']>parent.source_knots[0]]
    live_actions=active_live(recipe);previous_live=active_live(old_recipe)
    live_changed=live_actions!=previous_live and bool(live_actions or previous_live)
    if not static_changed and not live_changed:
        raise ValueError('No robot initialization or effective live warm-start change was proposed')
    delta_path=output/'reference_delta.npz'
    np.savez_compressed(delta_path,source_time_s=current_clock,old_robot_reference=old_targets,
                        new_robot_reference=new_targets,control_delta=delta)
    evidence=dict(program_evidence or {})
    evidence.update({str(conditioning):digest(conditioning),str(delta_path):digest(delta_path)})
    dependencies={str(p):digest(p) for p in (upstream_input,metadata,objective,schedule,old_reference)}
    if stage_source.is_file():dependencies[str(stage_source)]=digest(stage_source)
    if previous:dependencies[str(old_path)]=digest(old_path)
    evidence.update(dependencies)
    draft=create_draft(upstream_input,controls,output/'draft',program_evidence=evidence)
    files={str(p):digest(p) for p in (conditioning,delta_path,draft,output/'draft/controls.npz')}
    receipt=output/'OFFLINE_GRASP_DRAFT.json'
    write(receipt,dict(schema='dex-v2-offline-grasp-draft-v1',upstream_input=str(upstream_input),
        current_solver_problem=str(problem),previous_conditioning=str(old_path) if previous else None,
        conditioning_path=str(conditioning),draft_path=str(draft),delta_path=str(delta_path),
        input_sha256=dependencies,output_sha256=files,program_evidence=dict(program_evidence or {}),
        algorithm='stock+offline_repair+v2_conditioning',reference_replacement_not_accumulation=True,
        controls_changed=static_changed,live_warmstart_requested=bool(live_actions),
        live_warmstart_changed=live_changed,maximum_control_delta=float(np.abs(delta).max(initial=0)),
        parent_execution_sha256=parent.execution_sha256,source_and_execution_clock_unchanged=True,
        model_and_original_initial_state_unchanged=True,passive_reference_unchanged=True,
        original_source_proposal=original_proposal.provenance(),new_source_proposal=revised_proposal.provenance(),
        physical_execution_verified=False,control_seed_ready=False,task_success=None))
    return dict(draft_path=draft,conditioning_path=conditioning,receipt_path=receipt,
                controls_changed=static_changed,live_warmstart_requested=bool(live_actions))
