"""Version-bound target-hand proposals; never replace human motion with IK."""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json,shutil
import numpy as np
from agent_retarget.common import dump,digest, copy_frozen_model_artifact


def retain_superseded(record,motion,geometry):
    """Keep the old target receipt as history when its authoring arrays change."""
    binding=record.get('native_target_proposal')
    if binding is None:
        return None
    path=Path(binding['path'])
    if digest(path)!=binding['sha256']:
        raise ValueError('Native target proposal receipt changed')
    previous=json.loads(path.read_text())
    current_motion,current_geometry=digest(motion),digest(geometry)
    if (previous['human_motion_sha256'],previous['human_geometry_sha256'])==(current_motion,current_geometry):
        return None
    superseded=dict(binding=binding,motion_sha256=previous['human_motion_sha256'],
        geometry_sha256=previous['human_geometry_sha256'],
        current_motion_sha256=current_motion,current_geometry_sha256=current_geometry)
    record.setdefault('retained_native_target_proposals',[]).append(superseded)
    del record['native_target_proposal']
    return superseded


def verify(source):
    binding=source.record['native_target_proposal'];path=Path(binding['path'])
    if digest(path)!=binding['sha256']:raise ValueError('Native target proposal receipt changed')
    value=json.loads(path.read_text())
    for p,h in value['input_sha256'].items():
        if digest(p)!=h:raise ValueError('Native target proposal dependency changed')
    if (value['human_motion_sha256']!=digest(source.motion_path)
            or value['human_geometry_sha256']!=digest(source.geometry_path)
            or value['model_sha256']!=digest(source.scene/'model.mjb')
            or value['initialization_sha256']!=digest(source.scene/'INITIALIZATION.npz')):
        raise ValueError('Native target proposal belongs to another source or physical scene')
    return value


def bind_object_repair_hand_parent(bundle, parent, preview):
    """Bind the immediately preceding, inspected hand solution to an object-only repair."""
    from agent_retarget.rua.reference_preview import read_prepared

    bundle, preview = Path(bundle), Path(preview)
    read_prepared(parent, preview)
    with np.load(bundle/'MOTION.npz', allow_pickle=False) as z:
        fields = set(z.files) - {'object_transforms'}
        if fields != set(parent.motion) - {'object_transforms'}:
            raise ValueError('Object repair changed the source motion fields')
        if any(not np.array_equal(z[k], parent.motion[k], equal_nan=z[k].dtype.kind in 'fc')
               for k in fields):
            raise ValueError('Object repair changed the source hands, coordinates or clock')
        if not np.array_equal(z['object_transforms'][0], parent.motion['object_transforms'][0]):
            raise ValueError('A different object initialization requires a new hand fit')
    with np.load(bundle/'GEOMETRY.npz', allow_pickle=False) as z:
        if set(z.files) != set(parent.geometry) or any(
                not np.array_equal(z[k], parent.geometry[k], equal_nan=True) for k in z.files):
            raise ValueError('The source landmarks changed during the object-only repair')
    carry = bundle/'OBJECT_REPAIR_HAND_PARENT.json'
    dump(carry, dict(object_only=True, actual_parent_bundle=str(parent.manifest),
        actual_parent_bundle_sha256=digest(parent.manifest), actual_parent_motion_sha256=digest(parent.motion_path),
        actual_parent_geometry_sha256=digest(parent.geometry_path), motion_sha256=digest(bundle/'MOTION.npz'),
        geometry_sha256=digest(bundle/'GEOMETRY.npz'), parent_native_preview=dict(path=str(preview), sha256=digest(preview))))
    record = json.loads((bundle/'BUNDLE.json').read_text())
    record['input_sha256'][str(carry)] = digest(carry)
    dump(bundle/'BUNDLE.json', record)


def preserve_native_windows(source, prepared):
    """Carry forward bound target-hand samples outside actual local source edits."""
    import mujoco
    from agent_retarget.retarget.execution import restore_integration_state
    from agent_retarget.retarget.robot_binding import hands
    from agent_retarget.retarget.stage_source import load
    from agent_retarget.rua.native_initial_boundary import command_targets
    from agent_retarget.rua.reference_hand_edits import committed_hand_changes
    from agent_retarget.scene_init.source import source_times

    correction = source.bundle/'OBJECT_REPAIR_HAND_PARENT.json'
    object_only = correction.is_file()
    if not object_only:
        correction = source.bundle/'CORRECTION.json'
    if not correction.is_file() or source.record['input_sha256'].get(str(correction)) != digest(correction):
        if object_only:
            raise ValueError('The object-only source repair has a stale native hand receipt')
        return None
    edit = json.loads(correction.read_text())
    if object_only:
        if (edit.get('object_only') is not True or edit['motion_sha256'] != digest(source.motion_path)
                or edit['geometry_sha256'] != digest(source.geometry_path)):
            raise ValueError('Object-only hand carry belongs to a different source correction')
    elif not edit.get('objects_and_clock_unchanged'):
        return None
    parent_manifest = Path(edit['actual_parent_bundle'])
    if digest(parent_manifest) != edit['actual_parent_bundle_sha256']:
        raise ValueError('The preceding source hand-edit parent changed')
    previous = load(parent_manifest)
    proposal = previous.record.get('native_target_proposal')
    preview = edit.get('parent_native_preview')
    if not (proposal or preview):
        return None
    if (previous.original_source_id != source.original_source_id
            or previous.active_hands != source.active_hands
            or digest(previous.motion_path) != edit['actual_parent_motion_sha256']
            or digest(previous.geometry_path) != edit['actual_parent_geometry_sha256']):
        raise ValueError('Prior native window retention requires the exact same source and hand parent')
    frozen = ['object_ids', 'source_time_s', 'world_from_source']
    if not object_only:
        frozen.append('object_transforms')
    if any(not np.array_equal(previous.motion[key], source.motion[key]) for key in frozen):
        return None
    prepared = Path(prepared)
    if proposal and not object_only:
        prior = Path(verify(previous)['prepared'])
    else:
        from agent_retarget.rua.reference_preview import read_prepared

        receipt = Path(preview['path'])
        if digest(receipt) != preview['sha256']:
            raise ValueError('The preceding native hand preview receipt changed')
        prior = read_prepared(previous, receipt)
    if object_only and any(digest(prior/name) != digest(prepared/name)
                           for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json')):
        raise ValueError('Object repair changed the compiled model, hand binding or native initialization')
    if digest(prior/'model.mjb') != digest(prepared/'model.mjb'):
        return None
    with np.load(prior/'reference.npz', allow_pickle=False) as z:
        old = {name: z[name].copy() for name in z.files}
    with np.load(prepared/'reference.npz', allow_pickle=False) as z:
        current = {name: z[name].copy() for name in z.files}
    if any(not np.array_equal(old[key], current[key]) for key in (('time_s','object_ids') if object_only else ('time_s','object_ids','object_poses'))):
        return None

    model = mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    with np.load(prepared/'INITIALIZATION.npz', allow_pickle=False) as z:
        initial = restore_integration_state(model, z['episode_initial_state'])
    with np.load(prior/'INITIALIZATION.npz', allow_pickle=False) as z:
        parent_initial = restore_integration_state(model, z['episode_initial_state'])
    old_commands = old.get('position_command_targets')
    if old_commands is None:
        if not object_only:
            return None
        old_commands = command_targets(model, old['qpos'], initial.ctrl)
    commands = current.get('position_command_targets')
    if commands is None:
        commands = command_targets(model, current['qpos'], initial.ctrl)
    source_clock, clock = source_times(source.motion), current['time_s']
    changed = committed_hand_changes(previous, source.motion, source.geometry)
    robot_hands = hands(model)
    side_retention = {}
    for side in source.active_hands:
        robot = robot_hands[side]
        retained_roles = {}
        for role, joint_key in (('wrist','wrist_joints'),('finger','finger_joints')):
            joints = robot[joint_key]
            qcols, vcols = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
            drives = np.flatnonzero(np.isin(model.actuator_trnid[:, 0], joints))
            windows = changed[side][role+'_frame_windows']
            # Reference velocity at the first sample may be inferred from its
            # neighbour. The sealed integration state determines episode speed.
            same_start = all(np.array_equal(now, before) for now, before in (
                (initial.qpos[qcols], parent_initial.qpos[qcols]),
                (initial.qvel[vcols], parent_initial.qvel[vcols]),
                (initial.ctrl[drives], parent_initial.ctrl[drives]),
                (old['qpos'][0,qcols], current['qpos'][0,qcols]),
                (old_commands[0,drives], commands[0,drives])))
            opening_refit = (not same_start and not object_only and not source.record.get('given_original_initialization')
                             and bool(windows) and windows[0][0] == 0)
            if not same_start and not opening_refit:
                if object_only:
                    raise ValueError(f'Object repair changes native {side} {role} at the given initial sample')
                continue
            blend = np.zeros(len(clock))
            for first, last in windows:
                left, right = max(0, first-1), min(len(source_clock)-1, last+1)
                knots = {source_clock[left]: 0., source_clock[first]: 1., source_clock[last]: 1., source_clock[right]: 0.}
                if last == right:
                    knots[source_clock[right]] = 1.
                keys = sorted(knots)
                weight = np.interp(clock, keys, [knots[key] for key in keys], left=0., right=0.)
                blend = np.maximum(blend, weight**3*(10.+weight*(-15.+6.*weight)))
            blend[0] = float(opening_refit)
            # Keep zero/one-weight samples bit-identical. Interpolation affects
            # only the transitions adjacent to the genuinely changed source span.
            preserved = blend == 0.
            transition = (blend > 0.) & (blend < 1.)
            if not preserved[1:].any():
                continue
            current['qpos'][np.ix_(preserved,qcols)] = old['qpos'][np.ix_(preserved,qcols)]
            commands[np.ix_(preserved,drives)] = old_commands[np.ix_(preserved,drives)]
            current['qvel'][np.ix_(preserved,vcols)] = old['qvel'][np.ix_(preserved,vcols)]
            for array, original, columns in ((current['qpos'], old['qpos'], qcols),
                                             (commands, old_commands, drives)):
                selection = np.ix_(transition, columns)
                array[selection] = original[selection] + blend[transition,None]*(array[selection]-original[selection])
            if windows:
                speed = np.empty(model.nv)
                for i in np.flatnonzero(~(preserved[:-1] & preserved[1:]))+1:
                    mujoco.mj_differentiatePos(model, speed, clock[i]-clock[i-1],
                                              current['qpos'][i-1], current['qpos'][i])
                    current['qvel'][i,vcols] = speed[vcols]
            retained_roles[role] = dict(source_changed_frame_windows=windows,
                native_position_and_control_samples_retained=int(preserved.sum()),
                original_episode_start_verified=same_start,source_derived_opening_refitted=opening_refit)
        if retained_roles:
            side_retention[side] = dict(source_changed_frame_windows=changed[side]['changed_frame_windows'],
                native_position_and_control_samples_retained=min(
                    row['native_position_and_control_samples_retained'] for row in retained_roles.values()),
                channels=retained_roles)
    if not side_retention:
        return None
    current['position_command_targets'] = commands
    temporary = prepared/'.reference_edited_windows.npz'
    atomic_npz(np.savez_compressed, temporary, **current)
    temporary.replace(prepared/'reference.npz')
    metadata = json.loads((prepared/'protocol.json').read_text())
    metadata['reference_sha256'] = digest(prepared/'reference.npz')
    dump(prepared/'protocol.json', metadata)
    return dict(parent_reference_sha256=digest(prior/'reference.npz'), sides=side_retention,
                edit_receipt_sha256=digest(correction), source_clock_and_passive_targets_unchanged=not object_only,
                current_object_targets_retained=True,
                actual_dynamics_verified=False)


def preserve_unchanged_hand(source, prepared, hand, reason, output):
    """Propose reuse of an unedited hand's immediately preceding native fit."""
    import mujoco
    from agent_retarget.retarget.execution import restore_integration_state
    from agent_retarget.retarget.robot_binding import hands
    from agent_retarget.retarget.stage_source import load
    from agent_retarget.rua.native_initial_boundary import command_targets

    correction = source.manifest.parent/'CORRECTION.json'
    if not correction.is_file() or source.record['input_sha256'].get(str(correction)) != digest(correction):
        raise ValueError('Use this after a sealed source hand revision with a preceding native fit')
    revision = json.loads(correction.read_text())
    previous = load(revision['actual_parent_bundle'])
    previous_inputs = ('actual_parent_bundle_sha256', 'actual_parent_motion_sha256',
                       'actual_parent_geometry_sha256')
    if any(digest(p) != revision[k] for p, k in zip(
            (previous.manifest, previous.motion_path, previous.geometry_path), previous_inputs)):
        raise ValueError('The previous source hand revision changed')
    if previous.original_source_id != source.original_source_id or hand not in source.active_hands:
        raise ValueError('Choose an active hand from the same original source')
    if any(not np.array_equal(previous.motion[k], source.motion[k]) for k in (
            hand+'_wrist_positions', hand+'_wrist_rotations', 'object_ids', 'object_transforms',
            'source_time_s', 'world_from_source')) or not np.array_equal(
                previous.geometry[hand+'_joints'], source.geometry[hand+'_joints']):
        raise ValueError('This hand or its passive context changed; use its current fit and reobserve')
    if 'native_target_proposal' not in previous.record:
        raise ValueError('No immediately preceding native fit was bound')
    earlier = Path(verify(previous)['prepared'])
    prepared, output = Path(prepared), Path(output)
    for name in ('model.mjb','BINDINGS.json'):
        if digest(earlier/name) != digest(prepared/name):
            raise ValueError('The preceding native fit belongs to a different compiled scene')
    with np.load(earlier/'reference.npz', allow_pickle=False) as data:
        prior = {k:data[k].copy() for k in data.files}
    with np.load(prepared/'reference.npz', allow_pickle=False) as data:
        current = {k:data[k].copy() for k in data.files}
    if any(not np.array_equal(prior[k],current[k]) for k in ('time_s','object_ids','object_poses')):
        raise ValueError('The preceding native fit must use the same passive motion and full clock')
    model = mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    actor = hands(model)[hand]
    joints = actor['wrist_joints'] + actor['finger_joints']
    qcols, vcols = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    controls = np.flatnonzero(np.isin(model.actuator_trnid[:,0], joints))
    if not np.array_equal(prior['qpos'][0,qcols], current['qpos'][0,qcols]):
        raise ValueError('The fitted start changed. Preserve the current native initialization.')
    with np.load(prepared/'INITIALIZATION.npz', allow_pickle=False) as data:
        initial = restore_integration_state(model,data['episode_initial_state'])
    current_commands = current.get('position_command_targets')
    if current_commands is None:
        current_commands = command_targets(model, current['qpos'], initial.ctrl)
    old_commands = prior.get('position_command_targets')
    if old_commands is None:
        old_commands = command_targets(model, prior['qpos'], initial.ctrl)
    moved = np.linalg.norm(current['qpos'][:,qcols]-prior['qpos'][:,qcols],axis=1)>1e-9
    if not moved.any():
        raise ValueError('The current native fit already has the prior hand positions')
    current['qpos'][:,qcols] = prior['qpos'][:,qcols]
    current['qvel'][1:,vcols] = prior['qvel'][1:,vcols]
    current_commands[1:,controls] = old_commands[1:,controls]
    current['position_command_targets'] = current_commands
    parent = output/'prepared'
    shutil.copytree(prepared, parent, copy_function=copy_frozen_model_artifact)
    atomic_npz(np.savez_compressed, parent/'reference.npz', **current)
    protocol = json.loads((parent/'protocol.json').read_text())
    protocol['reference_sha256'] = digest(parent/'reference.npz')
    dump(parent/'protocol.json',protocol)
    receipt = dict(source_native_prepared=str(prepared), hand=hand, reason=reason,
        previous_native_prepared=str(earlier), previous_source=str(previous.manifest),
        input_sha256={str(p):digest(p) for p in (correction, previous.manifest,
            Path(previous.record['native_target_proposal']['path']),earlier/'reference.npz',
            *[prepared/n for n in ('reference.npz','model.mjb','INITIALIZATION.npz','BINDINGS.json')])},
        changed_native_frames=int(moved.sum()), original_start_preserved=True, accepted=False)
    evidence = output/'PRESERVED_NATIVE_HAND.json'
    dump(evidence,receipt)
    return parent,evidence


def bind(source,prepared,correction_receipt,quality_path,destination):
    """Make a new immutable bundle; original arrays and initial state stay exact."""
    from agent_retarget.rua.original_initialization import copy_scene
    from .estimated_sim_source import EstimatedSimSource
    import mujoco
    root=Path(destination);prepared=Path(prepared)
    correction=json.loads(Path(correction_receipt).read_text());base=Path(correction['source_native_prepared'])
    for p,h in correction['input_sha256'].items():
        if digest(p)!=h:raise ValueError('Native pose correction parent changed')
    with np.load(base/'reference.npz',allow_pickle=False) as z:old={k:z[k].copy() for k in z.files}
    with np.load(prepared/'reference.npz',allow_pickle=False) as z:new={k:z[k].copy() for k in z.files}
    model=mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    from agent_retarget.retarget.robot_binding import hands
    robot=hands(model)
    selected=list(robot) if correction['hand']=='both' else [correction['hand']]
    active=model.jnt_qposadr[[j for side in selected for j in robot[side]['wrist_joints']+robot[side]['finger_joints']]]
    frozen=np.setdiff1d(np.arange(model.nq),active)
    if (not np.array_equal(old['time_s'],new['time_s']) or float(new['time_s'][-1])!=source.duration
            or not np.array_equal(old['qpos'][:,frozen],new['qpos'][:,frozen])
            or not np.array_equal(old['qpos'][0],new['qpos'][0])
            or not np.array_equal(old['qvel'][0],new['qvel'][0])):
        raise ValueError('Native target edit changed passive/other-hand/time-zero state or the full clock')
    for name in ('model.mjb','BINDINGS.json'):
        if digest(prepared/name)!=digest(source.scene/name):raise ValueError('Native target edit changed the original scene')
    geometry_init = digest(source.scene/'INITIALIZATION.npz')
    native_init = digest(base/'INITIALIZATION.npz')
    if digest(prepared/'INITIALIZATION.npz') != native_init:
        raise ValueError('Native target edit changed its actual episode initialization')
    initialization_proof = {}
    if native_init != geometry_init:
        if source.record.get('given_original_initialization'):
            raise ValueError('Native target edit must retain the supplied episode initialization')
        prior = source.record.get('native_target_proposal')
        if prior:
            prior_value = verify(source)
            if digest(Path(prior_value['prepared'])/'INITIALIZATION.npz') != native_init:
                raise ValueError('Native target edit does not use the bound episode initialization')
            initialization_proof[prior['path']] = prior['sha256']
        else:
            fit_path = base.parent/'TARGET_HAND_PREPARATION.json'
            fit = json.loads(fit_path.read_text())
            if (Path(fit['prepared']).resolve() != base.resolve()
                    or fit['geometry_model_sha256'] != digest(source.scene/'model.mjb')
                    or fit['source_motion_sha256'] != digest(source.motion_path)
                    or fit['source_geometry_sha256'] != digest(source.geometry_path)
                    or fit['original_geometry_initialization_sha256'] != geometry_init
                    or fit['target_hand_initialization_sha256'] != native_init
                    or fit.get('original_passive_initial_qpos_unchanged') is not True
                    or fit.get('original_passive_initial_qvel_unchanged') is not True):
                raise ValueError('Native target edit needs the verified fit for this estimated source')
            initialization_proof[str(fit_path)] = digest(fit_path)
    root.mkdir(parents=True,exist_ok=False)
    for name in ('BUNDLE.json','MOTION.npz','GEOMETRY.npz','CONTEXT.json'):shutil.copy2(source.bundle/name,root/name)
    value=dict(schema='dex-bound-native-target-hand-proposal-v1',prepared=str(prepared),
        human_motion_sha256=digest(root/'MOTION.npz'),human_geometry_sha256=digest(root/'GEOMETRY.npz'),
        model_sha256=digest(source.scene/'model.mjb'),initialization_sha256=geometry_init,
        native_episode_initialization_sha256=native_init,
        quality_path=str(quality_path),correction_receipt=str(correction_receipt),
        input_sha256={str(p):digest(p) for p in [Path(correction_receipt),Path(quality_path),base/'reference.npz',
            *[prepared/n for n in ('reference.npz','model.mjb','INITIALIZATION.npz','BINDINGS.json','protocol.json')]]}
            | initialization_proof,
        native_full_source_duration_s=source.duration,original_human_arrays_unchanged=True,
        reference_accepted=False,RUA2_executed=False,physical_model_or_object_controls_modified=False)
    receipt=root/'NATIVE_TARGET_PROPOSAL.json';dump(receipt,value)
    record=json.loads((root/'BUNDLE.json').read_text());record['native_target_proposal']=dict(path=str(receipt),sha256=digest(receipt))
    record['input_sha256'][str(receipt)]=digest(receipt);dump(root/'BUNDLE.json',record)
    if record.get('given_original_initialization'):
        copy_scene(root)
    else:
        scene = root/'scene'
        shutil.copytree(source.scene, scene, copy_function=copy_frozen_model_artifact)
        binding = scene/'OBSERVED_SCENE_BINDING.json'
        observed = json.loads(binding.read_text())
        observed['source_bundle_sha256'] = digest(root/'BUNDLE.json')
        dump(binding, observed)
    result=EstimatedSimSource(root)
    result.original_guidance_root=getattr(source,'original_guidance_root',None)
    verify(result);return result


def prepare(source,output):
    """Native target preparation consumes the bound proposal."""
    value=verify(source);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    parent=output/'prepared';shutil.copytree(value['prepared'],parent,copy_function=copy_frozen_model_artifact)
    quality=json.loads(Path(value['quality_path']).read_text());scene=output/'scene';scene.mkdir()
    dump(scene/'ROBOT_REFERENCE.json',dict(quality=quality,owner='retarget',not_human_GT=True,
        consumed_bound_native_target_proposal_sha256=source.record['native_target_proposal']['sha256']))
    record=json.loads((parent/'protocol.json').read_text())
    record.update(source_motion_sha256=digest(source.motion_path),source_geometry_sha256=digest(source.geometry_path),
        reference_sha256=digest(parent/'reference.npz'),target_hand_proposal_owner='retarget',
        bound_native_target_proposal_sha256=source.record['native_target_proposal']['sha256'])
    dump(parent/'protocol.json',record)
    if (parent/'OBSERVED_SCENE_BINDING.json').exists():
        observed=json.loads((parent/'OBSERVED_SCENE_BINDING.json').read_text());observed['source_bundle_sha256']=digest(source.manifest)
        dump(parent/'OBSERVED_SCENE_BINDING.json',observed)
    dump(output/'TARGET_HAND_PREPARATION.json',dict(stage='retarget',prepared=str(parent),
        source_motion_sha256=digest(source.motion_path),source_geometry_sha256=digest(source.geometry_path),
        geometry_model_sha256=digest(parent/'model.mjb'),target_hand_initialization_sha256=digest(parent/'INITIALIZATION.npz'),
        bound_native_target_proposal_sha256=source.record['native_target_proposal']['sha256'],
        existing_proposal_consumed=True,new_IK=False,geometry_rebuilt=False,physics_steps=0,
        human_or_object_reference_modified=False,accepted=False))
    return parent
