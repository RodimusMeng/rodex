"""Resolve the target hand against the scene published by Prelude before integration."""
from agent_retarget.case_phase_timing import timed
from pathlib import Path
import json

import numpy as np

from agent_retarget.common import dump, verified_digest
from agent_retarget.retarget.reference_execution import replay_binding_scope
from . import kinematic_mount


def _binding(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': verified_digest(path)}


def read_effective_source(result, reference):
    from agent_retarget.retarget.upstream import load
    original = json.loads(Path(reference).read_bytes())
    if not original.get('pending_kinematic_hand'):
        if result.get('grounded_reference'):
            raise ValueError('Unexpected mixed-hand replacement for an original source')
        if mount := result.get('target_hand_mount'):
            source = kinematic_mount.source_artifacts(original,Path(original['prepared']).resolve())
            if source is None:
                raise ValueError('Kinematic hand mount has no signed objects-only parent')
            prepared = Path(result['prepared']).resolve(strict=True)
            kinematic_mount.verify_prepared(kinematic_mount.read(mount,source),prepared)
            return dict(original,prepared=str(prepared),accepted_object_scene=original['prepared'],
                        kinematic_target_hand_mount=mount)
        return original
    binding = result.get('grounded_reference')
    if not binding or _binding(binding['path']) != binding:
        raise ValueError('Mixed hand needs its signed kinematic grounding before dynamics')
    resolved,_ = load(binding['path'])
    if (resolved.get('pending_kinematic_hand') or not resolved.get('reference_grounding') or
            not resolved.get('reference_acceptance') or resolved['manifest'] != original['manifest'] or
            resolved.get('source_task_card') != original.get('source_task_card') or
            resolved.get('kinematic_parent') != _binding(reference)):
        raise ValueError('Grounded hand belongs to a different source or lacks engineering acceptance')
    if mount := result.get('target_hand_mount'):
        signed = kinematic_mount.source_artifacts(original,Path(original['prepared']).resolve())
        if signed is None:
            raise ValueError('No bound object scene for the grounded hand mount')
        kinematic_mount.verify_prepared(kinematic_mount.read(mount,signed),Path(resolved['prepared']))
    return resolved


def _scene_evidence(source):
    prepared = Path(source['prepared'])
    return dict(compiled={name:_binding(prepared/name) for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json')},
                review=_binding(source['scene_review']) if source.get('scene_review') else None,
                estimate=source.get('prelude_scene_plan'))


def _check_scene(source, workspace):
    if source.get('source_kind') == 'provided_human_reference' or (source.get('scene_review') and not source.get('prelude_scene_plan')):
        from .scene_review import verify_live_provided_scene
        from .prelude_provided_scene import published_pair_findings
        verify_live_provided_scene(source)
        from .prelude_scene_owner import KIND, verify_decision
        verdict = json.loads(Path(source['scene_review']).read_bytes())
        if verdict.get('scene_acceptance_kind') == KIND:
            verify_decision(verdict, prepared=source['prepared'], manifest=source['manifest'],
                            source_card=source['source_task_card'])
            return
        findings = published_pair_findings(source, workspace)
        if findings:
            raise ValueError('Cannot bind this earlier scene evidence to the kinematic input: '+str(findings))
    elif plan := source.get('prelude_scene_plan'):
        from .prelude import read_compiled_estimate, retained_estimate_findings
        if _binding(plan['path']) != plan or source['input_sha256'].get(plan['path']) != plan['sha256']:
            raise ValueError('The signed weak-input scene plan changed')
        config = json.loads(Path(plan['path']).read_bytes())
        accepted = read_compiled_estimate(config)
        if (accepted['manifest'] != _binding(source['manifest']) or
                any(verified_digest(Path(accepted['prepared'])/name) != verified_digest(Path(source['prepared'])/name)
                    for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json'))):
            raise ValueError('The published kinematic model differs from the accepted Prelude model')
        findings = retained_estimate_findings(config,accepted,workspace)
        if findings:
            raise ValueError('Cannot bind this earlier scene evidence to the kinematic input: '+str(findings))
    elif source.get('source_kind') == 'estimated_reference':
        raise ValueError('The archived estimate has no bound decision for this compiled scene.')


def read_prepared(receipt, reference, *, scene_workspace=None, return_source=False):
    path = Path(receipt['path']).resolve(strict=True)
    if verified_digest(path) != receipt['sha256']:
        raise ValueError('Kinematic delivery changed after publication')
    result = json.loads(path.read_bytes())
    if result['schema'] != 'dex-kinematic-retarget-v1' or result['prelude_input'] != _binding(reference):
        raise ValueError('Kinematic delivery belongs to a different Prelude scene or trajectory')
    source = json.loads(Path(reference).read_bytes())
    if admission := result.get('scene_evidence'):
        if admission != _scene_evidence(source):
            raise ValueError('The scene inputs differ from the checks already bound by kinematics.')
    else:
        _check_scene(source, scene_workspace or path.parent)
    effective = read_effective_source(result, reference)
    prepared = Path(result['prepared']).resolve(strict=True)
    if result.get('grounded_reference') and prepared != Path(effective['prepared']).resolve():
        raise ValueError('Kinematic target differs from its independently grounded hand')
    required = {'model.mjb','INITIALIZATION.npz','BINDINGS.json','reference.npz','protocol.json'}
    if set(result['prepared_sha256']) != required:
        raise ValueError('Incomplete kinematic artifact identity')
    for name, sha in result['prepared_sha256'].items():
        if verified_digest(prepared/name) != sha:
            raise ValueError(f'Kinematic delivery has changed {name}')
    original = Path(source['prepared']).resolve()
    artifacts = kinematic_mount.source_artifacts(source,original)
    if not result.get('target_hand_mount') and (
            artifacts is not None or verified_digest(original/'model.mjb') != result['prepared_sha256']['model.mjb']):
        raise ValueError('Kinematic and Prelude compiled model differ without a verified hand mount')
    return (prepared, effective) if return_source else prepared


@timed("kinematics")
def prepare(reference, output, *, target_hand_template=None):
    reference, output = Path(reference).resolve(strict=True), Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (output/'.kinematic.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _prepare(reference,output,target_hand_template)


def _prepare(reference,output,target_hand_template):
    from agent_retarget.retarget.upstream import load
    from agent_retarget.retarget.stage_source import load as load_source
    from agent_retarget.retarget.hand_model import verify_object_contact_paths
    from .prelude_semantic_handoff import SourceOperation
    import mujoco
    receipt = output/'KINEMATIC_DELIVERY.json'
    if receipt.is_file():
        binding = _binding(receipt)
        read_prepared(binding, reference)
        return binding
    source, proposal = load(reference)
    original = Path(source['prepared']).resolve()
    _check_scene(source, output)
    output.mkdir(parents=True, exist_ok=True)
    mount = None
    hands = json.loads(Path(source['source_receipt']).read_bytes())['active_hands']
    if artifacts := kinematic_mount.source_artifacts(source,original):
        configured = target_hand_template or source.get('kinematic_target_hand_template')
        original, mount = kinematic_mount.attach(original,artifacts,configured,hands,output/'target_hand_mount')
    prepared = original
    grounded = None
    if pending := source.get('pending_kinematic_hand'):
        from .hand_refinement import refine
        from agent_retarget.retarget.upstream import publish_reference
        handle = Path(pending['plan'])
        if verified_digest(handle) != pending['sha256']:
            raise ValueError('Mixed source plan changed before hand grounding')
        folder = output/'grounded_hand'
        folder.mkdir(exist_ok=True)
        plan = dict(json.loads(handle.read_bytes()),reference_event_grounding=True,observation=source['observation'])
        plan['reference_grounding_artifact'] = str(folder/'hand_refinement/REFERENCE_GROUNDING.json')
        plan_path = folder/'PLAN.json'
        artifact = folder/'INPUT.json'
        parent = load_source(source['bundle'])
        if artifact.is_file():
            restored,_ = load(artifact)
            if restored.get('kinematic_parent') != _binding(reference):
                raise ValueError('Mixed-hand checkpoint belongs to another source')
            prepared = Path(restored['prepared'])
        else:
            dump(plan_path,plan)
            corrected,prepared = refine(plan,parent,original,folder/'hand_refinement',
                experience=plan.get('experience'),development=plan.get('development',False),
                mounted_target=original if mount else None)
            a,b = parent.sample(),corrected.sample()
            from .reference_estimate import mutable_estimates
            visual = (mount and source.get('source_kind') == 'estimated_reference' and
                      mutable_estimates(parent.record) and mutable_estimates(corrected.record))
            if not np.array_equal(a['object_transforms'],b['object_transforms']):
                if not visual or not np.array_equal(a['object_transforms'][0],b['object_transforms'][0]):
                    raise ValueError('Changed a reliable object track or a signed initial pose')
                # Each change came from an image-backed revision of this owner.
                verify_visual_history(parent, corrected, folder/'hand_refinement')
            for field in ('source_time_s','object_ids'):
                if not np.array_equal(a[field],b[field]):
                    raise ValueError('Grounding the hand changed the accepted source object track')
            artifact = publish_reference(plan_path,corrected,prepared,source['observation'],folder,
                                         source_task_card=source['source_task_card'],kinematic_parent=reference)
        grounded = _binding(artifact)
    elif proposal is None:
        from agent_retarget.rgbd.estimated_sim_source import prepare_robot_proposal,retained_robot_proposal

        target = output/'target_hand'
        checkpoint = target/'TARGET_HAND_PREPARATION.json'
        if checkpoint.is_file():
            done = json.loads(checkpoint.read_bytes())
            if (Path(done['prepared']).resolve() != (target/'prepared').resolve()
                    or done['geometry_model_sha256'] != verified_digest(original/'model.mjb')
                    or done['target_hand_initialization_sha256'] != verified_digest(target/'prepared/INITIALIZATION.npz')
                    or ('original_geometry_initialization_sha256' in done and
                        done['original_geometry_initialization_sha256'] != verified_digest(original/'INITIALIZATION.npz'))
                    or done['source_motion_sha256'] != source['reference_artifact']['source_motion_sha256']
                    or done['source_geometry_sha256'] != source['reference_artifact']['source_geometry_sha256']):
                raise ValueError('Target-hand checkpoint belongs to different source trajectories')
            prepared = target/'prepared'
        else:
            retained = None
            if target.exists():
                marker=target/'RETAINED_ROBOT_PROPOSAL.json'
                if not marker.is_file():
                    raise ValueError('Target-hand preparation interrupted before publication. Recover its original checkpoint.')
                retained=_binding(marker)
                scope=json.loads(marker.read_bytes())
                if (scope.get('reference')!=_binding(reference) or scope.get('source_card')!=source['source_task_card']
                        or scope.get('mount')!=mount):
                    raise ValueError('Retained robot proposal is not the current signed handoff and hand mount')
            adapter = load_source(source['bundle'])
            # Geometry and reset come from the accepted publication. Source
            # bundles can still point to a pre-revision assembly.
            adapter.scene = original
            if mount:
                adapter.admission = dict(adapter.admission,scene_model_scope='objects_and_mounted_target_hand',
                                         target_hand_proposal_owner='kinematics')
            prepared = (retained_robot_proposal(adapter,target,retained) if retained
                        else prepare_robot_proposal(adapter,target))
    if verified_digest(prepared/'model.mjb') != verified_digest(original/'model.mjb'):
        raise ValueError('Target-hand IK changed the accepted compiled model')
    source_operation = SourceOperation(source['source_task_card'], source['manifest'])
    with np.load(prepared/'reference.npz', allow_pickle=False) as archive:
        clock = archive['time_s']
        if (clock.ndim != 1 or len(clock) < 2 or not np.isfinite(clock).all() or (np.diff(clock) <= 0).any()
                or clock[0] > source_operation.clock[0] + 1e-7 or clock[-1] < source_operation.clock[-1] - 1e-7):
            raise ValueError('Target-hand proposal does not cover the reviewed source operation clock')
        interval = [float(clock[0]), float(clock[-1])]
    tracked, _ = replay_binding_scope(prepared)
    model = mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    if verified_digest(prepared/'INITIALIZATION.npz') != verified_digest(original/'INITIALIZATION.npz'):
        from agent_retarget.retarget.conditioning import _robot_channels
        from agent_retarget.retarget.execution import restore_integration_state
        _,robot_q,robot_v = _robot_channels(model)
        passive_q = np.setdiff1d(np.arange(model.nq),robot_q)
        passive_v = np.setdiff1d(np.arange(model.nv),robot_v)
        with np.load(prepared/'INITIALIZATION.npz',allow_pickle=False) as current, np.load(original/'INITIALIZATION.npz',allow_pickle=False) as previous:
            for name in ('source_initial_state','settled_state','episode_initial_state'):
                old = restore_integration_state(model,previous[name])
                new = restore_integration_state(model,current[name])
                if not (np.array_equal(old.qpos[passive_q],new.qpos[passive_q]) and
                        np.array_equal(old.qvel[passive_v],new.qvel[passive_v]) and
                        np.array_equal(old.eq_active,new.eq_active)):
                    raise ValueError('Target-hand preparation changed passive object or mechanism initialization')
    verify_object_contact_paths(model, tracked, hands)
    if mount:
        kinematic_mount.verify_prepared(kinematic_mount.read(mount,artifacts),prepared)
    names = ('model.mjb', 'INITIALIZATION.npz', 'BINDINGS.json', 'reference.npz', 'protocol.json')
    dump(receipt, dict(schema='dex-kinematic-retarget-v1', prelude_input=_binding(reference),
                       source_task_card=source['source_task_card'], source_clock_s=interval,
                       scene_evidence=_scene_evidence(source),
                       **({'grounded_reference':grounded} if grounded else {}),
                       **({'target_hand_mount':mount} if mount else {}),
                       prepared=str(prepared), target_hand_proposal=('grounded' if grounded else 'retained' if proposal is not None else 'prepared'),
                       prepared_sha256={name:verified_digest(prepared/name) for name in names},
                       physics_steps=0))
    return _binding(receipt)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--target-hand-template', type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.reference,args.output,target_hand_template=args.target_hand_template)))


def verify_visual_history(parent, corrected, work):
    """Reproduce edited rows from immutable inputs before accepting a changed visual estimate."""
    from .reference_estimate import corrected_poses
    from agent_retarget.rua.prelude_delivery import read
    frozen = corrected.record['input_sha256']
    path = Path(corrected.manifest).resolve()
    start = Path(parent.manifest).resolve()
    rows, seen = [], set()
    while path != start:
        if path in seen or not path.is_relative_to(work.resolve()):
            raise ValueError('The corrected visual reference has an unrelated parent')
        seen.add(path)
        change = path.parent/'CORRECTION.json'
        record = read(dict(path=str(change),sha256=frozen[str(change)]))
        path = Path(record['actual_parent_bundle']).resolve()
        if frozen.get(str(path)) != record['actual_parent_bundle_sha256'] or verified_digest(path)!=frozen[str(path)]:
            raise ValueError('The source estimate changed after the hand revision')
        if proof := record.get('visual_correction'):
            evidence = read(dict(path=proof['receipt'],sha256=proof['sha256']))
            if (not evidence.get('evidence_packet') or evidence['motion_sha256']!=record['actual_parent_motion_sha256']
                    or evidence['geometry_sha256']!=record['actual_parent_geometry_sha256']):
                raise ValueError('Visual correction has no received images for its parent')
            rows.append(proof['residuals'])
    motion = dict(parent.motion)
    for edits in reversed(rows):
        motion['object_transforms']=corrected_poses(motion,parent.record,edits)
    if not rows or not np.array_equal(motion['object_transforms'],corrected.motion['object_transforms']):
        raise ValueError('The corrected pose does not follow the observed estimate revisions')
