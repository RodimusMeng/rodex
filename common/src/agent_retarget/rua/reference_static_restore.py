"""Finish attributed, already-written hand commits after a terminal host fault.

Never reexecutes an agent program, edits an array, steps physics, or accepts a
reference. Restored estimates still require current-version agent inspection.
"""
from pathlib import Path
import json
import shutil
import numpy as np
from agent_retarget.common import dump, digest


def same(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return np.array_equal(a, b, equal_nan=True) if a.dtype.kind in 'fc' else np.array_equal(a, b)


def validate_arrays(original, revision):
    """Only the original explicitly editable estimated-hand channels may vary."""
    allowed = {s + tail for s in original.active_hands
               for tail in ('_wrist_positions', '_wrist_rotations')}
    for filename, baseline, editable in (
        ('MOTION.npz', original.motion, allowed),
        ('GEOMETRY.npz', original.geometry, {s + '_joints' for s in original.active_hands}),
    ):
        with np.load(Path(revision) / filename, allow_pickle=False) as z:
            if set(z.files) != set(baseline):
                raise ValueError('Committed array channels changed')
            for key, old in baseline.items():
                new = z[key]
                if old.shape != new.shape or old.dtype != new.dtype:
                    raise ValueError('Committed full-clock array axes changed')
                if key not in editable and not same(old, new):
                    raise ValueError('Non-hand motion, geometry, clock or calibration changed: ' + key)


def submitted_partial(hand_stage):
    """Match every partial, in order, to its actual failed commit invocation."""
    hand_stage = Path(hand_stage)
    partials = sorted(hand_stage.glob('revision_*/CORRECTION.json'))
    calls = []
    for trace in sorted((hand_stage / 'session').glob('round_*/program/TOOL_TRACE.json')):
        for call in json.loads(trace.read_text()):
            if call['name'] == 'commit_hand_revision':
                calls.append((trace, call))
    if not partials:
        if calls:
            raise ValueError('Submitted hand commit has no recoverable array receipt')
        return None
    if len(partials) != len(calls):
        raise ValueError('Partial hand commits are ambiguous; do not select by quality')
    for correction, (trace, call) in zip(partials, calls):
        report = json.loads(correction.read_text())
        reason = call.get('kwargs', {}).get('reason')
        if reason is None and call.get('args'):
            reason = call['args'][0]
        if (call['feedback'].get('ok') is not False
                or not call['feedback'].get('error', '').startswith('KeyError:')
                or report['reason'] != reason
                or report.get('objects_and_clock_unchanged') is not True
                or report.get('original_hand_GT_loaded') is not False
                or report.get('physics_or_evaluation_changed') is not False):
            raise ValueError('Only exact terminal host-failed submitted commits can be restored')
    return partials[-1].parent, calls[-1][0], calls[-1][1]


def complete(candidate, destination):
    from agent_retarget.rgbd.estimated_sim_source import EstimatedSimSource
    from unittest.mock import patch
    import mujoco
    candidate, destination = Path(candidate), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    original = EstimatedSimSource(candidate / 'inputs')
    if not (original.scene / 'INITIALIZATION.npz').is_file():
        raise ValueError('Static scene initialization is incomplete; cannot repeat it here')
    for name in ('model.mjb', 'INITIALIZATION.npz'):
        if digest(candidate / 'prepared' / name) != digest(original.scene / name):
            raise ValueError('Previous static parent differs from its attributed source scene')
    partial = submitted_partial(candidate / 'hand_refinement')
    if partial:
        validate_arrays(original, partial[0])
    source = destination / 'current_source'
    shutil.copytree(original.bundle, source)
    descriptor = json.loads((source / 'BUNDLE.json').read_text())
    if partial:
        revision, trace, call = partial
        for name in ('MOTION.npz', 'GEOMETRY.npz', 'CORRECTION.json'):
            shutil.copy2(revision / name, source / name)
            descriptor['input_sha256'][str(revision / name)] = digest(revision / name)
            descriptor['input_sha256'][str(source / name)] = digest(source / name)
        fields = descriptor.setdefault('reference_authority', {}).setdefault('fields', {})
        fields.setdefault('human_reference', dict(origin='attributed_estimate', source_read_only=False))
        fields.setdefault('object_reference', dict(origin='attributed_estimate', source_read_only=False))
        fields['human_reference'].update(correction=str(source / 'CORRECTION.json'),
                                        correction_sha256=digest(source / 'CORRECTION.json'))
        fields['object_reference'].update(source=str(source / 'MOTION.npz'),
                                         sha256=digest(source / 'MOTION.npz'))
        dump(source / 'BUNDLE.json', descriptor)
        binding_path = source / 'scene/OBSERVED_SCENE_BINDING.json'
        binding = json.loads(binding_path.read_text())
        binding['source_bundle_sha256'] = digest(source / 'BUNDLE.json')
        dump(binding_path, binding)
    # Compatibility fits belong to an old hand revision. The new preview will
    # compute and inspect its own kinematics; physical model/state stay exact.
    for name in ('ROBOT_REFERENCE.npz', 'ROBOT_REFERENCE.json', 'INITIAL_ROBOT_FIT.json'):
        (source / 'scene' / name).unlink(missing_ok=True)
    revised = EstimatedSimSource(source)
    for name in ('model.mjb', 'INITIALIZATION.npz'):
        if digest(revised.scene / name) != digest(original.scene / name):
            raise ValueError('Original static model or state changed')
    # Missing original protocol receipts can be finished separately, using the
    # original unedited source. This leaves old candidate/session files intact.
    with patch.object(mujoco, 'mj_step', side_effect=AssertionError('No dynamics in static recovery')), \
         patch.object(mujoco, 'mj_step1', side_effect=AssertionError('No dynamics in static recovery')), \
         patch.object(mujoco, 'mj_step2', side_effect=AssertionError('No dynamics in static recovery')):
        prepared = revised.prepare_parent(destination / 'current_prepared')
        original_prepared = candidate / 'prepared'
        if not (original_prepared / 'protocol.json').is_file():
            if (original.scene / 'ROBOT_REFERENCE.npz').is_file():
                raise ValueError('Incomplete robot-fit preparation needs its own exact continuation')
            original_prepared = original.prepare_parent(destination / 'original_static_prepared')
    proof = dict(source_bundle=str(source), prepared=str(prepared),
                 original_static_prepared=str(original_prepared),
                 submitted_partial=str(partial[0]) if partial else None,
                 original_trace=str(partial[1]) if partial else None,
                 original_trace_sha256=digest(partial[1]) if partial else None,
                 original_call=partial[2] if partial else None,
                 model_calls=0, provider_inference_repeated=False, physics_steps=0,
                 original_inputs_changed=False, original_answers_redrawn=False,
                 reference_accepted=False,
                 source_input_sha256={str(p): digest(p) for p in original.bundle.rglob('*') if p.is_file()})
    dump(destination / 'RESTORED_PRIMITIVE.json', proof)
    return proof
