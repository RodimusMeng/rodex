"""Replay a sealed full execution with the current backend, without a planner.

This is migration evidence, not a new retarget attempt or a new task score.
The input stays read-only; reports belong to the caller's new output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from .execution import audit_replay, restore_integration_state


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(source: Path, output: Path) -> dict:
    import mujoco

    source, output = source.resolve(), output.resolve()
    project = Path(__file__).resolve().parents[3]
    if not output.is_relative_to(project / 'outputs'):
        raise ValueError('Replay reports must be written under this checkout/outputs')
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Output must not overlap the sealed input')
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(schema='full_execution_replay/1', source=str(source),
                  evidence_kind='backend_migration', new_scientific_attempt=False,
                  verified=False, interpreter=sys.executable,
                  versions=dict(numpy=np.__version__, mujoco=mujoco.__version__),
                  code_sha256={str(p.relative_to(project)): digest(p) for p in
                      (Path(__file__), Path(__file__).with_name('execution.py'),
                       project / 'src/agent_retarget/evaluation.py',
                       project / 'src/agent_retarget/contact_observation.py')})
    try:
        audit = json.loads((source / 'AUDIT.json').read_text())
        if audit.get('status') != 'complete':
            raise ValueError('Input is not sealed as complete')
        files = {'model.mjb': 'model_sha256', 'execution.npz': 'execution_sha256',
                 'protocol.json': 'protocol_sha256', 'metrics.json': 'metrics_sha256'}
        hashes = {name: digest(source / name) for name in files}
        if any(hashes[name] != audit[key] for name, key in files.items()):
            raise ValueError('Sealed input checksum differs')
        report['input_sha256'] = hashes
        protocol = json.loads((source / 'protocol.json').read_text())
        previous = json.loads((source / 'metrics.json').read_text())
        if previous.get('full_source_coverage') is not True:
            raise ValueError('Original execution does not cover the full source')
        scope = protocol['source_scope']
        if not scope['whole_parent'] or scope['source_reset_count'] != 0:
            raise ValueError('Partial source or source reset')
        if not scope['all_objects_preserved']:
            from .annotated_scope_projection import verify_replay_scope
            if not verify_replay_scope(scope, protocol):
                raise ValueError('Execution omits original objects without a bound physical projection')
        bindings = protocol['object_bindings']
        if not bindings or len({b['object_id'] for b in bindings}) != len(bindings):
            raise ValueError('Object identities are empty or duplicated')
        model = mujoco.MjModel.from_binary_path(str(source / 'model.mjb'))
        for b in bindings:
            if model.body(b['body_id']).name != b['body_name']:
                raise ValueError('Object binding differs from the sealed model')
        with np.load(source / 'execution.npz', allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        required = ('ctrl', 'ticks', 'qpos', 'qvel', 'time_s', 'initial_integration_state',
                    'final_integration_state', 'reference_source_time_s',
                    'source_clock_knots_s', 'execution_clock_knots_s')
        if any(not np.isfinite(arrays[key]).all() for key in required):
            raise ValueError('Nonfinite execution or clock')
        ticks = arrays['ticks']
        if not len(ticks) or not np.issubdtype(ticks.dtype, np.integer) or np.any(ticks < 1):
            raise ValueError('Invalid control hold durations')
        if arrays['ctrl'].shape != (len(ticks), model.nu):
            raise ValueError('Controls do not match the model')
        initial = restore_integration_state(model, arrays['initial_integration_state'])
        expected_time = initial.time + np.cumsum(ticks) * model.opt.timestep
        if not np.allclose(arrays['time_s'], expected_time, atol=1e-7, rtol=0):
            raise ValueError('Execution clock is not the full uninterrupted control sequence')
        sk, ek = arrays['source_clock_knots_s'], arrays['execution_clock_knots_s']
        if sk.ndim != 1 or ek.shape != sk.shape or len(sk) < 2 or np.any(np.diff(sk) <= 0) or np.any(np.diff(ek) <= 0):
            raise ValueError('Invalid source/execution clock mapping')
        if not np.allclose([sk[0], sk[-1]], [scope['start_s'], scope['end_s']], atol=1e-7, rtol=0):
            raise ValueError('Clock mapping does not cover the entire source')
        if abs(initial.time - ek[0]) > 1e-7:
            raise ValueError('Initial state does not start at the first clock knot')
        if not ek[-1] - 1e-7 <= arrays['time_s'][-1] <= ek[-1] + model.opt.timestep + 1e-7:
            raise ValueError('Execution is truncated or exceeds the terminal integration step')
        mapped = np.interp(arrays['time_s'], ek, sk)
        if not np.allclose(mapped, arrays['reference_source_time_s'], atol=1e-7, rtol=0):
            raise ValueError('Archived source time disagrees with the common clock')
        result = audit_replay(model, arrays['initial_integration_state'], arrays, bindings,
                              assemblies=protocol.get('passive_assemblies'))
        contacts = result.pop('contact_observations')
        (output / 'contact_observations.json').write_text(json.dumps(contacts, allow_nan=False))
        if any(digest(source / name) != checksum for name, checksum in hashes.items()):
            raise ValueError('Input changed while replaying')
        report.update(result, full_source_coverage=True, control_frames=len(ticks),
                      source_duration_s=float(sk[-1] - sk[0]),
                      execution_duration_s=float(arrays['time_s'][-1] - initial.time),
                      original_functional_success=previous.get('functional_success'),
                      original_metrics_recomputed=False,
                      contact_observations_sha256=digest(output / 'contact_observations.json'))
    except Exception as exc:
        report.update(verified=False, error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        report['wall_time_s'] = time.monotonic() - started
        (output / 'REPLAY.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = replay(args.source, args.output)
    print(json.dumps(report, indent=2))
    if not report['verified']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
