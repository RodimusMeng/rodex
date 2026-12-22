"""Host publication of an executed upstream solution, with immutable bindings.

The handoff contains actual controls and the prepared optimization problem.
Review findings cannot substitute for dynamics, and neither is a GT score.
"""
from pathlib import Path
import json

import numpy as np

from agent_retarget.rgbd.visual_evidence import digest, write
from .control_seed import ControlSeed


def publish(candidate, parent, bundle, scene, manifest, observation, source_review, output):
    candidate, parent, bundle, scene, manifest, observation, source_review, output = map(
        lambda p: Path(p).resolve(),
        (candidate, parent, bundle, scene, manifest, observation, source_review, output))
    from .stage_source import receipt as source_receipt, verify_scene
    source_file, receipt = source_receipt(bundle)
    provided = source_file.name == 'SOURCE.json'
    verify_scene(bundle,scene,parent)
    report = json.loads((candidate/'execution/EXECUTION.json').read_text())
    if not report['full_source_coverage'] or not report['independently_replayed'] or report.get('failure'):
        raise ValueError('An actual complete independently replayed solution is required')
    checked = json.loads(source_review.read_text())
    if checked.get('schema') != 'dex-source-execution-review-v1' or checked.get('passed') is not True:
        raise ValueError('Source/execution review has not passed')
    # A review of another candidate, source, or observation cannot authorize this one.
    required = [manifest, observation, candidate/'execution/EXECUTION.json',
                candidate/'execution/model.mjb', candidate/'execution/execution.npz',
                candidate/'execution/protocol.json']
    for path in required:
        if checked['input_sha256'].get(str(path)) != digest(path):
            raise ValueError('Review is not bound to this source and executed candidate')
    for path, signature in checked['input_sha256'].items():
        if digest(path) != signature:
            raise ValueError('Reviewed evidence changed')
    review_session = source_review.parent/'session/SESSION.json'
    if digest(review_session) != checked['session_sha256']:
        raise ValueError('Review session changed')
    session = json.loads(review_session.read_text())
    if (session.get('stage') != 'reference.source_review' or session.get('status') != 'stage_complete'
            or session.get('value') != checked['review']
            or not checked['review']['findings']
            or any(row['verdict'] != 'preserved' for row in checked['review']['findings'])):
        raise ValueError('Independent review does not establish visible source fidelity')
    from agent_retarget import decision_call
    for row in session['rounds']:
        folder = review_session.parent/f'round_{row["round"]:03d}'
        decision_call.audit_provenance(folder/'model', json.loads((folder/'model/call.json').read_text()))
        if (json.loads((folder/'model/decision.json').read_text())['program'] != row['program']
                or json.loads((folder/'program/RESULT.json').read_text()) != row['execution']):
            raise ValueError('Review history differs from the actual model/program evidence')
    if (receipt['source_manifest'] != str(manifest)
            or (not provided and (receipt['observed_scene'] != str(scene)
                or receipt['observed_scene_sha256'] != digest(scene)))):
        raise ValueError('Prepared source/scene does not match the reviewed solution')
    for path, signature in receipt['input_sha256'].items():
        if digest(path) != signature:
            raise ValueError('Prepared estimator inputs changed')
    execution = candidate/'execution'
    if digest(parent/'model.mjb') != digest(execution/'model.mjb'):
        raise ValueError('Executed and prepared models differ')
    output.mkdir(parents=True, exist_ok=False)
    witness = dict(report['replay'], full_source_coverage=True, error=None,
        control_frames=report['control_frames'],
        input_sha256={name: digest(execution/name) for name in
                      ('model.mjb', 'execution.npz', 'protocol.json')})
    write(output/'REPLAY_WITNESS.json', witness)
    seed = ControlSeed.load(execution, output/'REPLAY_WITNESS.json')
    from agent_retarget.scene_init.pipeline import restore
    from .execution import integration_state
    model, data = restore(parent)
    protocol = json.loads((execution/'protocol.json').read_text())['config']
    seed.bind(parent/'model.mjb', integration_state(model, data),
              protocol['integration_dt_s'], protocol['control_hold_s'])
    with np.load(parent/'reference.npz', allow_pickle=False) as reference:
        if not np.allclose(reference['time_s'][[0, -1]], seed.source_knots[[0, -1]], atol=1e-7, rtol=0):
            raise ValueError('Executed controls do not cover the entire prepared reference')
    files = required+[source_review, review_session, output/'REPLAY_WITNESS.json']
    from agent_retarget.rgbd.scene_geometry import check_path
    files += ([Path(p) for p in receipt['input_sha256']] if provided else [scene,check_path(scene)])
    files += [p for p in review_session.parent.rglob('*') if p.is_file()]
    files += [Path(p) for p in checked['input_sha256']]
    files += [p for p in bundle.iterdir() if p.is_file()]
    files += [parent/name for name in ('model.mjb', 'protocol.json', 'reference.npz',
        'INITIALIZATION.npz', 'INITIALIZATION.json', 'BINDINGS.json', 'scene.xml',
        'stages.json','source_scope.json')]
    solver_problem = candidate/'solver'
    if (solver_problem/'PROBLEM.json').exists():
        problem = json.loads((solver_problem/'PROBLEM.json').read_text())
        files += [solver_problem/name for name in ('PROBLEM.json','objective.npz',problem['schedule_file'])]
    else:
        solver_problem = None
    record = dict(schema='dex-executed-solution-v1', stage='reference',
        candidate=str(candidate), prepared=str(parent), bundle=str(bundle),
        source_kind='provided_human_reference' if provided else 'estimated_observation',
        source_receipt=str(source_file),
        scene=str(scene), manifest=str(manifest), observation=str(observation),
        execution=str(execution), replay_witness=str(output/'REPLAY_WITNESS.json'),
        solver_problem=str(solver_problem) if solver_problem else None,
        source_review=str(source_review), input_sha256={str(p): digest(p) for p in files},
        control_seed=seed.provenance(), full_source_coverage=True,
        physical_execution_verified=True, visible_source_fidelity_reviewed=True,
        source_fidelity_method=checked['method'], source_fidelity_limitations=checked['review']['limitations'],
        source_or_corrected_reference_is_gt=False, final_task_success=None,
        downstream_may_modify=['New control candidates and separately versioned optimization outputs'],
        downstream_may_not_modify=['Upstream artifacts', 'Scene/model', 'Protocol', 'Source observations'])
    # Manifest is last: an exception leaves an unpublished directory, not a solution.
    write(output/'SOLUTION.json', record)
    return load(output/'SOLUTION.json')


def load(path):
    path = Path(path).resolve()
    record = json.loads(path.read_text())
    if record.get('schema') != 'dex-executed-solution-v1' or record.get('stage') != 'reference':
        raise ValueError('A published reference-stage solution is required')
    for key in ('full_source_coverage', 'physical_execution_verified', 'visible_source_fidelity_reviewed'):
        if record.get(key) is not True:
            raise ValueError('Incomplete published stage evidence: '+key)
    required = [Path(record[key]) for key in ('manifest', 'observation', 'scene', 'source_review', 'replay_witness')]
    required += [Path(record['execution'])/name for name in
                 ('model.mjb', 'execution.npz', 'protocol.json', 'EXECUTION.json')]
    required += [Path(record['prepared'])/name for name in
                 ('model.mjb', 'protocol.json', 'reference.npz', 'INITIALIZATION.npz', 'BINDINGS.json')]
    from .stage_source import receipt as source_receipt, verify_scene
    source_file, source_record = source_receipt(record['bundle'])
    required += [source_file]
    if source_file.name=='SOURCE.json':
        required.remove(Path(record['scene']))
        required += [Path(p) for p in source_record['input_sha256']]
        verify_scene(record['bundle'],record['scene'],record['prepared'])
    if record.get('solver_problem'):
        problem_path = Path(record['solver_problem'])
        problem = json.loads((problem_path/'PROBLEM.json').read_text())
        required += [problem_path/name for name in ('PROBLEM.json','objective.npz',problem['schedule_file'])]
    if any(str(p) not in record['input_sha256'] for p in required):
        raise ValueError('Published handoff omits required actual artifacts')
    for source, signature in record['input_sha256'].items():
        if digest(source) != signature:
            raise ValueError('Published upstream artifact changed')
    reviewed = json.loads(Path(record['source_review']).read_text())
    if reviewed.get('passed') is not True or reviewed.get('schema') != 'dex-source-execution-review-v1':
        raise ValueError('Published source/execution review did not pass')
    seed = ControlSeed.load(record['execution'], record['replay_witness'])
    if seed.provenance() != record['control_seed']:
        raise ValueError('Published control seed differs from replayed controls')
    return record, seed
