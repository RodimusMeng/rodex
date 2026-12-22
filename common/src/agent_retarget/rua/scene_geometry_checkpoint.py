"""Single-flight, source-bound numerical scene measurements for Prelude."""
import fcntl
import hashlib
import json
from pathlib import Path

from agent_retarget.case_phase_timing import timed
from agent_retarget.common import dump, verified_digest
from agent_retarget.retarget.stage_source import receipt
from .program import ToolFeedbackError


@timed("prelude.geometry_measurement")
def measured_geometry(config, fixed, arguments, folder, run):
    folder = Path(folder).resolve()
    prepared = Path(arguments['prepared'])
    source_path, source = receipt(arguments['source_bundle'])
    for path, sig in source.get('input_sha256', {}).items():
        if verified_digest(path) != sig:
            raise ValueError('Source geometry input changed before measurement reuse')
    names = ('model.mjb', 'scene.xml', 'BINDINGS.json', 'BACKGROUND_BINDINGS.json', 'ASSETS.json',
             'ASSET_INVENTORY.json', 'COLLISION_PROVIDER.json', 'INITIALIZATION.npz', 'RECONSTRUCTED_BACKGROUND.json')
    from .session import implementation_identity
    inputs = {k: verified_digest(prepared/k) for k in names if (prepared/k).is_file()}
    key = dict(inputs=inputs, source=verified_digest(source_path), scope=arguments.get('source_task_card'),
               profile=arguments['profile'], code=implementation_identity(),
               numeric_python=verified_digest(config['numerical_python']))
    for path in (arguments.get('manifest'), (arguments.get('source_task_card') or {}).get('path')):
        if path and verified_digest(path) != fixed[path]:
            raise ValueError('Source card or calibrated scene input changed before audit')
    if arguments.get('manifest'):
        key['manifest_sha256'] = fixed[arguments['manifest']]
    identity = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    control = folder.parent/(folder.name+'_checkpoints')
    control.mkdir(exist_ok=True)
    with (control/'claim.lock').open('a') as claim:
        fcntl.flock(claim, fcntl.LOCK_EX)
        journal = control/identity
        journal.mkdir(exist_ok=True)
        target = folder/'GEOMETRY_AUDIT.json'
        complete = journal/'COMPLETE.json'
        if complete.is_file():
            saved = json.loads(complete.read_bytes())
            selected = Path(saved['report'])
            if saved['key'] != key or verified_digest(selected) != saved['sha256']:
                raise ValueError('Stored geometry audit differs from its completed measurement')
            return selected
        attempt = 0
        while (journal/f'provider_{attempt:03d}').exists():
            attempt += 1
        # A new measurement writes into its own work area. Existing evidence and
        # terminal subprocess records survive a stopped provider or an old release.
        artifacts = journal/'measurements'
        args = dict(arguments, output=str(artifacts), checkpoint_key=identity)
        def measured_members():
            return {path.relative_to(artifacts) for path in artifacts.glob('*/MEMBER.json')}

        prior = measured_members()
        first = journal/f'provider_{attempt:03d}'
        try:
            run(config, fixed, 'audit_source_geometry', args, first)
        except ToolFeedbackError as error:
            failed = first/'EXECUTION.json'
            finished = measured_members() - prior
            if (not config.get('functional_prelude_driver_v2') or not failed.is_file()
                    or json.loads(failed.read_bytes()).get('timed_out') is not True or not finished):
                raise
            resumed = journal/f'provider_{attempt+1:03d}'
            dump(journal/f'RESUME_{attempt+1:03d}.json',dict(
                source_card=key['scope'],measurement_key=identity,first_attempt=str(failed),
                first_attempt_sha256=verified_digest(failed),retry=str(resumed),
                newly_completed_members=sorted(map(str,finished)),
                reused_verified_measurements=True, scene_compiled_again=False))
            try:
                run(config, fixed, 'audit_source_geometry', args, resumed)
            except ToolFeedbackError as later:
                raise ToolFeedbackError(
                    f'Numerical audit did not finish after resuming completed object shards. '
                    f'Use the existing installed scene and retained progress at {journal}. {later}') from error
        report = artifacts/'GEOMETRY_AUDIT.json'
        data = json.loads(report.read_bytes())
        if (data.get('model_sha256') != inputs['model.mjb'] or data.get('profile') != key['profile']
                or type(data.get('complete')) is not bool):
            raise ValueError('Geometry audit measured a different model or profile')
        folder.mkdir(exist_ok=True)
        if not target.exists():
            import os
            os.link(report, target)
            selected = target
        elif verified_digest(target) == verified_digest(report):
            selected = target
        else:
            selected = report
        dump(complete, dict(key=key, report=str(selected), sha256=verified_digest(selected)))
        return selected
