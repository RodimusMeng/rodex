"""Explicit lossless recovery of redundant session JSON, never a model retry.

Only missing derived records are writable. Original responses, programs, ledgers
and results must agree first; a live session or conflicting record is rejected.
"""
from pathlib import Path
import json
import jsonschema

from agent_retarget.astra_client import extract_text, _invalid_constant
from agent_retarget.common import digest, dump


def recover_estimate(reference, handle):
    """Restore missing derived inspection JSON from original tool feedback.

    Sensor/asset/image bytes and redundant model/program history must agree.
    No inspection, estimation, model inference or physical execution is rerun.
    Existing conflicting records are always errors.
    """
    import re
    from agent_retarget import decision_call
    from agent_retarget.rgbd.rgbd_contract import load_manifest, relative_file
    from agent_retarget.rgbd.visual_evidence import write
    reference = Path(reference).resolve()
    if not re.fullmatch(r'estimate_query_[0-9]{3}', handle):
        raise ValueError('Use an original estimate-query handle')
    folder, session = reference/'estimates'/handle, reference/'session'
    status = json.loads((session/'SESSION.json').read_text())
    if status['status'] == 'running':
        raise ValueError('A running writer cannot be repaired')
    images = json.loads((folder/'IMAGES.json').read_text())
    provenance = json.loads((folder/'PROVENANCE.json').read_text())
    evidence = {str(folder/name):digest(folder/name) for name in ('IMAGES.json','PROVENANCE.json')}
    for path, signature in provenance['inputs'].items():
        if digest(path) != signature:
            raise ValueError('Inspection source changed')
        evidence[path] = signature
    plan = json.loads((reference/'PROVIDER_PLAN.json').read_text())
    manifest_path = Path(plan['manifest']); manifest = load_manifest(manifest_path)
    for row in provenance['source_frames']:
        frame = manifest['frames'][row['index']]
        for field in ('rgb','depth'):
            path = relative_file(manifest_path.parent, frame[field])
            if digest(path) != row[field+'_sha256']:
                raise ValueError('Original sensor pixels changed')
            evidence[str(path)] = row[field+'_sha256']
    for asset in manifest['object_assets']:
        path = relative_file(manifest_path.parent, asset['mesh'])
        if digest(path) != provenance['assets'][asset['object_id']]:
            raise ValueError('Inspection source asset changed')
        evidence[str(path)] = digest(path)
    for row in images:
        path = folder/row['path']
        if path.parent != folder or digest(path) != row['sha256']:
            raise ValueError('Original inspection overlay changed')
        evidence[str(path)] = row['sha256']
    matches = []
    for row in status['rounds']:
        program = session/f'round_{row["round"]:03d}'/'program'
        recorded = json.loads((program/'RESULT.json').read_text())
        if recorded != row['execution'] or digest(program/'program.py') != recorded['program_sha256']:
            raise ValueError('Original program history changed')
        model = program.parent/'model'
        decision_call.audit_provenance(model, json.loads((model/'call.json').read_text()))
        if json.loads((model/'decision.json').read_text())['program'] != row['program']:
            raise ValueError('Original substantive answer differs from program')
        for call in recorded['tool_calls']:
            if call['name'] != 'inspect_estimates' or not call['feedback']['ok']:
                continue
            args = dict(zip(('indices','reason'), call['args'])); args.update(call['kwargs'])
            if args['indices'] == [i['frame_index'] for i in images]:
                matches.append(call['feedback']['value'])
                evidence[str(program/'RESULT.json')] = digest(program/'RESULT.json')
                evidence[str(model/'call.json')] = digest(model/'call.json')
    if len(matches) != 1:
        raise ValueError('Original estimate query is absent or ambiguous')
    value = matches[0]
    if [f['frame_index'] for f in value['frames']] != [i['frame_index'] for i in images]:
        raise ValueError('Stored inspection frames differ from original overlays')
    for row, image in zip(value['frames'], images):
        if row['source_time_s'] != image['source_time_s']:
            raise ValueError('Original source clock changed')
    base = {k:v for k,v in value.items() if k not in ('reason','remaining_queries','original_observations')}
    if base.get('schema') != 'dex-estimate-inspection-v1' or base.get('ground_truth_loaded') is not False:
        raise ValueError('Expected original estimated-only inspection result')
    outputs = {'RESULT.json':base, 'TOOL_RESULT.json':value}
    missing = []
    for name, content in outputs.items():
        path = folder/name
        if path.exists():
            if json.loads(path.read_text()) != content:
                raise ValueError('Existing inspection JSON conflicts with original evidence')
        else:
            missing.append(name)
    if not missing:
        return dict(status='already_readable', handle=handle)
    receipt = session/'artifact_recovery'/(handle+'.json')
    if receipt.exists():
        raise ValueError('Inspect the existing recovery receipt')
    record = dict(status='prepared', handle=handle, restored_files=missing, evidence=evidence,
        source='Redundant original program feedback, bound sensor/asset/image bytes',
        inference_repeated=False, physics_reexecuted=False, original_json_bytes_known=False)
    write(receipt, record)
    for name in missing:
        write(folder/name, outputs[name])
    record.update(status='restored', restored_sha256={name:digest(folder/name) for name in missing})
    write(receipt, record)
    return dict(status='restored', handle=handle, files=missing)


def recover(session, artifact):
    root = Path(session).resolve()
    read = lambda path: json.loads(path.read_text(), parse_constant=_invalid_constant)
    state = read(root / 'SESSION.json')
    if state['status'] == 'running':
        raise ValueError('Stop and verify the writer before recovering artifacts')
    target = root / artifact
    if target.is_symlink() or not target.resolve().is_relative_to(root):
        raise ValueError('Recovery must stay within the session')
    evidence = {}

    def checked(path):
        value = read(path)
        evidence[str(path.relative_to(root.parent))] = digest(path)
        return value

    def request(call):
        ledger = checked(call / 'call.json')
        for name, key in [('input.json', 'input_sha256'), ('schema.json', 'schema_sha256'),
                          ('prompt.txt', 'prompt_sha256'), ('api_schema.json', 'api_schema_sha256')]:
            if key in ledger:
                actual = digest(call / name)
                if actual != ledger[key]:
                    raise ValueError('Recorded request changed: ' + name)
                evidence[str((call / name).relative_to(root.parent))] = actual
        return ledger

    if artifact == 'CONTEXT.json':
        call = root / 'round_000/model'
        request(call)
        public = checked(call / 'input.json')
        value = dict(public['context'])
        for key in ('previous_rounds', 'attached_images', 'image_delivery', 'model_calls_remaining'):
            value.pop(key, None)
        tool_context = checked(root.parent / 'tools/CONTEXT.json')
        tool_context['observation_budget'] = checked(root.parent / 'tools/TOOL_POLICY.json')['limits']
        if value != tool_context:
            raise ValueError('Independent tool and model contexts disagree')
    elif target.name == 'decision.json' and target.parent.name == 'model':
        call = target.parent
        ledger = request(call)
        if ledger['status'] != 'complete':
            raise ValueError('No completed original model response')
        response = checked(call / 'response.json')
        text = (call / 'raw_response.txt').read_text()
        evidence[str((call / 'raw_response.txt').relative_to(root.parent))] = digest(call / 'raw_response.txt')
        if extract_text(response) != text or response.get('usage') != ledger['usage']:
            raise ValueError('Original response records disagree')
        value = json.loads(text, parse_constant=_invalid_constant)
        jsonschema.validate(value, checked(call / 'schema.json'))
        program = call.parent / 'program'
        execution = checked(program / 'RESULT.json')
        if value['program'] != (program / 'program.py').read_text() or digest(program / 'program.py') != execution['program_sha256']:
            raise ValueError('Original response and executed program disagree')
        number = int(call.parent.name.removeprefix('round_'))
        if state['rounds'][number]['execution'] != execution or state['rounds'][number]['program'] != value['program']:
            raise ValueError('Session history disagrees with executed program')
        evidence[str((program / 'program.py').relative_to(root.parent))] = digest(program / 'program.py')
    else:
        raise ValueError('This artifact has no supported lossless recovery')
    try:
        existing = read(target)
    except FileNotFoundError:
        pass
    else:
        if existing != value:
            raise ValueError('Existing artifact conflicts; never overwrite it')
        return dict(status='already_readable', artifact=artifact)
    receipt = root / 'artifact_recovery' / (artifact.replace('/', '__') + '.json')
    if receipt.exists():
        raise ValueError('Inspect the previous recovery receipt before retrying')
    record = dict(status='prepared', artifact=artifact, evidence=evidence,
                  source='Redundant original records, no new inference or execution',
                  value=value, byte_identity_of_missing_file_known=False)
    dump(receipt, record)
    dump(target, value)
    if read(target) != value:
        raise RuntimeError('Recovered artifact could not be verified')
    record.update(status='restored', restored_sha256=digest(target))
    dump(receipt, record)
    return dict(status='restored', artifact=artifact, restored_sha256=record['restored_sha256'])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('session', type=Path)
    parser.add_argument('artifact')
    args = parser.parse_args()
    print(json.dumps(recover(args.session, args.artifact), indent=2))
