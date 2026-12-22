
"""Seal case-local functional measurements for an independent Prelude decision."""
import json
import math
from pathlib import Path

from agent_retarget.common import verified_digest
from .case_workbench import CaseWorkbench, relative_path
from .prelude_delivery import bind, dump, read

TASK_INPUTS = ('model.mjb', 'INITIALIZATION.npz', 'BINDINGS.json')
SCHEMA = 'dex-prelude-functional-workbench-v1'
OUTPUT = 'dex-prelude-functional-verifier-result-v1'


def relation_scope(operation, object_id, relations, frames):
    known = {row['id']: row for row in (operation.card.get('scene_setup') or {}).get('relations', ())}
    covered = sorted(set(relations))
    selected = sorted(set(frames))
    if not covered or not selected or any(type(f) is not int or not 0 <= f < len(operation.clock) for f in selected):
        raise ValueError('Bind actual source relation IDs and source frame indices')
    if len(covered) != len(relations) or len(selected) != len(frames):
        raise ValueError('Verifier relations and source frames must be unique')
    available = sorted(key for key, row in known.items()
                       if object_id in (row['subject'], row['reference'])
                       and row['requirement']['authority'] in ('observed', 'inferred'))
    for key in covered:
        row = known.get(key)
        if row is None:
            raise ValueError(f'Unknown source relation {key}. Relations for {object_id}: {available}')
        if object_id not in (row['subject'], row['reference']):
            raise ValueError(f'Relation {key} binds {row["subject"]} and {row["reference"]}. '
                             f'Relations for {object_id}: {available}')
        if row['requirement']['authority'] not in ('observed', 'inferred'):
            raise ValueError(f'Relation {key} lacks a source-supported requirement. '
                             f'Source-supported relations for {object_id}: {available}')
        # The source anchors describe why the relation was authored, not
        # every time at which that relation may be measured. A genuine
        # owner-chosen terminal frame or intervening interval is valid
        # evidence; frame membership and exact output binding remain checked.
    return covered, selected


def compiled_receipt(prepared, operation):
    return {name: bind(Path(prepared)/name) for name in TASK_INPUTS} | {'task_card.json': operation.binding}


def measure_command(workspace, job, artifact, actual):
    """Verify exact script, read-only snapshots, model and declared output."""
    # A command uses /result/name, while its sealed receipt stores name.
    artifact = artifact.removeprefix('/result/')
    bench = CaseWorkbench(Path(workspace).resolve(strict=True), lambda: {}, lambda: {}, lambda: {})
    request, scripts, command = bench.reviewed_command(job)
    folder = bench.job(job)
    refs = {}
    for name, expected in actual.items():
        if (request.get('scene_handle') and request.get('scene_input_map') and
                request['inputs'].get(name,{}).get('sha256')!=expected['sha256']):
            raise ValueError('The requested measurement is not for the selected primary scene.')
        candidates = (key for key in request['inputs']
                      if key in (name, 'compiled_'+name)
                      or (key.startswith('candidate_') and key.endswith('_'+name)))
        key = next((key for key in candidates if request['inputs'][key]['sha256'] == expected['sha256']), None)
        if key is None:
            raise ValueError('Verifier must mount the selected candidate’s actual '+name)
        location = relative_path(folder/'inputs',key)
        if verified_digest(location) != request['inputs'][key]['sha256'] or request['inputs'][key]['sha256'] != expected['sha256']:
            raise ValueError('Verifier belongs to a different actual '+name)
        refs[str(location)] = expected['sha256']
    for key, item in request['inputs'].items():
        path = relative_path(folder/'inputs', key)
        if verified_digest(path) != item['sha256']:
            raise ValueError('Functional verifier input snapshot changed: '+key)
        refs[str(path)] = item['sha256']
    result = folder/'RESULT.json'
    receipt = json.loads(result.read_bytes())
    path = relative_path(folder/'artifacts',artifact)
    if (artifact not in request.get('declared_outputs', ()) or receipt.get('exit_code') != 0
            or receipt.get('artifact_sha256', {}).get(artifact) != verified_digest(path)):
        raise ValueError('Use the exact declared output of a successfully executed workbench verifier')
    source_root = Path(request['source_root']).resolve(strict=True)
    runtime_file = source_root/'RELEASE_MANIFEST.json'
    if not runtime_file.is_file():
        # The current source package is also permitted for an isolated review.
        from .session import implementation_identity
        runtime = {'root': str(source_root), 'implementation_sha256': implementation_identity(source_root/'src/agent_retarget')}
    else:
        runtime = bind(runtime_file)
    files = {str(p):verified_digest(p) for p in (*scripts.values(), folder/'REQUEST.json', result, path)}
    files.update(refs)
    if 'path' in runtime:
        files[runtime['path']] = runtime['sha256']
    return dict(workspace=str(Path(workspace).resolve()), job=job, artifact=artifact, command=command,
                files=files, runtime=runtime, measurements=bind(path))



def repair_measurement(work, scene_handle, evidence):
    """Bind one existing owner-selected measurement to the actual repair parent."""
    from .prelude_semantic_handoff import SourceOperation
    if evidence is None:return None
    _, publication=work.current_installed_candidate(scene_handle)
    if publication is None:raise ValueError('Choose the exact installed scene used in the workbench measurement.')
    prepared=Path(publication['prepared'])
    operation=SourceOperation(publication['source_task_card'],publication['manifest'])
    workspace=Path(work.model_request()).resolve(strict=True).parents[2]
    executed=measure_command(workspace,evidence['job'],evidence['artifact'],compiled_receipt(prepared,operation))
    measurement=executed['measurements']
    # USDCraft's read_file consumes JSON/text. Numerical archives remain on
    # Prelude's workbench; send the relevant named measurement, not a giant array.
    if Path(measurement['path']).suffix.lower() not in ('.json','.txt','.md'):
        raise ValueError('Attach a small JSON or textual measurement from the same workbench job.')
    return measurement


def measured_output(reference, object_id, relation_ids, frames):
    return packet_checks(read(reference), object_id, relation_ids, frames)


def packet_checks(packet, object_id, relation_ids, frames):
    if not isinstance(packet,dict):
        raise ValueError('Use a functional-verifier packet. Diagnostic files do not declare source-relation checks.')
    if packet.get('schema') != OUTPUT or packet.get('object_id') != object_id:
        raise ValueError('Functional verifier output must identify the actual source object')
    checks = packet.get('checks')
    if not isinstance(checks, list) or not checks:
        raise ValueError('Functional verifier has no declared executed check')
    observed = set()
    for check in checks:
        if not isinstance(check,dict) or type(check.get('frame')) is not int:
            raise ValueError('Use a measured source relation and a zero-based RGB frame ID.')
        if (check.get('relation_id') not in relation_ids or check.get('frame') not in frames
                or check.get('status') not in ('pass','fail','unresolved') or not check.get('measurement')):
            raise ValueError('Verifier output lacks a relation, frame, verdict or physical measurement')
        observed.add(check['relation_id'])
    if observed != set(relation_ids):
        raise ValueError('The executed verifier omits a declared source relation')
    return checks


def submission_scope(packet, job, artifact):
    # Read attribution from a sealed measured result. The existing consumer
    # still checks the same model, source relations, frames and measurements.
    if not isinstance(packet, dict) or packet.get('schema') != OUTPUT or not isinstance(packet.get('object_id'), str):
        return None
    checks = packet.get('checks')
    if (not isinstance(checks, list) or not checks
            or not all(isinstance(row, dict) and isinstance(row.get('relation_id'), str)
                       and type(row.get('frame')) is int for row in checks)):
        return None
    return dict(job=job, artifact=artifact, object_id=packet['object_id'],
                relation_ids=sorted({row['relation_id'] for row in checks}),
                source_frames=sorted({row['frame'] for row in checks}))


def seal(output, workspace, job, artifact, prepared, operation, source_id, object_id,
         relation_ids, source_frames, prerequisites=()):
    relations, frames = relation_scope(operation, object_id, relation_ids, source_frames)
    actual = compiled_receipt(prepared, operation)
    executed = measure_command(workspace, job, artifact, actual)
    measured_output(executed['measurements'], object_id, relations, frames)
    dependencies = [measure_command(**record, actual=actual) for record in prerequisites]
    record = dict(schema=SCHEMA, source=source_id, source_card=operation.binding, object_id=object_id,
                  relations=relations, frames=frames, compiled=actual, execution=executed, dependencies=dependencies,
                  authority='Executed case workbench evidence awaiting independent scene review')
    dump(output, record)
    return bind(output)



def visible_neighbor_output(reference, prepared, operation, object_id):
    """Check a visible scene-only part without inventing a work relation."""
    import mujoco

    # The reusable source inventory is outside the signed card. Any actual
    # semantic mention keeps the original relation-based verification path.
    if object_id in json.dumps(operation.card, ensure_ascii=False):
        raise ValueError('A signed task object cannot use a scene-neighbor proof')
    proof = read(reference)
    if (proof.get('schema') != 'dex-prelude-visible-scene-neighbor-result-v1'
            or proof.get('object_id') != object_id
            or proof.get('status') not in ('pass','fail')
            or proof.get('source_frame_indices') != list(range(len(operation.clock)))
            or proof.get('source_time_span_s') != [float(operation.clock[0]), float(operation.clock[-1])]):
        raise ValueError('Scene-neighbor evidence needs the exact source clock and installed identity')
    prepared = Path(prepared)
    model = mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    rows = {row['object_id']: row for row in json.loads((prepared/'BINDINGS.json').read_bytes())}
    bound = rows.get(object_id)
    if not bound or model.nu:
        raise ValueError('Use the actual no-hand scene and the visible neighbor body')
    body = model.body(bound['body_name']).id
    same_assembly = int(model.body_rootid[body])
    expected_geoms = [model.geom(i).name for i in range(model.ngeom)
                      if model.geom_bodyid[i] == body and (model.geom_contype[i] or model.geom_conaffinity[i])]
    required = {row['id'] for row in operation.card['entities']} & rows.keys()
    participants = {name for name in required
                    if int(model.body_rootid[model.body(rows[name]['body_name']).id]) != same_assembly}
    active = {phase['hand'] for phase in operation.card['phases']}
    hands = {'left','right'} if 'both' in active else active & {'left','right'}
    if (not hands or not expected_geoms or proof.get('compiled_contact_geometry') != expected_geoms
            or set(proof.get('supported_task_object_ids', ())) != participants
            or set(proof.get('object_clearance', {})) != participants
            or set(proof.get('hand_clearance', {})) != hands):
        raise ValueError('Scene neighbor lacks actual geometry, source hands or task-object sweeps')
    camera = proof.get('visible_source_views')
    if not isinstance(camera, list) or len(camera) < 2 or len(set(camera)) != len(camera):
        raise ValueError('Bind registered source views that identify the visible scene neighbor')
    clearances = [row.get('minimum_gap_m') for kind in ('object_clearance','hand_clearance')
                  for row in proof[kind].values()]
    if (not clearances or any(type(x) not in (float,int) or not math.isfinite(x) for x in clearances)
            or proof.get('minimum_conservative_sweep_clearance_m') != min(clearances)):
        raise ValueError('Missing or inconsistent actual clearances for the visible scene neighbor')
    hold = proof.get('gravity_2s', {})
    if (type(hold.get('executed_s')) not in (int,float) or hold['executed_s'] < 2.0
            or not isinstance(hold.get('unexpected_contacts'), list)):
        raise ValueError('A scene neighbor needs the normal unforced initialization/contact test')
    passed = all(x > 0. for x in clearances) and not hold['unexpected_contacts']
    if (proof['status'] == 'pass') != passed:
        raise ValueError('Scene-neighbor verdict conflicts with its executed checks')
    return passed


def seal_visible_neighbor(output, workspace, job, artifact, prepared, operation, source_id, object_id):
    """Seal a measured noninteracting part while retaining regular geometry and reset gates."""
    actual = compiled_receipt(prepared, operation)
    executed = measure_command(workspace, job, artifact, actual)
    visible_neighbor_output(executed['measurements'], prepared, operation, object_id)
    record = dict(schema=SCHEMA, source=source_id, source_card=operation.binding, object_id=object_id,
                  relations=[], frames=[], compiled=actual, execution=executed, dependencies=[],
                  kind='visible_noninteracting_scene_neighbor',
                  authority='Same installed model: source-visible neighbor sweep and passive initialization')
    dump(output, record)
    return bind(output)

def verified(refs, prepared, operation, numeric, source_id):
    """Keep provenance and known failures for the independent reviewer."""
    actual = compiled_receipt(prepared, operation)
    rows = {}
    frozen = {}
    for ref in refs:
        record = read(ref)
        obj = record['object_id']
        if (record.get('schema') != SCHEMA or record['source'] != source_id
                or record['compiled'] != actual or record['source_card'] != operation.binding):
            raise ValueError('Functional verifier belongs to a different source, model, reset or binding')
        if obj not in numeric['objects'] or obj in rows:
            raise ValueError('Use one verifier receipt for a known installed object')
        neighbor = record.get('kind') == 'visible_noninteracting_scene_neighbor'
        if neighbor:
            if record['relations'] or record['frames'] or record.get('dependencies'):
                raise ValueError('A scene-neighbor proof cannot also assert functional relations')
            geometry = numeric['dexagent']['objects'].get(obj, {})
            if geometry.get('ok') is not True or geometry.get('issues'):
                raise ValueError('Scene-neighbor proof cannot override failed compiled geometry')
            relations, frames = [], []
        else:
            relations, frames = relation_scope(operation, obj, record['relations'], record['frames'])
        saved = record['execution']
        if measure_command(saved['workspace'],saved['job'],saved['artifact'],actual) != saved:
            raise ValueError('Functional verifier command or its evidence changed')
        for dep in record.get('dependencies', ()):
            if measure_command(dep['workspace'], dep['job'], dep['artifact'], actual) != dep:
                raise ValueError('A prerequisite verifier command or output changed')
            if dep['measurements']['sha256'] not in saved['files'].values():
                raise ValueError('Verified prerequisite output was not used by the sealed command')
            frozen.update(dep['files'])
        available = (visible_neighbor_output(saved['measurements'], prepared, operation, obj)
                     if neighbor else all(c['status']=='pass'
                         for c in measured_output(saved['measurements'],obj,relations,frames)))
        required = numeric['objects'][obj].get('required_property')
        if not required:
            raise ValueError('This geometry measurement has no signed task property to verify')
        rows[obj] = dict(receipt=ref, object_id=obj, relations=relations, frames=frames,
                         required_property=required,
                         evidence_available=available,
                         **({'proof_kind': 'visible_noninteracting_scene_neighbor'} if neighbor else {}),
                         measurements=saved['measurements'], code=saved['command']['code'])
        frozen.update(saved['files'])
        frozen[ref['path']] = ref['sha256']
    return rows, frozen


def unresolved_geometry(findings, functionals):
    """Only route uncovered properties to independent review after successful execution."""
    return [row for row in findings if not (row.get('role') == 'Functional interface'
            and functionals.get(row['entity'], {}).get('evidence_available'))]


def separate_raw_mating_findings(findings, functionals, operation, *, installed_audit=None):
    """Keep source-pose counterexamples visible when the actual pair has measured function."""
    relations = {r['id']:r for r in operation.card['scene_setup']['relations']}
    verified_pairs = {}
    for uid, evidence in functionals.items():
        if not evidence.get('evidence_available'):
            continue
        output = read(evidence['measurements'])
        trial = output.get('mating_probe')
        if not isinstance(trial,dict):
            continue
        parent, child = trial.get('parent_component_id'), trial.get('child_component_id')
        relation_id = trial.get('relation_id')
        relation = relations.get(relation_id)
        if (not relation or parent == child or not {parent,child} == {relation['subject'],relation['reference']}
                or uid not in (parent,child) or relation_id not in evidence['relations']
                or len({c['frame'] for c in output['checks'] if c['relation_id'] == relation_id}) < 3
                or not all(trial.get(key) is True for key in
                           ('closed_retention_tested','withdrawal_tested','reseating_tested'))):
            raise ValueError('The sealed mating trial must match the two parts, source relation and actual tested phases')
        verified_pairs[parent,child] = trial.get('episode_initial_probe') or {}
    installed = {row['pair_id']: row for row in (installed_audit or {}).get('pairs', ())}
    remaining, diagnostics = [], []
    for row in findings:
        witness = row.get('host_pair_mating_counterexample',{})
        pair = witness.get('parent_component_id'),witness.get('child_component_id')
        trial = verified_pairs.get(pair)
        if row.get('role') != 'Native mating interface' or trial is None:
            remaining.append(row)
            continue
        if witness.get('source_path_witness') and witness.get('observed_pair_actions'):
            diagnostics.append(row)
            continue
        if source_reset_diagnostic(witness, installed.get(witness.get('pair_id')), trial):
            diagnostics.append(row)
        else:
            remaining.append(row)
    return remaining, diagnostics


def source_reset_diagnostic(witness, installed, measured_reset):
    # The original frame-zero GT can differ from an explicitly measured
    # physical assembly. Verify both observations against the installation.
    raw_gap = witness.get('actual_source_initial_minimum_pair_gap_m')
    bound = witness.get('material_resolution_bound_m')
    distance = measured_reset.get('minimum_signed_distance_m') if isinstance(measured_reset, dict) else None
    if (witness.get('source_frame_index') != 0 or installed is None
            or not all(type(x) in (int,float) and math.isfinite(x) for x in (raw_gap,bound,distance))
            or not (bound > 0 and raw_gap < -bound and distance >= -bound)):
        return False
    states = installed['actual_initialization']
    if (installed['parent_component_id'] != witness['parent_component_id']
            or installed['child_component_id'] != witness['child_component_id']
            or states['source_initial_state']['minimum_pair_gap_m'] != raw_gap):
        return False
    episode = states['episode_initial_state']
    gap = episode['minimum_pair_gap_m']
    return (len(episode['pair_body_collider_counts']) == 2
            and all(episode['pair_body_collider_counts'])
            and ((gap is None and episode['pair_contact_count'] == 0)
                 or (type(gap) in (int,float) and math.isfinite(gap) and gap >= -bound)))


def verify_review_delivery(review, prepared, operation, numeric, findings, source_id):
    accepted = review.get('functional_verifier_evidence')
    if review.get('scene_acceptance_kind') == 'prelude_owner_functional_acceptance':
        from .scene_owner_acceptance import verify_owner_record
        if not verify_owner_record(review) or not review.get('passed') or review.get('reconstruction_requests'):
            return False
        if not accepted:
            return numeric.get('complete') is True and not findings
        refs = [row['receipt'] for row in accepted['measurements'].values()]
        measured, fixed = verified(refs,prepared,operation,numeric,source_id)
        return (measured == accepted['measurements'] and not unresolved_geometry(findings,measured)
                and (bool(review.get('owner_signoff'))
                     or all(row['evidence_available'] for row in measured.values()))
                and all(review['input_sha256'].get(p)==h for p,h in fixed.items()))
    if not accepted:
        return numeric.get('complete') is True and not findings
    refs = [row['receipt'] for row in accepted['measurements'].values()]
    measured, fixed = verified(refs, prepared, operation, numeric, source_id)
    reads = accepted.get('independent_reads', {})
    if (measured != accepted['measurements'] or any(review['input_sha256'].get(p) != h for p,h in fixed.items())
            or reads.keys() != measured.keys()
            or any(not row['evidence_available'] for row in measured.values())
            or not approvals_passed(measured, accepted['decisions'])):
        return False
    for uid,row in measured.items():
        seen = reads[uid]
        if (review['input_sha256'].get(seen['path']) != seen['sha256']
                or read(seen) != dict(object_id=uid, measurement=row['measurements'], receipt=row['receipt'])):
            return False
    return not unresolved_geometry(findings, measured)


def approvals_passed(measurements, reviews):
    distinct = {row['object_id'] for row in reviews}
    if distinct != set(measurements) or len(distinct) != len(reviews):
        return False
    return all(row['status']=='verified' and row.get('reason','').strip() and
               set(row['relations'])==set(measurements[row['object_id']]['relations']) for row in reviews)

