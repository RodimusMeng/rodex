"""Read-only transfer of published case evidence, without models or raw data.

Publication performs the scientific checks. This module checks the published
bytes and retains its failure/completion labels; transfer is not a new replay.
"""
from pathlib import Path, PurePosixPath
import hashlib
import json
import sys
import tarfile


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def relative(value):
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or '..' in path.parts
            or str(path) != value or '\\' in value or '\n' in value or '\r' in value):
        raise ValueError('A canonical relative artifact path is required')
    return path


def _external_reference_verified(edge, flow, task):
    """Verify one external handoff against the frozen published flow/task."""
    path = Path(edge['artifact'])
    if edge.get('source') != 'reference' or not path.is_file():
        return False
    expected = edge.get('sha256')
    if not expected or file_hash(path) != expected:
        return False
    if edge.get('destination') == 'retarget':
        proof = flow.get('published_reference') or {}
        return bool(proof.get('original_stage_read_only')
            and path.resolve() == Path(proof.get('handoff', '')).resolve()
            and expected == proof.get('handoff_sha256'))
    if edge.get('destination') == 'offline_repair':
        return bool(flow.get('input_route') == 'existing_complete_failed_baseline'
            and flow.get('algorithm') == 'stock+offline_repair'
            and task.get('algorithm') == 'stock+offline_repair'
            and task.get('input_sha256', {}).get(str(path.resolve())) == expected)
    return False


def case_manifest(root, case):
    root, case = Path(root).resolve(), Path(case).resolve()
    case_name = str(case.relative_to(root))
    relative(case_name)
    publication = case/'provenance/PUBLICATION.json'
    if not publication.is_file():
        return dict(case=case_name, state='awaiting_publication', delivery_complete=False)
    signature = file_hash(publication)
    seal = json.loads(publication.read_text())
    if seal.get('schema') != 'dex-rua-publication-v1':
        raise ValueError('Unsupported publication format')
    bound = {**seal['input_sha256'], **seal['output_sha256']}
    selected = {}

    def add(value, expected=None):
        path = Path(value)
        path = path if path.is_absolute() else case/path
        if not path.resolve().is_relative_to(case):
            raise ValueError('A transferred artifact escapes its own case')
        name = str(path.relative_to(root)); relative(name)
        expected = expected or bound.get(str(path)) or bound.get(str(path.resolve()))
        if not expected or not path.is_file() or file_hash(path) != expected:
            raise ValueError('Missing or changed sealed artifact: '+name)
        row = dict(path=name, sha256=expected, bytes=path.stat().st_size)
        if name in selected and selected[name] != row:
            raise ValueError('Conflicting artifact binding')
        selected[name] = row

    result_path = case/'metrics/RESULT.json'
    add(result_path)
    result = json.loads(result_path.read_text())
    add(case/result['process_exit_record'])
    add(publication, signature)
    flow_path = case/result['dataflow']; add(flow_path)
    task_path = case/'provenance/TASK.json'
    if not task_path.is_file(): task_path = case/'TASK.json'
    add(task_path)
    if str(case/'provenance/COST.json') in bound:add(case/'provenance/COST.json')
    supplement=case/'provenance/RECOMPUTE_COST.json'
    if supplement.is_file():
        costs=json.loads(supplement.read_text())
        own=str(case/'provenance/COST.json')
        if (costs.get('schema')!='dex-rua-attempt-cost-aggregate-v1' or own not in bound
                or costs['input_sha256'].get(own)!=bound[own]):
            raise ValueError('Recomputation supplement is not bound to the published attempt cost')
        if any(file_hash(p)!=h for p,h in costs['input_sha256'].items()):
            raise ValueError('Recomputation cost evidence changed')
        # A post-run supplement can accompany a frozen older publisher's
        # result without rewriting that result, its scores or its original seal.
        add(supplement,bound.get(str(supplement),file_hash(supplement)))
    flow = json.loads(flow_path.read_text())
    if flow['status'] == 'running' or flow['status'] != result['pipeline_status']:
        raise ValueError('A result must retain its terminal published dataflow')
    # Failed and partial program calls remain visible in the actual event graph.
    # No broker requests, private model credentials or external dataset files
    # are discovered through a recursive directory export.
    for node in flow.get('evidence_graph', {}).get('nodes', []):
        if node.get('path') and node.get('sha256'):
            path = Path(node['path'])
            if path.resolve().is_relative_to(case) and path.suffix in ('.json', '.py', '.mmd'):
                add(path, node['sha256'])
    external_references=[]
    for edge in flow.get('edges', []):
        path = Path(edge['artifact'])
        if path.suffix != '.json': continue
        if path.resolve().is_relative_to(case):
            add(path, edge['sha256'])
            continue
        # A reused RUA1 is deliberately outside this task. Verify the exact
        # published edge, retain its identity, and transfer none of its tree.
        # TASK.json was verified against the publication seal above. Offline
        # repair binds its original handoff in that task's immutable inputs.
        task = json.loads(task_path.read_text())
        if not _external_reference_verified(edge, flow, task):
            raise ValueError('Unbound or changed external reference edge')
        external_references.append(dict(source=edge['source'],destination=edge['destination'],
            path=str(path),sha256=edge['sha256'],transferred=False))
    if result['delivery_complete']:
        if result['infrastructure_or_execution_error'] or result['canonical_execution_entry'] is None:
            raise ValueError('Inconsistent delivery labels')
        # Canonical files get priority for content deduplication below.
        add(case/'videos/result.mp4'); add(case/'videos/VIDEO_SOURCE.json')
    for row in result['entries']:
        if not row['complete']: continue
        metric = case/row['metrics']; add(metric)
        if row.get('peer_metrics'): add(case/row['peer_metrics'])
        # New publications seal the selected review and its actual session.
        # Older seals remain immutable and are transferred under their own contract.
        review = metric.parent.parent/'source_review/SOURCE_REVIEW.json'
        if str(review) in bound:
            add(review)
            record = json.loads(review.read_text())
            stage = review.parent.resolve()
            session = Path(record.get('session_path', stage/'session/SESSION.json')).resolve()
            if session.name != 'SESSION.json' or not session.is_relative_to(stage):
                raise ValueError('Sealed source review session escaped its stage')
            if str(session) in bound:add(session)
            # Continuation lineage is already sealed by publication. Transfer
            # its in-stage JSON receipts, preserving prior sessions and calls;
            # external observations and model assets are not exported.
            for path in record.get('input_sha256', {}):
                evidence = Path(path).resolve()
                if evidence.is_relative_to(stage) and evidence.suffix == '.json' and str(evidence) in bound:
                    add(evidence)

        execution = metric.parent.parent/'execution'
        for name in ('EXECUTION.json', 'execution.npz', 'protocol.json'):
            add(execution/name)
        if result['delivery_complete']:
            add(case/row['video']); add(case/row['video_source'])
    files = []; contents = {}
    for row in selected.values():
        # Distinct original paths and all first/recovery metrics are preserved.
        # Identical files become local hard links instead of duplicate downloads.
        key = (row['sha256'], row['bytes'])
        if key in contents: row = dict(row, copy_from=contents[key])
        else: contents[key] = row['path']
        files.append(row)
    if file_hash(publication) != signature:
        raise ValueError('Publication changed during export selection')
    return dict(case=case_name, state='sealed', name=result['name'],
        delivery_complete=result['delivery_complete'], task_success=result['task_success'],
        pipeline_status=result['pipeline_status'], publication_sha256=signature,
        files=files, external_references=external_references, transfer_is_not_scientific_validation=True,
        models_and_raw_dataset_not_exported=True)


def inventory(root, cases=None):
    root = Path(root).resolve()
    if cases is None:
        cases = [str(p.parents[1].relative_to(root))
                 for p in sorted((root/'runs').rglob('provenance/PUBLICATION.json'))]
    rows = []
    for case in cases:
        relative(case)
        try: rows.append(case_manifest(root, root/case))
        except (ValueError, KeyError, OSError) as error:
            rows.append(dict(case=case, state='export_error', error=str(error), delivery_complete=False))
    return dict(schema='dex-rua-result-transfer-v1', root=str(root), cases=rows,
                new_scientific_attempts=0, model_calls=0)


def archive(root, request, stream):
    """Only inventory-selected regular file bytes may cross the transfer edge."""
    root = Path(root).resolve()
    current = inventory(root, request['cases'])
    allowed = {r['path']:r for case in current['cases'] if case['state']=='sealed'
               for r in case['files'] if 'copy_from' not in r}
    wanted = request['files']
    if len({r['path'] for r in wanted}) != len(wanted):
        raise ValueError('Duplicate archive requests are not allowed')
    for row in wanted:
        if allowed.get(row['path']) != row:
            raise ValueError('Requested transfer changed or was not published')
    with tarfile.open(fileobj=stream, mode='w|', dereference=True) as output:
        for row in wanted:
            path = root/relative(row['path'])
            output.add(path, arcname=row['path'], recursive=False)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--case', action='append')
    parser.add_argument('--archive', action='store_true')
    args = parser.parse_args()
    if args.archive: archive(args.root, json.load(sys.stdin), sys.stdout.buffer)
    else: print(json.dumps(inventory(args.root, args.case), ensure_ascii=False))


if __name__ == '__main__': main()
