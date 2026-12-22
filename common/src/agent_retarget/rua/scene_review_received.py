"""Recover only hash-bound source images actually delivered to this independent role."""
import json
from pathlib import Path

from agent_retarget.common import digest


def received_scene_evidence(session, eligible, requested):
    requested = set(requested)
    result = {}
    for directory in sorted(Path(session).glob('round_*/model'), reverse=True):
        receipt = directory/'RECEIVED_IMAGES.json'
        if not receipt.is_file():
            continue
        proof = json.loads(receipt.read_text())
        relevant = (requested - result.keys()) & set(proof['image_handles']) & eligible.keys()
        if not relevant or proof.get('successful_model_response') is not True:
            continue
        attached = directory/'ATTACHED_IMAGES.json'
        if (digest(attached) != proof['attachment_sha256']
                or digest(directory/'call.json') != proof['call_sha256']):
            raise ValueError('Independent reviewer image delivery receipt changed')
        for item in json.loads(attached.read_text())['images']:
            row = item['record']
            handle = row['image_handle']
            if handle not in relevant or row != eligible[handle]:
                continue
            if digest(item['path']) != row['image_sha256']:
                raise ValueError('Previously received independent review image changed')
            result[handle] = row
        if requested <= result.keys():
            break
    return result


def relevance_evidence(session, originals, handles):
    """Keep witnessed source and supplementary diagnostic evidence attributable to their own producers."""
    diagnostics_path = Path(session) / 'workbench' / 'IMAGES.json'
    diagnostics = {}
    if diagnostics_path.is_file():
        for handle, item in json.loads(diagnostics_path.read_bytes()).items():
            row = item['record']
            if row.get('kind') == 'case_workbench_diagnostic' and row['image_handle'] == handle:
                diagnostics[handle] = row
    seen = received_scene_evidence(session, {**diagnostics, **originals}, handles)
    source = [h for h in handles if h in seen and h in originals]
    extra = [seen[h] for h in handles if h in seen and h not in originals]
    missing = sorted(set(handles) - seen.keys())
    if missing or not source:
        catalogue = received_scene_evidence(session, originals, originals)
        raise ValueError(f'At least one original source observation must support this scene decision. '
                         f'Unknown or undelivered: {missing}. Supplementary workbench observations: '
                         f'{[r["image_handle"] for r in extra]}. Delivered source handles: {sorted(catalogue)}. '
                         'Resubmit with the corresponding original source view; workbench images may be included alongside it.')
    return source, {h: seen[h] for h in source}, extra
