"""Restore charged repair observations from completed public tool receipts.

The caller constructs the actual Evidence for the same frozen execution and
separately verifies the committed model decision and session provenance. This
module does not execute programs, reissue tools, or modify a budget ledger.
"""
from pathlib import Path
import json
import shutil

from agent_retarget.rgbd.visual_evidence import digest, write


def restore(evidence, previous_output, completed_results, committed_input, committed_call):
    """Restore a stopped round into a fresh Evidence output; return seen indices.

    All result files must be the ordered, provenance-verified completed program
    receipts for this evidence object. Original artifacts remain read-only.
    """
    old = Path(previous_output).resolve()
    destination = Path(evidence.output).resolve()
    if old == destination or old in destination.parents:
        raise ValueError('Restored evidence requires a separate fresh output')
    original = json.loads((old / 'EVIDENCE.json').read_text())
    if any(evidence.hashes.get(k) != v for k, v in original.get('input_sha256', {}).items()):
        raise ValueError('Evidence execution/source identity changed')
    if not original.get('input_sha256'):
        raise ValueError('Original evidence has no source bindings')
    request = json.loads(Path(committed_input).read_text())
    call = json.loads(Path(committed_call).read_text())
    if digest(committed_input) != call.get('input_sha256'):
        raise ValueError('Committed public request changed')
    records = request['context']['attached_images']
    if [dict(handle=r['image_handle'], sha256=r['image_sha256']) for r in records] != call['evidence_images']:
        raise ValueError('Committed visible images disagree with the charged call')

    samples = {}
    last_state = None
    def collect(value):
        if isinstance(value, dict):
            if 'control_frame' in value and 'source_s' in value and 'qpos' in value:
                frame = value['control_frame']
                if frame in samples and samples[frame] != value:
                    raise ValueError('Contradictory retained numerical samples')
                samples[frame] = value
            for item in value.values(): collect(item)
        elif isinstance(value, list):
            for item in value: collect(item)
    for filename in completed_results:
        result = json.loads(Path(filename).read_text())
        for tool in result.get('tool_calls', []):
            feedback = tool.get('feedback', {})
            if feedback.get('ok') is not True: continue
            value = feedback.get('value')
            collect(value)
            if isinstance(value, dict):
                state = value if 'new_numerical_queries_used' in value else value.get('evidence_state')
                if isinstance(state, dict) and 'new_numerical_queries_used' in state:
                    last_state = state
    if not last_state or last_state['candidate'] != str(evidence.candidate):
        raise ValueError('No matching retained evidence state')
    count = last_state['new_numerical_queries_used']
    indices = set(last_state['numerical_indices'])
    if type(count) is not int or not 0 <= count <= 12 or set(samples) != indices:
        raise ValueError('Retained numerical state does not match tool receipts')
    image_indices = set(last_state['image_indices'])
    if (len(image_indices) > 32 or set(last_state['image_handles']) != {r['image_handle'] for r in records}
            or image_indices != {r['control_frame'] for r in records}):
        raise ValueError('Cached images and committed visibility differ')
    for number in range(1, count + 1):
        path = old / f'query_{number:03d}.json'
        rows = json.loads(path.read_text())
        if any(samples.get(row.get('control_frame')) != row for row in rows):
            raise ValueError('Retained numerical cache differs from tool receipts')
        shutil.copyfile(path, destination / path.name)
    evidence.read_indices = indices
    evidence.sample_cache = samples
    evidence.query_count = count
    evidence.images = {}
    for row in records:
        handle = row['image_handle']
        if handle != f"comparison_{row['control_frame']:06d}":
            raise ValueError('Image handle does not bind its control frame')
        path = old / f'{handle}.jpg'
        if digest(path) != row['image_sha256']:
            raise ValueError('Retained image changed')
        evidence.images[handle] = dict(path=path, record=row)
    evidence.image_indices = image_indices
    evidence.check()
    receipt = dict(schema='dex-repair-evidence-restoration-v1', original_evidence=str(old),
        completed_tools_replayed=False, original_answers_redrawn=False,
        state=evidence.state(), committed_request_sha256=digest(committed_input),
        input_sha256={str(Path(p).resolve()):digest(p) for p in
            [old/'EVIDENCE.json', committed_input, committed_call, *completed_results,
             *(old/f'query_{i:03d}.json' for i in range(1,count+1)),
             *(entry['path'] for entry in evidence.images.values())]})
    write(destination/'RESTORED_EVIDENCE.json', receipt)
    return image_indices
