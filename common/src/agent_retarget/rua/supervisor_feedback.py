"""Immutable, version-bound supervisor evidence for the existing native workbench.

Evidence is data, never a tool execution. The active native role still chooses and
verifies changes. A receipt becomes visible only with its exact current replay.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import tempfile

from agent_retarget.common import digest

SCHEMA = 'dex.native_supervisor_feedback.v1'
HEX = re.compile(r'^[0-9a-f]{64}$')
HANDLE = re.compile(r'^[a-zA-Z0-9._-]{1,80}$')
BINDINGS = ('source_card_sha256', 'model_sha256', 'reference_sha256', 'execution_sha256')


def _identity(value):
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def _validate_body(body):
    if body.get('schema') != SCHEMA or set(body) != {'schema', *BINDINGS, 'phase_ids', 'summary', 'files'}:
        raise ValueError('Invalid supervisor feedback receipt schema')
    if any(not isinstance(body[k], str) or not HEX.fullmatch(body[k]) for k in BINDINGS):
        raise ValueError('Supervisor feedback requires four exact SHA-256 input bindings')
    phases = body['phase_ids']
    if not isinstance(phases, list) or not phases or len(set(phases)) != len(phases) or any(not isinstance(p, str) or not HANDLE.fullmatch(p) for p in phases):
        raise ValueError('Identify distinct source phases for the feedback')
    summary = body['summary']
    if not isinstance(summary, str) or not summary.strip() or len(summary) > 4096:
        raise ValueError('Give a concise, evidence-specific feedback summary (up to 4096 characters)')
    files = body['files']
    if not isinstance(files, dict) or not files or len(files) > 32:
        raise ValueError('Supply one to 32 actual evidence artifacts')
    for name, value in files.items():
        if (not isinstance(name, str) or not HANDLE.fullmatch(name) or name in ('.', '..', 'RECEIPT.json')
                or not isinstance(value, dict) or set(value) != {'sha256', 'bytes'}
                or not isinstance(value['sha256'], str) or not HEX.fullmatch(value['sha256'])
                or not isinstance(value['bytes'], int) or value['bytes'] < 0):
            raise ValueError('Invalid feedback artifact name, size or content hash')


def _read_packet(folder, *, verify_payload=True):
    if folder.is_symlink() or not folder.is_dir() or not HEX.fullmatch(folder.name):
        raise ValueError('Feedback packet must be an immutable content-addressed directory')
    receipt = folder / 'RECEIPT.json'
    if receipt.is_symlink() or not receipt.is_file():
        raise ValueError('Missing feedback receipt')
    data = json.loads(receipt.read_text())
    if not isinstance(data, dict) or data.get('receipt_id') != folder.name:
        raise ValueError('Feedback receipt ID differs from its directory')
    body = {k: v for k, v in data.items() if k != 'receipt_id'}
    _validate_body(body)
    if _identity(body) != folder.name:
        raise ValueError('Feedback receipt changed after publication')
    if verify_payload:
        for name, entry in body['files'].items():
            file = folder / name
            if file.is_symlink() or not file.is_file() or file.stat().st_size != entry['bytes'] or digest(file) != entry['sha256']:
                raise ValueError(f'Feedback artifact changed: {name}')
    return data


def publish(root, *, source_card, model, reference, execution, phase_ids, summary, files):
    """Publish local evidence atomically. The role independently checks all bindings.

    Only the named artifacts are copied, never the raw input archive or the model.
    `files` maps workbench handles to already measured immutable local artifacts.
    """
    root = Path(root).resolve() / 'supervisor_feedback' / 'packets'
    sources = {name: Path(path).resolve(strict=True) for name, path in files.items()}
    body = dict(schema=SCHEMA, source_card_sha256=digest(source_card), model_sha256=digest(model),
                reference_sha256=digest(reference), execution_sha256=digest(execution), phase_ids=list(phase_ids),
                summary=summary, files={name: dict(sha256=digest(path), bytes=path.stat().st_size) for name, path in sources.items()})
    _validate_body(body)
    receipt_id = _identity(body)
    receipt = dict(body, receipt_id=receipt_id)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / receipt_id
    if destination.exists():
        if _read_packet(destination) != receipt:
            raise ValueError('Existing feedback receipt differs')
        return receipt
    with tempfile.TemporaryDirectory(dir=root, prefix='.publish_') as temporary:
        staged = Path(temporary) / receipt_id
        staged.mkdir()
        for name, source in sources.items():
            target = staged / name
            shutil.copyfile(source, target)
            if target.stat().st_size != body['files'][name]['bytes'] or digest(target) != body['files'][name]['sha256']:
                raise ValueError(f'Supervisor feedback artifact changed during publication: {name}')
        (staged / 'RECEIPT.json').write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n')
        try:
            os.rename(staged, destination)
        except OSError:
            if not destination.is_dir() or _read_packet(destination) != receipt:
                raise
    return receipt


def matched(root, *, source_card_sha256, model_sha256, reference_sha256, execution_sha256, allowed_phases, scope='current_parent'):
    """Return verified current replay feedback handles and bounded dynamic summaries."""
    directory = Path(root) / 'supervisor_feedback' / 'packets'
    if not directory.is_dir():
        return {}, []
    if scope not in ('current_parent', 'prior_independent_replay'):
        raise ValueError('Unknown supervisor feedback replay scope')
    expected = dict(source_card_sha256=source_card_sha256, model_sha256=model_sha256,
                    reference_sha256=reference_sha256, execution_sha256=execution_sha256)
    files, summaries = {}, []
    for folder in sorted(directory.iterdir()):
        if not HEX.fullmatch(folder.name):
            continue
        try:
            receipt = _read_packet(folder, verify_payload=False)
            if any(receipt[k] != v for k, v in expected.items()) or not set(receipt['phase_ids']) <= set(allowed_phases):
                continue
            receipt = _read_packet(folder)
        except (ValueError, KeyError, OSError, TypeError):
            # Retain malformed or stale files for operator diagnosis, never mount them.
            continue
        prefix = 'feedback_' + receipt['receipt_id'][:20] + '_'
        receipt_handle = prefix + 'RECEIPT.json'
        handles = {name: prefix + name for name in receipt['files']}
        if any(handle in files for handle in [receipt_handle, *handles.values()]):
            raise ValueError('Supervisor feedback handle collision')
        files[receipt_handle] = dict(path=folder/'RECEIPT.json', sha256=digest(folder/'RECEIPT.json'))
        for key, handle in handles.items():
            files[handle] = dict(path=folder/key, sha256=receipt['files'][key]['sha256'])
        summaries.append(dict(receipt_id=receipt['receipt_id'], parent_reference_version=reference_sha256,
                              source_card_sha256=source_card_sha256, model_sha256=model_sha256,
                              execution_sha256=execution_sha256, phase_ids=receipt['phase_ids'],
                              summary=receipt['summary'], receipt_handle=receipt_handle, input_handles=handles,
                              input_mount_paths={name: '/inputs/'+handle for name, handle in handles.items()},
                              feedback_scope=scope,
                              action=('Read the matching /inputs/ files, decide the smallest useful correction, and verify a real replay.'
                                      if scope == 'current_parent' else
                                      'This is a prior independent replay. Read its bound evidence; rebind and measure on the current parent before applying any revision.')))
    return files, summaries
