"""Retain one grounded reference and a witnessed return to its source owner."""
import json
from pathlib import Path
import re
import shutil

from agent_retarget.common import digest, dump
from agent_retarget.retarget.stage_source import load as load_source


def _same_handoff(previous, binding):
    if previous == binding:
        return True
    path = Path(binding['path'])
    if digest(path) != binding['sha256']:
        raise ValueError('Recovered Prelude handoff changed')
    current = json.loads(path.read_text())
    recovery = current.pop('compiled_dependency_recovery', None)
    if not recovery or recovery.get('original_handoff') != previous:
        return False
    old_path = Path(previous['path'])
    if digest(old_path) != previous['sha256']:
        raise ValueError('Original Prelude handoff changed during dependency recovery')
    old = json.loads(old_path.read_text())
    # The recovered authority may replace the compiled dependencies. All
    # observations, array bindings, timestamps and task semantics stay exact.
    old_files = {r['path']: r['sha256'] for r in old['inputs'].pop('metric_files')}
    live_files = {r['path']: r['sha256'] for r in current['inputs'].pop('metric_files')}
    removed = recovery['superseded']
    added = recovery['replacement']
    if not removed or not added or any(old_files.get(p) != h for p, h in removed.items()):
        raise ValueError('Recovered dependency authority does not match the original')
    expected = {p: h for p, h in old_files.items() if p not in removed}
    expected.update(added)
    return old == current and live_files == expected


def _inherits_handoff(adapter, binding, manifest):
    """Check the sealed source lineage of pre-fix hand and owner revisions."""
    seen=set()
    while adapter.manifest not in seen:
        seen.add(adapter.manifest)
        if Path(adapter.record['source_manifest']).resolve()!=manifest:
            return False
        if current:=adapter.record.get('prelude_source_handoff'):
            return _same_handoff(current, binding)
        inputs=adapter.record['input_sha256']
        correction=adapter.manifest.parent/'CORRECTION.json'
        rebase=adapter.manifest.parent.parent/'HAND_REBASE.json'
        if str(correction) in inputs and digest(correction)==inputs[str(correction)]:
            row=json.loads(correction.read_text())
            path=row.get('actual_parent_bundle',row['raw_estimates_retained'])
            bundle_hash=row['actual_parent_bundle_sha256']
            motion_hash=row['actual_parent_motion_sha256']
            geometry_hash=row['actual_parent_geometry_sha256']
        elif str(rebase) in inputs and digest(rebase)==inputs[str(rebase)]:
            row=json.loads(rebase.read_text())
            if not (row['hands_preserved'] and row['source_clock_preserved']):
                return False
            path=row['previous_bundle']
            bundle_hash=row.get('previous_bundle_sha256')
            motion_hash=row['previous_motion_sha256']
            geometry_hash=row['previous_geometry_sha256']
        else:
            return False
        parent=Path(path).resolve()
        if bundle_hash is not None and digest(parent)!=bundle_hash:
            return False
        adapter=load_source(parent.parent)
        if (digest(adapter.motion_path),digest(adapter.geometry_path))!=(motion_hash,geometry_hash):
            return False
    return False


def retained_owner_state(files, plan):
    """Resolve the successive hand owner's state and its witnessed diagnosis."""
    state = json.loads(files['retained_hand_state'].read_text())
    session = json.loads(files['hand_session'].read_text())
    request = json.loads(files['diagnosis'].read_text())
    hand_work = files['hand_session'].parents[1]
    status = session.get('status')
    if status == 'estimate_correction':
        if (files['diagnosis'].name != 'ESTIMATE_EVIDENCE.json'
                or request.get('owner') not in ('estimated_object_pose','source_frame_conversion')):
            raise ValueError('The local estimate has no matching evidence.')
    elif status != 'upstream_repair_required':
        raise ValueError('Unknown retained observation state')
    if (files['diagnosis'].parent != hand_work or files['retained_hand_state'].parent != hand_work
            or (session.get('value') or {}).get('state') != status
            or not request.get('evidence_packet')):
        raise ValueError('A successful same-role diagnosis and sealed received images are required')
    bundle = Path(state['bundle'])
    adapter = load_source(bundle if bundle.is_dir() else bundle.parent)
    expected = (digest(adapter.motion_path), digest(adapter.geometry_path))
    if expected != (request.get('motion_sha256'), request.get('geometry_sha256')) or expected != (
            state.get('motion_sha256'), state.get('geometry_sha256')):
        raise ValueError('The repair diagnosis is stale for its retained source arrays')
    if not _inherits_handoff(adapter, plan['prelude_handoff'], Path(plan['manifest']).resolve()):
        raise ValueError('The retained candidate uses another source')
    if adapter.record.get('prelude_scene_operation_revision') != plan.get('prelude_scene_operation_revision'):
        raise ValueError('The retained candidate uses another scene or operation revision')
    parent = Path(state['prepared']).resolve()
    if digest(parent/'model.mjb') != digest(adapter.scene/'model.mjb'):
        raise ValueError('Retained hand state and prepared contact model disagree')
    return dict(parent=parent, adapter=adapter, estimate_evidence=request, hand_work=str(hand_work))


def scene_guidance_root(original, source, prepared):
    """Keep the original source estimates across an authorized native scene rebase."""
    from .trajectory_lineage import Lineage, capture_source

    original = Path(original)
    if (original/'SCENE_EPOCH.json').is_file():
        previous = json.loads((original/'SCENE_EPOCH.json').read_text())
        original = Path(previous['original_guidance'])
        if digest(original/'ORIGINAL.json') != previous['original_lineage_sha256']:
            raise ValueError('Scene epoch no longer binds the first native reference')
    line = Lineage(original)
    if not line.manifest.is_file():
        return original
    native = line.inspect()
    model_sha = digest(Path(prepared)/'model.mjb')
    if native['identity']['hand_identity']['model_sha256'] == model_sha:
        return original
    estimates = capture_source(original, source)
    root = original/'scene_epochs'/model_sha
    root.mkdir(parents=True, exist_ok=True)
    files = {'SOURCE_ESTIMATE.json': digest(original/'SOURCE_ESTIMATE.json'),
             **estimates['snapshot_sha256']}
    receipt = dict(original_guidance=str(original.resolve()), original_native_sha256=native['reference_sha256'],
                   original_lineage_sha256=digest(line.manifest), current_model_sha256=model_sha,
                   first_source_snapshots=files,
                   authority='first native proposal in the revised scene; original source estimates retained')
    for name, signature in files.items():
        target = root/name
        if not target.is_file():
            shutil.copy2(original/name, target)
        if digest(target) != signature:
            raise ValueError('Rebased scene lost its first source estimates')
    path = root/'SCENE_EPOCH.json'
    if path.is_file() and json.loads(path.read_text()) != receipt:
        raise ValueError('Rebased guidance belongs to another source or scene')
    if not path.exists():
        dump(path, receipt)
    return root


def restore_owner_repair(binding, plan, stages, output):
    def read(path):
        return json.loads(path.read_text())

    path = Path(binding['path']).resolve()
    if digest(path)!=binding['sha256']:
        raise ValueError('Retained owner repair binding changed')
    saved = read(path)
    if saved.get('prelude_handoff')!=plan['prelude_handoff']:
        raise ValueError('Return to the same Prelude handoff for this owner repair')
    required = ('request', 'hand_session', 'diagnosis', 'retained_hand_state')
    files = {}
    for key in required:
        item = saved[key]
        file = Path(item['path']).resolve()
        if digest(file)!=item['sha256']:
            raise ValueError('Retained owner repair changed: '+key)
        files[key]=file
    restored = retained_owner_state(files, plan)
    adapter, parent = restored['adapter'], restored['parent']
    if guidance := saved.get('original_native_guidance'):
        first = Path(guidance['path'])
        if first.name != 'ORIGINAL.json' or digest(first) != guidance['sha256']:
            raise ValueError('Retained native guidance changed')
        adapter.original_guidance_root = scene_guidance_root(first.parent, adapter, parent)
    scene = read(files['request'])['scene_handle']
    scene_sha = digest(adapter.observed_scene)
    if scene not in stages:
        compiled = read(parent/'OBSERVED_SCENE_BINDING.json')
        if (not re.fullmatch(r'scene_[0-9]{3,}', scene)
                or adapter.record['observed_scene_sha256'] != scene_sha
                or compiled['observed_scene_sha256'] != scene_sha
                or compiled['model_sha256'] != digest(parent/'model.mjb')):
            raise ValueError('Retain only the exact agent-registered scene carried by the current compiled reference')
        stages[scene] = adapter.observed_scene
    elif scene_sha != digest(stages[scene]):
        raise ValueError('Retained owner repair belongs to a different prepared scene')
    folder = Path(output)/'candidates'/'candidate_000'
    if folder.exists():
        if (digest(folder/'REQUEST.json') != digest(files['request'])
                or not (folder/'inputs').is_symlink() or (folder/'inputs').resolve() != adapter.bundle
                or not (folder/'prepared').is_symlink() or (folder/'prepared').resolve() != parent):
            raise ValueError('Retained owner preparation no longer matches its sealed handoff')
    else:
        folder.mkdir(parents=True)
        shutil.copy2(files['request'], folder/'REQUEST.json')
        (folder/'inputs').symlink_to(adapter.bundle,target_is_directory=True)
        (folder/'prepared').symlink_to(parent,target_is_directory=True)
    return dict(restored, folder=folder, scene_handle=scene, upstream_revision=0, grounding_pending=True)
