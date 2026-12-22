"""Grant the same scene author another batch when actual work has advanced."""
from hashlib import sha256
import json
from pathlib import Path

from agent_retarget.common import verified_digest


def _signature(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def placement_identity(work, row):
    """Use the selected asset and pose without registration paths or scores."""
    path = Path(row['path'])
    if verified_digest(path) != row['sha256']:
        raise ValueError('Saved builder registration changed')
    registration = json.loads(path.read_bytes())
    selected = registration.get('selected')
    if type(selected) is not int:
        return None
    placed = registration['objects'][selected]
    if placed.get('registration_accepted') is not True:
        return None
    asset_id = placed.get('asset_provenance', {}).get('original_asset_id')
    native = work.assets.get(asset_id, {}).get('usdcraft_native') or {}
    return (row['entity_handle'], row.get('construction_instance'), placed.get('object_id'),
            placed.get('mesh_sha256'), placed.get('initial_transform_world'),
            placed.get('geometry_scale'), native.get('sha256'))


def evidence(work):
    """Count compiled assets, fitted placements and installed scenes once each."""
    proof = set()
    for row in work.assets.values():
        if row.get('usdcraft_native') or row.get('compiled_sha256'):
            ref = row.get('mesh_path')
            expected = row.get('mesh_sha256')
            if ref and expected and verified_digest(ref) == expected:
                compiled = row.get('compiled_sha256')
                if isinstance(compiled, dict):
                    compiled = sorted(compiled.values())
                proof.add(('authored_asset', _signature((
                    row.get('entity_id'), expected, compiled, (row.get('usdcraft_native') or {}).get('sha256')
                ))))
    for row in work.registrations.values():
        identity = placement_identity(work, row)
        if identity is not None:
            proof.add(('fitted_asset', _signature(identity)))
    for row in work.scenes.values():
        revision = Path(row['revision'])
        if verified_digest(revision) != row['sha256']:
            raise ValueError('Saved installed scene changed')
        data = json.loads(revision.read_bytes())
        if data.get('handoff'):
            handoff = json.loads(Path(data['handoff']).read_bytes())
            model = Path(handoff['prepared'])/'model.mjb'
            pose = model.with_name('INITIALIZATION.npz')
            model_sha, pose_sha = verified_digest(model),verified_digest(pose)
            if all(handoff['input_sha256'].get(str(path)) == sig
                   for path,sig in ((model,model_sha),(pose,pose_sha))):
                proof.add(('installed_scene',_signature((model_sha,pose_sha))))
    return proof


def grant(work, batch_rounds):
    """Renew the host's original builder batch only for unspent progress."""
    before = {tuple(key) for key in work.builder_progress_baseline}
    before.update(tuple(key) for row in work.builder_round_grants for key in row['progress'])
    advanced = sorted(evidence(work) - before)
    if not advanced:
        return None
    result = dict(rounds=batch_rounds, progress=[list(key) for key in advanced])
    work.builder_round_grants.append(result)
    work.save()
    return result
