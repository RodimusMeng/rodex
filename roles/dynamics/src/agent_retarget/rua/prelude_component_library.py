"""Find previously qualified source-local assets before opening an author order."""
from pathlib import Path

from .prelude_delivery import bind, read


CATALOGUE = Path(__file__).resolve().parents[3] / 'library/prelude_methods/references/verified-components.json'


def exact_components(meshes):
    if not CATALOGUE.is_file():
        return []
    packet = read(bind(CATALOGUE))
    if packet['schema'] != 'prelude-verified-components-v1':
        raise ValueError('Unknown Prelude component catalogue')
    return [row for row in packet['components'] if row['object_id'] in meshes
            and bind(meshes[row['object_id']])['sha256'] == row['source_mesh_sha256']]


def retained_native(topology, source):
    """Try a single, previously qualified native component through the normal installer."""
    from agent_retarget.scene_init.assets import component_groups

    groups = component_groups(source.context, source.motion['object_ids'])
    output = dict(topology)
    reused = []
    unavailable = []
    for row in exact_components(source.meshes):
        uid = row['object_id']
        if row['kind'] != 'native_asset' or uid in topology or groups.get(uid) != [uid]:
            continue
        try:
            read(row['verified_scene'])
            candidate = read(row['topology'])[uid]
            if (candidate['component_ids'] != [uid] or candidate['root_component_id'] != uid
                    or candidate['kind'] != 'native_mechanism'
                    or set(candidate['body_mapping']) != {uid}):
                raise ValueError('Stored native asset is not this single source component')
            native = candidate['evidence']['native']
            dependencies = {**native['input_sha256'], candidate['model_path']: candidate['model_sha256']}
            for path, wanted in dependencies.items():
                if bind(path)['sha256'] != wanted:
                    raise ValueError(f'Stored asset dependency changed: {path}')
        except (OSError, ValueError, KeyError) as error:
            unavailable.append(dict(object_id=uid, detail=str(error)))
            continue
        output[uid] = candidate
        reused.append(dict(object_id=uid, source_mesh_sha256=row['source_mesh_sha256'],
                           local_asset=bind(candidate['model_path']), donor=row['verified_scene']))
    return output, dict(installed_inputs=reused, unavailable=unavailable,
                        target_scene_functional_signoff=False)
