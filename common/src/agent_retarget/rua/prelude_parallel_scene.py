"""Prepare a real released scene for the Prelude workbench during semantic authoring."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np

from agent_retarget.case_phase_timing import timed
from agent_retarget.scene_init.assets import NativeInitialPoseMismatch, asset_inventory
from .prelude_delivery import bind, dump, read


def inputs(raw, settings):
    with np.load(raw['motion'], allow_pickle=False) as source:
        motion = dict(source)
    with np.load(raw['geometry'], allow_pickle=False) as source:
        geometry = dict(source)
    context = json.loads(Path(raw['context']).read_bytes())
    meshes = {uid: Path(path) for uid, path in raw['meshes'].items()}
    topology = raw['topology']
    reuse = {}
    if settings.get('prelude_mainline_v1'):
        from .prelude_component_library import retained_native

        topology, reuse = retained_native(topology, SimpleNamespace(context=context, motion=motion, meshes=meshes))
    return motion, geometry, context, meshes, topology, reuse


@timed('prelude.parallel_released_scene')
def prepare(raw, raw_binding, settings, root, loaded=None):
    """Expose only validated released geometry. An unresolved joint remains an author job."""
    from .prelude_oakink_compile import finish_source

    root = Path(root)
    receipt = root/'PREVIEW.json'
    if receipt.exists():
        saved = read(bind(receipt))
        if saved['raw'] != raw_binding:
            raise ValueError('Retained scene preview has different original inputs')
        return saved
    root.mkdir(parents=True, exist_ok=True)
    motion, geometry, context, meshes, topology, reuse = loaded if loaded is not None else inputs(raw, settings)
    ids = list(map(str, motion['object_ids']))
    ready = asset_inventory(context, ids, topology)
    if pending := [row['asset_id'] for row in ready if not row['ready']]:
        saved = dict(raw=raw_binding, available=False, unresolved_source_assets=pending)
    else:
        args = SimpleNamespace(robot=None, cache=Path(settings['cache']),
                               read_only_caches=settings['read_only_caches'], registry=None,
                               topology=None, collision_proxy=None)
        original = json.loads(Path(raw['original_inputs']['ORIGINAL_ASSETS.json']).read_bytes())
        try:
            descriptor = finish_source(root, raw['source_id'], args, motion, context, geometry,
                                       ids, meshes, original, topology,
                                       input_root=Path(raw['motion']).parent, scene_only=True)
        except NativeInitialPoseMismatch as failure:
            saved = dict(raw=raw_binding, available=False, installed_counterexample=failure.diagnostic)
        else:
            saved = dict(raw=raw_binding, available=True, provided=bind(descriptor),
                         topology=topology, reused=bool(reuse.get('installed_inputs')),
                         purpose='Released scene for task-local workbench checks. Requires final source and physical signoff.')
    dump(receipt, saved)
    return saved


def mount_preview(root):
    path = Path(root)/'PREVIEW.json'
    if not path.exists():
        return {}
    preview = read(bind(path))
    result = {'released_scene_preview.json': bind(path)}
    if preview['available']:
        descriptor = read(preview['provided'])
        scene = Path(descriptor['scene'])
        for name in ('model.mjb', 'INITIALIZATION.npz', 'BINDINGS.json', 'ASSETS.json'):
            p = scene/name
            ref = bind(p)
            if descriptor['input_sha256'][ref['path']] != ref['sha256']:
                raise ValueError('Released scene preview changed')
            result['released_'+name] = ref
    return result


def promotable(preview, topology, operation, meshes, cache):
    """Keep the same binary when the final scene requirements select the same asset route."""
    from agent_retarget.scene_init.assets import asset_inventory
    from agent_retarget.scene_init.functional_collision import cached_convex, rigid_solid_members

    if not preview['available'] or preview['topology'] != topology:
        return None
    descriptor = read(preview['provided'])
    context = json.loads(Path(descriptor['context']).read_bytes())
    present = asset_inventory(context, list(meshes), topology)
    installed_native = {uid for group in present if group.get('model_path') for uid in group['parts']}
    for uid, recipe in rigid_solid_members(operation).items():
        if uid not in installed_native and cached_convex(meshes[uid], cache, approximate=recipe['approximate']):
            return None
    return Path(preview['provided']['path'])


def author_first_assembly(plan, raw, work, loaded, proposal):
    """An evidence-ready draft can start its existing USDCraft author route before the card."""
    from .prelude_oakink_raw import author_groups
    from .prelude_parallel_orders import sourced_assembly_orders
    from .program import ToolFeedbackError

    motion, _, context, meshes, topology, _ = loaded
    source = SimpleNamespace(meshes=meshes, context=context, motion=motion,
                             original_source_id=raw['source_id'], sample=lambda: motion)
    if not sourced_assembly_orders(proposal, plan, source, topology):
        return None
    folder = work/'parallel_author'
    folder.mkdir(parents=True, exist_ok=True)
    try:
        authored = author_groups(source, None, topology, [], plan, folder, initial_order=proposal)
    except ToolFeedbackError as error:
        dump(folder/'AUTHOR_RETURN.json', dict(order=proposal, detail=str(error)))
        return None
    return authored
