"""Reuse a measured pose and visual when USDCraft patches only native collisions."""

from copy import deepcopy
from tempfile import TemporaryDirectory
from hashlib import sha256
from pathlib import Path

from agent_retarget.scene_init.retained_visual_collision import compose
from .prelude_delivery import bind, dump, read
from .program import ToolFeedbackError


def registered_asset(work, registration):
    row = work.registrations[registration]
    packet = read({key: row[key] for key in ('path', 'sha256')})
    selected = packet['selected']
    if selected is None:
        raise ToolFeedbackError('Choose a successfully fitted registration for the asset.')
    fitted = packet['objects'][selected]
    asset_id = fitted.get('asset_provenance', {}).get('original_asset_id')
    asset = work.assets.get(asset_id, {})
    if (not fitted.get('registration_accepted') or fitted.get('template_shape_estimate')
            or not asset.get('usdcraft_native') or not asset.get('entity_id')
            or fitted['mesh_sha256'] != asset['mesh_sha256']):
        raise ToolFeedbackError('Choose a registered metric USDCraft asset for the same observed object.')
    return row, packet, fitted, asset


def visual_fitting_asset(work, asset_id):
    """Read the promoted revision's own visual in the same root frame as its native asset."""
    from .prelude_usdcraft import export_tracking_mesh

    asset = work.assets[asset_id]
    if asset.get('template_only') and asset.get('asset_namespace') == 'signed_prelude_templates':
        native = asset.get('usdcraft_native', {})
        paths = {asset['mesh_path'], *native.get('input_sha256', {})}
        if native.get('path'):
            paths.add(native['path'])
        if any(not Path(path).is_file() for path in paths):
            raise ToolFeedbackError('The retained optional library template has unavailable files. '
                                    'Use query_assets for an available equivalent or the current authored asset.')
    if not asset.get('collision_only_parent') or not asset_id.startswith('usdcraft_mesh_'):
        return asset
    folder = work.root / asset_id
    publication = bind(folder / 'RESULT.json')
    result = read(publication)
    urdf = result['compiled_urdf']
    if (result['candidate_handle'] != asset_id
            or result['compiled_sha256'][urdf] != asset['compiled_sha256']
            or bind(urdf)['sha256'] != asset['compiled_sha256']
            or bind(asset['usdcraft_native']['path'])['sha256'] != asset['usdcraft_native']['sha256']):
        raise ValueError('The authored registration candidate differs from its promoted compile.')
    visual_record = folder / 'REGISTRATION_VISUAL.json'
    mesh = folder / 'registration_visual.obj'
    if visual_record.is_file():
        frozen = read(bind(visual_record))
        if (frozen['publication'] != publication or frozen['mesh'] != bind(mesh)
                or any(bind(item['path']) != item for item in frozen['dependencies'])):
            raise ValueError('The retained visual fitting inputs changed.')
    else:
        with TemporaryDirectory(dir=folder, prefix='visual_fit_') as temp:
            exported = Path(temp) / 'visual.obj'
            dependencies = [bind(path) for path in export_tracking_mesh(Path(urdf), exported)]
            if any(result['compiled_sha256'].get(item['path']) != item['sha256'] for item in dependencies):
                raise ValueError('The authored visual uses an unverified compiled dependency.')
            exported.replace(mesh)
        frozen = dict(publication=publication, mesh=bind(mesh), dependencies=dependencies)
        dump(visual_record, frozen)
    fitted = dict(asset, mesh_path=str(mesh), mesh_sha256=frozen['mesh']['sha256'])
    work.assets[asset_id] = fitted
    return fitted


def retain_registration(work, entity, previous, handles):
    if previous not in work.registrations or len(handles) != 1 or handles[0] not in work.assets:
        raise ToolFeedbackError('Use one authored asset handle and the verified prior registration handle.')
    row, packet, fitted, old = registered_asset(work, previous)
    (new,) = (work.assets[h] for h in handles)
    if (entity not in (row['entity_handle'], old['entity_id']) or new.get('entity_id') != old['entity_id']
            or not new.get('usdcraft_native')
            or new.get('collision_only_parent', row['sha256']) != row['sha256']):
        raise ToolFeedbackError(
            f'Use the registered entity {row["entity_handle"]!r} (author ID {old["entity_id"]!r}) '
            'and a patch authored for this exact parent registration.')
    entity = row['entity_handle']
    old_native, authored = old['usdcraft_native'], new['usdcraft_native']
    if old_native['sha256'] == authored['sha256']:
        return dict(registration_handle=previous, reused=True, selected=packet['selected'])
    key = sha256((row['sha256'] + authored['sha256']).encode()).hexdigest()[:20]
    handle, asset_id = 'registration_collision_'+key, 'usdcraft_collision_'+key
    if handle in work.registrations:
        saved = work.registrations[handle]
        read({name: saved[name] for name in ('path', 'sha256')})
        return dict(registration_handle=handle, reused=True, selected=0, retained_visual_registration=previous)

    folder = work.root/handle
    try:
        native = compose(old_native, authored, folder/'native')
    except (ValueError, KeyError) as exc:
        raise ToolFeedbackError(f'Cannot apply a collision-only update: {exc} Retain the old placement and ask USDCraft to preserve the approved body frame, or use an authored asset with a matching new visual registration.') from exc
    # Keep the original mesh provenance used by registration. The new native
    # record gives the compiler the revised colliders and original visual.
    candidate = deepcopy(fitted)
    candidate['asset_id'] = asset_id
    candidate['asset_provenance']['original_asset_id'] = asset_id
    target = folder/'fit/REGISTRATION.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    dump(target, dict(packet, objects=[candidate], selected=0,
                      collision_only_reuse=dict(original_registration=row['sha256'],
                                                new_native=native['sha256'])))
    work.assets[asset_id] = dict(old, asset_id=asset_id, usdcraft_native=native,
                                 compiled_sha256=new['compiled_sha256'])
    if new.get('published_author_code'):
        work.assets[asset_id]['published_author_code'] = new['published_author_code']
    work.registrations[handle] = dict(row, **bind(target))
    work.save()
    return dict(registration_handle=handle, entity_handle=entity, selected=0, reused=False,
                retained_visual_registration=previous, initial_transform_world=candidate['initial_transform_world'],
                original_visual_sha256=old['mesh_sha256'], native_sha256=native['sha256'],
                physical_task_success=None)


def published_generation_parent(work, asset):
    from .prelude_usdcraft import USDCraftGeneration, generation_response

    generation = Path(asset['mesh_path']).parent
    binding = generation/'COMPILED_BINDING.json'
    binding_ref = bind(binding)
    publication = read(binding_ref)
    author_path = generation/'author.json'
    if not author_path.is_file() and (generation/'REUSE.json').is_file():
        retained = read(bind(generation/'REUSE.json'))
        origin = generation.parent/'author.json'
        if (Path(retained['outputs']['mesh']) != Path(asset['mesh_path'])
                or Path(retained['outputs']['binding']) != binding
                or retained['input_sha256'].get(str(binding)) != binding_ref['sha256']
                or retained['original_author_sha256'] != bind(origin)['sha256']):
            raise ValueError('Recovered Generation does not match its original authored publication')
        author_path = origin
    worker = USDCraftGeneration(**work.cfg['usdcraft_generation'])
    author = generation_response(author_path, worker.checkout, worker.provider)
    header = Path(author['record_dir'])/'record.json'
    return _published_code(header, publication['input_sha256'].get(str(header)))


def request_patch(work, object_id, registration, image_handle, up_axis, front_axis, reason, *, repair_scope=None, measurement=None):
    """Ask USDCraft to amend its own published asset using the source evidence."""
    from agent_retarget.common import verified_digest
    from .functional_pair_author import PROFILE
    from .prelude_semantic_handoff import SourceOperation
    from .scene_work_order_routes import InterruptedSceneAuthor, reconstruct_object

    work.verify()
    if registration not in work.registrations:
        raise ToolFeedbackError('Choose a registered asset from this scene.')
    row, _, fitted, asset = registered_asset(work, registration)
    if object_id != asset['entity_id']:
        raise ToolFeedbackError(f'Use the registered source-card object ID {asset["entity_id"]!r}.')
    original = {r['image_handle']: r for r in work.observations.image_records()}
    original.update({key: value['record'] for key, value in work.images.items()
                     if value['record'].get('kind') == 'original_calibrated_scene_view'})
    if image_handle not in original or (image_handle not in work.seen()
                                        and image_handle not in work.received_originals(original)):
        raise ToolFeedbackError('Cite an original image received by this Prelude session.')
    image, = work.image_paths([image_handle])
    if verified_digest(image) != original[image_handle]['image_sha256']:
        raise ValueError('The source RGB receipt changed.')
    operation = SourceOperation(work.plan['source_task_card'], work.plan['manifest'])
    setup = operation.card.get('scene_setup') or {}
    relations = [r for r in (*setup.get('relations', ()), *setup.get('attachment_sites', ()))
                 if object_id in (r['subject'], r['reference'])]
    partners = sorted({r[key] for r in relations for key in ('subject','reference')} - {object_id})
    files = {'pair/source_card.json': operation.binding,
             'pair/registration.json': {key:row[key] for key in ('path','sha256')}}
    for i, name in enumerate(partners):
        if name in work.source.meshes:
            path = Path(work.source.meshes[name])
            files[f'pair/partner_{i:02d}{path.suffix}'] = bind(path)
    code = asset.get('published_author_code')
    if code is None:
        # Older Generation handles carry the sealed compiler publication in
        # their own per-asset directory instead of storing the code reference.
        code = published_generation_parent(work, asset)
    read_code = bind(code['path'])
    if read_code != code:
        raise ValueError('The published USDCraft model source changed.')
    files['pair/parent_model.py'] = code
    if measurement is not None:
        if bind(measurement['path'])!=measurement:raise ValueError('Repair measurement changed.')
        files['pair/installed_measurement'+Path(measurement['path']).suffix.lower()]=measurement
    context = dict(order=operation.binding, source=work.source.original_source_id, target=object_id,
                   profile=PROFILE, files=files, notes=dict(
                       relationships=relations, co_operating_source_ids=partners,
                       original_registered_pose=fitted['initial_transform_world'],
                       source_observation=original[image_handle],
                       parent_registration=registration,
                       defect_and_expected_function=reason))
    if measurement is not None:
        context['notes']['installed_measurement']='pair/installed_measurement'+Path(measurement['path']).suffix.lower()
    config = {**work.cfg['usdcraft_generation'],
              'command': [str(Path(__file__).resolve().parents[3]/'usdcraft_pair_provider')]}
    requirement = ('Revise the supplied published model for the specified function. Preserve the metric body frame, '
                   'material, placement and already usable surfaces except for the changes explicitly requested. '
                   'Export the native root as BaseMode.FLOATING; '
                   'the registered scene installer fixes the root for a stationary support. This export flag '
                   'does not ask for any additional movable component. If the defect is physical only, change the '
                   f'working collision surfaces. Source observation and requested repair: {reason}')
    if repair_scope=='collision_only':
        from .functional_pair_author import COLLISION_AUTHORING
        requirement += ' ' + COLLISION_AUTHORING
    try:
        result = reconstruct_object(Path(asset['mesh_path']), Path(image), object_id=object_id,
                                    requirement=requirement, up_axis=up_axis, front_axis=front_axis,
                                    config=config, workspace=work.root, functional_context=context)
    except InterruptedSceneAuthor as exc:
        return dict(status='author_interrupted', author_handle=exc.handle, checkpoint=exc.receipt)
    return _publish_patch(work, asset, row, registration, result)


def resume_patch(work, interrupted, original, reason):
    from agent_retarget.common import verified_digest
    from .author_continuation import resume_validated_author
    from .scene_work_order_routes import InterruptedSceneAuthor, reconstruct_object

    previous = original['functional_context']
    registration = previous['notes']['parent_registration']
    row, _, _, asset = registered_asset(work, registration)
    if (interrupted['source'] != work.source.original_source_id or interrupted['target'] != asset['entity_id']
            or previous['files']['pair/registration.json']['sha256'] != row['sha256']
            or asset['mesh_sha256'] != original['released_mesh_sha256']
            or verified_digest(original['source_image']) != original['source_image_sha256']):
        raise ValueError('The interrupted author belongs to different registered work.')
    context = resume_validated_author(interrupted['failed_author'])
    context['notes']['resume_reason'] = reason
    config = {**work.cfg['usdcraft_generation'],
              'command': [str(Path(__file__).resolve().parents[3]/'usdcraft_pair_provider')]}
    try:
        result = reconstruct_object(Path(asset['mesh_path']), Path(original['source_image']),
                                    object_id=asset['entity_id'], requirement=original['requirement'],
                                    up_axis=original['up_axis'], front_axis=original['front_axis'],
                                    config=config, workspace=work.root, functional_context=context)
    except InterruptedSceneAuthor as exc:
        return dict(status='author_interrupted', author_handle=exc.handle, checkpoint=exc.receipt)
    return _publish_patch(work, asset, row, registration, result)


def _publish_patch(work, asset, row, registration, result):
    from agent_retarget.scene_init.usdcraft_native import materialize

    ref = result['compiled_sha256']
    urdf = result['compiled_urdf']
    handle = result['candidate_handle']
    if handle not in work.assets:
        native = materialize(urdf, ref, work.root/handle/'native')
        record = Path(result['compile_record'])/'record.json'
        work.assets[handle] = dict(asset, asset_id=handle, usdcraft_native=native, compiled_sha256=ref[urdf],
                                   published_author_code=_published_code(record, ref.get(str(record))),
                                   collision_only_parent=row['sha256'])
        work.save()
    return dict(asset_handle=handle, entity_id=asset['entity_id'], parent_registration=registration,
                next_tool='register_scene_background', compiled_sha256=ref[urdf])


def installed_author_source(provenance):
    order = provenance.get('order')
    hashes = provenance.get('native', {}).get('input_sha256', {})
    if not order or not hashes:
        return None
    read(order)
    for receipt in sorted(Path(order['path']).parent.glob('usdcraft_mesh_*/RESULT.json')):
        result = read(bind(receipt))
        compiled = result['compiled_urdf']
        if not hashes.get(compiled) or hashes[compiled] != result['compiled_sha256'][compiled]:
            continue
        if bind(Path(compiled))['sha256'] != hashes[compiled]:
            raise ValueError('The author publication does not match the installed asset.')
        header = Path(result['compile_record'])/'record.json'
        return _published_code(header, result['compiled_sha256'][str(header)])
    return None


def _published_code(header, signature):
    record = read(dict(path=str(header), sha256=signature))
    source = (header.parent/record['artifacts']['model_py']).resolve(strict=True)
    ref = bind(source)
    if not source.is_relative_to(Path(header.parent).resolve()) or ref['sha256'] != record['hashes']['model_py_sha256']:
        raise ValueError('USDCraft source code does not match its published record.')
    return ref
