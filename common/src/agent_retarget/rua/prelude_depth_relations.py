"""Bind portable depth measurements to the current Prelude evidence."""
from agent_retarget.storage_pressure import atomic_npz
from functools import partial

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from agent_retarget.common import dump
from agent_retarget.rgbd import depth_relations
from agent_retarget.rgbd.rgbd_contract import intrinsics_at, load_manifest, read_frame, relative_file, rigid_transform

from .observe import obj
from .prelude import OBJECT, REGION, TEXT, _bind, _read, _verified
from .program import Tool, ToolFeedbackError


def mask_for(region, shape, path=None):
    h, w = shape
    points = np.asarray(region['polygon'], dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.isfinite(points).all() or np.any((points < 0) | (points > 1))):
        raise ValueError('Choose a valid visible surface polygon in original RGB coordinates')
    canvas = Image.new('L', (w, h))
    ImageDraw.Draw(canvas).polygon([tuple(point) for point in points * [w-1, h-1]], fill=255)
    mask = np.asarray(canvas) > 0
    if path is not None:
        with Image.open(path) as image:
            segmented = np.asarray(image.convert('L')) > 0
        if segmented.shape != shape:
            raise ValueError('Segmentation and RGB must share the original pixel grid')
        mask &= segmented
    return mask


def _mask_binding(host, handle, index, object_identity, *, excluded_identity=None):
    from agent_retarget.rgbd.segmentation import observed_mask

    paths = host.perception._resolve(host.perception.masks, handle)
    seen = [row for row in _read(paths['masks'])['objects'] if row['frame_index'] == index]
    if handle.startswith('input_mask_'):
        seen = [row for row in seen if row['handle'] == handle.removeprefix('input_mask_')]
    if (len(seen) != 1 or seen[0]['handle'] == excluded_identity
            or (object_identity is not None and seen[0]['handle'] != object_identity)):
        raise ValueError('Select the exact-frame segmentation for the identified surface owner')
    checked = observed_mask(host.manifest, paths['seeds'], paths['masks'], seen[0]['handle'])
    return _bind(checked['mask_root'] / checked['initial_mask'])


def _hand_surface(mesh, hands, index, side):
    selected = [row for row in hands['frames'][index]['hands'] if row['side_estimate'] == side]
    if mesh is None or len(selected) != 1:
        return None
    estimate = selected[0]
    vertex_record = estimate.get('mano_vertex_record')
    if (estimate.get('quality', {}).get('state') == 'optimizer_unconverged'
            or vertex_record is None):
        return None
    if (type(vertex_record) is not int or not 0 <= vertex_record < len(mesh['vertices_camera_m'])
            or mesh['frame_index'][vertex_record] != index or mesh['hand_side'][vertex_record] != side):
        raise ValueError('MANO surface does not match the selected original frame and hand')
    return mesh['vertices_camera_m'][vertex_record], mesh['faces']


def _sheet(path, rgb, samples, request, estimate_check):
    canvas = Image.fromarray(rgb)
    annotated = canvas.copy()
    draw = ImageDraw.Draw(annotated)
    for name, color in [('hand', '#42e0ff'), ('object', '#ffd152')]:
        item = samples[name]
        for (u, v), depth, predicted in zip(item['pixels'], item['observed_z_m'], item['estimate_z_m'], strict=True):
            matched = depth is not None and (predicted is not None or not estimate_check)
            fill = color if matched else '#f45e72'
            draw.ellipse((u-2, v-2, u+2, v+2), fill=fill)
    views = [ImageOps.contain(image, (720, 540)) for image in (canvas, annotated)]
    sep = 6
    sheet = Image.new('RGB', (sum(view.width for view in views) + sep, views[0].height + 29), '#152332')
    sheet.paste(views[0], (0, 0))
    sheet.paste(views[1], (views[0].width + sep, 0))
    ImageDraw.Draw(sheet).text((6, views[0].height + 6),
        f'Source frame {request["frame_index"]} | hand: cyan | object: yellow | unmatched: red', fill='white')
    sheet.save(path)
    return _bind(path)


def inspect(host, paths, requests, side, object_id, edge_pixels, depth_candidate, phase_id=None):
    from agent_retarget.rgbd.object_tracks import load as load_objects
    from agent_retarget.rgbd.segmentation import observed_seed_indices

    metric = host.perception.metric_manifest()
    inputs = {key: _bind(path) for key, path in paths.items() if key in ('hands', 'objects', 'mano_mesh')}
    if depth_candidate is not None:
        receipt = host.root/'depth_revisions'/depth_candidate/'REVIEW.json'
        if not receipt.is_file():
            raise ValueError('Select a completed depth revision candidate')
        review = _read(receipt)
        if review['before'] != _bind(metric):
            raise ValueError('The depth candidate was proposed against another registered version')
        for path, signature in review['files'].items():
            _verified(dict(path=path, sha256=signature))
        metric = _verified(review['metric'])
        inputs['depth_candidate'] = _bind(receipt)
    data = load_manifest(metric)
    inputs['metric'] = _bind(metric)
    inputs['source'] = host.source
    _verified(host.source)
    hands = _read(paths['hands']) if paths else None
    objects, object_inputs = load_objects(paths['objects'], metric) if paths else ({}, {})
    clock = [frame['source_time_s'] for frame in data['frames']]
    for track in (hands, objects):
        if not track:
            continue
        if len(track['frames']) != len(clock) or not np.allclose(
                [row['source_time_s'] for row in track['frames']], clock, rtol=0, atol=1e-9):
            raise ValueError('Hand, object and depth must use the same original clock')
    asset = next((item for item in data['object_assets'] if item['object_id'] == object_id), None)
    if paths and asset is None:
        raise ValueError('Select a declared object asset ID')
    if paths:
        asset_path = relative_file(metric.parent, asset['mesh'])
        inputs['asset'] = _bind(asset_path)
    inputs['object_dependencies'] = [_bind(path) for path in sorted(object_inputs)]
    object_identity = objects.get('object_handles', {}).get(object_id)
    if not object_identity:
        object_identity = (objects.get('initial_mask_provenance') or {}).get('object_handle')
    selections = []
    original = _read(host.manifest)
    for request in requests:
        index = request['frame_index']
        if type(index) is not int or not 0 <= index < len(clock):
            raise ValueError('Choose a valid original source frame')
        rgb = _bind(relative_file(metric.parent, data['frames'][index]['rgb']))
        raw_rgb = _bind(relative_file(host.manifest.parent, original['frames'][index]['rgb']))
        if rgb['sha256'] != raw_rgb['sha256']:
            raise ValueError('Metric RGB bytes differ from the original source frame')
        if index not in observed_seed_indices(host.seen.values(), {index: raw_rgb['sha256']}):
            raise ValueError('Receive the original RGB before selecting visible surface patches')
        mask_paths = {}
        for key in ('hand', 'object'):
            if handle := request[key].get('mask_handle'):
                mask_paths[key] = _mask_binding(host, handle, index, object_identity if key == 'object' else None,
                                               excluded_identity=object_identity if key == 'hand' else None)
        depth = _bind(relative_file(metric.parent, data['frames'][index]['depth']))
        selections.append(dict(rgb=rgb, raw_rgb=raw_rgb, depth=depth, masks=mask_paths))
    config = dict(inputs=inputs, selections=selections, requests=requests, side=side,
                  object_id=object_id, edge_pixels=edge_pixels)
    if phase_id is not None:
        operation=getattr(host,'source_operation',None)
        if operation is None:
            raise ValueError('This input has no reviewed source operation card')
        config['source_operation']=operation.request(phase_id,'depth',frames=[r['frame_index'] for r in requests])
        inputs['source_task_card']=operation.binding
    key = host._record('depth_relation_request', config)
    folder = host.root/'depth_relations'/key
    report_path = folder/'REPORT.json'
    if (folder/'RECEIPT.json').is_file():
        return key, verified_report(host, key)

    mesh = None
    if paths:
        import trimesh
        mesh = trimesh.load(asset_path, force='mesh')
    hand_mesh = None
    if 'mano_mesh' in inputs:
        with np.load(_verified(inputs['mano_mesh']), allow_pickle=False) as archive:
            hand_mesh = {name: archive[name] for name in ('vertices_camera_m', 'faces', 'frame_index', 'hand_side')}
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, (request, selection) in enumerate(zip(requests, selections, strict=True)):
        index = request['frame_index']
        rgb, depth = read_frame(metric, data, index)
        masks = [mask_for(request[name], depth.shape, _verified(selection['masks'][name])
                         if name in selection['masks'] else None) for name in ('hand', 'object')]
        hand = _hand_surface(hand_mesh, hands, index, side) if paths else None
        estimates = [row for row in objects['frames'][index]['object_estimates']
                     if row['object_id'] == object_id] if paths else []
        body = None
        if len(estimates) == 1:
            pose = rigid_transform(estimates[0]['T_camera_object'])
            body = (mesh.vertices @ pose[:3, :3].T + pose[:3, 3], mesh.faces)
        intrinsics = intrinsics_at(data, index)
        samples = depth_relations.measure(depth, intrinsics, *masks, hand, body,
                                          edge_pixels=edge_pixels)
        image = _sheet(folder/f'patches_{number:02d}.jpg', rgb, samples, request, estimate_check=bool(paths))
        rows.append(dict(request=request, source_time_s=clock[index], depth_source=data['frames'][index]['depth_source'],
            summary=depth_relations.summarize(samples), samples=samples, image=image,
            intrinsics=intrinsics.tolist(),
            geometry_available=dict(hand=hand is not None, object=body is not None)))
    report = dict(config=config, rows=rows)
    dump(report_path, report)
    dump(folder/'RECEIPT.json', _bind(report_path))
    return key, report


def verified_report(host, key):
    folder = host.root/'depth_relations'/key
    receipt = folder/'RECEIPT.json'
    if not receipt.is_file():
        raise ValueError('Select a completed depth relation review')
    path = _verified(_read(receipt))
    if path != (folder/'REPORT.json').resolve():
        raise ValueError('Depth relation receipt points outside the requested review')
    report = _read(path)
    if host._record('depth_relation_request', report['config']) != key:
        raise ValueError('Depth relation request changed')
    cfg = report['config']
    for field, entry in cfg['inputs'].items():
        for record in entry if field == 'object_dependencies' else [entry]:
            _verified(record)
    for selection in cfg['selections']:
        for record in [selection['rgb'], selection['raw_rgb'], selection['depth'], *selection['masks'].values()]:
            _verified(record)
    for row in report['rows']:
        _verified(row['image'])
    return report


def compare_reports(before, after):
    first, second = before['config'], after['config']
    shared = ('requests', 'side', 'object_id', 'edge_pixels')
    observed = lambda cfg: [(item['raw_rgb']['sha256'], item['masks']) for item in cfg['selections']]
    if (any(first[name] != second[name] for name in shared)
            or first.get('source_operation') != second.get('source_operation')
            or first['inputs']['source'] != second['inputs']['source'] or observed(first) != observed(second)):
        raise ValueError('Compare the same versioned source phase, frames, surface selections and masks')
    return [dict(request=a['request'], calibration_changed=a['intrinsics'] != b['intrinsics'],
                 depth_file_changed=old['depth']['sha256'] != new['depth']['sha256'],
                 **depth_relations.compare(a['samples'], b['samples']))
            for a, b, old, new in zip(before['rows'], after['rows'],
                                      first['selections'], second['selections'], strict=True)]


def inspect_depth_relation(host, hand_handle, object_handle, object_id, side, requests, edge_pixels=1,
                           depth_candidate=None, phase_id=None):
    if (hand_handle is None) != (object_handle is None) or (hand_handle and depth_candidate):
        raise ToolFeedbackError('Use both current estimate handles, or inspect depth alone before selecting a candidate')
    paths = host.perception.resolve(hand_handle, object_handle) if hand_handle is not None else {}
    try:
        key, result = inspect(host, paths, requests, side, object_id, edge_pixels, depth_candidate, phase_id)
    except ValueError as exc:
        raise ToolFeedbackError(str(exc)) from exc
    rows = []
    for i, row in enumerate(result['rows']):
        frame = row['request']['frame_index']
        record = dict(image_handle=f'depth_relation_{key}_{i}', kind='prelude_joint_depth',
                      image_sha256=row['image']['sha256'], frame_index=frame,
                      source_time_s=row['source_time_s'])
        host._publish_image(_verified(row['image']), record)
        rows.append({field: value for field, value in row.items() if field not in ('samples', 'image')}
                    | {'image': record})
    operation={key:result['config'][key] for key in ('source_operation',) if key in result['config']}
    return dict(review_handle=key, side=side, object_id=object_id, rows=rows, **operation,
                authority='Visible patch consistency on the registered grid. Estimated depth can be biased.')


def compare_depth_relations(host, before, after):
    try:
        original = verified_report(host, before)
        candidate = verified_report(host, after)
        for key, report in ((before, original), (after, candidate)):
            if not all(f'depth_relation_{key}_{i}' in host.received_handles for i in range(len(report['rows']))):
                raise ValueError('Receive the sample overlays for both versions before comparing')
        rows = compare_reports(original, candidate)
    except ValueError as exc:
        raise ToolFeedbackError(str(exc)) from exc
    result = dict(before=before, after=after, rows=rows,
                  authority='Common source rays. A changed depth reference needs independent corroboration.')
    if 'source_operation' in original['config']:
        result['source_operation']=original['config']['source_operation']
    return dict(comparison=host._record('depth_relation_comparison', result), **result)


def _check_review_binding(host, report, paths):
    expected = dict(source=host.source, metric=_bind(host.perception.metric_manifest()),
                    **{name:_bind(paths[name]) for name in ('hands','objects','mano_mesh')})
    if any(report['config']['inputs'].get(name) != value for name,value in expected.items()):
        raise ValueError('Inspect both current estimates on the selected RGB-D before aligning')


def propose_joint_alignment(host, hand_handle, object_handle, review_handle, owners, limit_m):
    from agent_retarget.rgbd.joint_depth_alignment import check_comparison, fit_offsets, ray_translation
    from agent_retarget.rgbd.object_tracks import load, translate_window
    import trimesh

    try:
        paths = host.perception.resolve(hand_handle, object_handle)
        if 'mano_mesh' not in paths:
            raise ValueError('Use WiLoR estimates with a bound visible hand mesh')
        prior = verified_report(host, review_handle)
        _check_review_binding(host, prior, paths)
        cfg = prior['config']
        rows = prior['rows']
        if not all(f'depth_relation_{review_handle}_{i}' in host.received_handles for i in range(len(rows))):
            raise ValueError('Receive the original sample overlays before proposing a correction')
        frames = [row['request']['frame_index'] for row in rows]
        if len(frames) < 3 or frames != list(range(frames[0],frames[-1]+1)):
            raise ValueError('Review a contiguous source window with two fixed endpoint frames')
        if not all('hand' in row['masks'] for row in cfg['selections']):
            raise ValueError('Supply observed same-frame hand instance masks for this window')
        metric = host.perception.metric_manifest()
        hands = _read(paths['hands'])
        if hands.get('input_manifest_sha256') != _bind(metric)['sha256'] or hands.get('depth_independent_multiview'):
            raise ValueError('Use directly bound WiLoR estimates for source-camera translation')
        objects,_ = load(paths['objects'],metric)
        shifts = fit_offsets([row['summary'] for row in rows], [row['source_time_s'] for row in rows],
                             owners, limit_m)
        request = dict(before=review_handle, hand_handle=hand_handle, object_handle=object_handle,
                       owners=owners, limit_m=limit_m)
        key = host._record('joint_depth_alignment',request)
        root = host.root/'joint_depth_alignment'/key
        root.mkdir(parents=True,exist_ok=True)
        side, object_id = cfg['side'], cfg['object_id']
        world = rigid_transform(hands['camera']['T_world_camera'])
        with np.load(paths['mano_mesh'],allow_pickle=False) as source:
            mano = {name:source[name] for name in source.files}
        mesh = trimesh.load(_verified(cfg['inputs']['asset']),force='mesh')
        translations = {}
        for index,(hand_dz,object_dz) in zip(frames,shifts,strict=True):
            if hand_dz:
                hand = next(row for row in hands['frames'][index]['hands'] if row['side_estimate']==side)
                vertices = mano['vertices_camera_m'][hand['mano_vertex_record']]
                shift = ray_translation(vertices,hand_dz)
                vertices += shift.astype(vertices.dtype)
                joints = (np.asarray(hand['joints_camera_m'])+shift)
                hand['joints_camera_m'] = joints.tolist()
                hand['joints_world_m'] = (joints@world[:3,:3].T+world[:3,3]).tolist()
                if hand.get('T_world_anatomical_wrist') is not None:
                    wrist = rigid_transform(hand['T_world_anatomical_wrist'])
                    wrist[:3,3] += world[:3,:3]@shift
                    hand['T_world_anatomical_wrist'] = wrist.tolist()
            if object_dz:
                body = next(row for row in objects['frames'][index]['object_estimates'] if row['object_id']==object_id)
                pose = rigid_transform(body['T_camera_object'])
                vertices = mesh.vertices@pose[:3,:3].T+pose[:3,3]
                translations[str(index)] = ray_translation(vertices,object_dz).tolist()

        hpaths = host.perception._resolve(host.perception.hands, hand_handle)
        opaths = host.perception._resolve(host.perception.objects, object_handle)
        if np.any(shifts[:,0]):
            hands['relative_depth_revision'] = dict(parent=_bind(paths['hands']), proposal=key)
            hpaths.update(hands=root/'HANDS.json', mano_mesh=root/'MANO_MESHES_CAMERA.npz')
            dump(hpaths['hands'],hands)
            atomic_npz(np.savez_compressed, hpaths['mano_mesh'],**mano)
        if translations:
            opaths['objects'] = root/'OBJECTS.json'
            parent = _bind(paths['objects'])
            dump(opaths['objects'],dict(translate_window(objects,object_id,translations),
                relative_depth_revision=dict(parent=parent['path'], sha256=parent['sha256'], object_id=object_id,
                                             translations=translations)))
        after_key, after = inspect(host,{**hpaths,**opaths}, cfg['requests'],side,object_id,
                                   cfg['edge_pixels'],None,cfg.get('source_operation',{}).get('phase_id'))
        comparison = compare_reports(prior,after)
        improvement = check_comparison(comparison)
        images = []
        for i,row in enumerate(after['rows']):
            record = dict(image_handle=f'depth_relation_{after_key}_{i}',kind='prelude_joint_depth',
                image_sha256=row['image']['sha256'],frame_index=row['request']['frame_index'],
                source_time_s=row['source_time_s'])
            host._publish_image(_verified(row['image']),record)
            images.append(record)
        dump(root/'PROPOSAL.json',dict(request=request, after=after_key,
            hands=host.perception._seal(hpaths),objects=host.perception._seal(opaths),images=images,
            improvement=improvement,offsets_m=shifts.tolist()))
        return dict(candidate=key, after_review=after_key, images=images, frames=frames,
                    offsets_m=shifts.tolist(), **improvement)
    except (ValueError, StopIteration) as exc:
        raise ToolFeedbackError(str(exc) or 'A hand or object estimate is missing at an edited frame') from exc


def use_joint_alignment(host, candidate, reason):
    folder = host.root/'joint_depth_alignment'/candidate
    if not (folder/'PROPOSAL.json').is_file():
        raise ToolFeedbackError('Select a completed joint depth alignment proposal')
    value = _read(folder/'PROPOSAL.json')
    if not {item['image_handle'] for item in value['images']} <= host.received_handles:
        raise ToolFeedbackError('Receive and inspect the revised surface overlays before adoption')
    request = value['request']
    try:
        before = verified_report(host,request['before'])
        paths = host.perception.resolve(request['hand_handle'],request['object_handle'])
        _check_review_binding(host,before,paths)
        after = verified_report(host,value['after'])
        for kind in ('hands','objects'):
            bound = host.perception._resolve({candidate:value[kind]},candidate)
            for name,path in bound.items():
                if name in after['config']['inputs'] and _bind(path)!=after['config']['inputs'][name]:
                    raise ValueError('The adopted estimates differ from the reviewed proposal')
    except ValueError as exc:
        raise ToolFeedbackError(str(exc)) from exc
    handle = f'joint_depth_{candidate}'
    dump(folder/'SELECTED.json',dict(reason=reason, proposal=_bind(folder/'PROPOSAL.json')))
    host.perception.hands[handle] = value['hands']
    host.perception.objects[handle] = value['objects']
    host.perception._save()
    return dict(hand_handle=handle,object_handle=handle,review_handle=value['after'],**value['improvement'])


DEPTH_PATCH = obj(dict(surface=TEXT, polygon=REGION['properties']['polygon'], mask_handle=TEXT))
DEPTH_PATCH['required'].remove('mask_handle')
DEPTH_PAIR = obj(dict(frame_index=dict(type='integer', minimum=0), event=TEXT,
                      hand=DEPTH_PATCH, object=DEPTH_PATCH))


def tools(host):
    digest_input = dict(type='string', pattern='^[a-f0-9]{64}$')
    optional_text = dict(type=['string', 'null'], minLength=1)
    inspect_schema=obj(dict(hand_handle=optional_text, object_handle=optional_text,
        object_id=optional_text, depth_candidate=dict(digest_input, type=['string', 'null']),
        side=dict(enum=['left','right']), requests=dict(type='array', items=DEPTH_PAIR, minItems=1, maxItems=8),
        edge_pixels=dict(type='integer', minimum=0, maximum=8)))
    inspect_schema['properties']['phase_id']=optional_text
    return [
        Tool('inspect_prelude_depth_relation',
             'Measure hand minus object camera Z from visible patches on received RGB. Bind a reviewed phase_id '
             'to the same-phase original frames. Null estimate handles inspect depth alone before adoption.',
             partial(inspect_depth_relation, host), inspect_schema, OBJECT),
        Tool('compare_prelude_depth_relations',
             'Compare two received depth relation reviews on identical source pixels. Report common coverage and whether the depth reference changed.',
             partial(compare_depth_relations, host), obj(dict(before=digest_input, after=digest_input)), OBJECT),
        Tool('propose_prelude_joint_depth_alignment',
             'Fit bounded hand/object ray translations on a received contiguous masked-depth window. Keep endpoint poses and recheck both visible surfaces.',
             partial(propose_joint_alignment,host), obj(dict(hand_handle=TEXT,object_handle=TEXT,
                 review_handle=digest_input,owners=dict(enum=['hand','object','both']),
                 limit_m=dict(type='number',exclusiveMinimum=0,maximum=.25))), OBJECT),
        Tool('use_prelude_joint_depth_alignment',
             'Bind the revised estimates after receiving their source overlays. Use the returned handles in the existing handoff.',
             partial(use_joint_alignment,host), obj(dict(candidate=digest_input,reason=TEXT)), OBJECT),
    ]
