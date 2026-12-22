"""Bound deliverables consumed between video preparation and native retargeting."""
from pathlib import Path
import json

import numpy as np

from agent_retarget.common import digest, dump
from agent_retarget.rgbd.rgbd_contract import load_manifest, relative_file, rigid_transform


def bind(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=digest(path))


def read(record):
    path = Path(record['path'])
    if digest(path) != record['sha256']:
        raise ValueError('Prelude delivery dependency changed: ' + path.name)
    return json.loads(path.read_text())


def gap_evidence(windows, observed):
    """Every explicit window needs the observed anchors and an inspected missing frame."""
    for row in windows:
        first, last = row['first_frame'], row['last_frame']
        frames = set(row['evidence_frames'])
        if (not set(row['anchors']) <= frames or not any(first <= i <= last for i in frames)
                or not frames <= set(observed)):
            raise ValueError(f'Inspect original RGB for {row["object_id"]}, anchors {row["anchors"]} '
                             f'and its occlusion F{first}–{last} before handing off the window.')


def same_projected_frame(previous, current, frame, cache, provisional=()):
    """Verify unchanged projected inputs, with explicit exclusions for unseen poses."""
    for key in ('metric','visual_map'):
        a,b = previous.get(key),current.get(key)
        if a != b:
            if not (a and b and a['sha256']==b['sha256']):
                return False
            for entry in (a,b):
                token = ('verified projection dependency',entry['path'],entry['sha256'])
                if token not in cache:
                    if bind(entry['path']) != entry:
                        raise ValueError('Earlier projection camera or metric bytes changed')
                    cache[token] = True
    for key in ('hands','objects'):
        if previous[key] == current[key]:
            continue
        rows = []
        for entry in (previous[key],current[key]):
            signature = (entry['path'],entry['sha256'])
            if signature not in cache:
                cache[signature] = read(entry)['frames']
            value = cache[signature][frame]
            if key == 'objects' and provisional:
                value = dict(value, object_estimates=[
                    pose for pose in value['object_estimates'] if pose['object_id'] not in provisional])
            rows.append(value)
        if rows[0] != rows[1]:
            return False
    return True


def verify_projection_reuse(entry, current, session_root, cache, windows=()):
    from .image_delivery import verify_received_images

    row,frame = entry['image'],entry['image']['frame_index']
    provisional = sorted({window['object_id'] for window in windows
                          if window['first_frame'] <= frame <= window['last_frame']})
    receipt = Path(entry['receipt']['path']).resolve()
    if not receipt.is_relative_to(session_root) or bind(receipt) != entry['receipt']:
        raise ValueError('A reused projection must come from this source role')
    request = read(entry['request'])
    images = read(entry['images'])
    image = next((item for item in images if item['frame_index']==frame),None)
    if (image is None or image['sha256'] != row['image_sha256']
            or image['source_time_s'] != row['source_time_s']
            or row not in verify_received_images(receipt)
            or row['image_handle'] != f'pose_{Path(entry["images"]["path"]).parent.name}_{frame}'
            or bind(entry['pixels']['path']) != entry['pixels']
            or entry['pixels']['sha256'] != image['sha256']
            or entry.get('pending_object_ids', []) != provisional
            or not same_projected_frame(request,current,frame,cache,provisional)):
        raise ValueError('Earlier projection differs from current same-frame camera, assets, hands or objects')
    return frame


def asset_receipt(inputs, registrations):
    metric = Path(inputs['metric']['path'])
    assets = load_manifest(metric)['object_assets']
    by_id = {}
    for registration in registrations:
        row = read(registration)
        generation = read(row['generation'])
        files = generation['model_files']
        geo = {name: ref for name, ref in files.items() if name in ('mesh', 'compiled')}
        for ref in geo.values():
            if bind(ref['path']) != ref:
                raise ValueError('Generated asset dependency changed')
        if recovery_binding := generation.get('rigid_cache_recovery'):
            recovery = read(recovery_binding)
            original = read(recovery['source_generation'])
            old = read(recovery['old_rigidity_evidence'])
            if (recovery['schema'] != 'dex-prelude-rigid-cache-recovery-v1'
                    or recovery['object_id'] != row['object_id']
                    or old['joints'] or old['mesh_sha256'] != geo['mesh']['sha256']
                    or recovery['registered_visual_mesh']['sha256'] != geo['mesh']['sha256']
                    or original['model_files']['mesh'] != geo['mesh']
                    or original['model_files']['compiled'] != recovery['original_compiled']
                    or recovery['model'] != geo['compiled']
                    or recovery.get('dynamics_executed') is not False
                    or any(bind(ref['path']) != ref for ref in recovery['collision_proxies'])):
                raise ValueError('Rebuilt rigid asset no longer matches its admitted source geometry')
            geo['rigid_cache_recovery'] = recovery_binding
        by_id[row['object_id'], geo['mesh']['sha256']] = dict(registration=registration, **geo)
    identities = []
    for asset in assets:
        oid = asset['object_id']
        mesh = bind(relative_file(metric.parent, asset['mesh']))
        generation = by_id.get((oid, mesh['sha256']))
        if any(key[0] == oid for key in by_id) and generation is None:
            raise ValueError(f'Asset {oid} differs from its registered compiled geometry')
        identities.append(dict(object_id=oid, mesh=mesh, generation=generation,
                               source=asset.get('source')))
    return dict(schema='dex-prelude-assets-v1', source=inputs['source'], metric=inputs['metric'],
                semantic_card=inputs.get('source_task_card'), assets=identities)


def scene_scope_coverage(inputs, fixture_assembly=None):
    """For audited cards, reconcile actual supports and passive registrations with semantic scope."""
    if not inputs.get('source_task_card'):
        return None
    packet=read(inputs['source_task_card'])
    card=packet['card']
    setup=card.get('scene_setup') or {}
    if not (setup.get('inclusion_audit') or setup.get('support_footprints')):
        return None
    from .prelude_scene_scope import assembly_coverage
    from agent_retarget.scene_init.background import load_prelude_assembly
    from agent_retarget.rgbd.scene_geometry import validate_scene
    from agent_retarget.rgbd import observations
    scene_path=Path(inputs['scene']['path'])
    scene=validate_scene(scene_path)
    registered=load_prelude_assembly(fixture_assembly,inputs['source']['path'],scene_path) if fixture_assembly else []
    metric=observations.load(inputs['metric']['path'])
    result=assembly_coverage(card,read(inputs['scene_plan'])['entities'],
        [r['component_id'] for r in scene['supports']],registered,
        [r['object_id'] for r in metric.get('object_assets',[])], support_geometry=scene['supports'])
    if result['footprint_mismatches']:
        raise ValueError('Selected scene does not meet its source support footprints: '
            +str(result['footprint_mismatches'])+'. Refit the named support on the existing plane '
             'with fit_rectangular_working_support or fit_round_working_support, review source '
             'overlays, then bind the new component in record_prelude_scene.')
    if not result['complete']:
        raise ValueError('Scene scope incomplete: missing independent passive props '
            +str(result['passive']['missing'])+'; passive incorrectly treated as tracked '
            +str(result['passive']['unexpected_tracked'])+'; fixed/support geometry not bound '
            +str(result['fixed']['missing'])+'. Resolve only these members: use the existing reviewed scene '
             'assembly registration for passive props or fixtures, or bind the actual selected support components '
             'in record_prelude_scene. Do not run full object tracking for passive props.')
    return result


def scene_receipt(inputs, assets, fixture_assembly=None):
    from agent_retarget.rgbd.scene_geometry import check_path, validate_scene

    scene_path = Path(inputs['scene']['path'])
    scene = validate_scene(scene_path)
    check = bind(check_path(scene_path))
    if scene['input_sha256'].get(inputs['metric']['path']) != inputs['metric']['sha256']:
        raise ValueError('Scene and tracks use different coordinate/depth versions')
    world = rigid_transform(scene['T_world_camera_estimated'])
    supports = []
    for row in scene['supports']:
        world_normal = world[:3, :3] @ np.asarray(row['normal_camera'])
        vertices = np.asarray(row['vertices_camera_m'])
        if (world_normal[2] <= 0 or len(vertices) < 3 or not np.isfinite(vertices).all()
                or np.linalg.matrix_rank(vertices - vertices[0]) < 2):
            raise ValueError('Resolve an inverted or unusable basic support surface in Prelude')
        supports.append(dict(component_id=row['component_id'], normal_world=world_normal.tolist(),
                             vertex_count=len(vertices)))
    if not supports:
        raise ValueError('The scene needs attributed basic support geometry')
    if fixture_assembly:
        from agent_retarget.scene_init.background import load_prelude_assembly

        load_prelude_assembly(fixture_assembly, inputs['source']['path'], scene_path)
    result=dict(schema='dex-prelude-scene-v1',source=inputs['source'], scene=inputs['scene'],
                check=check, assets=assets, supports=supports, fixture_assembly=fixture_assembly,
                world_from_first_camera=world.tolist(), support_scope='basic scene geometry')
    coverage=scene_scope_coverage(inputs,fixture_assembly)
    if coverage is not None:
        result['physical_scene_coverage']=coverage
    return result


def retained_object_windows(objects):
    """Carry already attributed candidates forward without promoting them to observations."""
    ref = read(objects)
    rows = [(ref, objects)]
    for member in ref.get('tracks', []):
        binding = dict(path=member['paths']['objects'],sha256=member['hashes']['objects'])
        rows.append((read(binding), binding))
    windows = []
    for track, binding in rows:
        if not (policy := track.get('occluded_gap_completion')):
            continue
        parent = read(policy['parent'])
        read(policy['visibility_evidence'])
        start,end = policy['unobserved_range']
        originals = parent['frames']
        current = track['frames']
        anchors = policy['observed_anchor_indices']
        if (track['object_ids'] != parent['object_ids'] or len(current) != len(originals)
                or not 0 <= start <= end < len(current) or not anchors
                or any(originals[i]['object_estimates'] for i in range(start,end+1))
                or any(not originals[i]['object_estimates'] for i in anchors)
                or originals[:start] != current[:start] or originals[end+1:] != current[end+1:]):
            raise ValueError('Retained occlusion proposal changed an observed object frame or anchor')
        windows.append(dict(object_id=track['object_ids'][0],first_frame=start,last_frame=end,
            anchors=anchors,confidence='low',reason=policy['chosen_reason'],owner='kinematics',
            retained_proposal=binding,visibility_evidence=policy['visibility_evidence']))
    return windows


def required_projections(objects, windows):
    """Review observable repair seams and samples inside each changed interval."""
    collection = read(objects)
    tracks = [read(dict(path=row['paths']['objects'],sha256=row['hashes']['objects']))
              for row in collection.get('tracks', [])] or [collection]
    required = {i for row in windows for i in row['anchors']}
    for track in tracks:
        ids = track.get('object_ids', [])
        hidden = {i for row in windows if ids == [row['object_id']]
                  for i in range(row['first_frame'], row['last_frame']+1)}
        ranges = []
        for i in sorted(set(track.get('repair_review_frames', [])) - hidden):
            if ranges and i == ranges[-1][1]+1:
                ranges[-1][-1] = i
            else:
                ranges.append([i,i])
        for first,last in ranges:
            required.update((first,(first+last)//2,last))
    return required


def coarse_revision_projections(inputs, active_hands, windows, baseline, operation):
    """Sample the semantic clock and actual changes to a retained coarse baseline."""
    if set(baseline) != {'hands', 'objects'} or operation is None:
        raise ValueError('Coarse revision review requires a source task card and retained hand and object tracks')
    current_hands, current_objects = (read(inputs[k]) for k in ('hands','objects'))
    clock = list(operation.clock)
    metric = inputs['metric']['sha256']

    def check_clock(track):
        if [row['source_time_s'] for row in track['frames']] != clock or track.get('source') != 'estimated':
            raise ValueError('Coarse revision review requires the same original source clock and estimate authority')

    check_clock(current_hands)
    check_clock(current_objects)
    old_hands = read(baseline['hands'])
    check_clock(old_hands)
    if any(track.get(k) is not False for track in (old_hands,current_hands)
           for k in ('mano_or_mocap_truth_loaded','object_truth_loaded')):
        raise ValueError('Retained coarse review requires estimated-only hand tracks')
    changed_hands = [i for i,(direct,old) in enumerate(zip(current_hands['frames'],old_hands['frames'],strict=True))
                     if [h for h in direct['hands'] if h['side_estimate'] in active_hands] !=
                        [h for h in old['hands'] if h['side_estimate'] in active_hands]]
    ids = set(current_objects['object_handles'])
    if set(baseline['objects']) != ids or current_objects['input_manifest_sha256'] != metric:
        raise ValueError('Retained baselines must cover each declared object on the current metric input')
    required = {i for row in windows for i in row['anchors']}
    for phase in operation.overview()['phases']:
        first,last = phase['frame_range']
        required.update((first,(first+last)//2,last))

    def add_changes(indices):
        from itertools import groupby

        for _,group in groupby(enumerate(indices),key=lambda item:item[1]-item[0]):
            run = [i for _,i in group]
            first,last = run[0],run[-1]
            required.update(i for i in (first-1,first,(first+last)//2,last,last+1) if 0<=i<len(clock))

    add_changes(changed_hands)
    for oid, binding in baseline['objects'].items():
        previous = read(binding)
        check_clock(previous)
        if (previous.get('object_ids') != [oid] or previous['input_manifest_sha256'] != metric
                or previous.get('ground_truth_motion_loaded') is not False):
            raise ValueError('A retained baseline must bind the same observed object, asset and sensor input')
        skipped = {i for window in windows if window['object_id']==oid
                   for i in range(window['first_frame'],window['last_frame']+1)}
        add_changes([i for i,(curr,old) in enumerate(zip(current_objects['frames'],previous['frames'],strict=True))
                     if i not in skipped and [o for o in curr['object_estimates'] if o['object_id']==oid]
                     != old['object_estimates']])
    return required


def hand_gaps(report):
    ranges = []
    for frame in report['constructed_frame_indices']:
        if ranges and frame == ranges[-1][-1]+1:
            ranges[-1][-1] = frame
        else:
            ranges.append([frame,frame])
    observed = set(report['observed_frame_indices'])
    return [dict(first_frame=first,last_frame=last,confidence='low',owner='kinematics',
                 anchors=[i for i in (first-1,last+1) if i in observed],
                 reason=report['policy']['reason'])
            for first,last in ranges]


def hand_anchor_frames(hands, sides):
    frames = read(hands)['frames']
    required = set()
    for side in sides:
        valid = [i for i,row in enumerate(frames) if sum(
            candidate['side_estimate'] == side and candidate['wrist_valid']
            and candidate['quality']['state'] != 'optimizer_unconverged'
            for candidate in row['hands']) == 1]
        missing = sorted(set(range(len(frames)))-set(valid))
        for gap in hand_gaps(dict(constructed_frame_indices=missing,observed_frame_indices=valid,
                                  policy={'reason':'observed hand anchors'})):
            required.update(gap['anchors'])
    return required


def track_receipt(inputs, outputs, payload, scene):
    metric = load_manifest(inputs['metric']['path'])
    times = np.asarray([row['source_time_s'] for row in metric['frames']])
    with np.load(outputs['MOTION.npz']['path'],allow_pickle=False) as motion:
        clock = motion['source_time_s']
        indices = np.searchsorted(clock,times)
        if (np.any(indices>=len(clock)) or not np.array_equal(clock[indices],times)
                or not np.isfinite(motion['object_transforms']).all()
                or list(motion['object_ids']) != [row['object_id'] for row in metric['object_assets']]):
            raise ValueError('Deliver a full source clock and finite coarse targets for exactly the scene objects')
    hand_windows = {}
    if completion := outputs.get('HAND_TARGET_COMPLETION.json'):
        hand_windows = {side: hand_gaps(row)
                        for side,row in read(completion).items() if row['constructed_frame_indices']}
    return dict(schema='dex-prelude-coarse-tracks-v1', source=inputs['source'], scene=scene,
                hands=inputs['hands'], objects=inputs['objects'], motion=outputs['MOTION.npz'],
                geometry=outputs['GEOMETRY.npz'], source_frames=len(times),
                object_windows=[*retained_object_windows(inputs['objects']),
                    *(dict(row,owner='kinematics') for row in payload.get('object_completion',()))],
                hand_completion=hand_windows, remaining=payload['remaining'], physical_acceptance=False)


def write(folder, inputs, outputs, payload, registrations):
    folder = Path(folder)
    assets, scene, tracks = (folder / filename for filename in
                            ('ASSET_DELIVERY.json', 'SCENE_DELIVERY.json', 'COARSE_TRACK_DELIVERY.json'))
    dump(assets, asset_receipt(inputs, registrations))
    dump(scene, scene_receipt(inputs, bind(assets), payload.get('fixture_assembly')))
    dump(tracks, track_receipt(inputs, outputs, payload, bind(scene)))
    return dict(assets=bind(assets), scene=bind(scene), tracks=bind(tracks))


def verify(payload):
    receipts = payload['deliveries']
    inputs, outputs = payload['inputs'], payload['outputs']
    assets = read(receipts['assets'])
    generations = [row['generation']['registration'] for row in assets['assets'] if row['generation']]
    if assets != asset_receipt(inputs, generations):
        raise ValueError('Prelude asset receipt differs from the actual tracking meshes')
    if read(receipts['scene']) != scene_receipt(inputs, receipts['assets'], payload.get('fixture_assembly')):
        raise ValueError('Prelude scene receipt differs from the admitted support geometry')
    if read(receipts['tracks']) != track_receipt(inputs, outputs, payload, receipts['scene']):
        raise ValueError('Prelude trajectory receipt differs from the handed-off clock or revision')
    return receipts
