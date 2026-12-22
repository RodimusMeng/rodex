"""Compose independent object estimates without losing identities or clocks.

The existing pose provider still estimates one asset at a time. Composition
copies its measured outputs, including missing poses; it never fills a track.
Every constituent retains its own observed seed, mask and input version.
"""
from pathlib import Path
import json
from copy import deepcopy

import numpy as np

from .object_frontend import digest
from .rgbd_contract import load_manifest, relative_file


SCHEMA = 'dex-object-track-collection-v1'


def compatible_manifest(source, target, object_ids):
    """A change to other meshes does not change this track's sensor or asset."""
    source,target=Path(source),Path(target)
    if digest(source)==digest(target):
        return True
    def canonical(path):
        manifest=load_manifest(path)
        assets={row['object_id']:row for row in manifest.pop('object_assets')}
        for identifier in object_ids:
            asset=assets[identifier]
            asset['mesh']=digest(relative_file(path.parent,asset['mesh']))
        for frame in manifest['frames']:
            for field in ('rgb','depth'):
                frame[field]=digest(relative_file(path.parent,frame[field]))
        return manifest,{identifier:assets[identifier] for identifier in object_ids}
    try:
        return canonical(source)==canonical(target)
    except (KeyError,OSError,ValueError):
        return False


def splice_window(parent, replacement, start, end):
    """Copy only a same-object, same-clock repair window with evidence."""
    frames = parent['frames']
    patch = replacement['frames']
    if (type(start) is not int or type(end) is not int or not 0 <= start <= end < len(frames)
            or (start==0 and end==len(frames)-1)):
        raise ValueError('Choose a bounded repair interval and preserve part of the original track')
    ids = parent['object_ids']
    if (len(ids)!=1 or ids!=replacement.get('object_ids')
            or parent.get('input_manifest_sha256')!=replacement.get('input_manifest_sha256')
            or [row['source_time_s'] for row in frames]!=[row['source_time_s'] for row in patch]):
        raise ValueError('Repair requires the same object identity, input version and original clock')
    if any([item['object_id'] for item in row['object_estimates']]!=ids for row in patch[start:end+1]):
        raise ValueError('The replacement must contain one supported pose for every frame in the interval')
    value = deepcopy(parent)
    value['frames'][start:end+1] = deepcopy(patch[start:end+1])
    prior = set(parent.get('repair_review_frames',[]))
    value['repair_review_frames'] = sorted(prior | {i for i in (start-1,start,(start+end)//2,end,end+1) if 0<=i<len(frames)})
    value['pose_estimates'] = sum(bool(row['object_estimates']) for row in value['frames'])
    return value


def exclude_pose_window(parent, start, end):
    """Make a visually contradicted section unavailable as tracked evidence."""
    frames = parent['frames']
    if (len(parent['object_ids']) != 1 or type(start) is not int or type(end) is not int
            or not 0 <= start <= end < len(frames)
            or not any(row['object_estimates'] for row in frames[start:end+1])):
        raise ValueError('Choose an original-clock interval with existing poses for one object')
    result = deepcopy(parent)
    for row in result['frames'][start:end+1]:
        row['object_estimates'] = []
    result['pose_estimates'] = sum(bool(row['object_estimates']) for row in result['frames'])
    seams = {i for i in (start-1,end+1) if 0 <= i < len(frames) and frames[i]['object_estimates']}
    result['repair_review_frames'] = sorted((set(parent.get('repair_review_frames', ()))
                                             - set(range(start,end+1))) | seams)
    return result


def translate_window(parent, object_id, offsets):
    """Rebuild a translation-only proposal from its immutable object track."""
    value = deepcopy(parent)
    frames = value['frames']
    for index, shift in offsets.items():
        if not index.isdecimal() or not 0 < int(index) < len(frames)-1:
            raise ValueError('Preserve the original first and last object poses')
        items = [row for row in frames[int(index)]['object_estimates'] if row['object_id']==object_id]
        delta = np.asarray(shift,dtype=float)
        if len(items)!=1 or delta.shape!=(3,) or not np.isfinite(delta).all() or abs(delta[2]) > .25:
            raise ValueError('Object translation must be finite, bounded and attached to one visible identity')
        pose = np.asarray(items[0]['T_camera_object'],dtype=float)
        pose[:3,3] += delta
        items[0]['T_camera_object'] = pose.tolist()
    return value


def validate_seed(data, manifest_path):
    manifest_path = Path(manifest_path)
    manifest = load_manifest(manifest_path)
    mask = data.get('initial_mask_provenance', {})
    seed = data.get('seed_frame_index', 0)
    if (data.get('source') != 'estimated' or data.get('ground_truth_motion_loaded') is not False
            or mask.get('manual_box_used') is not False or mask.get('ground_truth_mask_used') is not False
            or type(seed) is not int or not 0 <= seed < len(manifest['frames'])
            or mask.get('input_rgb_sha256') != digest(relative_file(
                manifest_path.parent, manifest['frames'][seed]['rgb']))):
        raise ValueError('Same-source automatically seeded object estimate required')


def compose(manifest_path, observation_path, bindings, raw_manifest_path):
    """Rebuild the complete collection from immutable individual provider outputs."""
    from .segmentation import observed_mask, validate_observed_identity
    manifest_path, observation_path = Path(manifest_path), Path(observation_path)
    raw_manifest_path = Path(raw_manifest_path)
    if raw_manifest_path.resolve() != manifest_path.resolve():
        from .monocular_geometry import assert_same_rgb
        assert_same_rgb(raw_manifest_path, manifest_path)
    manifest = load_manifest(manifest_path)
    clock = [f['source_time_s'] for f in manifest['frames']]
    ids = [a['object_id'] for a in manifest['object_assets']]
    tracks = {}; sources = {}; hashes = {}
    if not ids or not bindings:
        raise ValueError('Declare all physical objects and their independent tracks')
    for binding in bindings:
        if not {'paths','hashes'}<=set(binding) or set(binding)-{'paths','hashes','object_handle'} or set(binding['paths']) != set(binding['hashes']):
            raise ValueError('Complete immutable object-track binding required')
        paths = {k: Path(p) for k, p in binding['paths'].items()}
        required = {'objects', 'object_receipt', 'seeds', 'masks', 'metric_manifest'}
        sealed_handoff = set(paths)==(required-{'object_receipt'})|{'prelude_handoff'}
        given=set(paths)==required|{'given_initial_state','calibration_manifest'}
        if set(paths) != required and not (given or sealed_handoff):
            raise ValueError('Object track requires its own provider, seed and mask evidence')
        if ('object_handle' in binding)!=given:
            raise ValueError('Given-pose tracking must separately bind its observed visual identity')
        for key, path in paths.items():
            if digest(path) != binding['hashes'][key]:
                raise ValueError('Object-track input changed: ' + key)
            hashes[str(path.resolve())] = digest(path)
        original_metric=paths['metric_manifest']
        data = json.loads(paths['objects'].read_text())
        ids_in_track={item['object_id'] for frame in data['frames'] for item in frame['object_estimates']}
        if not ids_in_track or not compatible_manifest(original_metric,manifest_path,ids_in_track):
            raise ValueError('Object tracks use different camera/depth/asset inputs')
        if any(key in data for key in ('bounded_window_revision', 'automatic_seed_recovery', 'rejected_pose_window')):
            data, parents = load(paths['objects'], original_metric)
            hashes.update(parents)
        if not given:validate_seed(data, manifest_path)
        if sealed_handoff:
            from agent_retarget.rua.prelude import verify_handoff

            published = verify_handoff(paths['prelude_handoff'],raw_manifest_path)['inputs']
            for field in ('objects','seeds','masks','metric_manifest'):
                upstream=published['metric' if field=='metric_manifest' else field]
                if Path(upstream['path']).resolve()!=paths[field].resolve() or upstream['sha256']!=binding['hashes'][field]:
                    raise ValueError('Retained object does not match its published Prelude handoff')
            source_signature=data.get('input_manifest_sha256')
        else:
            receipt = json.loads(paths['object_receipt'].read_text())
            source_signature=receipt['input_manifest_sha256']
        if (source_signature != digest(original_metric) or [f['source_time_s'] for f in data['frames']] != clock):
            raise ValueError('Object track source or complete clock differs')
        seed = json.loads(paths['seeds'].read_text())
        if seed['observation_session_sha256'] != digest(observation_path):
            raise ValueError('Object identity belongs to another observation')
        handle = binding['object_handle'] if given else data['initial_mask_provenance']['object_handle']
        validate_observed_identity(observation_path, paths['seeds'], handle)
        checked = observed_mask(raw_manifest_path, paths['seeds'], paths['masks'], handle)
        if not given and data['initial_mask_provenance'] != checked['mask_provenance']:
            raise ValueError('Track and segmentation lineage differ')
        mask_path = checked['mask_root'] / checked['initial_mask']
        hashes[str(mask_path.resolve())] = digest(mask_path)
        found = {o['object_id'] for f in data['frames'] for o in f['object_estimates']}
        if len(found) != 1 or any(len(f['object_estimates']) > 1 for f in data['frames']):
            raise ValueError('Each constituent must estimate exactly one identifiable object')
        oid = next(iter(found))
        if given:
            from .given_object_seed import load as load_given_seed
            _,provenance=load_given_seed(paths['given_initial_state'],binding['hashes']['given_initial_state'],
                manifest_path,oid,calibration_manifest=paths['calibration_manifest'])
            if (data.get('source')!='estimated' or data.get('ground_truth_motion_loaded') is not False
                    or data.get('initial_GT_supplied') is not True or data.get('post_initial_GT_loaded') is not False
                    or data.get('seed_frame_index')!=0 or data.get('initial_mask_provenance') is not None
                    or data.get('supplied_initial_pose_provenance')!=provenance
                    or receipt.get('initial_GT_supplied') is not True or receipt.get('post_initial_GT_loaded') is not False
                    or receipt.get('supplied_initial_pose_provenance')!=provenance):
                raise ValueError('Given initialization and later estimated tracking lineage differ')
        if oid not in ids or oid in tracks or handle in sources.values():
            raise ValueError('Object assets and observed identities must map one-to-one')
        tracks[oid] = data; sources[oid] = handle
    if set(tracks) != set(ids):
        raise ValueError('All declared objects must be represented; no subset scoring')
    result = dict(schema=SCHEMA, source='estimated', ground_truth_motion_loaded=False,
        input_manifest_sha256=digest(manifest_path), observation_sha256=digest(observation_path),
        raw_manifest_path=str(raw_manifest_path.resolve()),
        tracks=bindings, object_handles=sources,
        frames=[dict(source_time_s=t, object_estimates=[o for oid in ids
            for o in tracks[oid]['frames'][i]['object_estimates']]) for i, t in enumerate(clock)])
    review_frames = sorted({i for track in tracks.values() for i in track.get('repair_review_frames',[])})
    if review_frames:
        result['repair_review_frames'] = review_frames
    return result, hashes


def load(path, manifest_path, *, ancestors=()):
    """Validate and load either the existing single track or an exact collection."""
    path = Path(path).resolve()
    if path in ancestors:
        raise ValueError('Cyclic object track revision')
    data = json.loads(path.read_text())
    if rejected := data.get('rejected_pose_window'):
        from agent_retarget.rua.image_delivery import verify_received_images
        from agent_retarget.rua.prelude_delivery import read

        parent = Path(rejected['parent']['path']).resolve()
        projection = read(rejected['projection'])
        images = {row['frame_index']: row for row in read(rejected['images'])}
        if projection['objects'] != rejected['parent'] or digest(parent) != rejected['parent']['sha256']:
            raise ValueError('Rejected object window requires its content-bound parent')
        original, hashes = load(parent, manifest_path, ancestors=(*ancestors,path))
        expected = exclude_pose_window(original, rejected['first_frame'], rejected['last_frame'])
        if data != dict(expected, rejected_pose_window=rejected):
            raise ValueError('A rejected object window changed retained poses')
        if not rejected['witnesses'] or not rejected['reason'].strip():
            raise ValueError('A disputed pose window needs an observed reason')
        hashes.update({binding['path']:binding['sha256'] for binding in
                       (rejected['parent'], rejected['projection'], rejected['images'])})
        for witness in rejected['witnesses']:
            frame = witness['frame_index']
            image, receipt = witness['image'], witness['receipt']
            source_image = images.get(frame)
            if (not rejected['first_frame'] <= frame <= rejected['last_frame']
                    or not original['frames'][frame]['object_estimates'] or not source_image
                    or image['sha256'] != source_image['sha256'] or digest(image['path']) != image['sha256']
                    or digest(receipt['path']) != receipt['sha256']
                    or not any(row['image_handle']==witness['image_handle'] and row['image_sha256']==image['sha256']
                               for row in verify_received_images(Path(receipt['path'])))):
                raise ValueError('Rejected pose witness differs from the received projection')
            hashes.update({binding['path']:binding['sha256'] for binding in (image, receipt)})
        return data, hashes
    if revision:=data.get('bounded_window_revision'):
        inputs={}
        hashes={}
        for name in ('parent','replacement'):
            binding=revision[name]
            source=Path(binding['path']).resolve()
            if digest(source)!=binding['sha256']:
                raise ValueError('A bounded object window input changed')
            inputs[name], lineage = load(source,manifest_path,ancestors=(*ancestors,path))
            hashes.update(lineage)
            hashes[str(source)]=binding['sha256']
        expected=splice_window(inputs['parent'],inputs['replacement'],revision['start_frame'],revision['end_frame'])
        if data != dict(expected,bounded_window_revision=revision):
            raise ValueError('A bounded object repair changed data outside its source interval')
        return data,hashes
    if recovery:=data.get('automatic_seed_recovery'):
        from .object_recovery import gaps, merge_supported

        origin=Path(recovery['parent']['path']).resolve()
        if digest(origin)!=recovery['parent']['sha256']:
            raise ValueError('Automatic recovery parent changed')
        rebuilt,hashes=load(origin,manifest_path,ancestors=(*ancestors,path))
        hashes[str(origin)]=digest(origin)
        evidence=[*recovery.get('evidence',[]),
                  *(step['seed_mask'] for step in recovery['attempts'] if step.get('seed_mask'))]
        for binding in evidence:
            underlying=Path(binding['path']).resolve()
            if digest(underlying)!=binding['sha256']:
                raise ValueError('Automatic recovery source evidence changed')
            hashes[str(underlying)]=binding['sha256']
        original_count=sum(bool(row['object_estimates']) for row in rebuilt['frames'])
        for step in recovery['attempts']:
            proposal=relative_file(path.parent,step['proposal'])
            if digest(proposal)!=step['sha256']:
                raise ValueError('Automatic recovery proposal changed')
            hashes[str(proposal)]=step['sha256']
            if step['overlap_conflicts'] or not step.get('admitted', True):
                if step['added']:
                    raise ValueError('A conflicting recovery cannot be adopted')
                continue
            candidate=json.loads(proposal.read_text())
            rebuilt,added=merge_supported(rebuilt,candidate,*step['range'])
            if added!=step['added']:
                raise ValueError('Automatic recovery coverage has changed')
        if (recovery['preserved_pose_count']!=original_count
                or recovery['unresolved_intervals']!=[list(pair) for pair in gaps(rebuilt['frames'])]
                or data!=dict(rebuilt,automatic_seed_recovery=recovery)):
            raise ValueError('Automatic recovery changed the retained estimates or unresolved gaps')
        return data,hashes
    revision = data.get('relative_depth_revision')
    if revision is not None:
        parent_path = Path(revision['parent'])
        if digest(parent_path)!=revision['sha256']:
            raise ValueError('Depth revision requires its content-bound object parent')
        original, hashes = load(parent_path, manifest_path, ancestors=(*ancestors,path))
        expected = dict(translate_window(original, revision['object_id'], revision['translations']),
                        relative_depth_revision=revision)
        if data != expected:
            raise ValueError('Depth revision changed object data outside its declared translations')
        return data, {**hashes, str(parent_path.resolve()): revision['sha256']}
    if data.get('schema') != SCHEMA:
        validate_seed(data, manifest_path)
        return data, {}
    observation = Path(data['observation_path'])
    rebuilt, hashes = compose(manifest_path, observation, data['tracks'], data['raw_manifest_path'])
    expected = dict(rebuilt, observation_path=str(observation))
    if expected != data:
        raise ValueError('Composed object estimates differ from their immutable provider outputs')
    hashes[str(observation.resolve())] = digest(observation)
    return data, hashes
