"""Qualify original RGB, view identity, and projection for a registered contact view."""
from pathlib import Path

import numpy as np

from agent_retarget.common import digest
from agent_retarget.scene_init.source import world_from_source


def verified_oakink_views(packet, metadata, clock, frame, motion):
    if packet['source_id'] != metadata['source'] or clock['source'] != packet['source_id']:
        raise ValueError('Contact RGB belongs to another source sequence')
    for name, expected in metadata['input_sha256'].items():
        if digest(name) != expected:
            raise ValueError('Contact calibration input changed')
    source_row = clock['frames'][frame]
    with np.load(metadata['camera'], allow_pickle=False) as camera:
        names = list(map(str, camera['camera_names']))
        expected_id = int(camera['image_frame_ids'][frame])
        expected_time = float(camera['source_time_s'][frame])
        world = world_from_source(motion)
        verified = []
        for view in packet['views']:
            index = names.index(view['view_id'])
            extrinsic = camera['extrinsics'][frame, index]
            if (view['source_frame_index'] != frame or view['source_frame_id'] != expected_id
                    or view['source_time_s'] != expected_time or expected_id != source_row['source_frame_id']
                    or view['original_rgb'] is not True
                    or not np.array_equal(view['intrinsics'], camera['intrinsics'][frame, index])
                    or not np.allclose(view['camera_from_world'], extrinsic @ np.linalg.inv(world), rtol=0, atol=1e-9)
                    or digest(Path(view['image'])) != view['image_sha256']):
                raise ValueError('Source camera ID, frame, projection or pixel witness differs from the bound input')
            verified.append(view)
    # Prioritize the camera that supplied the actual source clock.
    return sorted(verified, key=lambda view: view['view_id'] != clock['view'])


def local_archive_views(source, camera_inputs):
    """Adapt released camera arrays already mounted without a camera descriptor."""
    from hashlib import sha256
    from io import BytesIO
    import json
    from PIL import Image
    from .oakink2_local_views import WAVE, local_frame

    source_id = source.original_source_id
    if not source_id or Path(source_id).name != source_id:
        raise ValueError('Original camera source ID is not bound')
    camera, metadata = (Path(camera_inputs[name]).resolve(strict=True)
                        for name in ('camera.npz', 'camera.json'))
    bound = {}
    for path in (camera, metadata):
        expected = source.record['input_sha256'].get(str(path))
        if not expected or digest(path) != expected:
            raise ValueError('Original camera input is not bound to the native source')
        bound[str(path)] = expected
    manifest = Path(source.record['source_manifest']).resolve(strict=True)
    expected_manifest = source.record['input_sha256'].get(str(manifest))
    if not expected_manifest or digest(manifest) != expected_manifest:
        raise ValueError('Original visual manifest is not bound to this native source')
    local_clock = manifest.parent/'SOURCE_CLOCK_RECEIPT.json'
    legacy_clock = WAVE/'ready'/source_id/'source_clock/SOURCE_CLOCK_RECEIPT.json'
    clock_path = local_clock if local_clock.is_file() else legacy_clock
    raw = json.loads(clock_path.read_bytes())
    if clock_path == local_clock and raw.get('manifest_sha256') != expected_manifest:
        raise ValueError('Contact camera clock does not match the bound visual manifest')
    calibration = dict(source=source_id, camera=str(camera), clock=str(clock_path), input_sha256=bound)
    world = world_from_source(source.motion)
    with np.load(camera, allow_pickle=False) as data:
        names = list(map(str, data['camera_names']))
        ids, times = data['image_frame_ids'], data['source_time_s']
        intrinsics, extrinsics = data['intrinsics'], data['extrinsics']
    if raw['source'] != source_id or not np.array_equal(ids, [row['source_frame_id'] for row in raw['frames']]) or not np.array_equal(times, [row['source_time_s'] for row in raw['frames']]):
        raise ValueError('Archived camera index does not match the original source clock')

    def views(frame, output):
        view_id = raw['view']
        info, encoded = local_frame(source_id, view_id, frame, int(ids[frame]), raw, camera_metadata=metadata)
        encoded_sha = sha256(encoded).hexdigest()
        if encoded_sha != raw['frames'][frame]['original_sha256']:
            raise ValueError('Original camera frame differs from the source clock witness')
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        image = output/f'{frame:06d}_{view_id}.png'
        if image.is_file() and digest(image) != encoded_sha:
            raise ValueError('Archived source image changed')
        if not image.is_file():
            image.write_bytes(encoded)
        assert Image.open(BytesIO(encoded)).format == 'PNG'
        index = names.index(view_id)
        item = dict(view_id=view_id, source_frame_id=int(ids[frame]), source_frame_index=frame,
                    source_time_s=float(times[frame]), archive_member=info['archive_member'],
                    image=str(image), image_sha256=encoded_sha, archive_encoded_sha256=encoded_sha, original_rgb=True,
                    camera_from_world=(extrinsics[frame,index]@np.linalg.inv(world)).tolist(),
                    intrinsics=intrinsics[frame,index].tolist())
        return verified_oakink_views(dict(source_id=source_id, views=[item]), calibration, raw, frame, source.motion)
    return times, views
