"""Publish the calibrated camera binding once for consumers of a provided source."""
import json
from pathlib import Path

import numpy as np

from agent_retarget.common import digest, dump

SCHEMA = 'dex-provided-calibrated-camera-handoff-v1'


def publish(source, manifest, inputs, output):
    if str(source.dataset).casefold() != 'oakink2' or not {'camera.npz', 'camera.json'} <= set(inputs):
        return None
    manifest = Path(manifest).resolve()
    clock = manifest.parent / 'SOURCE_CLOCK_RECEIPT.json'
    if not clock.is_file():
        return None
    proof = json.loads(clock.read_bytes())
    selected = Path(inputs['camera.npz']).resolve(strict=True)
    metadata = Path(inputs['camera.json']).resolve(strict=True)
    if proof['source'] != source.original_source_id or proof['manifest_sha256'] != digest(manifest):
        raise ValueError('The observed RGB and calibration must declare the same original source clock')
    rows = proof['frames']
    with np.load(selected, allow_pickle=False) as camera:
        names = list(map(str, camera['camera_names']))
        if (not np.array_equal(camera['image_frame_ids'], [row['source_frame_id'] for row in rows])
                or not np.array_equal(camera['source_time_s'], [row['source_time_s'] for row in rows])
                or camera['intrinsics'].shape != (len(rows), len(names), 3, 3)
                or camera['extrinsics'].shape != (len(rows), len(names), 4, 4)
                or proof['view'] not in names or len(names) != len(set(names))):
            raise ValueError('Provided camera IDs, calibration arrays or frame clock are inconsistent')
    files = {str(p): digest(p) for p in (selected, metadata, clock, manifest)}
    document = dict(schema=SCHEMA, source=source.original_source_id, camera=str(selected),
                    camera_metadata=str(metadata), clock=str(clock), manifest=str(manifest),
                    primary_camera=proof['view'], camera_ids=names, frame_count=len(rows),
                    archive_revision=proof['archive_revision'], archive_sha256=proof['archive_sha256'],
                    input_sha256=files)
    dump(output, document)
    return dict(path=str(output), sha256=digest(output))


def verify(handoff, source, manifest, inputs):
    path = Path(handoff['path']).resolve(strict=True)
    if digest(path) != handoff['sha256']:
        raise ValueError('Provided camera handoff changed')
    value = json.loads(path.read_bytes())
    if (value['schema'] != SCHEMA or value['source'] != source.original_source_id
            or Path(value['manifest']).resolve() != Path(manifest).resolve()
            or any(Path(value[k]).resolve() != Path(inputs[n]).resolve()
                   for k, n in [('camera', 'camera.npz'), ('camera_metadata', 'camera.json')])
            or any(digest(name) != expected for name, expected in value['input_sha256'].items())):
        raise ValueError('Provided camera handoff names a different source, calibration or RGB clock')
    return path, value
