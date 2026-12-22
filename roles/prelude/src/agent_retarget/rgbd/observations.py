"""Raw observations before metric reconstruction, separate from its contract.

RGB plus a task prompt is sufficient here. Missing calibration/depth/assets are
absent information, never identity calibration, zero depth, or dataset labels.
The existing strict RGB-D contract remains the boundary for metric fusion.
"""
from pathlib import Path
import hashlib
import json
import subprocess

import numpy as np

from .rgbd_contract import InputError, load_manifest as load_metric_manifest, relative_file, relative_files, validate_frame_intrinsics, rigid_transform


SCHEMA = 'dex-visual-input-v1'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path,*,check_sensor_files=True):
    """Read only declared sensor files; do not search the surrounding dataset."""
    path = Path(path)
    value = json.loads(path.read_text())
    if value.get('schema_version') == 'dex-rgbd-input-v1':
        return load_metric_manifest(path,check_sensor_files=check_sensor_files)
    required = {'schema_version', 'sequence_id', 'camera', 'frames'}
    if value.get('schema_version') != SCHEMA or not required <= value.keys() or set(value) - required - {'object_assets','source_interval_s','prompt'}:
        raise InputError('Expected raw visual inputs only; annotations and execution results are not inputs')
    if any(not isinstance(value[k],str) or not value[k].strip() for k in ('sequence_id','prompt') if k in value):
        raise InputError('A named sequence and a nonempty task prompt, if supplied, are required')
    camera = value['camera']
    if not {'width', 'height'} <= camera.keys() or set(camera) - {'width', 'height', 'intrinsics', 'calibration_source', 'T_world_camera', 'extrinsic_source'}:
        raise InputError('Camera accepts image dimensions and optional attributed intrinsics')
    if any(type(camera[k]) is not int or camera[k] <= 0 for k in ('width', 'height')):
        raise InputError('Positive integer image dimensions required')
    if ('intrinsics' in camera) != ('calibration_source' in camera):
        raise InputError('Intrinsics and their measured/estimated attribution must appear together')
    if 'intrinsics' in camera:
        K = np.asarray(camera['intrinsics'], dtype=float)
        if (K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0
                or not np.allclose(K[2], [0, 0, 1]) or camera['calibration_source'] not in ('measured', 'estimated')):
            raise InputError('Invalid attributed pinhole intrinsics')
    if ('T_world_camera' in camera) != ('extrinsic_source' in camera):
        raise InputError('World transform and measured/estimated attribution must appear together')
    if 'T_world_camera' in camera:
        rigid_transform(camera['T_world_camera'])
        if camera['extrinsic_source'] not in ('measured','estimated'):
            raise InputError('Invalid world calibration attribution')
    times = []
    sensor_paths = []
    for frame in value['frames']:
        if not {'source_time_s', 'rgb'} <= frame.keys() or set(frame) - {'source_time_s', 'rgb', 'depth', 'intrinsics', 'calibration_source'}:
            raise InputError('Each frame contains RGB, its time and optional registered depth')
        validate_frame_intrinsics(frame)
        times.append(frame['source_time_s'])
        sensor_paths.append(frame['rgb'])
        if 'depth' in frame:
            depth = frame['depth']
            if set(depth) != {'file', 'time_s', 'source', 'scale_m_per_unit', 'registered_to_rgb', 'max_pair_skew_s'}:
                raise InputError('Depth needs its own time, metric scale, registration and source')
            if depth['source'] not in ('measured', 'estimated') or depth['registered_to_rgb'] is not True:
                raise InputError('Depth must be attributed and registered before pixel pairing')
            if (not np.isfinite([depth['time_s'], depth['scale_m_per_unit'], depth['max_pair_skew_s']]).all()
                    or depth['scale_m_per_unit'] <= 0 or not 0 <= depth['max_pair_skew_s'] <= .05
                    or abs(depth['time_s'] - frame['source_time_s']) > depth['max_pair_skew_s']):
                raise InputError('Invalid depth scale or RGB/depth pairing')
            sensor_paths.append(depth['file'])
    if check_sensor_files:
        relative_files(path.parent,sensor_paths)
    else:
        for name in sensor_paths:relative_file(path.parent,name,check_exists=False)
    interval = value.get('source_interval_s')
    if interval is not None:
        if (not isinstance(interval, list) or len(interval) != 2
                or any(type(t) not in (int, float) for t in interval)
                or not np.isfinite(interval).all() or interval[0] != 0 or interval[1] <= 0
                or not times or times[0] < 0 or times[-1] > interval[1]):
            raise InputError('Declared source interval must contain every original sensor timestamp')
    if len(times) < 2 or not np.isfinite(times).all() or (times[0] != 0 and interval is None) or not np.all(np.diff(times) > 0):
        raise InputError('Full source requires increasing finite timestamps beginning at zero')
    ids = []
    for asset in value.get('object_assets', []):
        if set(asset) != {'object_id', 'mesh', 'source'} or asset['source'] not in ('known_asset', 'reconstructed'):
            raise InputError('Optional geometry is separate from pose/motion truth')
        if not isinstance(asset['object_id'], str) or not asset['object_id']:
            raise InputError('Geometry needs an object identity')
        relative_file(path.parent, asset['mesh'])
        ids.append(asset['object_id'])
    if len(ids) != len(set(ids)):
        raise InputError('Duplicate object identities')
    return value


def depth_info(manifest, index):
    frame = manifest['frames'][index]
    if 'depth' not in frame:
        return None
    if manifest['schema_version'] == SCHEMA:
        return frame['depth']
    camera = manifest['camera']
    return dict(file=frame['depth'], time_s=frame['depth_time_s'], source=frame['depth_source'],
                scale_m_per_unit=camera['depth_scale_m_per_unit'], registered_to_rgb=True,
                max_pair_skew_s=camera['max_pair_skew_s'])


def read_frame(path, manifest, index):
    from PIL import Image
    path = Path(path)
    frame = manifest['frames'][index]
    rgb = np.asarray(Image.open(relative_file(path.parent, frame['rgb'])).convert('RGB'))
    shape = (manifest['camera']['height'], manifest['camera']['width'])
    if rgb.shape[:2] != shape:
        raise InputError('RGB dimensions differ from declared camera')
    info = depth_info(manifest, index)
    if info is None:
        return rgb, None
    file = relative_file(path.parent, info['file'])
    raw = np.load(file, allow_pickle=False) if file.suffix == '.npy' else np.asarray(Image.open(file))
    if raw.shape != shape:
        raise InputError('Registered depth dimensions differ from RGB')
    return rgb, raw.astype(float) * info['scale_m_per_unit']


def context(manifest):
    """Agent-visible projection: no paths, source IDs, GT annotations or scores."""
    depths = [depth_info(manifest, i) for i in range(len(manifest['frames']))]
    camera = manifest['camera']
    value = dict(prompt=manifest.get('prompt'), frame_count=len(manifest['frames']),
                source_duration_s=manifest.get('source_interval_s', [0, manifest['frames'][-1]['source_time_s']])[-1],
                image_size=[camera['width'], camera['height']],
                intrinsics=camera.get('intrinsics'), calibration_source=camera.get('calibration_source'),
                depth_frames=[i for i, d in enumerate(depths) if d is not None],
                depth_sources=sorted({d['source'] for d in depths if d is not None}),
                optional_assets=[{'handle': f'asset_{i}', 'source': a['source']}
                                 for i, a in enumerate(manifest.get('object_assets', []))],
                world_calibration_supplied='T_world_camera' in camera,
                authority='Sensor observations and optional geometry; no motion truth or executable reference')
    if 'source_interval_s' in manifest:
        value['observed_rgb_interval_s'] = [manifest['frames'][0]['source_time_s'],
                                            manifest['frames'][-1]['source_time_s']]
    return value


def import_video(video, output, *, sequence_id, prompt):
    """Decode every video frame at its presentation time; no FPS resampling.

    This is a host-side importer, not an agent filesystem capability. Original
    sensor frames should be preferred when available: decoding a published
    source video cannot recover timing or pixels lost in its earlier encoding.
    """
    video, output = Path(video).resolve(), Path(output).resolve()
    if not video.is_file() or not prompt.strip() or not sequence_id.strip():
        raise InputError('Existing source video, task prompt and sequence name required')
    if video.is_relative_to(output):
        raise InputError('Input and new output must be separate')
    signature = sha256(video)
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames',
        '-show_entries', 'frame=best_effort_timestamp_time,width,height', '-of', 'json', str(video)], text=True))
    frames = probe['frames']
    if len(frames) < 2:
        raise InputError('Source must contain at least two timestamped frames')
    times = np.asarray([float(f['best_effort_timestamp_time']) for f in frames])
    if not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise InputError('Missing or non-increasing source presentation timestamps')
    sizes = {(f['width'], f['height']) for f in frames}
    if len(sizes) != 1:
        raise InputError('Changing image dimensions require an explicit preprocessing adapter')
    width, height = sizes.pop()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'rgb').mkdir()
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-noautorotate', '-i', str(video),
                    '-map', '0:v:0', '-vsync', '0', '-threads', '2', '-start_number', '0',
                    str(output / 'rgb/%08d.png')], check=True)
    decoded = sorted((output / 'rgb').glob('*.png'))
    if len(decoded) != len(frames) or sha256(video) != signature:
        raise InputError('Full decode count or original input identity changed')
    manifest = dict(schema_version=SCHEMA, sequence_id=sequence_id, prompt=prompt,
                    camera=dict(width=width, height=height),
                    frames=[dict(source_time_s=float(t-times[0]), rgb=str(p.relative_to(output)))
                            for t, p in zip(times, decoded)])
    file = output / 'INPUT.json'
    file.write_text(json.dumps(manifest, indent=2))
    loaded = load(file)
    for i in range(len(frames)):
        read_frame(file, loaded, i)
    # Host-only record: never automatically projected into agent context.
    receipt = dict(source_video=str(video), source_sha256=signature, source_frame_count=len(frames),
                   source_first_pts_s=float(times[0]), source_last_pts_s=float(times[-1]),
                   clock_authority='Input video presentation timestamps, not verified capture timestamps',
                   rgb_decode='Lossless PNG of decoder output; no resize, rotation, frame drop or duplication',
                   original_sensor_pixels_claimed=False, manifest_sha256=sha256(file),
                   frames=[dict(file=str(p.relative_to(output)), sha256=sha256(p)) for p in decoded])
    (output / 'IMPORT.json').write_text(json.dumps(receipt, indent=2))
    return file


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Import a complete RGB video without privileged annotations')
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--prompt', required=True)
    args = parser.parse_args()
    print(import_video(args.video, args.output, sequence_id=args.name, prompt=args.prompt))
