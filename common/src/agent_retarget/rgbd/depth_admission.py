"""Versioned source-depth review before calibrated consumers."""

from pathlib import Path
import json
import os
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from agent_retarget.common import digest, dump
from agent_retarget.rgbd.rgbd_contract import relative_file
from agent_retarget.rua.prelude_depth import reconcile_pixels
from .single_stream_depth_review import prepare


def read(path):
    return json.loads(Path(path).read_text())


def rectangle(shape, box):
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError('Choose a bounded box on the registered source image')
    h, w = shape
    mask = np.zeros(shape, bool)
    mask[int(y0*h):int(np.ceil(y1*h)), int(x0*w):int(np.ceil(x1*w))] = True
    return mask


def fixed_camera(packet):
    frames = packet['frames']
    K, T = (np.asarray(frames[0][key]) for key in ('intrinsics', 'T_calibration_source_camera'))
    return (packet.get('calibration_source') == 'measured'
            and not packet.get('camera_pose_changes', False)
            and all(np.allclose(f['intrinsics'], K, atol=1e-8, rtol=0)
                    and np.allclose(f['T_calibration_source_camera'], T, atol=1e-8, rtol=0)
                    for f in frames))


def _rgb(manifest, frame):
    with Image.open(manifest.parent/frame['rgb']) as image:
        return np.asarray(image.convert('RGB'))


def _depth(manifest, frame):
    return np.load(manifest.parent/frame['depth'], allow_pickle=False)


def propose(manifest, output, edit, repeat_depth):
    packet = read(manifest)
    frames = packet['frames']
    mode = edit['mode']
    first, last = edit['first_frame'], edit['last_frame']
    if packet['depth_source'] != 'estimated':
        raise ValueError('Measured depth is retained')
    if not 0 <= first <= last < len(frames) or last-first > 24:
        raise ValueError('Select a valid local source window of at most 25 frames')
    if mode == 'static_background' and (not fixed_camera(packet) or first == 0 or last+1 == len(frames)):
        raise ValueError('Static repair needs verified fixed calibration and adjacent observations')
    if mode == 'operation_repeat' and first != last:
        raise ValueError('Operation repair uses exactly one RGB observation with two repeat estimates')
    if mode not in ('static_background', 'operation_repeat'):
        raise ValueError('Select a supported depth repair')
    changed = {}
    stats = {}
    for index in range(first, last+1):
        row = frames[index]
        if row.get('depth_source',packet['depth_source']) == 'measured':
            raise ValueError('Measured depth is retained')
        current = _depth(manifest, row)
        region = rectangle(current.shape, edit['box'])
        if mode == 'static_background':
            region &= ~rectangle(current.shape, edit['protected_hand_object_box'])
            a, b = frames[index-1], frames[index+1]
            rgb = _rgb(manifest, row).astype(np.int16)
            region &= np.max(abs(_rgb(manifest, a)-rgb), axis=2) <= 3
            region &= np.max(abs(_rgb(manifest, b)-rgb), axis=2) <= 3
            first_map, second_map = _depth(manifest, a), _depth(manifest, b)
        else:
            first_map, second_map = repeat_depth(manifest, index, output.parent/(output.name+'_repeats'))
        if first_map.shape != current.shape or second_map.shape != current.shape:
            raise ValueError('Repeat maps must use the current registered grid')
        adjusted, mask = reconcile_pixels(current, first_map, second_map, region)
        if mask.any():
            changed[index] = (adjusted.astype(current.dtype), mask)
            stats[index] = dict(source_time_s=row['source_time_s'], corrected_pixels=int(mask.sum()),
                                p95_depth_change_m=float(np.quantile(abs(adjusted[mask]-current[mask]), .95)))
    if not changed:
        raise ValueError('The selected region has no bounded depth correction supported by both observations')
    return _write_candidate(manifest, output, edit, frames, changed, stats)


def conservative_overlap(manifest, output):
    """Reconcile only agreeing depth from overlaps of the identical RGB frame."""
    packet = read(manifest)
    prepared = manifest.parent/'SAME_FRAME_REPEATS.json'
    if packet['depth_source'] != 'estimated' or not prepared.is_file():
        return None
    report = read(prepared)
    if report['manifest_sha256'] != digest(manifest):
        raise ValueError('Depth overlap bank belongs to a different registered source')
    changed, stats = {}, {}
    frames = packet['frames']
    for repeat in report['repeats']:
        index = repeat['frame']
        row = frames[index]
        if row.get('depth_source',packet['depth_source']) == 'measured':
            continue
        rgb_path = relative_file(manifest.parent, row['rgb'])
        repeat_path = relative_file(manifest.parent, repeat['path'])
        if (repeat['source_rgb_sha256'] != digest(rgb_path)
                or repeat['source_time_s'] != row['source_time_s']
                or repeat['sha256'] != digest(repeat_path)):
            raise ValueError('A conservative overlap changed image, time or depth contents')
        current, alternative = _depth(manifest, row), np.load(repeat_path, allow_pickle=False)
        if current.shape != alternative.shape:
            raise ValueError('A conservative overlap left the registered grid')
        adjusted, mask = reconcile_pixels(current, current, alternative, np.ones(current.shape, bool),
                                          min_change_m=.001)
        if mask.any():
            changed[index] = (adjusted.astype(current.dtype), mask)
            stats[index] = dict(source_time_s=row['source_time_s'], corrected_pixels=int(mask.sum()),
                                p95_depth_change_m=float(np.quantile(abs(adjusted[mask]-current[mask]), .95)))
    if changed:
        return _write_candidate(manifest, output, dict(mode='agreeing_same_frame_overlap',
                                evidence_sha256=digest(prepared)), frames, changed, stats)
    return None


def _write_candidate(manifest, output, edit, frames, changed, stats):
    packet = read(manifest)
    output.mkdir()
    for i, row in enumerate(frames):
        for key in ('rgb', 'depth'):
            old, new = (root/row[key] for root in (manifest.parent, output))
            new.parent.mkdir(parents=True, exist_ok=True)
            if key == 'depth' and i in changed:
                np.save(new, changed[i][0])
                np.save(output/f'changed_{i:06d}.npy', changed[i][1])
            else:
                try:
                    os.link(old, new)
                except OSError:
                    shutil.copyfile(old, new)
    for name in ('CAMERA_TRAJECTORY.npz', 'PROGRESS.json'):
        if (manifest.parent/name).is_file():
            shutil.copyfile(manifest.parent/name, output/name)
    target = output/'RGBD_SEQUENCE.json'
    dump(target, packet)
    result = dict(before=dict(path=str(manifest),sha256=digest(manifest)),
                  after=dict(path=str(target),sha256=digest(target)), edit=edit,
                  frames={i:record['corrected_pixels'] for i,record in stats.items()}, frame_stats=stats)
    dump(output/'REVISION.json',result)
    return target, result


def visual_pair(manifest, directory, indices, *, before=None, scale=None):
    directory.mkdir()
    packet = read(manifest)
    rows = []
    for i in sorted(set(indices)):
        frame = packet['frames'][i]
        rgb = _rgb(manifest, frame)
        depth = _depth(manifest, frame)
        prior = _depth(before, frame) if before is not None else depth
        valid = np.isfinite(prior) & (prior > 0)
        low, high = scale if scale is not None else (np.percentile(prior[valid], [5, 95]) if valid.any() else (0.,1.))
        def color(values):
            ratio = np.clip((values-low)/max(high-low, 1e-6), 0, 1)
            invalid = ~np.isfinite(values) | (values <= 0)
            ratio[invalid] = 0
            pixels = (255*np.stack([ratio, 1-abs(2*ratio-1), 1-ratio], axis=-1)).astype(np.uint8)
            pixels[invalid] = 0
            return pixels
        if before is None:
            images = (rgb, color(depth))
        else:
            mask = np.isfinite(depth) & np.isfinite(prior) & (abs(depth-prior) > 1e-6)
            changed = rgb.copy()
            changed[mask] = (255, 80, 90)
            images = (rgb, color(prior), color(depth), changed)
        size = 360
        canvas = Image.new('RGB',(size*len(images), size+28),'#10202e')
        label = 'RGB / depth' if before is None else 'RGB / before / candidate / changed pixels'
        ImageDraw.Draw(canvas).text((8, 8), f'Frame {i} | {label} | same depth scale', fill='white')
        for column, array in enumerate(images):
            image = ImageOps.contain(Image.fromarray(array),(size,size))
            canvas.paste(image,(column*size+(size-image.width)//2,28))
        path = directory/f'frame_{i:06d}.jpg'
        canvas.save(path, quality=92)
        rows.append(dict(path=str(path), sha256=digest(path), frame=i))
    return rows


def fingerprints(manifest):
    packet = read(manifest)
    leaves = {str(manifest):digest(manifest)}
    for row in packet['frames']:
        for key in ('rgb','depth'):
            path = manifest.parent/row[key]
            leaves[str(path)] = digest(path)
    camera = manifest.parent/'CAMERA_TRAJECTORY.npz'
    if camera.is_file():
        leaves[str(camera)] = digest(camera)
    return leaves


def release(manifest, output, decision_receipt, evidence, *, keep_reason, reviewed_files, adopted=(),
            source_operation=None):
    if fingerprints(manifest)!=reviewed_files or any(digest(Path(row['path']))!=row['sha256'] for row in evidence):
        raise ValueError('Source depth or its review images changed during Agent review')
    operation={}
    if source_operation is not None:
        context=source_operation.depth_review_context(manifest)
        operation=dict(source_task_card=source_operation.binding,source_manifest=str(source_operation.manifest),
                       source_operation_phase_ids=[phase['id'] for phase in context['phases']])
    dump(output, dict(schema='dex-reviewed-source-depth-v1', manifest=str(manifest),
                      files=reviewed_files, decision=decision_receipt, images=evidence,
                      adopted=list(adopted), reason=keep_reason,**operation))
    return output


def record_supplied_measurements(manifest, output):
    manifest=Path(manifest).resolve()
    packet=read(manifest)
    if (packet['depth_source']!='measured' or
        any(row.get('depth_source','measured')!='measured' for row in packet['frames'])):
        raise ValueError('Only registered measured depth can bypass estimated-depth selection')
    dump(output,dict(schema='dex-supplied-measured-depth-v1',manifest=str(manifest),
                     files=fingerprints(manifest),model_called=False))
    return output


def approved_depth(receipt):
    admission = read(receipt)
    schema=admission.get('schema')
    if schema not in ('dex-reviewed-source-depth-v1','dex-supplied-measured-depth-v1'):
        raise ValueError('A valid source depth review receipt is required')
    if schema=='dex-reviewed-source-depth-v1':
        decision=admission['decision']
        path=Path(decision['path'])
        if digest(path)!=decision['sha256'] or read(path)['decision']['action']!='accept':
            raise ValueError('The bound Agent depth decision is unavailable or no longer accepts this version')
    else:
        manifest=Path(admission['manifest'])
        packet=read(manifest)
        if (packet['depth_source']!='measured' or
            any(row.get('depth_source','measured')!='measured' for row in packet['frames']) or
            fingerprints(manifest)!=admission['files']):
            raise ValueError('Supplied measured depth no longer matches its receipt')
        return manifest
    for name, sha in admission['files'].items():
        if digest(Path(name)) != sha:
            raise ValueError('Reviewed RGB-D data changed after admission')
    if admission.get('source_task_card'):
        from agent_retarget.rua.prelude_semantic_handoff import SourceOperation
        operation=SourceOperation(admission['source_task_card'],admission['source_manifest'])
        if list(operation.phases)!=admission['source_operation_phase_ids']:
            raise ValueError('Reviewed depth differs from the admitted source operation phases')
    return Path(admission['manifest'])


def prepare_review(manifest, directory):
    packet_path = prepare(manifest, directory)
    return read(packet_path)


def save_overlap(manifest_root, index, rgb, time, depth):
    folder = manifest_root/'overlap_repeats'
    folder.mkdir(exist_ok=True)
    path = folder/f'{index:06d}.npy'
    np.save(path, depth)
    return dict(frame=index, path=str(path.relative_to(manifest_root)), sha256=digest(path),
                source_rgb_sha256=digest(rgb), source_time_s=time)
