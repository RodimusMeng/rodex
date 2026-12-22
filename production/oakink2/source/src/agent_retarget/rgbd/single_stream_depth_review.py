"""Immutable single-camera depth audit and visual review packet.

This creates observations for the depth agent, never a synthetic approval or a
temporal filter. Image stability is a diagnostic, not proof of static geometry.
"""
from pathlib import Path
import json
import numpy as np
from agent_retarget.common import digest, dump
from .rgbd_contract import load_manifest, read_frame, intrinsics_at


def prepare(manifest, output):
    from PIL import Image, ImageDraw
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    envelope = json.loads(manifest.read_text())
    moving = envelope.get('schema') == 'dex-calibrated-rgbd-sequence-v1'
    if moving:
        from .multiview_rgbd_sequence import load
        m = load(manifest,visual_review=True)
    else:
        m = load_manifest(manifest)
    def read(index):
        if not moving:
            return read_frame(manifest, m, index)
        f = m['frames'][index]
        rgb = np.asarray(Image.open(manifest.parent/f['rgb']).convert('RGB'))
        d = np.load(manifest.parent/f['depth'], allow_pickle=False).astype(float)
        if rgb.shape[:2] != d.shape:
            raise ValueError('Registered depth grid changed')
        return rgb, d
    output.mkdir(parents=True, exist_ok=False)
    bound = {str(manifest): digest(manifest)}
    rows, previous, sampled = [], None, []
    for i, frame in enumerate(m['frames']):
        rgb, depth = read(i)
        valid = np.isfinite(depth) & (depth > 0)
        for key in ('rgb', 'depth'):
            p = manifest.parent / frame[key]
            bound[str(p)] = digest(p)
        sample = depth[::16, ::16]
        sampled.extend(sample[np.isfinite(sample) & (sample > 0)].tolist())
        row = dict(frame=i, source_time_s=frame['source_time_s'],
                   depth_source=m['depth_source'] if moving else frame['depth_source'],
                   invalid_fraction=float(1-valid.mean()))
        if previous is not None:
            old_rgb, old_depth, old_k, old_pose = previous
            # Identical pixels can be compared only under unchanged K/E.
            stable = np.max(np.abs(rgb.astype(np.int16)-old_rgb.astype(np.int16)), axis=2) <= 3
            keep = valid & np.isfinite(old_depth) & (old_depth > 0) & stable
            current_pose = frame.get('T_calibration_source_camera', m['camera'].get('T_world_camera'))
            if (not np.array_equal(old_k, intrinsics_at(m, i))
                    or not np.allclose(old_pose, current_pose, atol=1e-10, rtol=0)):
                keep[:] = False
            step = np.abs(depth[keep]-old_depth[keep])
            row.update(appearance_stable_pixels=int(keep.sum()),
                       stable_depth_step_p95_m=float(np.percentile(step, 95)) if len(step) else None,
                       stability_does_not_prove_static_surface=True)
            if moving:
                from .consistency import _pair
                row['temporal_static_scene_hypothesis_reprojection'] = _pair(
                    m['frames'][i-1], frame, old_depth, depth, old_rgb, rgb)
                row['reprojection_residual_may_include_real_object_motion'] = True
        rows.append(row)
        previous = rgb, depth, intrinsics_at(m, i), frame.get('T_calibration_source_camera', m['camera'].get('T_world_camera'))
    lo, hi = np.percentile(sampled, [2, 98]) if sampled else (0., 1.)
    if hi <= lo:
        hi = lo + 1e-6
    selected = set(np.linspace(0, len(rows)-1, 5).round().astype(int).tolist())
    peaks = sorted(rows, key=lambda r: max(r.get('stable_depth_step_p95_m') or 0,
        r.get('temporal_static_scene_hypothesis_reprojection',{}).get('p95_absolute_residual_m') or 0), reverse=True)
    selected.update(r['frame'] for r in peaks[:3])
    selected.update(max(0, r['frame']-1) for r in peaks[:3])
    selected.update(min(len(rows)-1, r['frame']+1) for r in peaks[:3])
    images = []
    for i in sorted(selected):
        rgb, depth = read(i)
        valid = np.isfinite(depth) & (depth > 0)
        gray = np.clip((depth-lo)/(hi-lo), 0, 1)
        colors = np.stack([gray, 1-np.abs(2*gray-1), 1-gray], axis=-1)
        colors[~valid] = 0
        w, h = rgb.shape[1], rgb.shape[0]
        canvas = Image.new('RGB', (w*2, h+32))
        canvas.paste(Image.fromarray(rgb), (0, 32))
        canvas.paste(Image.fromarray((colors*255).astype(np.uint8)), (w, 32))
        ImageDraw.Draw(canvas).text((8, 8),
            f"frame {i} | t={m['frames'][i]['source_time_s']:.6f}s | RGB / {rows[i]['depth_source']} depth | shared range {lo:.3f}..{hi:.3f}m",
            fill='white')
        p = output / f'rgbd_{i:06d}.jpg'
        canvas.save(p, quality=94)
        images.append(dict(path=str(p), sha256=digest(p), frame=i,
                           source_time_s=m['frames'][i]['source_time_s']))
    for p, h in bound.items():
        if digest(p) != h:
            raise ValueError('Input changed during depth audit')
    record = dict(schema='dex-single-stream-depth-review-packet-v1',
        manifest=str(manifest), input_sha256=bound, frames=rows, images=images,
        camera_count=1, full_source_frames=len(rows), source_interval_s=m.get('source_interval_s'),
        measured_per_frame_camera_poses=moving and m.get('calibration_source')=='measured',
        shared_depth_display_range=[float(lo),float(hi)],
        depth_is_estimated=any(row['depth_source']=='estimated' for row in rows),
        maps_modified=False, actual_agent_review_complete=False,
        allowed_for_new_downstream_consumption=False,
        review_objectives=[
            'Inspect full-clock coverage and priority before/current/after RGB-depth pairs.',
            'Distinguish real image motion, occlusion/disocclusion, boundary leakage and depth-only jumps.',
            'Request additional same-camera crops/frames when these pairs do not resolve the uncertainty.',
            'Keep raw arrays; any proposed correction needs evidence and a new version with explicit changed-pixel masks.',
            'Do not blend moving hand/object boundaries or treat appearance stability as proven static background.',
            'Release the exact inspected manifest only after the agent records its substantive findings.'
        ])
    dump(output/'DEPTH_REVIEW_PACKET.json', record)
    return output/'DEPTH_REVIEW_PACKET.json'


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('manifest', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    print(prepare(args.manifest, args.output))
