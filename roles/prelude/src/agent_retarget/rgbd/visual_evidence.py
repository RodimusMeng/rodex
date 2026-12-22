"""Sensor evidence for estimated-input supervision and source-aligned publication.

RGB/depth are observations. WiLoR/MANO and object pose tracks remain estimates.
Selection is uniform over the complete source and never uses rollout outcomes.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import numpy as np
from .rgbd_contract import load_manifest, read_frame, relative_file
from . import observations
from agent_retarget.common import atomic_text, digest


def write(path, data):
    atomic_text(path, json.dumps(data, indent=2))


def prepare(manifest_path, output, samples=32, indices=None, *, bound_manifest=None):
    """Render source RGB and available depth, without inventing missing depth."""
    from PIL import Image, ImageDraw
    from matplotlib import colormaps
    manifest_path = Path(manifest_path).resolve()
    if bound_manifest is None:
        manifest = observations.load(manifest_path)
    else:
        manifest, original_sha256 = bound_manifest
        if digest(manifest_path) != original_sha256:
            raise ValueError('Source manifest changed during observation')
    if indices is not None and any(type(i) is not int for i in indices):
        raise ValueError('Evidence indices must be integers, not truncated floats')
    if indices is None and (type(samples) is not int or samples < 1):
        raise ValueError('Positive evidence sample count required')
    selected = np.unique(np.linspace(0, len(manifest['frames'])-1,
                         min(samples, len(manifest['frames'])), dtype=int)) if indices is None else np.unique(np.asarray(indices,dtype=int))
    if not len(selected) or selected.min()<0 or selected.max()>=len(manifest['frames']):
        raise ValueError('Evidence indices outside the sensor source')
    output = Path(output)
    receipt_path = output / 'MANIFEST.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt['source_manifest_sha256'] != digest(manifest_path):
            raise ValueError('Visual evidence source changed; use a new attempt')
        if [r['index'] for r in receipt['samples']] != selected.tolist():
            raise ValueError('Evidence request changed; use a distinct evidence query')
        for frame in receipt['samples']:
            if digest(output / frame['image']) != frame['image_sha256']:
                raise ValueError('Visual evidence changed')
            source = manifest['frames'][frame['index']]
            info = observations.depth_info(manifest, frame['index'])
            if (digest(relative_file(manifest_path.parent, source['rgb'])) != frame['rgb_sha256']
                    or (digest(relative_file(manifest_path.parent, info['file'])) if info else None) != frame['depth_sha256']):
                raise ValueError('Original sensor bytes changed after evidence creation')
        return receipt
    output.mkdir(parents=True, exist_ok=True)
    w, h = manifest['camera']['width'], manifest['camera']['height']
    records = []
    # Fixed metric range for every sequence; missing depth stays black.
    low, high = .1, 2.
    for i in selected:
        rgb, depth = observations.read_frame(manifest_path, manifest, int(i))
        info = observations.depth_info(manifest, int(i))
        if depth is not None:
            valid = np.isfinite(depth) & (depth > 0)
            color = (colormaps['turbo'](np.clip((depth-low)/(high-low), 0, 1))[..., :3]*255).astype(np.uint8)
            color[~valid] = 0
        frame = manifest['frames'][i]
        canvas = Image.new('RGB', (w*(2 if depth is not None else 1), h+48), '#101820')
        canvas.paste(Image.fromarray(rgb), (0, 48))
        if depth is not None:
            canvas.paste(Image.fromarray(color), (w, 48))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 5), f'Original RGB | source t={frame["source_time_s"]:.3f}s | sample {i}', fill='white')
        if depth is not None:
            draw.text((w+8, 5), f'Depth ({info["source"]}) | fixed 0.1-2.0 m | invalid=black', fill='white')
            draw.text((w+8, 24), 'Near=blue; far=red; outside display range clipped. Not confidence or GT pose.', fill='white')
        else:
            draw.text((8, 24), 'RGB only | no depth supplied for this frame', fill='white')
        name = f'frames/{int(i):06d}.jpg'
        path = output / name
        path.parent.mkdir(exist_ok=True)
        canvas.save(path, quality=94)
        grid=[]
        for ys in np.array_split(np.arange(h),6) if depth is not None else []:
            row=[]
            for xs in np.array_split(np.arange(w),8):
                patch=depth[np.ix_(ys,xs)];values=patch[np.isfinite(patch)&(patch>0)]
                row.append(dict(median_m=float(np.median(values)) if len(values) else None,valid_fraction=float(len(values)/patch.size)))
            grid.append(row)
        records.append(dict(index=int(i), source_time_s=frame['source_time_s'], image=name,
                            image_sha256=digest(path), rgb_sha256=digest(relative_file(manifest_path.parent, frame['rgb'])),
                            depth_sha256=digest(relative_file(manifest_path.parent, info['file'])) if info else None,
                            depth_source=info['source'] if info else None,
                            depth_valid_fraction=float(valid.mean()) if depth is not None else None,
                            metric_depth_grid_6x8=grid if depth is not None else None))
    receipt = dict(schema='dex-rgbd-visual-evidence-v1', source_manifest=str(manifest_path),
                   source_manifest_sha256=digest(manifest_path), sequence_id=manifest['sequence_id'],
                   source_frame_count=len(manifest['frames']), selection='Uniform full-source overview' if indices is None else 'Explicit evidence query; indices retained; no execution outcomes used',
                   samples=records, camera=manifest['camera'], clock=manifest.get('clock_provenance'),
                   source_duration_s=manifest['frames'][-1]['source_time_s'],
                   depth_display_range_m=[low, high], depth_raw_values_modified=False,
                   hand_estimate_authority='Third-party RGB reconstruction/depth fusion only; no dataset MANO or motion truth',
                   metric_authority='Images/depth are observational evidence, not ground-truth 6D poses or functional labels')
    write(receipt_path, receipt)
    return receipt


def publish(manifest_path, case):
    """Publish source RGB, depth, and an original-on-top comparison in one case."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    from matplotlib import colormaps
    case = Path(case)
    evidence = case / 'inputs/visual_evidence'
    receipt = prepare(manifest_path, evidence)
    manifest_path = Path(receipt['source_manifest'])
    manifest = load_manifest(manifest_path)
    video_dir = case / 'videos'
    video_dir.mkdir(exist_ok=True)
    source_dir = case / 'inputs/media'
    source_dir.mkdir(parents=True, exist_ok=True)
    internal_dir = case / 'execution/media'
    internal_dir.mkdir(parents=True, exist_ok=True)
    published = case / 'provenance/source_media.json'
    prior = json.loads(published.read_text()) if published.exists() else {}
    for kind in ('rgb', 'depth'):
        target = source_dir / ('source_' + kind + '.mp4')
        # Existing source_rgb provenance is verified by the enclosing manifest.
        if target.exists():
            continue
        temporary = source_dir / ('source_' + kind + '.partial.mp4')
        with imageio.get_writer(temporary, fps=30, codec='libx264', quality=7,
                                ffmpeg_params=['-threads', '2'], macro_block_size=1) as writer:
            times = np.asarray([f['source_time_s'] for f in manifest['frames']])
            last = None
            for t in np.arange(int(np.ceil(times[-1]*30))+1)/30:
                index = max(0, int(np.searchsorted(times, min(t, times[-1]), side='right')-1))
                if last != index:
                    rgb, depth = read_frame(manifest_path, manifest, index)
                    if kind == 'rgb':
                        image = rgb
                    else:
                        color = (colormaps['turbo'](np.clip((depth-.1)/1.9, 0, 1))[..., :3]*255).astype(np.uint8)
                        color[~(np.isfinite(depth) & (depth > 0))] = 0
                        canvas = Image.fromarray(color)
                        ImageDraw.Draw(canvas).text((8, 8), 'Depth: fixed 0.1-2.0m; invalid black; near blue / far red', fill='white')
                        image = np.asarray(canvas)
                    last = index
                writer.append_data(image)
        temporary.replace(target)
    comparison = internal_dir / 'comparison.mp4'
    if not comparison.exists():comparison = video_dir / 'comparison.mp4'
    composite = internal_dir / 'source_comparison.mp4'
    signature = digest(comparison) if comparison.exists() else None
    if comparison.exists() and (not composite.exists() or prior.get('comparison_sha256') != signature):
        temporary = composite.with_name('source_comparison.partial.mp4')
        # Relabel, without replacing or altering the archived comparison.
        filters = ('[0:v]fps=20,scale=640:480,pad=1280:528:320:48:black,'
                   "drawtext=text='ORIGINAL SENSOR RGB - declared source clock':x=20:y=12:fontcolor=white:fontsize=20[top];"
                   '[1:v]fps=20,drawbox=x=0:y=0:w=640:h=25:color=black:t=fill,'
                   "drawtext=text='ASTRA-CONDITIONED KINEMATIC REFERENCE - NOT GT':x=8:y=7:fontcolor=white:fontsize=16[bottom];"
                   '[top][bottom]vstack=inputs=2:shortest=1[v]')
        subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
                        '-i', str(source_dir/'source_rgb.mp4'), '-i', str(comparison),
                        '-filter_complex_threads', '1', '-filter_complex', filters, '-map', '[v]',
                        '-an', '-c:v', 'libx264', '-threads', '2', '-crf', '20', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', str(temporary)], check=True)
        temporary.replace(composite)
    receipt = dict(receipt, comparison_sha256=signature,
                   media={p.name:dict(sha256=digest(p), size=p.stat().st_size)
                          for p in [source_dir/'source_rgb.mp4', source_dir/'source_depth.mp4', composite] if p.exists()},
                   source_video_is_reencoded=True, original_selected_rgb_frames_preserved=True,
                   raw_source_is_not_ik=True, archived_comparison_unchanged=True)
    write(published, receipt)
    return receipt
