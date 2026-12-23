"""Localize scene/depth contradictions without changing admission or geometry.

FoundationPose's upstream erosion rule is reported only as a diagnostic. Raw
observations, candidate scores and acceptance remain unchanged. This exposes
actual pixels to the agent instead of asking it to optimize an aggregate score.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
from .rgbd_contract import intrinsics_at
import json
import numpy as np
from PIL import Image, ImageDraw

from .rgbd_contract import load_manifest, read_frame
from .scene_geometry import ray_box_depth
from .visual_evidence import digest, write


def diagnose(manifest, scene_path, output):
    manifest, scene_path, output = map(lambda p: Path(p).resolve(), (manifest, scene_path, output))
    m = load_manifest(manifest)
    scene = json.loads(scene_path.read_text())
    if scene['input_sha256'].get(str(manifest)) != digest(manifest):
        raise ValueError('Candidate source differs')
    if len(scene['supports']) != 1:
        raise ValueError('Cuboid diagnostic requires one declared solid')
    output.mkdir(parents=True, exist_ok=False)
    vertices = np.asarray(scene['supports'][0]['solid_vertices_camera_m'])
    basis = np.asarray(scene['T_world_camera_estimated'])[:3, :3].T
    lower, upper = (vertices @ basis).min(0), (vertices @ basis).max(0)
    w, h = m['camera']['width'], m['camera']['height']
    yy, xx = np.mgrid[:h:4, :w:4]
    uv = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)], axis=1)
    rows, points = [], []
    for i, frame in enumerate(m['frames']):
        K=intrinsics_at(m,i)
        rays = np.linalg.solve(K, uv.T).T
        entry, hits = ray_box_depth(rays, basis, lower, upper)
        _, depth = read_frame(manifest, m, i)
        measured = depth[::4, ::4].ravel()
        valid = hits & np.isfinite(measured) & (measured > 0)
        bad = np.flatnonzero(valid & ((measured - entry) > .008))
        filtered = 0
        for index in bad:
            u, v = int(uv[index, 0]), int(uv[index, 1])
            z = float(measured[index])
            patch = depth[max(0, v-2):min(h, v+3), max(0, u-2):min(w, u+3)]
            # Utils.py erode_depth defaults, evaluated only at conflicting rays.
            fraction = float(np.mean((patch < .001) | (patch >= 100) | (np.abs(patch-z) > .001)))
            excluded = z < .001 or z >= 100 or fraction > .8
            filtered += int(excluded)
            points.append([i, frame['source_time_s'], u, v, z, float(entry[index]),
                           float(z-entry[index]), fraction, int(excluded)])
        rows.append(dict(frame_index=i, source_time_s=frame['source_time_s'],
                         conflicting_rays=len(bad), would_erode_in_foundationpose=filtered,
                         checked_rays=int(valid.sum())))
    array = np.asarray(points, dtype=float).reshape(-1, 9)
    atomic_npz(np.savez_compressed, output/'CONFLICTS.npz', samples=array,
        columns=np.asarray(['frame_index','source_time_s','u','v','measured_z_m',
                            'candidate_z_m','free_space_error_m','neighbor_disagreement_fraction',
                            'foundationpose_would_erode']))
    overlays = []
    for row in sorted(rows, key=lambda x: -x['conflicting_rays'])[:4]:
        if not row['conflicting_rays']:
            continue
        i = row['frame_index']
        rgb, _ = read_frame(manifest, m, i)
        K=intrinsics_at(m,i)
        canvas = Image.fromarray(rgb); draw = ImageDraw.Draw(canvas)
        projection = vertices @ K.T
        pixels = projection[:, :2] / projection[:, 2, None]
        for a in range(8):
            for b in range(a+1, 8):
                if (a ^ b) in (1, 2, 4):
                    draw.line([tuple(pixels[a]), tuple(pixels[b])], fill=(255,180,20), width=1)
        selected = array[array[:, 0] == i]
        for point in selected:
            u, v = point[2:4]
            draw.ellipse((u-4, v-4, u+4, v+4), outline=(255,0,0), width=2)
        draw.text((8,8), f'Raw depth conflicts: {len(selected)}; candidate unchanged', fill='white')
        path = output/f'conflicts_{i:06d}.jpg'; canvas.save(path, quality=94)
        overlays.append(dict(frame_index=i, source_time_s=row['source_time_s'],
                             path=path.name, sha256=digest(path)))
    result = dict(schema='dex-scene-conflict-diagnostic-v1', scene_sha256=digest(scene_path),
        source_sha256=digest(manifest), source_frames=len(rows), checked_rays=sum(r['checked_rays'] for r in rows),
        conflicting_rays=len(array), would_erode_in_foundationpose=sum(r['would_erode_in_foundationpose'] for r in rows),
        top_conflicts=array[np.argsort(-array[:,6])[:16]].tolist(),
        conflict_columns=['frame_index','source_time_s','u','v','measured_z_m','candidate_z_m',
                          'free_space_error_m','neighbor_disagreement_fraction','foundationpose_would_erode'],
        all_frame_checks=rows, overlays=overlays, geometry_modified=False, acceptance_modified=False,
        preprocessing_applied=False,
        preprocessing_reference='NVlabs/FoundationPose Utils.py erode_depth: radius=2, depth_diff_thres=.001, ratio_thres=.8, zfar=100')
    write(output/'DIAGNOSTIC.json', result)
    return result


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    for name in ('manifest','scene','output'): parser.add_argument('--'+name, type=Path, required=True)
    args=parser.parse_args()
    result=diagnose(args.manifest,args.scene,args.output)
    print(json.dumps({k:result[k] for k in ('conflicting_rays','would_erode_in_foundationpose','preprocessing_applied')}))
