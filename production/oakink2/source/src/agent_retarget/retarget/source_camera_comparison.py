"""Matched RGB and replay views for moving-camera tasks with registered rectification."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

from agent_retarget.common import digest, dump
from agent_retarget.rgbd.moving_camera import relative_camera_poses
from .stage_source import receipt


def render_batch(manifest, candidate, destination, indices, *, detail_box=None):
    if not indices:
        return {}
    if not any((candidate / "inputs" / filename).is_file() for filename in ("BUNDLE.json", "SOURCE.json")):
        return {}
    _, source = receipt(candidate / "inputs")
    originals = source.get('additional_original_inputs', {})
    provided_camera = (candidate/'inputs/SOURCE.json').is_file() and bool(
        {'camera.json', 'camera.npz'}.intersection(originals))
    if not provided_camera:
        if not source.get("camera_trajectory") or not source.get("observed_scene"):
            return {}
        camera = source["camera_trajectory"]
        if digest(camera["receipt"]) != camera["receipt_sha256"]:
            raise ValueError("Moving-camera receipt changed before rendering")
        calibration = json.loads(Path(camera["receipt"]).read_text())
        if not calibration.get("rectified_manifest") or not calibration.get("rectified_rgb_hashes"):
            return {}
    destination.mkdir(parents=True, exist_ok=True)
    package = Path(__file__).resolve().parents[2]
    bootstrap = ("import sys,runpy;sys.path.insert(0,sys.argv.pop(1));"
                 "runpy.run_module('agent_retarget.retarget.source_camera_comparison',run_name='__main__')")
    command = [sys.executable, "-c", bootstrap, str(package), str(manifest), str(candidate),
               str(destination), *map(str, indices)]
    if detail_box is not None:
        command.extend(("--detail-box", json.dumps(detail_box)))
    env = dict(os.environ, MUJOCO_GL="egl", PYTHONDONTWRITEBYTECODE="1")
    if device := env.get("DEX_RUA_RENDER_EGL_DEVICE_ID"):
        env["MUJOCO_EGL_DEVICE_ID"] = device
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=180)
    if result.returncode:
        raise RuntimeError("Source-camera render failed. Retain the execution and retry the view: " + result.stderr[-1200:])
    return {int(k): v for k, v in json.loads(result.stdout).items()}


def write_images(manifest, candidate, destination, indices, *, detail_box=None):
    import mujoco as mj
    from .source_pose_view import render_source_grid
    from .execution import restore_integration_state
    from .media_scene import hide_inactive_hands, hide_noncolliding_planes, readable_display
    from .reference_media import _display_camera_transform

    _, source = receipt(candidate / "inputs")
    if (candidate/'inputs/SOURCE.json').is_file() and {'camera.npz','camera.json'}.intersection(source.get('additional_original_inputs', {})):
        from .registered_video_camera import candidate_camera
        sensors = json.loads(manifest.read_bytes())
        registered = candidate_camera(manifest, sensors, candidate)
        if registered is not None:
            return write_captured_views(manifest, candidate, destination, indices, detail_box, source, registered)
        if not source.get('observed_scene') or not source.get('camera_trajectory'):
            return {}
    camera = source["camera_trajectory"]
    geometry = Path(source["observed_scene"])
    if digest(geometry) != source["observed_scene_sha256"]:
        raise ValueError("Source scene differs from the compiled scene binding")
    calibration = json.loads(Path(camera["receipt"]).read_text())
    rectified = Path(calibration["rectified_manifest"])
    if digest(rectified) != calibration["rectified_manifest_sha256"]:
        raise ValueError("Rectified RGB inventory changed")
    rgb = json.loads(rectified.read_text())["frames"]
    sensors = json.loads(manifest.read_text())
    frames = sensors["frames"]
    relative = relative_camera_poses(camera, manifest, frames)
    if [r["source_time_s"] for r in rgb] != [r["source_time_s"] for r in frames]:
        raise ValueError("Rectified images use a different source clock")
    world = _display_camera_transform(manifest, sensors, candidate/"inputs", source)
    if world is None:
        raise ValueError("No native world transform binds the registered source camera to this replay")
    world = np.asarray(world)
    model = mj.MjModel.from_binary_path(str(candidate / "execution/model.mjb"))
    archive_path = candidate / "execution/execution.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        data = restore_integration_state(model, archive["initial_integration_state"])
        qpos = np.vstack((data.qpos.copy(), archive["qpos"]))
        times = np.r_[0., archive["reference_source_time_s"]]
    hide_inactive_hands(model, source["active_hands"])
    hide_noncolliding_planes(model)
    with np.load(candidate / "prepared/reference.npz", allow_pickle=False) as reference:
        display, _ = readable_display(model, reference["object_poses"][:, :, :3])
    K = calibration["intrinsics"]
    first_path = rectified.parent / rgb[indices[0]]["rgb"]
    with Image.open(first_path) as im:
        width, height = im.size
    scale = min(480 / max(width, height), 1.)
    crop = None
    if detail_box is not None:
        extent = np.asarray(detail_box, dtype=float)
        if (extent.shape != (4,) or not np.isfinite(extent).all()
                or np.any(extent < 0) or np.any(extent > 1)
                or np.any(extent[2:] <= extent[:2])):
            raise ValueError("Use normalized [left, top, right, bottom] in the rectified source image")
        span = (extent[2:] - extent[:2]) * [width, height]
        if np.any(span < 1):
            raise ValueError("The detail box must contain source pixels in both dimensions")
        scale = min(max(scale, 560 / max(span)), 1536 / max(width, height), 1.)
    size = (max(1, round(scale*width)), max(1, round(scale*height)))
    if detail_box is not None:
        pixels = extent * [size[0], size[1], size[0], size[1]]
        crop = tuple(map(int, np.r_[np.floor(pixels[:2]), np.ceil(pixels[2:])]))
        model.vis.global_.offwidth = max(size[0], model.vis.global_.offwidth)
        model.vis.global_.offheight = max(size[1], model.vis.global_.offheight)
    pane = (crop[2] - crop[0], crop[3] - crop[1]) if crop else size
    result = {}
    projection_file = destination / "REGISTERED_PROJECTIONS.json"
    binding = dict(camera_receipt_sha256=camera["receipt_sha256"],
                   model_sha256=digest(candidate/"execution/model.mjb"),
                   replay_sha256=digest(archive_path))
    projection = json.loads(projection_file.read_text()) if projection_file.is_file() else dict(
        binding=binding, coordinate_convention="Column vectors, native world metres to rectified pixel centres. Divide the first two homogeneous coordinates by positive camera Z.",
        source_size_px=[width,height], pane_size_px=list(pane), pane_label_height_px=22, frames={})
    if projection["binding"] != binding:
        raise ValueError("Registered projections belong to a different camera, compiled model or replay")
    manifest_sha = digest(manifest)
    matrix = np.array([[K["fx"],0.,K["cx"]],[0.,K["fy"],K["cy"]],[0.,0.,1.]])
    with mj.Renderer(model, height=size[1], width=size[0]) as renderer:
        for index in indices:
            item = rgb[index]
            raw = manifest.parent / frames[index]["rgb"]
            image = rectified.parent / item["rgb"]
            if digest(raw) != item["original_rgb_sha256"] or digest(image) != calibration["rectified_rgb_hashes"][index]:
                raise ValueError(f"Original or rectified source F{index} changed")
            sample = int(np.argmin(abs(times - item["source_time_s"])))
            data.qpos[:] = qpos[sample]
            mj.mj_fwdPosition(model, data)
            transform = world @ relative[index]
            actual_view = render_source_grid(renderer, data, display, transform, matrix, (width,height), size)
            canvas = Image.new("RGB", (pane[0]*2, pane[1]+22), (17,23,25))
            with Image.open(image) as im:
                source_view = im.convert("RGB").resize(size, Image.Resampling.LANCZOS)
                canvas.paste(source_view.crop(crop) if crop else source_view, (0,22))
            canvas.paste(actual_view.crop(crop) if crop else actual_view, (pane[0],22))
            labels = ImageDraw.Draw(canvas)
            labels.text((5,3), f"Source F{index} | rectified RGB", fill="white")
            labels.text((pane[0]+5,3), f"Actual replay | estimated source camera F{index}", fill="white")
            path = destination / f"matched_source_{index:06d}.jpg"
            canvas.save(path, quality=93)
            result[index] = dict(path=str(path), source_camera_sha256=camera["receipt_sha256"],
                rectified_rgb_sha256=calibration["rectified_rgb_hashes"][index],
                archived_state_time_s=float(times[sample]), actual_control_index=sample-1)
            if crop:
                result[index].update(detail_box=list(detail_box), rendered_size_px=list(size),
                                     crop_px=[int(i) for i in crop])
            projection["frames"][str(index)] = dict(original_source_time_s=item["source_time_s"],
                archived_state_time_s=float(times[sample]), actual_control_index=sample-1,
                rectified_rgb_sha256=calibration["rectified_rgb_hashes"][index],
                source_manifest_sha256=manifest_sha, pane_size_px=list(pane), rendered_size_px=list(size),
                crop_px=list(crop) if crop else None, image_sha256=digest(path),
                source_pixels_from_world=(matrix @ np.linalg.inv(transform)[:3]).tolist())
    dump(projection_file, projection)
    return result


def write_captured_views(manifest, candidate, destination, indices, box, source, registered):
    """Render a checked source frame and one actual archived state on the same pixel grid."""
    import mujoco as mj
    from .execution import restore_integration_state
    from .media_scene import hide_inactive_hands, hide_noncolliding_planes
    from .registered_video_camera import nearest_archived_sample

    if any(type(i) is not int or not 0 <= i < len(registered.rows) for i in indices):
        raise ValueError('Choose valid original frame indices for the registered camera')
    if box is not None and (len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
        raise ValueError('Choose a nonempty normalized crop on the original image')
    model_path = candidate/'execution/model.mjb'
    archive = candidate/'execution/execution.npz'
    model = mj.MjModel.from_binary_path(str(model_path))
    hide_inactive_hands(model,source['active_hands'])
    hide_noncolliding_planes(model)
    with np.load(archive,allow_pickle=False) as run:
        data = restore_integration_state(model,run['initial_integration_state'])
        initial = data.qpos.copy()
        times = np.r_[0.,run['reference_source_time_s']]
        qpos = run['qpos']
    binding = dict(calibration_sha256=registered.bindings, model_sha256=digest(model_path),
                   replay_sha256=digest(archive), camera_id=registered.name, detail_box=box)
    path = destination/'REGISTERED_PROJECTIONS.json'
    projection = json.loads(path.read_bytes()) if path.exists() else dict(binding=binding,frames={})
    if projection['binding'] != binding:
        raise ValueError('Registered images belong to a different replay, camera or crop')
    images = {}
    with Image.open(manifest.parent/registered.rows[indices[0]]['rgb']) as im:
        size = im.size
    scale = min(1.,1536/max(size))
    render_size = tuple(max(1,round(x*scale)) for x in size)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth,render_size[0])
    model.vis.global_.offheight = max(model.vis.global_.offheight,render_size[1])
    crop = None
    if box is not None:
        x0,y0,x1,y1 = np.asarray(box)*np.tile(render_size,2)
        crop = [int(np.floor(x0)),int(np.floor(y0)),int(np.ceil(x1)),int(np.ceil(y1))]
    camera = mj.MjvCamera()
    with mj.Renderer(model,height=render_size[1],width=render_size[0]) as renderer:
        for index in indices:
            sample = nearest_archived_sample(times,registered.times[index])
            evidence = registered.evidence(index,manifest,size,sample-1,times[sample])
            data.qpos[:] = initial if sample==0 else qpos[sample-1]
            mj.mj_kinematics(model,data)
            mj.mj_comPos(model,data)
            actual = registered.render(index,renderer,data,camera,size,render_size)
            with Image.open(manifest.parent/registered.rows[index]['rgb']) as im:
                if im.size != size:
                    raise ValueError('Source image dimensions changed inside the registered view')
                rgb=im.convert('RGB').resize(render_size,Image.Resampling.LANCZOS)
            if crop:
                actual,rgb = actual.crop(crop),rgb.crop(crop)
            pane=rgb.size
            canvas=Image.new('RGB',(2*pane[0],pane[1]+22),(17,23,25))
            canvas.paste(rgb,(0,22)); canvas.paste(actual,(pane[0],22))
            labels=ImageDraw.Draw(canvas)
            labels.text((5,3),f'{registered.name} | source F{index}',fill='white')
            labels.text((pane[0]+5,3),f'Actual replay | {times[sample]:.4f}s',fill='white')
            outfile=destination/f'matched_source_{index:06d}.png'
            canvas.save(outfile)
            row=dict(**evidence,archived_state_time_s=float(times[sample]),actual_control_index=sample-1,
                     state_basis='independent_native_replay',rendered_size_px=list(render_size),
                     pane_size_px=list(pane),crop_px=crop,detail_box=box,registered_camera_input_sha256=registered.bindings)
            images[index]=dict(path=str(outfile),**row)
            projection['frames'][str(index)]=dict(row, image_sha256=digest(outfile),
                source_manifest_sha256=digest(manifest),original_source_time_s=evidence['source_time_s'])
    projection.update(source_size_px=list(size),pane_size_px=list(pane),pane_label_height_px=22)
    dump(path,projection)
    return images


if __name__ == "__main__":
    args = sys.argv[4:]
    detail_box = None
    if "--detail-box" in args:
        position = args.index("--detail-box")
        detail_box = json.loads(args[position + 1])
        args = args[:position]
    print(json.dumps(write_images(*(Path(p) for p in sys.argv[1:4]), [int(i) for i in args],
                                  detail_box=detail_box)))
