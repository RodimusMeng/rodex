"""Render actual or staged native state through a verified original camera."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from agent_retarget.common import digest
from agent_retarget.retarget.source_pose_view import render_source_grid
from .reference_preview import original_views


def render(source, model_path, times, qpos, folder, frames, *, fk, crop=None, draft=False):
    import mujoco as mj

    from .camera_lifetime import render_inputs, save_pair
    clock, source_views = original_views(source, primary_only=True)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model = mj.MjModel.from_binary_path(str(model_path))
    model.vis.global_.offwidth = max(960, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(720, model.vis.global_.offheight)
    data, camera = mj.MjData(model), mj.MjvCamera()
    basis = 'prepared_reference_FK' if fk else 'independent_native_replay'
    label = 'Staged FK' if fk else 'Actual replay'
    if draft:
        basis, label = 'single_pass_control_diagnostic', 'Actual control (draft)'
    results = {}
    with mj.Renderer(model, width=960, height=720) as renderer:
        for frame in frames:
            with render_inputs(folder) as private:
                calibrated = source_views(frame, private)
                original = next((view for view in calibrated if view.get('archive_encoded_sha256')
                                 or view.get('calibration_sha256')), None)
                if original is None:
                    raise ValueError('Original optical projection unavailable for this source frame')
                stamp = float(clock[frame])
                index = int(np.argmin(abs(times - stamp)))
                period = min((abs(float(clock[side]) - stamp) for side in (frame-1, frame+1)
                              if 0 <= side < len(clock)), default=.1)
                if abs(float(times[index]) - stamp) > period:
                    raise ValueError('Native state is outside one original source frame')
                data.qpos[:] = qpos[index]
                mj.mj_forward(model, data)
                with Image.open(original['image']) as raw:
                    rgb = raw.convert('RGB')
                native = render_source_grid(renderer, data, camera,
                                            np.linalg.inv(original['camera_from_world']),
                                            original['intrinsics'], rgb.size, rgb.size)
                if crop is not None:
                    width, height = rgb.size
                    box = tuple(round(v*scale) for v, scale in zip(crop, (width, height, width, height)))
                    if box[0] >= box[2] or box[1] >= box[3]:
                        raise ValueError('The normalized source crop contains no pixels')
                    rgb, native = rgb.crop(box), native.crop(box)
                width, height = rgb.size
                pair = Image.new('RGB', (2*width, height+24), '#111820')
                pair.paste(rgb, (0, 24))
                pair.paste(native, (width, 24))
                caption = ImageDraw.Draw(pair)
                caption.text((4, 4), f"Source F{frame} {original['view_id']}", fill='white')
                caption.text((width+4, 4), f"{label} | {float(times[index]):.4f} s", fill='white')
                output = folder/f'pair_{frame:06d}.png'
                save_pair(pair, output)
                results[frame] = dict(path=str(output), state_basis=basis, source_camera_id=original['view_id'],
                                      source_image_sha256=digest(original['image']), original_source_time_s=stamp,
                                      native_source_time_s=float(times[index]),
                                      calibration=dict(camera_from_world=original['camera_from_world'],
                                                       intrinsics=original['intrinsics']))
    return results
