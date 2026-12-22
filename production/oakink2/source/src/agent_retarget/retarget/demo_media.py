"""Shared display settings for the delivered native two-panel DEX demos."""

import hashlib
import json
from pathlib import Path
from xml.etree.ElementTree import SubElement

import numpy as np

from .media_scene import readable_display


PANEL_WIDTH = 640
PANEL_HEIGHT = 480
OUTPUT_FPS = 60
HEADER_HEIGHT = 32
FOOTER_HEIGHT = 32
CANVAS_COLOR = '#0b151e'
SKYBOX_SHA256 = 'c9bd2aa628c888e2eb30ca79390f4eb910f3cf93453d20d5df2e09455575f801'
FLOOR_MATERIAL = 'left_groundplane'


def add_demo_textures(assets):
    """Add the original display assets to a new render-only MJCF scene."""
    SubElement(assets, 'texture', type='skybox', builtin='gradient',
               rgb1='1 1 1', rgb2='1 1 1', width='512', height='3072')
    SubElement(assets, 'texture', type='2d', name=FLOOR_MATERIAL, builtin='checker',
               mark='edge', rgb1='.2 .3 .4', rgb2='.1 .2 .3', markrgb='.8 .8 .8',
               width='300', height='300')
    SubElement(assets, 'material', name=FLOOR_MATERIAL, texture=FLOOR_MATERIAL,
               texuniform='true', texrepeat='5 5', reflectance='.2')


def read_demo_camera(receipt_path):
    """Use the final exported camera when a receipt also contains draft styling."""
    receipt = json.loads(Path(receipt_path).read_text())
    return receipt['camera'] if 'camera' in receipt else receipt['style']['camera']


def _set_camera(camera, settings):
    lookat = np.asarray(settings['lookat'], dtype=float)
    distance, azimuth, elevation = (float(settings[k]) for k in ('distance', 'azimuth', 'elevation'))
    if lookat.shape != (3,) or not np.isfinite(lookat).all():
        raise ValueError('The display camera needs a finite world-space lookat')
    if not np.isfinite([distance, azimuth, elevation]).all() or distance <= 0 or abs(elevation) > 90:
        raise ValueError('Invalid display camera distance or orientation')
    camera.lookat[:] = lookat
    camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation


def configure_demo_view(display_model, object_centers, *, envelope=None, camera_settings=None,
                        source_camera_transform=None, active_hands=None, duplicate_display_geoms=()):
    """Configure a private display model. Load it separately from the running scene."""
    import mujoco

    model = display_model
    skyboxes = []
    for index in range(model.ntex):
        if model.tex_type[index] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            start = int(model.tex_adr[index])
            length = int(model.tex_width[index] * model.tex_height[index] * model.tex_nchannel[index])
            skyboxes.append(hashlib.sha256(model.tex_data[start:start+length].tobytes()).hexdigest())
    if not skyboxes or any(digest != SKYBOX_SHA256 for digest in skyboxes):
        raise ValueError('Original DEX demo skybox unavailable in the display model')

    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    material = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, FLOOR_MATERIAL)
    if floor < 0 or model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE or material < 0:
        raise ValueError('An existing native floor and its checker material are required')
    if (not np.allclose(model.mat_texrepeat[material], [5., 5.])
            or not model.mat_texuniform[material] or not np.isclose(model.mat_reflectance[material], .2)):
        raise ValueError('Checker material differs from the delivered demo')

    hidden = set()
    if active_hands is not None:
        from .robot_binding import hands

        available = hands(model)
        active = set(active_hands)
        if not active or not active <= available.keys():
            raise ValueError('Choose the participating hands from the compiled model')
        inactive_roots = {info['palm_body'] for side, info in available.items() if side not in active}
        for geom, origin in enumerate(model.geom_bodyid):
            body = int(origin)
            while body and body not in inactive_roots:
                body = int(model.body_parentid[body])
            if body:
                hidden.add(geom)
    for name in duplicate_display_geoms:
        geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if geom < 0 or geom == floor:
            raise ValueError(f'Choose an existing duplicate display geometry: {name}')
        hidden.add(geom)

    colors = model.geom_rgba.copy()
    camera, details = readable_display(model, object_centers, envelope=envelope)
    model.geom_rgba[:] = colors
    if camera_settings is not None:
        _set_camera(camera, camera_settings)
    if source_camera_transform is not None:
        from .media_scene import demo_camera_angles

        camera.azimuth,camera.elevation=demo_camera_angles(source_camera_transform,camera.azimuth)
    model.vis.global_.offwidth = max(PANEL_WIDTH, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(PANEL_HEIGHT, model.vis.global_.offheight)
    model.geom_matid[floor] = material
    model.geom_rgba[floor] = [.5, .5, .5, 1.]
    model.light_active[:] = False
    for geom in hidden:
        model.geom_rgba[geom, 3] = 0
    return camera, dict(
        camera=dict(lookat=camera.lookat.tolist(), distance=camera.distance,
                    azimuth=camera.azimuth, elevation=camera.elevation),
        headlight=details['headlight'], skybox_sha256=skyboxes, floor_material=FLOOR_MATERIAL,
        floor_position_m=model.geom_pos[floor].tolist(), floor_reflectance=float(model.mat_reflectance[material]),
        viewport=[PANEL_WIDTH, PANEL_HEIGHT], fps=OUTPUT_FPS,
        hidden_display_geometry_ids=sorted(hidden),
        archived_camera_reused=camera_settings is not None and source_camera_transform is None,
        source_camera_angle_used=source_camera_transform is not None)


def comparison_frame(rgb, render_panels, source_time_s, *, footer=None):
    """Compose source RGB and one or two named, same-event simulation frames."""
    from PIL import Image, ImageDraw, ImageOps

    panels = [('ORIGINAL RGB', rgb), *render_panels]
    if len(panels) not in (2, 3):
        raise ValueError('A comparison needs one or two render panels')
    height = HEADER_HEIGHT + PANEL_HEIGHT + FOOTER_HEIGHT
    canvas = Image.new('RGB', (PANEL_WIDTH * len(panels), height), CANVAS_COLOR)
    draw = ImageDraw.Draw(canvas)
    for index, (label, frame) in enumerate(panels):
        if not isinstance(frame, Image.Image):
            frame = Image.fromarray(frame)
        frame = ImageOps.contain(frame.convert('RGB'), (PANEL_WIDTH, PANEL_HEIGHT))
        left = PANEL_WIDTH * index
        canvas.paste(frame, (left + (PANEL_WIDTH - frame.width)//2,
                             HEADER_HEIGHT + (PANEL_HEIGHT - frame.height)//2))
        draw.text((left + 8, 10), f'{label} | {source_time_s:.3f}s', fill='white')
    if footer:
        draw.text((8, height - 21), footer, fill='#ddc98d')
    return np.asarray(canvas)


def display_clock(source_times, *, fps=OUTPUT_FPS, last_frame_duration=None):
    """Return synchronized source times and held RGB indices, retaining the last frame."""
    times = np.asarray(source_times, dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('A finite increasing source RGB clock is required')
    if last_frame_duration is None:
        last_frame_duration = times[-1] - times[-2]
    if not np.isfinite([fps, last_frame_duration]).all() or fps <= 0 or last_frame_duration <= 0:
        raise ValueError('Positive frame rate and last-frame duration required')
    count = int(np.ceil((times[-1] + last_frame_duration - times[0]) * fps - 1e-9))
    clock = np.minimum(times[0] + np.arange(count) / fps, times[-1])
    indexes = np.searchsorted(times, clock + 1e-9, side='right') - 1
    if indexes[-1] != len(times) - 1:
        clock = np.append(clock, times[-1])
        indexes = np.append(indexes, len(times) - 1)
    return clock, indexes


def archived_pose_sampler(model, times, qpos):
    """Interpolate for display on MuJoCo's position manifold and preserve archived samples."""
    import mujoco

    times = np.asarray(times, dtype=float)
    poses = np.asarray(qpos, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or poses.shape != (len(times), model.nq)
            or not np.isfinite(times).all() or not np.isfinite(poses).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError('One finite qpos per archived source time required')

    def at(time):
        i = int(np.clip(np.searchsorted(times, time, side='right') - 1, 0, len(times) - 1))
        q = poses[i].copy()
        if i == len(times) - 1 or time <= times[i]:
            return q
        velocity = np.empty(model.nv)
        mujoco.mj_differentiatePos(model, velocity, times[i+1] - times[i], poses[i], poses[i+1])
        mujoco.mj_integratePos(model, q, velocity, time - times[i])
        return q

    return at


def export_demo(manifest_path, model_path, states_path, camera_receipt, output, *,
                execution_receipt=None, source_camera_transform=None, active_hands=None,
                duplicate_display_geoms=()):
    """Render an existing native trajectory or independently replayed archive."""
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image

    from agent_retarget.common import digest, dump

    manifest_path, model_path, states_path, output = map(Path, (manifest_path, model_path, states_path, output))
    manifest = json.loads(manifest_path.read_text())
    if source_camera_transform is None:
        source_camera_transform = manifest.get('camera', {}).get('T_model_camera')
    frames = manifest['frames']
    selection = None
    if source_camera_transform is not None and np.ndim(source_camera_transform) == 3:
        from .media_scene import representative_demo_camera
        source_camera_transform, selection = representative_demo_camera(
            source_camera_transform, [row['source_time_s'] for row in frames])
    clock, rgb_indexes = display_clock([row['source_time_s'] for row in frames])
    model = mujoco.MjModel.from_binary_path(str(model_path))
    view = read_demo_camera(camera_receipt)
    camera, style = configure_demo_view(model, [view['lookat']], camera_settings=view,
                                         source_camera_transform=source_camera_transform,
                                         active_hands=active_hands,
                                         duplicate_display_geoms=duplicate_display_geoms)
    data = mujoco.MjData(model)
    execution = execution_receipt is not None
    with np.load(states_path, allow_pickle=False) as states:
        if execution:
            receipt = Path(execution_receipt).resolve()
            if states_path.resolve() != receipt.parent/'execution.npz' or model_path.resolve() != receipt.parent/'model.mjb':
                raise ValueError('Use the native model and replay archive from the execution receipt directory')
            status = json.loads(receipt.read_text())
            if not status['full_source_coverage'] or not status['independently_replayed'] or status.get('failure'):
                raise ValueError('The dynamics panel requires a complete, independently replayed archive')
            mujoco.mj_setState(model, data, states['initial_integration_state'], mujoco.mjtState.mjSTATE_INTEGRATION)
            times = np.r_[clock[0], states['reference_source_time_s']]
            qpos = np.vstack([data.qpos.copy(), states['qpos']])
        else:
            times, qpos = states['time_s'], states['qpos']
    if times[0] > clock[0] + 1e-6 or times[-1] < clock[-1] - 1e-6:
        raise ValueError('Stored poses must cover the complete RGB source clock')
    at_time = archived_pose_sampler(model, times, qpos)
    output.mkdir(parents=True, exist_ok=False)
    label = 'ACTUAL DYNAMICS REPLAY' if execution else 'KINEMATIC REFERENCE'
    video = output/'result.mp4'
    current_rgb = None
    last_index = -1
    with mujoco.Renderer(model, height=PANEL_HEIGHT, width=PANEL_WIDTH) as renderer, imageio.get_writer(
            str(video), fps=OUTPUT_FPS, codec='libx264', quality=8, macro_block_size=16,
            ffmpeg_params=['-movflags', '+faststart']) as writer:
        for time, index in zip(clock, rgb_indexes, strict=True):
            if index != last_index:
                with Image.open(manifest_path.parent/frames[index]['rgb']) as frame:
                    current_rgb = frame.convert('RGB')
                last_index = index
            data.qpos[:] = at_time(time)
            mujoco.mj_fwdPosition(model, data)
            renderer.update_scene(data, camera=camera)
            writer.append_data(comparison_frame(current_rgb, [(label, renderer.render())], time))
    dump(output/'MEDIA.json', dict(style, panels=['ORIGINAL RGB', label], frames=len(clock),
         source_time_s=clock.tolist(), rgb_frame_indices=rgb_indexes.tolist(),
         media_sha256=digest(video), model_sha256=digest(model_path), archive_sha256=digest(states_path),
         source_manifest_sha256=digest(manifest_path), camera_receipt_sha256=digest(Path(camera_receipt)),
         source_camera_selection=selection, source_camera_transform=np.asarray(source_camera_transform).tolist() if source_camera_transform is not None else None,
         execution_receipt_sha256=digest(Path(execution_receipt)) if execution else None,
         physics_steps=0, inset=False))
    return video


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('manifest', 'model', 'states', 'camera-receipt', 'output'):
        parser.add_argument('--'+argument, type=Path, required=True)
    parser.add_argument('--execution-receipt', type=Path)
    parser.add_argument('--source-camera-transform', type=Path,
                        help='JSON with a calibrated T_model_camera in the native model frame')
    parser.add_argument('--active-hand', action='append', choices=('left', 'right'))
    parser.add_argument('--hide-duplicate-display-geom', action='append', default=[])
    args = parser.parse_args()
    transform = json.loads(args.source_camera_transform.read_text())['T_model_camera'] if args.source_camera_transform else None
    print(export_demo(args.manifest, args.model, args.states, args.camera_receipt,
                     args.output, execution_receipt=args.execution_receipt,
                     source_camera_transform=transform,
                     active_hands=args.active_hand, duplicate_display_geoms=args.hide_duplicate_display_geom))
