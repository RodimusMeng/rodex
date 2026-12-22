"""Original observed RGB beside complete archived candidate execution.

Rendering reads archived states; it does not create a new physical rollout.
The source pane holds each actual observed frame until its next timestamp.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import math
import signal
import numpy as np
from PIL import Image

from agent_retarget.rgbd.observations import load as load_manifest, read_frame
from agent_retarget.rgbd.visual_evidence import digest,write
from .demo_media import OUTPUT_FPS
from .execution import restore_integration_state


_RENDER_BOOTSTRAP = '''
import importlib.util
from pathlib import Path
import runpy
import sys

root = Path(sys.argv[1]).resolve(strict=True)
name = 'agent_retarget.retarget.reference_media'
expected = root/'agent_retarget/retarget/reference_media.py'
sys.path.insert(0, str(root))
spec = importlib.util.find_spec(name)
if spec is None or not spec.origin or Path(spec.origin).resolve() != expected:
    raise RuntimeError('Archived-state media worker did not resolve its frozen source')
sys.argv = [str(expected), *sys.argv[2:]]
runpy.run_module(name, run_name='__main__', alter_sys=True)
'''


def _sealed_media(manifest,candidate,output,fps,source_window_s=None):
    saved=json.loads((output/'VIDEO_SOURCE.json').read_text())
    for key,path in [('source_manifest_sha256',manifest),('model_sha256',candidate/'execution/model.mjb'),
                     ('execution_sha256',candidate/'execution/execution.npz'),('video_sha256',output/'result.mp4')]:
        if saved[key]!=digest(path):raise ValueError('Sealed comparison media inputs changed')
    if saved['fps']!=fps or saved.get('source_window_s')!=(list(source_window_s) if source_window_s else None):
        raise ValueError('Do not silently reuse another video clock or clip window')
    if any(digest(p)!=sha for p,sha in saved.get('registered_camera_input_sha256',{}).items()):
        raise ValueError('Sealed registered camera source changed')
    return saved


def _render_isolated(manifest,candidate,output,fps,internal,source_window_s=None):
    """One fresh GL process, reading the same archived states without rollout.

    A long-lived numerical host can already own CUDA and GL resources. Never
    initialize another Renderer in that host, and never silently rerun physics
    when this display-only worker fails. The normal media seal is authoritative.
    """
    timeout=float(os.environ.get('DEX_RUA_RENDER_TIMEOUT_S','3600'))
    if not math.isfinite(timeout) or timeout<=0:raise ValueError('Finite positive media worker timeout required')
    env=dict(os.environ,MUJOCO_GL='egl',PYTHONDONTWRITEBYTECODE='1',DEX_RUA_REFERENCE_MEDIA_WORKER='1')
    # Bind to this exact package, including a frozen runtime, rather than a
    # different checkout that happens to be on the caller's import path.
    package_root=str(Path(__file__).resolve().parents[2])
    paths=[package_root]+[p for p in env.get('PYTHONPATH','').split(os.pathsep) if p and p!=package_root]
    env['PYTHONPATH']=os.pathsep.join(paths)
    device=env.get('DEX_RUA_RENDER_EGL_DEVICE_ID')
    if device is not None:
        if not device.isdecimal():raise ValueError('Explicit render EGL device must be a nonnegative index')
        env['MUJOCO_EGL_DEVICE_ID']=device
    command=[sys.executable,'-c',_RENDER_BOOTSTRAP,package_root,
        '--manifest',str(manifest),'--candidate',str(candidate),'--output',str(output),
        '--fps',str(fps),'--worker']
    if source_window_s is not None:
        command.extend(('--source-window-s',*map(str,source_window_s)))
    # Keep failed attempts and diagnostics in the existing internal media tree.
    # A retry cannot erase the original GL failure or publish its unsealed mp4.
    with (internal/'render_worker.log').open('ab',buffering=0) as log:
        log.write((json.dumps(dict(command=command,mujoco_gl=env['MUJOCO_GL'],
            egl_device_id=env.get('MUJOCO_EGL_DEVICE_ID'),physics_reexecuted=False))+'\n').encode())
        try:
            process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,
                start_new_session=True)
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            # imageio owns an ffmpeg child. Reap the entire private session,
            # including that encoder, rather than leaving it holding the pipe.
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            process.wait()
            raise RuntimeError('Archived-state media worker timed out; numerical execution remains sealed') from exc
        except BaseException:
            if 'process' in locals():
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                process.wait()
            raise
    if process.returncode:
        raise RuntimeError(f'Archived-state media worker failed with return code {process.returncode}; host render log retained')
    if not (output/'VIDEO_SOURCE.json').is_file():
        raise RuntimeError('Media worker exited without its complete video seal')
    return _sealed_media(manifest,candidate,output,fps,source_window_s)


def render(manifest,candidate,output,fps=OUTPUT_FPS,*,recover_incomplete=False,source_window_s=None):
    """Reuse sealed media or explicitly rebuild an interrupted render.

    An unsealed file is never published as a valid result. Rebuilding preserves
    that file under execution/media and reads the same complete actual archive.
    """
    import fcntl
    manifest,candidate,output=map(lambda p:Path(p).resolve(),(manifest,candidate,output))
    report=json.loads((candidate/'execution/EXECUTION.json').read_text())
    if not report['full_source_coverage'] or not report['independently_replayed'] or report.get('failure'):
        raise ValueError('Complete independently replayed execution required for full-result media')
    internal=candidate/'execution/media';internal.mkdir(parents=True,exist_ok=True)
    with (internal/'render.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (output/'VIDEO_SOURCE.json').is_file():
            return _sealed_media(manifest,candidate,output,fps,source_window_s)
        if output.exists():
            if not recover_incomplete:
                raise FileExistsError('Unsealed comparison media requires explicit recover_incomplete')
            serial=len(list(internal.glob('unsealed_comparison_*')))+1
            archive=internal/f'unsealed_comparison_{serial:03d}'
            hashes={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}
            shutil.move(str(output),archive)
            write(archive/'REBUILD.json',dict(reason='Interrupted or missing media seal',
                retained_files_sha256=hashes,physics_reexecuted=False,source_duration_changed=False))
        return _render_isolated(manifest,candidate,output,fps,internal,source_window_s)


def _display_camera_transform(manifest, sensors, bundle, source, *, presentation=False):
    """Use the source-view axis from its actual calibrated route when available."""
    explicit = sensors.get('camera',{}).get('T_model_camera')
    if explicit is not None and (not presentation or not source.get("camera_trajectory")):
        return (explicit, {"policy": "fixed_source_transform"}) if presentation else explicit
    binding = source.get('camera_trajectory')
    if not binding:
        return (None, {"policy": "unbound_source_camera"}) if presentation else None
    from agent_retarget.rgbd.moving_camera import relative_camera_poses
    from agent_retarget.scene_init.source import world_from_source

    motion = bundle/'MOTION.npz'
    if explicit is not None:
        alignment = np.asarray(explicit, dtype=float)
    elif motion.is_file() and digest(motion) in source.get('input_sha256',{}).values():
        with np.load(motion,allow_pickle=False) as content:
            if 'world_from_source' not in content:
                return (None, {"policy": "unbound_source_camera"}) if presentation else None
            alignment = world_from_source(content)
    elif scene := source.get('observed_scene'):
        if digest(scene)!=source.get('observed_scene_sha256'):
            raise ValueError('The source-aligned scene for the archived replay changed')
        geometry=json.loads(Path(scene).read_text())
        alignment=world_from_source({'world_from_source':geometry['T_world_camera_estimated']})
    else:
        return (None, {"policy": "unbound_source_camera"}) if presentation else None
    relative = relative_camera_poses(binding,manifest,sensors['frames'])
    if presentation:
        from .media_scene import representative_demo_camera
        return representative_demo_camera(alignment @ relative, [f["source_time_s"] for f in sensors["frames"]])
    return alignment @ relative[0]


def _render(manifest,candidate,output,fps=OUTPUT_FPS,source_window_s=None):
    # New source-bound task videos expose the actual pipeline stages. Sealed
    # older media is still reused by render(); this branch only builds new
    # displays in its isolated worker, never changes a live frozen runtime.
    candidate=Path(candidate).resolve()
    if (candidate/'inputs/SOURCE.json').is_file() and (candidate/'solver/objective.npz').is_file():
        from .pipeline_comparison_media import render as render_pipeline
        if source_window_s is not None:
            raise ValueError('Pipeline media exports the complete four-pane comparison')
        return render_pipeline(manifest,candidate,output,fps)
    import mujoco
    import imageio.v2 as imageio
    manifest,candidate,output=map(lambda p:Path(p).resolve(),(manifest,candidate,output))
    result=json.loads((candidate/'execution/EXECUTION.json').read_text())
    if not result['full_source_coverage'] or not result['independently_replayed']:
        raise ValueError('Complete independently replayed execution required for full-result media')
    m=load_manifest(manifest);times=np.asarray([f['source_time_s'] for f in m['frames']])
    with np.load(candidate/'execution/execution.npz',allow_pickle=False) as z:a={k:z[k] for k in z.files}
    provided=(candidate/'inputs/SOURCE.json').is_file()
    from .registered_video_camera import candidate_camera
    registered=candidate_camera(manifest,m,candidate)
    if source_window_s is not None and registered is None:
        raise ValueError('A diagnostic clip requires actual source-camera registration')
    with np.load(candidate/'prepared/reference.npz',allow_pickle=False) as z:
        targets=z['object_poses'][:,:,:3].copy()
        reference_qpos=z['qpos'].copy()
    model=mujoco.MjModel.from_binary_path(str(candidate/'execution/model.mjb'))
    from .demo_media import PANEL_WIDTH, PANEL_HEIGHT, archived_pose_sampler, comparison_frame
    from .media_scene import hide_inactive_hands,hide_noncolliding_planes,readable_display,render_readable_frame,replay_display_envelope
    hidden_planes=hide_noncolliding_planes(model)
    data=restore_integration_state(model,a['initial_integration_state'])
    initial_q=data.qpos.copy()
    output.mkdir(parents=True,exist_ok=False)
    from .stage_source import receipt as source_receipt
    _,source_record=source_receipt(candidate/'inputs')
    inactive_geometries = hide_inactive_hands(model, source_record['active_hands'])
    from .reference_execution import replay_binding_scope
    bindings,_=replay_binding_scope(candidate/'prepared')
    envelope,envelope_policy=replay_display_envelope(model,a,reference_qpos,bindings,source_record['active_hands'])
    source_camera, camera_selection = _display_camera_transform(manifest,m,candidate/'inputs',source_record,presentation=True)
    from .media_scene import demo_camera_angles, OAKINK_ORIENTATION
    angles = demo_camera_angles(source_camera, OAKINK_ORIENTATION[0]) if source_camera is not None else None
    camera,display=readable_display(model,targets,envelope=envelope,envelope_policy=envelope_policy,
        source_camera_transform=source_camera, presentation_angles=angles)
    source_clock=a['reference_source_time_s'];duration=float(m.get('source_interval_s',[0,times[-1]])[-1])
    start,end=(map(float,source_window_s) if source_window_s is not None else (0.,duration))
    if not np.isfinite([start,end,fps]).all() or fps<=0 or not 0<=start<end<=duration:
        raise ValueError('Video window must lie on the complete original source clock')
    clock=np.minimum(start+np.arange(int(np.ceil((end-start)*fps))+1)/fps,end)
    archive_clock=np.r_[0.,source_clock]
    archived_qpos=np.vstack([initial_q,a['qpos']])
    sample_pose=archived_pose_sampler(model,archive_clock,archived_qpos)
    if registered is not None:
        from .registered_video_camera import nearest_archived_sample
        camera_selection=dict(policy='official_per_captured_frame',camera_id=registered.name,
                             matches_original_rgb_projection=True,presentation_orbit_used=False)
    shown=[];state_indices=[];selected=set(np.linspace(0,len(clock)-1,8).astype(int).tolist())
    overlays=[];last_rgb=-2;rgb=None;captured_frames={};actual_image=None
    filename=output/'result.mp4'
    with mujoco.Renderer(model,height=PANEL_HEIGHT,width=PANEL_WIDTH,max_geom=max(10000,model.ngeom+256)) as renderer,imageio.get_writer(
            filename,fps=fps,codec='libx264',quality=8,macro_block_size=16,
            ffmpeg_params=['-movflags','+faststart']) as writer:
        for frame,t in enumerate(clock):
            source=int(np.clip(np.searchsorted(times,t+1e-9,side='right')-1,-1,len(times)-1))
            index=int(np.searchsorted(source_clock,t+1e-9,side='right')-1)
            changed=source!=last_rgb
            if changed:
                rgb=(read_frame(manifest,m,source)[0] if source>=0 else np.zeros((PANEL_HEIGHT,PANEL_WIDTH,3),dtype=np.uint8))
                last_rgb=source
            label='ACTUAL DYNAMICS REPLAY'
            if registered is not None:
                if source>=0:
                    sample=nearest_archived_sample(archive_clock,registered.times[source])
                    index=sample-1
                    if changed:
                        data.qpos[:]=archived_qpos[sample]
                        mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
                        shape=(rgb.shape[1],rgb.shape[0])
                        scale=min(PANEL_WIDTH/shape[0],PANEL_HEIGHT/shape[1])
                        size=tuple(max(1,round(l*scale)) for l in shape)
                        actual_image=np.asarray(registered.render(source,renderer,data,camera,shape,size))
                        captured_frames[source]=registered.evidence(source,manifest,shape,index,archive_clock[sample])
                    label=f'ACTUAL | {registered.name} | source F{captured_frames[source]["source_frame_id"]}'
                else:
                    actual_image=np.zeros_like(rgb)
                    index=-1
                    label='ACTUAL | awaiting first captured RGB'
                execution=actual_image
            else:
                data.qpos[:]=sample_pose(t)
                mujoco.mj_fwdPosition(model,data)
                execution=render_readable_frame(renderer,data,camera,display['background_rgb'])
            canvas=comparison_frame(rgb,[(label,execution)],t,footer=f'{fps:g} fps | Original speed')
            writer.append_data(canvas);shown.append(source);state_indices.append(index)
            if frame in selected:
                p=output/f'comparison_{frame:06d}.jpg';Image.fromarray(canvas).save(p,quality=93)
                overlays.append(dict(path=p.name,sha256=digest(p),source_time_s=float(t),frame_index=source))
    with filename.open('rb') as stream:os.fsync(stream.fileno())
    report=dict(schema='dex-reference-comparison-media-v1',source_manifest_sha256=digest(manifest),
        model_sha256=digest(candidate/'execution/model.mjb'),execution_sha256=digest(candidate/'execution/execution.npz'),
        video_sha256=digest(filename),source_duration_s=duration,video_frames=len(clock),fps=fps,
        input_rgb_frames=len(times),represented_input_rgb_frames=len(set(shown)-{-1}),source_frame_indices=shown,
        original_rgb_interval_s=times[[0,-1]].tolist(),missing_initial_rgb_shown_as_blank=True,
        execution_state_indices=state_indices,render_times_s=clock.tolist(),sample_overlays=overlays,
        original_source_retained=True,rendering_policy='Original RGB sample hold; display interpolation of archived actual poses on the native position manifold, full source including final endpoint',
        fixed_display_camera=registered is None,estimated_reference_is_not_gt=True,physics_executed_by_renderer=False,
        input_reference_kind='provided_human_reference' if provided else 'estimated_observation',
        display_camera_origin=('Bound source-view angle, fixed full-action framing' if display['source_camera_angle_used']
                               else 'OakInk reference angle, fixed full-action framing'),
        display_version=display['version'],display_settings=display,source_camera_selection=camera_selection,
        hidden_noncolliding_display_planes=hidden_planes,
        hidden_inactive_hand_geometries=inactive_geometries,
        display_geometry_policy='OakInk checker, skybox and headlight. Preserve physical surfaces. A display-only floor can sit below the action in a finite workspace.',
        renderer_process=dict(isolated=os.environ.get('DEX_RUA_REFERENCE_MEDIA_WORKER')=='1',
            pid=os.getpid(),mujoco_gl=os.environ.get('MUJOCO_GL'),egl_device_id=os.environ.get('MUJOCO_EGL_DEVICE_ID')),
        candidate_accepted=False,source_video_intent_verified=False)
    if registered is not None:
        if any(digest(p)!=sha for p,sha in registered.bindings.items()):
            raise ValueError('Registered source changed while creating comparison media')
        report.update(display_camera_origin='Official source camera at every captured frame',
            rendering_policy='Captured RGB and exact same view projected on nearest genuine archived state; sample hold to original video clock',
            registered_camera_input_sha256=registered.bindings,registered_capture_frames=list(captured_frames.values()),
            actual_timeline_error_s=max((abs(v['source_time_s']-v['archive_actual_time_s'])
                                         for v in captured_frames.values()),default=None))
    if source_window_s is not None:
        report.update(source_window_s=[start,end],diagnostic_clip=True,complete_source_video=False)
    write(output/'VIDEO_SOURCE.json',report)
    return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for name in ('manifest','candidate','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--recover-incomplete',action='store_true')
    p.add_argument('--fps',type=float,default=OUTPUT_FPS)
    p.add_argument('--source-window-s',type=float,nargs=2,metavar=('START','END'))
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.worker:
        if os.environ.get('DEX_RUA_REFERENCE_MEDIA_WORKER')!='1':raise ValueError('Media worker is host managed')
        r=_render(a.manifest,a.candidate,a.output,a.fps,a.source_window_s)
    else:r=render(a.manifest,a.candidate,a.output,a.fps,recover_incomplete=a.recover_incomplete,source_window_s=a.source_window_s)
    print(json.dumps({k:r[k] for k in ['source_duration_s','video_frames','represented_input_rgb_frames']}))
