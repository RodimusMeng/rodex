"""Read-only synchronized RGB / RUA1 / solver reference / actual execution.

The human skeleton is the published source geometry, never robot IK. The
robot target is the archived objective actually consumed by this candidate.
Only the last pane shows independently replayed dynamics. No physics steps.
"""
from pathlib import Path
import json
import os
import numpy as np
from PIL import Image, ImageDraw

from agent_retarget.common import digest, dump


def previous_index(clock, time):
    return int(np.searchsorted(clock, time+1e-9, side='right')-1)


def render(manifest, candidate, output, fps=30):
    import mujoco
    import imageio.v2 as imageio
    from .stage_source import load
    from .execution import restore_integration_state
    from .media_scene import hide_noncolliding_planes, readable_display, archived_display_envelope
    from .robot_binding import hands
    from agent_retarget.scene_init.source import world_from_source
    from agent_retarget.rgbd.observations import load as load_manifest, read_frame
    manifest, candidate, output = map(lambda p:Path(p).resolve(), (manifest,candidate,output))
    report=json.loads((candidate/'execution/EXECUTION.json').read_text())
    if not report['full_source_coverage'] or not report['independently_replayed'] or report.get('failure'):
        raise ValueError('A complete actual independently replayed execution is required')
    source=load(candidate/'inputs');sample=source.sample()
    paths=[manifest,candidate/'execution/model.mjb',candidate/'execution/execution.npz',
           candidate/'execution/EXECUTION.json',candidate/'solver/objective.npz',candidate/'inputs/SOURCE.json',
           source.motion_path,source.geometry_path]
    fixed={str(p):digest(p) for p in paths}
    if output.exists():
        saved=json.loads((output/'VIDEO_SOURCE.json').read_text())
        if saved['input_sha256']!=fixed or saved['video_sha256']!=digest(output/'result.mp4'):
            raise ValueError('Existing comparison has different frozen inputs')
        return saved
    with np.load(candidate/'execution/execution.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
    with np.load(candidate/'solver/objective.npz',allow_pickle=False) as z:objective={k:z[k].copy() for k in z.files}
    refclock=objective['source_time_s'];qref=objective['qpos'][:len(refclock)]
    if len(qref)!=len(refclock) or not np.isfinite(qref).all():raise ValueError('Incomplete solver reference')
    world=world_from_source(source.motion)
    joints=np.einsum('ij,tshj->tshi',world[:3,:3],sample['hand_joints_world_m'])+world[:3,3]
    source_clock=sample['source_time_s']
    sides=['left','right'];active=list(source.active_hands)
    for side in active:
        if not np.isfinite(joints[:,sides.index(side)]).all():raise ValueError('Published active hand geometry is incomplete')
    m=load_manifest(manifest);rgbclock=np.array([r['source_time_s'] for r in m['frames']])
    model=mujoco.MjModel.from_binary_path(str(candidate/'execution/model.mjb'))
    hide_noncolliding_planes(model)
    robot=hands(model);roots={b['palm_body'] for b in robot.values()};robotgeoms=[]
    # Include ancestors for floating wrist visuals as well as fingers.
    robotbodies=set()
    for binding in robot.values():
        for jid in binding['wrist_joints']+binding['finger_joints']:robotbodies.add(int(model.jnt_bodyid[jid]))
    for g in range(model.ngeom):
        b=int(model.geom_bodyid[g]);ancestor=b
        while ancestor and ancestor not in roots:ancestor=int(model.body_parentid[ancestor])
        if ancestor in roots or b in robotbodies:robotgeoms.append(g)
    rgba=model.geom_rgba[robotgeoms].copy()
    bindings=json.loads((candidate/'prepared/BINDINGS.json').read_text())
    envelope,policy=archived_display_envelope(model,a,bindings,active)
    human=joints[:,[sides.index(s) for s in active]].reshape(-1,3)
    # Fit all three geometric panes in exactly the same fixed world camera.
    target_envelope,_=archived_display_envelope(model,dict(a,qpos=qref),bindings,active)
    envelope=np.concatenate([envelope,human,target_envelope])
    from .reference_media import _display_camera_transform
    from .stage_source import receipt
    _, source_record = receipt(candidate/'inputs')
    source_camera, selection = _display_camera_transform(manifest, m, candidate/'inputs', source_record, presentation=True)
    from .media_scene import demo_camera_angles, OAKINK_ORIENTATION
    angles = demo_camera_angles(source_camera, OAKINK_ORIENTATION[0]) if source_camera is not None else None
    overview,overview_display=readable_display(model,objective['object_poses'][:,:,:3],envelope=envelope,envelope_policy=policy,source_camera_transform=source_camera, presentation_angles=angles)
    camera,display=readable_display(
        model, objective['object_poses'][:,:,:3], display_floor_envelope=envelope,source_camera_transform=source_camera, presentation_angles=angles)
    actual=restore_integration_state(model,a['initial_integration_state']);initial=actual.qpos.copy()
    reference=mujoco.MjData(model)
    duration=float(a['source_clock_knots_s'][-1])
    if abs(duration-refclock[-1])>1e-7 or abs(duration-source_clock[-1])>1e-7:
        raise ValueError('RUA1, solver and execution do not share the full source duration')
    clock=np.minimum(np.arange(int(np.ceil(duration*fps))+1)/fps,duration)
    output.mkdir(parents=True)
    edges=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
           (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
           (0,17),(17,18),(18,19),(19,20)]
    indices=[];selected=set(np.linspace(0,len(clock)-1,6).astype(int));overlays=[]
    with mujoco.Renderer(model,height=480,width=640) as renderer,imageio.get_writer(
            output/'result.mp4',fps=fps,codec='libx264',quality=7,macro_block_size=16) as writer:
        rgb=None;old=-2
        for frame,t in enumerate(clock):
            ri=previous_index(rgbclock,t);hi=previous_index(source_clock,t)
            qi=previous_index(refclock,t);ei=previous_index(a['reference_source_time_s'],t)
            if ri!=old:
                rgb=read_frame(manifest,m,ri)[0] if ri>=0 else np.zeros((480,640,3),np.uint8);old=ri
            reference.qpos[:]=qref[max(qi,0)];reference.qvel[:]=0;mujoco.mj_forward(model,reference)
            model.geom_rgba[robotgeoms,3]=0
            def scene(data, skeleton=False):
                images=[]
                for view in (camera,overview):
                    renderer.update_scene(data,camera=view)
                    if skeleton and hi>=0:
                        for side in active:
                            points=joints[hi,sides.index(side)];color=np.array([.2,.8,1.,1.] if side=='left' else [1.,.6,.1,1.])
                            for p1,p2 in edges:
                                g=renderer.scene.geoms[renderer.scene.ngeom]
                                mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),color)
                                mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.002,points[p1],points[p2])
                                renderer.scene.ngeom+=1
                    images.append(renderer.render().copy())
                main=Image.fromarray(images[0]);main.paste(Image.fromarray(images[1]).resize((160,120)),(480,0))
                ImageDraw.Draw(main).text((482,2),'FULL SCENE',fill='white')
                return np.asarray(main)
            kin=scene(reference,True);model.geom_rgba[robotgeoms]=rgba
            target=scene(reference)
            actual.qpos[:]=initial if ei<0 else a['qpos'][ei]
            actual.qvel[:]=0 if ei<0 else a['qvel'][ei];mujoco.mj_forward(model,actual)
            executed=scene(actual)
            canvas=Image.new('RGB',(1280,1024),(12,20,28));draw=ImageDraw.Draw(canvas)
            for image,xy in [(rgb,(0,32)),(kin,(640,32)),(target,(0,544)),(executed,(640,544))]:
                canvas.paste(Image.fromarray(image).resize((640,480)),xy)
            labels=[('ORIGINAL RGB | t=%.3fs | frame=%d'%(t,ri),(8,8)),
                ('RUA1 KINEMATIC | visual hand estimate + object reference',(648,8)),
                ('RUA2 SOLVER REFERENCE | robot target, NOT execution',(8,520)),
                ('RUA2 ACTUAL DYNAMICS | independently replayed control',(648,520))]
            for label,xy in labels:draw.text(xy,label,fill='white')
            writer.append_data(np.asarray(canvas));indices.append([ri,hi,qi,ei])
            if frame in selected:
                p=output/f'comparison_{frame:06d}.jpg';canvas.save(p,quality=90)
                overlays.append(dict(path=p.name,sha256=digest(p),source_time_s=float(t)))
    if any(digest(p)!=h for p,h in fixed.items()):raise ValueError('Scientific input changed while rendering')
    value=dict(schema='dex-pipeline-comparison-media-v1',input_sha256=fixed,
        source_manifest_sha256=digest(manifest),model_sha256=digest(candidate/'execution/model.mjb'),
        execution_sha256=digest(candidate/'execution/execution.npz'),video_sha256=digest(output/'result.mp4'),
        source_duration_s=duration,video_frames=len(clock),fps=fps,render_times_s=clock.tolist(),
        execution_state_indices=[r[3] for r in indices],source_frame_indices=[r[0] for r in indices],
        input_rgb_frames=len(rgbclock),represented_input_rgb_frames=len({r[0] for r in indices}-{-1}),
        synchronized_indices=indices,sample_overlays=overlays,display_settings=display,
        source_camera_selection=selection,complete_scene_inset=overview_display,main_view='Fixed object workspace; all outlying motion retained in full-scene inset',
        pane_order=['original_rgb','rua1_human_kinematics','rua2_consumed_solver_reference','rua2_actual_execution'],
        rua1_hands='Published visual estimates shown as skeleton; NOT MANO GT or robot IK',
        rua2_reference='Archived solver/objective.npz; unexecuted target, NOT physical result',
        human_coordinate_transform=world.tolist(),physics_executed_by_renderer=False,
        reference_or_controls_changed=False,original_source_retained=True)
    dump(output/'VIDEO_SOURCE.json',value)
    return value


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for name in ('manifest','candidate','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=render(a.manifest,a.candidate,a.output)
    print(json.dumps({k:r[k] for k in ('video_frames','source_duration_s','video_sha256')}))
