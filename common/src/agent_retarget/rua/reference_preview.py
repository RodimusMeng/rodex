"""RUA1 diagnostic native hand kinematics and source-camera comparisons.

No physical integration, control proposal search or success scoring. The human
reference stays separate from this target-hand diagnostic representation.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw
from agent_retarget.common import dump,digest

EDGES=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
       (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20)]


def identity(source):
    paths=[source.motion_path,source.geometry_path,
           source.scene/'model.mjb',source.scene/'INITIALIZATION.npz']
    carry = Path(source.bundle)/'OBJECT_REPAIR_HAND_PARENT.json' if getattr(source,'bundle',None) else None
    if carry and carry.is_file():
        if source.record.get('input_sha256',{}).get(str(carry)) != digest(carry):
            raise ValueError('Object repair hand receipt changed')
        paths.append(carry)
    if getattr(source,'record',{}).get('native_target_proposal'):
        from agent_retarget.rgbd.native_target_reference import verify
        verify(source)
        paths.append(Path(source.record['native_target_proposal']['path']))
    return {str(p.resolve()):digest(p) for p in paths}


def prepare(source,output):
    """Reuse the existing full-clock IK as a read-only diagnostic tool."""
    import fcntl

    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.preview.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _prepare_locked(source,output)


def read_prepared(source, receipt):
    """Read an existing sealed preview without creating a new proposal."""
    value = json.loads(receipt.read_text())
    if value['input_sha256'] != identity(source):
        raise ValueError('Kinematic preview belongs to a different reference revision')
    for file, signature in value['output_sha256'].items():
        if digest(file) != signature:
            raise ValueError('Kinematic preview changed after construction')
    return Path(value['prepared'])


def _prepare_locked(source,output):
    import tempfile
    from agent_retarget.rgbd.estimated_sim_source import prepare_robot_proposal

    receipt=output/'PREVIEW.json'
    if receipt.exists():
        return read_prepared(source,receipt)
    fixed=identity(source)
    # A killed renderer can leave an incomplete IK directory. Keep those
    # artifacts and reserve a clean attempt for the same reference version.
    attempt=output
    if (output/'ik').exists():
        attempt=Path(tempfile.mkdtemp(prefix='attempt_',dir=output))
    parent=prepare_robot_proposal(source,attempt/'ik')
    with np.load(parent/'reference.npz',allow_pickle=False) as z:
        if abs(float(z['time_s'][-1])-source.duration)>1e-8:
            raise ValueError('Native hand preview misses the original endpoint')
        import mujoco
        from agent_retarget.retarget.reference_geometry import full_clearance
        native=full_clearance(mujoco.MjModel.from_binary_path(str(parent/'model.mjb')),
            z['qpos'],z['time_s'],source.active_hands,json.loads((parent/'BINDINGS.json').read_text()),
            include_object_support=True)
    native_path=attempt/'FULL_NATIVE_CLEARANCE.json'
    quality_path=attempt/'ik/scene/ROBOT_REFERENCE.json'
    dump(native_path,native)
    if identity(source)!=fixed:raise ValueError('Kinematic preview modified the human reference or scene')
    dump(receipt,dict(schema='dex-rua1-kinematic-preview-v1',prepared=str(parent),
        input_sha256=fixed,output_sha256={**{str(parent/n):digest(parent/n) for n in ('reference.npz','model.mjb','INITIALIZATION.npz')},
            str(native_path):digest(native_path),str(quality_path):digest(quality_path)},
        quality_path=str(quality_path),quality_sha256=digest(quality_path),
        physics_steps=0,robot_control_executed=False,human_reference_modified=False,
        purpose='Target-hand contact, reach and initialization review before independent native execution'))
    return parent


def original_views(source, *, primary_only=False):
    """Select the bound archive camera rig or the original single RGB stream."""
    from agent_retarget.retarget.source_observations import export_calibrated_views,_camera_inputs

    camera_inputs = _camera_inputs(source)
    remote = camera_inputs.get('remote_camera_binding.json')
    if remote:
        metadata = json.loads(Path(remote).read_bytes())
        from agent_retarget.retarget.calibrated_contact_source import verified_oakink_views
        clock = json.loads(Path(metadata['clock']).read_bytes())
        with np.load(metadata['camera'], allow_pickle=False) as camera:
            times = np.asarray(camera['source_time_s'])
        def views(frame, output):
            packet = json.loads(export_calibrated_views(source, output, frame, camera_names=[clock['view']] if primary_only and clock.get('view') else None).read_bytes())
            return verified_oakink_views(packet, metadata, clock, frame, source.motion)
        return times, views
    binding=camera_inputs.get('calibrated_observation_source.json')
    if binding:
        from agent_retarget.retarget.oakink2_observations import load as load_camera

        _,_,camera=load_camera(binding)
        def views(frame, output):
            return json.loads(export_calibrated_views(source,output,frame).read_text())['views']
        return np.asarray(camera['source_time_s']), views
    if {'camera.npz', 'camera.json'} <= set(camera_inputs) and str(source.dataset).casefold() == 'oakink2':
        from agent_retarget.retarget.calibrated_contact_source import local_archive_views
        return local_archive_views(source, camera_inputs)
    from agent_retarget.rgbd.observations import load as load_rgb
    from agent_retarget.rgbd.rgbd_contract import intrinsics_at, relative_file
    from agent_retarget.rgbd.monocular_geometry import assert_same_rgb
    from agent_retarget.rgbd.moving_camera import relative_camera_poses

    record=source.record
    manifest=Path(record['source_manifest']).resolve()
    metric=Path(record.get('metric_manifest',manifest)).resolve()
    for path in (manifest,metric):
        if record['input_sha256'].get(str(path))!=digest(path):
            raise ValueError('Single-camera review must use the exact bound RGB and camera inputs')
    raw,calibrated=load_rgb(manifest),load_rgb(metric)
    if metric!=manifest:
        assert_same_rgb(manifest,metric)
    frames=raw['frames']
    trajectory=record.get('camera_trajectory')
    from .reference_coordinates import rectified_mapping

    calibrated_grid=rectified_mapping(source)
    if calibrated_grid is not None:
        mapping,source_from_camera=calibrated_grid
    else:
        source_from_camera=relative_camera_poses(trajectory,manifest,frames) if trajectory else None
    source_from_world=np.linalg.inv(source.motion['world_from_source'])

    def views(frame, _output):
        row=frames[frame]
        camera_from_source=np.linalg.inv(source_from_camera[frame]) if trajectory else np.eye(4)
        path=relative_file(manifest.parent,row['rgb'])
        view=dict(image=str(path), view_id=row.get('camera_id') or raw.get('camera_id') or 'primary_rgb',
                     camera_from_source=camera_from_source.tolist(),
                     camera_from_world=(camera_from_source@source_from_world).tolist(),
                     intrinsics=intrinsics_at(calibrated,frame).tolist())
        if calibrated_grid is not None:
            rectified=mapping.image(frame)
            if digest(rectified)!=digest(path):
                view.update(image=str(rectified), original_image=str(path), intrinsics=mapping.K.tolist(),
                            pixel_grid='rectified_rgb', calibration_sha256=trajectory['receipt_sha256'])
            else:
                view.update(intrinsics=mapping.K.tolist(), calibration_sha256=trajectory['receipt_sha256'])
        return [view]
    return np.asarray([r['source_time_s'] for r in frames]), views


def inspect(source,preview,times,output,*,focus_objects=None,focus_hands=None,contact_focus=None,viewpoints=None):
    """Each requested instant: all real cameras plus three native IK views."""
    import mujoco
    from agent_retarget.retarget.reference_geometry import snapshot
    from agent_retarget.retarget.media_scene import archived_display_envelope, hide_noncolliding_planes, readable_display
    from agent_retarget.rua.reference_development import reference_arrays
    preview,output=Path(preview),Path(output);output.mkdir(parents=True,exist_ok=False)
    with np.load(preview/'reference.npz',allow_pickle=False) as z:reference={k:z[k].copy() for k in z.files}
    times=np.asarray(times,float)
    if times.ndim!=1 or not len(times) or not np.isfinite(times).all() or min(times)<0 or max(times)>source.duration:
        raise ValueError('Explicit instants inside the complete source clock required')
    source_clock, views=original_views(source)
    model=mujoco.MjModel.from_binary_path(str(preview/'model.mjb'));hide_noncolliding_planes(model)
    bindings=json.loads((preview/'BINDINGS.json').read_text());data=mujoco.MjData(model)
    preview_indices = np.unique(np.argmin(np.abs(reference['time_s'][:, None] - times), axis=0))
    with np.load(preview/'INITIALIZATION.npz', allow_pickle=False) as initialized:
        floor_envelope, floor_binding = archived_display_envelope(
            model, dict(qpos=reference['qpos'][preview_indices],
                        initial_integration_state=initialized['episode_initial_state']),
            bindings, source.active_hands)
    view, display = readable_display(
        model, reference['object_poses'][:,:,:3], display_floor_envelope=floor_envelope)
    base = dict(azimuth=view.azimuth, elevation=view.elevation,
                lookat=view.lookat.copy(), distance=float(view.distance))
    arrays=reference_arrays(source);report=[];images=[]
    focus_objects=list(map(str,focus_objects or arrays['object_ids']));focus_hands=focus_hands or source.active_hands
    if not set(focus_objects)<=set(map(str,arrays['object_ids'])) or not set(focus_hands)<=set(source.active_hands):
        raise ValueError('Known current-reference object and hand identities required')
    if contact_focus:
        if (contact_focus['object_id'] not in focus_objects or contact_focus['hand'] not in focus_hands
                or np.asarray(contact_focus['point_object_m']).shape!=(3,)
                or not np.isfinite(contact_focus['point_object_m']).all() or not contact_focus['part_description'].strip()
                or not .005<=contact_focus['radius_m']<=.5):
            raise ValueError('Name the observed contact part and finite object-local point/radius in metres')
    from .native_viewpoint import normalize,witness
    angles=normalize(viewpoints,base['azimuth'],base['elevation'])
    if not angles:
        raise ValueError('Choose one to four explicit native render view angles, separate from real cameras')
    with mujoco.Renderer(model,height=300,width=400) as renderer:
        for number,t in enumerate(times):
            frame=int(np.argmin(np.abs(source_clock-t)))
            source_t=float(source_clock[frame]);qindex=int(np.argmin(np.abs(reference['time_s']-source_t)))
            hindex=int(np.argmin(np.abs(arrays['time_s']-source_t)))
            source_views=views(frame,output/f'original_{number:02d}')
            canvas=Image.new('RGB',(400*max(4,len(source_views)),640),(12,20,28));draw=ImageDraw.Draw(canvas)
            detail=Image.new('RGB',canvas.size,(12,20,28));detail_draw=ImageDraw.Draw(detail);crops=[]
            for column,row in enumerate(source_views):
                original=Image.open(row['image']).convert('RGB')
                image=original.copy();ink=ImageDraw.Draw(image)
                E=np.asarray(row['camera_from_source']);K=np.asarray(row['intrinsics'])
                focus=[]
                for side in source.active_hands:
                    joints=source.geometry[side+'_joints'][hindex];xyz=joints@E[:3,:3].T+E[:3,3]
                    projection=xyz@K.T;uv=projection[:,:2]/projection[:,2:3]
                    if side in focus_hands:focus.extend(uv[xyz[:,2]>0].tolist())
                    color=(40,210,255) if side=='left' else (255,160,35)
                    for a,b in EDGES:
                        if min(xyz[a,2],xyz[b,2])>0:
                            # PIL clips lines; never move an off-image estimate
                            # back into view or replace it with original hand GT.
                            ink.line([tuple(uv[a]),tuple(uv[b])],fill=color,width=3)
                # Crop the actual original pixels and preserve the full view
                # beside the close-up. Do not fabricate missing/occluded hands.
                for oid in focus_objects:
                    p=source.motion['object_transforms'][hindex,list(map(str,arrays['object_ids'])).index(oid),:3,3]
                    xyz=E[:3,:3]@p+E[:3,3]
                    if xyz[2]>0:focus.append((K@xyz)[:2]/xyz[2])
                if contact_focus:
                    idx=list(map(str,arrays['object_ids'])).index(contact_focus['object_id'])
                    pose=source.motion['object_transforms'][hindex,idx]
                    point=pose[:3,:3]@np.asarray(contact_focus['point_object_m'])+pose[:3,3]
                    xyz=E[:3,:3]@point+E[:3,3]
                    if xyz[2]>0:
                        uv=(K@xyz)[:2]/xyz[2]
                        span=np.array([K[0,0],K[1,1]])*contact_focus['radius_m']/xyz[2]
                        focus=[(uv-span).tolist(),(uv+span).tolist()]
                pts=np.asarray(focus,float).reshape(-1,2)
                visible=pts[(pts[:,0]>=0)&(pts[:,0]<image.width)&(pts[:,1]>=0)&(pts[:,1]<image.height)]
                if len(visible):
                    lo=visible.min(axis=0);hi=visible.max(axis=0);span=np.maximum(hi-lo,100);lo-=span*.2;hi+=span*.2
                    box=[int(max(0,lo[0])),int(max(0,lo[1])),int(min(image.width,hi[0])),int(min(image.height,hi[1]))]
                else:box=[0,0,image.width,image.height]
                cropped=original.crop(box);cropped.thumbnail((400,300));detail.paste(cropped,(column*400,24))
                rectified=row.get('pixel_grid')=='rectified_rgb'
                label='RECTIFIED RGB' if rectified else 'RAW RGB'
                detail_draw.text((column*400+4,4),row['view_id']+' | '+label+' | estimate-selected crop',fill='white')
                crop=dict(camera_id=row['view_id'],visible_projected_points=len(visible),
                    selected_from_estimates=True,overlays=False,
                    source_review='Compare with an independently selected original frame from the current stage.')
                if rectified:
                    crop.update(box_rectified_pixels=box,calibration_sha256=row['calibration_sha256'],
                                original_image_sha256=digest(row['original_image']))
                    raw=Image.open(row['original_image']).convert('RGB')
                    raw.thumbnail((400,300))
                    raw_column=len(source_views)
                    detail.paste(raw,(400*raw_column,24))
                    detail_draw.text((400*raw_column+4,4),row['view_id']+' | SAME FRAME | RAW RGB',fill='white')
                else:
                    crop['box_original_pixels']=box
                crops.append(crop)
                from .reference_frame_overlay import draw as draw_frame_grid
                grid=draw_frame_grid(image,row['camera_from_world'],row['intrinsics'])
                crops[-1]['frame_grid_diagnostic']=grid
                image.thumbnail((400,300));canvas.paste(image,(column*400,24))
                draw.text((column*400+4,4),row['view_id']+' | '+label+' + EST hand + frame grid',fill='white')
            data.qpos[:]=reference['qpos'][qindex];mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
            # Rendering requests the current kinematic state; no mj_step.
            mujoco.mj_fwdPosition(model,data)
            tracked_part=None
            if contact_focus:
                binding=next(b for b in bindings if str(b['object_id'])==contact_focus['object_id'])
                from agent_retarget.scene_init.source_frame_registration import source_frame_point_world

                tracked_part=source_frame_point_world(data,binding,contact_focus['point_object_m'])
            from agent_retarget.retarget.source_pose_view import render_source_grid
            for column,row in enumerate(source_views):
                if not (row.get('calibration_sha256') or row.get('archive_encoded_sha256')):
                    continue
                # Take the exact intrinsic/extrinsic pair that owns these source pixels.
                with Image.open(row['image']) as raw:
                    size=raw.size
                    original=raw.convert('RGB')
                original.thumbnail((400,300))
                pane=original.size
                actual=render_source_grid(renderer,data,view,np.linalg.inv(row['camera_from_world']),
                                          row['intrinsics'],size,pane)
                matched=Image.new('RGB',(2*pane[0],pane[1]+22),(17,23,25))
                matched.paste(original,(0,22));matched.paste(actual,(pane[0],22))
                lab=ImageDraw.Draw(matched)
                lab.text((4,4),f"Source F{frame} | {row['view_id']}",fill='white')
                lab.text((pane[0]+4,4),"FK | same source camera",fill='white')
                path=output/f'source_fk_{number:02d}_{column:02d}.jpg';matched.save(path,quality=93)
                images.append(dict(path=str(path),sha256=digest(path),source_time_s=source_t,
                    camera_ids=[row['view_id']],kind='reference_event_comparison',
                    source_camera_pair=dict(frame=frame, pane_size_px=list(pane), label_height_px=22,
                        source_rgb_sha256=digest(row['image']),native_sample_time_s=float(reference['time_s'][qindex]),
                        camera_from_world=row['camera_from_world'],intrinsics=row['intrinsics'],
                        calibration_sha256=row.get('calibration_sha256'),source_size_px=list(size))))
            camera_witnesses=[]
            for column,angle in enumerate(angles):
                az,el=angle['azimuth_deg'],angle['mujoco_elevation_deg']
                view.azimuth=az;view.elevation=el;renderer.update_scene(data,camera=view)
                camera_witnesses.append(witness(view,renderer.scene,angle))
                canvas.paste(Image.fromarray(renderer.render().copy()),(column*400,340))
                draw.text((column*400+4,322),'TARGET HAND KINEMATIC | view '+str(column+1),fill='white')
                full=Image.fromarray(renderer.render().copy());full.thumbnail((120,90))
                centers=[arrays['object_transforms'][hindex,list(map(str,arrays['object_ids'])).index(oid),:3,3] for oid in focus_objects]
                centers.extend(arrays['hand_joints_world_m'][hindex,['left','right'].index(side),0] for side in focus_hands)
                view.lookat[:]=np.mean(centers,axis=0);view.distance=max(.18,float(np.max(np.linalg.norm(np.asarray(centers)-view.lookat,axis=1),initial=0))*3+.18)
                if tracked_part is not None:
                    view.lookat[:]=tracked_part;view.distance=max(.12,contact_focus['radius_m']*5)
                renderer.update_scene(data,camera=view);detail.paste(Image.fromarray(renderer.render().copy()),(column*400,340))
                detail.paste(full,(column*400+280,340))
                detail_draw.text((column*400+4,322),'TARGET HAND '+str(column+1)+' | elevation above target '+str(angle['elevation_above_horizon_deg'])+'deg',fill='white')
                # Restore the full-scene camera for the next overview.
                view.lookat[:] = base['lookat']
                view.distance = base['distance']
            measurements=snapshot(model,reference['qpos'][qindex],source.active_hands,bindings,geometry_only=True)
            compact={}
            for side,row in measurements['hands'].items():
                distances=[dict(hand_geom=g['hand_geom'],**entry) for g in row['collision_geometry'] for entry in g['nearest_object_surfaces']]
                compact[side]={oid:sorted([d for d in distances if d['object_id']==oid],
                    key=lambda x:(x['signed_distance_m'] is None,x['signed_distance_m'] or 0.)) for oid in focus_objects}
            if len(angles)<4:draw.text((1206,345),f'Requested t={t:.3f}s\nOriginal t={source_t:.3f}s\nIK t={reference["time_s"][qindex]:.3f}s\nNo dynamics / no control\nNegative distance = penetration',fill='white')
            name=output/f'comparison_{number:02d}.jpg';canvas.save(name,quality=92)
            images.append(dict(path=str(name),sha256=digest(name),source_time_s=source_t,
                camera_ids=[v['view_id'] for v in source_views],kind='reference_event_comparison',native_camera_witnesses=camera_witnesses))
            name=output/f'contact_detail_{number:02d}.jpg';detail.save(name,quality=94)
            images.append(dict(path=str(name),sha256=digest(name),source_time_s=source_t,
                camera_ids=[v['view_id'] for v in source_views],kind='reference_event_comparison',native_camera_witnesses=camera_witnesses))
            dump(output/f'geometry_{number:02d}.json',measurements)
            report.append(dict(source_time_s=source_t,requested_time_s=float(t),
                robot_reference_time_s=float(reference['time_s'][qindex]),human_frame_index=hindex,robot_frame_index=qindex,
                original_frame_index=frame,nearest_native_geometry=compact,
                focus_objects=focus_objects,focus_hands=focus_hands,crops=crops,
                contact_focus=contact_focus,tracked_native_part_world_m=tracked_part.tolist() if tracked_part is not None else None,
                native_viewpoints=angles,native_camera_witnesses=camera_witnesses,
                full_measurement=f'geometry_{number:02d}.json',contact_or_force_certified=False))
    quality_path=preview.parent/'scene/ROBOT_REFERENCE.json'
    native_path=preview.parent.parent/'FULL_NATIVE_CLEARANCE.json'
    native=json.loads(native_path.read_text());native_summary={k:v for k,v in native.items() if k!='failed_frame_witnesses'}
    value=dict(schema='dex-rua1-event-preview-v1',input_sha256=identity(source),
        preview_sha256=digest(preview/'reference.npz'),images=images,measurements=report,
        full_source_kinematic_quality=json.loads(quality_path.read_text())['quality'],
        full_source_native_clearance=native_summary,full_source_native_clearance_path=str(native_path),
        display_plane=display['oakink_checker'], display_plane_geometry_binding=floor_binding,
        full_source_native_clearance_sha256=digest(native_path),
        quality_path=str(quality_path),quality_sha256=digest(quality_path),
        original_hand_GT_loaded=bool(getattr(source,'record',{}).get('given_initial_state')),
        initial_hand_GT_only=bool(getattr(source,'record',{}).get('given_initial_state')),
        post_initial_hand_GT_loaded=False,physics_steps=0,reference_modified=False)
    dump(output/'EVIDENCE.json',value)
    return value


if __name__=='__main__':
    import argparse
    from agent_retarget.retarget.stage_source import load as load_source
    parser=argparse.ArgumentParser()
    for name in ('source','preview','output','times','objects','hands'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--contact-focus',default='null');parser.add_argument('--viewpoints',default='null')
    parser.add_argument('--original-guidance-root')
    args=parser.parse_args();source=load_source(args.source)
    if args.original_guidance_root:source.original_guidance_root=Path(args.original_guidance_root)
    preview=prepare(source,args.preview)
    inspect(source,preview,json.loads(args.times),args.output,
        focus_objects=json.loads(args.objects),focus_hands=json.loads(args.hands),
        contact_focus=json.loads(args.contact_focus),viewpoints=json.loads(args.viewpoints))
