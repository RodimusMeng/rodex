"""Reusable DA3 -> all-camera RGB-D -> conservative quality/agent handoff."""
from pathlib import Path
import json,time,shutil,argparse
import numpy as np
from agent_retarget.common import dump,digest


def finalize(plan,output):
    """Model-free export, also reusable after a terminal metadata failure."""
    from .multiview_rgbd_sequence import SCHEMA,load
    from .rgbd_contract import load_manifest
    from .observations import load as load_rgb
    output=Path(output);original=load_rgb(plan['primary_rgb_manifest'])
    packets=sorted((output/'original').glob('frame_*/VIEWS.json'))
    if len(packets)!=len(original['frames']):raise ValueError('Every original instant must exist')
    names=None;rows={};hashes={};sizes={}
    for i,packet_path in enumerate(packets):
        packet=json.loads(packet_path.read_text());current=[v['view_id'] for v in packet['views']]
        if names is None:names=current;rows={name:[] for name in names}
        if current!=names:raise ValueError('Original camera inventory changed')
        for v in packet['views']:
            root=output/v['view_id'];rgb=list((root/'rgb').glob(f'{i:08d}.*'));dep=root/'depth'/f'{i:08d}.npy'
            if len(rgb)!=1:raise ValueError('Exactly one original RGB per camera/time required')
            rgb=rgb[0];d=np.load(dep,mmap_mode='r');sizes[v['view_id']]=v['image_size']
            if (d.shape!=tuple(v['image_size'][::-1]) or not np.isfinite(d).all() or not np.any(d>0)
                    or digest(rgb)!=v['image_sha256'] or v['source_time_s']!=original['frames'][i]['source_time_s']):
                raise ValueError('Original RGB/depth grid or clock changed')
            rows[v['view_id']].append(dict(source_time_s=v['source_time_s'],rgb=str(rgb.relative_to(root)),depth=str(dep.relative_to(root)),
                intrinsics=v['intrinsics'],T_calibration_source_camera=np.linalg.inv(np.asarray(v['original_camera_from_calibration_source'])).tolist()))
            for p in (rgb,dep,packet_path):hashes[str(p)]=digest(p)
    manifests={};static={}
    for name in names:
        root=output/name;w,h=sizes[name]
        sequence=dict(schema=SCHEMA,source_id=original['sequence_id'],camera_id=name,camera=dict(width=w,height=h),
            frames=rows[name],source_interval_s=original['source_interval_s'],depth_source='estimated',calibration_source='measured',
            post_initial_GT_loaded=False,per_frame_camera_pose_required=True)
        sequence['camera_pose_changes']=not np.allclose([r['T_calibration_source_camera'] for r in rows[name]],rows[name][0]['T_calibration_source_camera'],atol=1e-9,rtol=0)
        path=root/'RGBD_SEQUENCE.json';dump(path,sequence);load(path)
        manifests[name]=dict(path=str(path),sha256=digest(path));hashes[str(path)]=digest(path)
        if not sequence['camera_pose_changes']:
            metric=dict(schema_version='dex-rgbd-input-v1',sequence_id=original['sequence_id'],
                camera=dict(width=w,height=h,intrinsics=rows[name][0]['intrinsics'],calibration_source='measured',
                    T_world_camera=rows[name][0]['T_calibration_source_camera'],depth_scale_m_per_unit=1.,depth_registered_to_rgb=True,max_pair_skew_s=0.),
                frames=[dict(source_time_s=r['source_time_s'],rgb=r['rgb'],depth=r['depth'],depth_time_s=r['source_time_s'],depth_source='estimated',intrinsics=r['intrinsics'],calibration_source='measured') for r in rows[name]],
                object_assets=json.loads(Path(plan['metric_template']).read_text())['object_assets'],source_interval_s=original['source_interval_s'])
            p=root/'METRIC_INPUT.json';dump(p,metric);load_manifest(p);static[name]=p;hashes[str(p)]=digest(p)
        for p in (root/'assets').rglob('*'):
            if p.is_file():hashes[str(p)]=digest(p)
    primary_name=plan.get('primary_camera_id','allocentric_top')
    if primary_name not in static:raise ValueError('Legacy single-camera consumers need an explicitly static primary; moving cameras keep the new per-frame-pose schema')
    # Root compatibility manifest references that SAME primary data, not copies.
    primary=json.loads(static[primary_name].read_text())
    for frame in primary['frames']:
        for key in ('rgb','depth'):frame[key]=str(Path(primary_name)/frame[key])
    for asset in primary['object_assets']:asset['mesh']=str(Path(primary_name)/asset['mesh'])
    primary_path=output/'METRIC_INPUT.json';dump(primary_path,primary);load_manifest(primary_path);hashes[str(primary_path)]=digest(primary_path)
    seal=dict(schema='dex-estimated-multiview-rgbd-evidence-v1',source_frames=len(packets),camera_ids=names,
        manifests=manifests,primary_metric_manifest=str(primary_path),source_interval_s=original['source_interval_s'],
        output_sha256=hashes,all_original_views_used=True,measured_per_frame_K_E_preserved=True,
        post_initial_GT_loaded=False,depth_is_estimated_not_measured=True,reference_accepted=False,RUA2_executed=False)
    dump(output/'OUTPUT_SEAL.json',seal);return output/'OUTPUT_SEAL.json'


def qualify_existing(seal,output):
    """Add quality to a new derived handoff; original maps/seal stay immutable."""
    from .consistency import audit
    seal,output=Path(seal),Path(output);output.mkdir(parents=True,exist_ok=False)
    summary=audit(seal,output/'quality');quality=summary.parent/'RGBD_QUALITY.json'
    value=json.loads(seal.read_text());value.update(parent_seal=str(seal),parent_seal_sha256=digest(seal),
        consistency_audit=dict(path=str(quality),sha256=digest(quality)),
        consistency_summary=dict(path=str(summary),sha256=digest(summary)),
        conservative_preprocessing=dict(different_times_blended=False,automatic_temporal_edits=0,
            missing_or_foreground_depth_filled=False,raw_predictions_retained=True))
    value['output_sha256']={**value['output_sha256'],str(quality):digest(quality),str(summary):digest(summary)}
    target=output/'RGBD_WITH_QUALITY.json';dump(target,value);return target


def run(args):
    from .calibrated_multiview_depth import run as infer
    from .observations import load
    started=time.monotonic();manifest=load(args.manifest)
    if any('depth' in f for f in manifest['frames']):raise ValueError('Joint RGB-only inference must not overwrite supplied sensor depth')
    plan=dict(primary_rgb_manifest=str(args.manifest.resolve()),metric_template=str(args.manifest.resolve()),
        calibrated_observation_binding=str(args.binding.resolve()),source=str(args.source.resolve()),checkpoint=str(args.checkpoint.resolve()),
        process_res=args.process_res,output=str(args.output.resolve()),post_initial_GT_loaded=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    p=args.output.parent/'JOINT_RGBD_PLAN.json'
    if p.exists():raise FileExistsError('Completed/reserved joint RGB-D inputs must be reused, not redrawn')
    dump(p,plan);infer(p,args.output)
    raw=args.output/'OUTPUT_SEAL.json';handoff=qualify_existing(raw,args.output/'consistency_handoff')
    clock=[f['source_time_s'] for f in manifest['frames']]
    dump(args.output/'GEOMETRY.json',dict(status='complete',full_source_coverage=True,source_frames=len(clock),
        source_duration_s=manifest['source_interval_s'][1],wall_s=time.monotonic()-started,
        provider='DA3 calibrated joint multiview',metric_manifest=str(args.output/'METRIC_INPUT.json'),
        estimated_multiview_rgbd=str(handoff),consistency_summary=str(handoff.parent/'quality/AGENT_SUMMARY.json'),
        input_sha256={str(args.manifest):digest(args.manifest),str(args.binding):digest(args.binding)},
        physical_reference_complete=False,depth_accuracy_certified=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('manifest','binding','source','checkpoint','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--process-res',type=int,default=504)
    run(p.parse_args())
