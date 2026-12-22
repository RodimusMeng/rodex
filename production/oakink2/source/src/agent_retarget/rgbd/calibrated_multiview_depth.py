"""Joint same-instant RGB -> estimated RGB-D with measured multi-camera K/E.

Each query contains all original simultaneous cameras. Motion across time is
not assumed static; camera predictions never replace the measured calibration.
The depth remains estimated, not a new sensor or an acceptance certificate.
"""
from pathlib import Path
from types import SimpleNamespace
import json, os, shutil, sys
import numpy as np
from PIL import Image
from agent_retarget.common import dump,digest
from agent_retarget.retarget.oakink2_observations import load,export
from .da3_geometry import validate_prediction,original_grid


def predict(model,views,process_res=504):
    if len(views)<3:
        raise ValueError('Joint calibrated geometry requires simultaneous original views')
    stamps=[v['source_time_s'] for v in views]
    identities={(v['source_time_s'],v['view_id']) for v in views}
    names={v['view_id'] for v in views}
    if len(identities)!=len(views) or any({v['view_id'] for v in views if v['source_time_s']==t}!=names for t in stamps):
        raise ValueError('Each temporal instant must contain the same complete simultaneous camera set')
    E=np.asarray([v['original_camera_from_calibration_source'] for v in views],np.float32)
    K=np.asarray([v['intrinsics'] for v in views],np.float32)
    centers=-np.einsum('nji,nj->ni',E[:,:3,:3],E[:,:3,3])
    singular=np.linalg.svd(centers-centers.mean(axis=0),compute_uv=False)
    if singular[1]<1e-5 or not np.isfinite(E).all() or not np.isfinite(K).all():
        raise ValueError('Measured camera baseline is degenerate; no single-camera Umeyama fallback')
    prediction=model.inference([v['image'] for v in views],extrinsics=E,intrinsics=K,
        align_to_input_ext_scale=True,process_res=process_res,process_res_method='upper_bound_resize',
        ref_view_strategy='first',export_format='mini_npz')
    depth=validate_prediction(prediction,len(views))
    returned=np.asarray(prediction.extrinsics)
    if returned.shape!=E[:,:3].shape or not np.array_equal(returned,E[:,:3]):
        raise ValueError('DA3 replaced the measured camera transforms')
    return {(v['source_time_s'],v['view_id']):original_grid(d,np.asarray(v['intrinsics']),*v['image_size']) for v,d in zip(views,depth)}


def run(plan_path,output):
    if not os.environ.get('DEX_RGBD_GPU_LEASE'):raise RuntimeError('Use the shared GPU lease')
    plan=json.loads(Path(plan_path).read_text());output=Path(output);output.mkdir(parents=True,exist_ok=False)
    binding=Path(plan['calibrated_observation_binding']);record,_,camera=load(binding)
    template_path=Path(plan['metric_template']);template=json.loads(template_path.read_text())
    original_path=Path(plan['primary_rgb_manifest']);original=json.loads(original_path.read_text())
    clock=np.asarray(camera['source_time_s']);names=list(map(str,camera['camera_names']))
    if (record['source_id']!=original['sequence_id'] or len(clock)!=len(original['frames'])
            or not np.allclose(clock,[v['source_time_s'] for v in original['frames']],atol=1e-9,rtol=0)):
        raise ValueError('Keep complete original frame identities and timestamps')
    if not {'allocentric_top','allocentric_left','allocentric_right','egocentric'}<=set(names):
        raise ValueError('All four supplied original cameras must participate')
    sys.path.insert(0,str(Path(plan['source'])/'src'))
    from depth_anything_3.api import DepthAnything3
    import torch
    model=DepthAnything3.from_pretrained(str(Path(plan['checkpoint']).parent)).to(torch.device('cuda:0')).eval()
    source=SimpleNamespace(original_source_id=record['source_id'],dataset='Audited original RGB + measured cameras',
        observation_clock=clock,motion=dict(source_time_s=clock,world_from_source=np.eye(4)))
    rows={name:[] for name in names};sizes={};bindings={str(binding):digest(binding),str(original_path):digest(original_path),str(Path(plan_path)):digest(plan_path),str(Path(plan['checkpoint'])):digest(plan['checkpoint'])}
    for name in names:
        for folder in ['rgb','depth','assets']:(output/name/folder).mkdir(parents=True,exist_ok=False)
        for asset in template['object_assets']:
            target=output/name/asset['mesh'];target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(template_path.parent/asset['mesh'],target)
    packets={};pending={};overlap_reports=[];windows=[]
    def packet_at(i):
        if i not in packets:
            packet=json.loads(export(source,binding,output/'original'/f'frame_{i:06d}',i).read_text())
            top=next(v for v in packet['views'] if v['view_id']=='allocentric_top')
            original_rgb=original_path.parent/original['frames'][i]['rgb']
            if digest(top['image'])!=digest(original_rgb):raise ValueError('Primary raw bytes changed')
            packets[i]=packet
        return packets[i]
    def finish(i):
        stamp=clock[i];views=packet_at(i)['views'];depths=pending.pop(i)
        for view in views:
            name=view['view_id'];sizes[name]=view['image_size'];rgb=Path(view['image']);rgb_name=f'rgb/{i:08d}{rgb.suffix}'
            os.link(rgb,output/name/rgb_name);dname=f'depth/{i:08d}.npy';np.save(output/name/dname,depths[name])
            rows[name].append(dict(source_time_s=float(stamp),rgb=rgb_name,depth=dname,depth_time_s=float(stamp),
                depth_source='estimated',intrinsics=view['intrinsics'],calibration_source='measured'))
            bindings[str(rgb)]=view['image_sha256']
        dump(output/'PROGRESS.json',dict(state='running',completed_instants=i+1,total_instants=len(clock),
            simultaneous_views_per_query=len(names),source_time_s=float(stamp),future_GT_loaded=False))
    # Three synchronized instants x all four measured cameras. Consecutive
    # windows share an actual instant. Fuse two predictions of that SAME RGB
    # observation only; never average depths from different video times.
    for start in range(0,len(clock),2):
        stop=min(start+3,len(clock));indices=list(range(start,stop))
        views=[v for i in indices for v in packet_at(i)['views']]
        inferred=predict(model,views,plan.get('process_res',504))
        for i in indices:
            current={name:inferred[(float(clock[i]),name)] for name in names}
            if i in pending:
                for name in names:
                    a,b=pending[i][name],current[name];valid=(a>0)&(b>0)
                    errors=np.abs(a[valid]-b[valid])
                    overlap_reports.append(dict(frame_index=i,camera_id=name,identical_original_RGB=True,
                        median_depth_disagreement_m=float(np.median(errors)) if len(errors) else None,
                        p95_depth_disagreement_m=float(np.percentile(errors,95)) if len(errors) else None))
                    from .consistency import fuse_identical
                    view=next(v for v in packet_at(i)['views'] if v['view_id']==name)
                    identity=(float(clock[i]),name,view['image_sha256'])
                    current[name],quality=fuse_identical([a,b],[identity,identity])
                    overlap_reports[-1]['uncertain_fraction']=float(quality['uncertain'].mean())
            pending[i]=current
        windows.append(dict(start=start,stop=stop,views=len(views),camera_baseline_measured=True))
        # Retain completed window evidence even if metadata export later fails.
        with (output/'WINDOW_RECEIPTS.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(window=windows[-1],overlap=overlap_reports[-len(names):] if start else []))+'\n')
        last=stop if stop==len(clock) else stop-1
        for i in indices:
            if i<last:finish(i)
        if stop==len(clock):break
    from .calibrated_rgbd_workflow import finalize
    sealed=finalize(plan,output);seal=json.loads(sealed.read_text());manifests=seal['manifests']
    for p,h in bindings.items():
        if digest(p)!=h:raise ValueError('Bound source changed during joint depth inference')
    dump(output/'RESULT.json',dict(state='complete',source_frames=len(clock),camera_ids=names,manifests=manifests,
        source_interval_s=template['source_interval_s'],all_original_views_used=True,joint_same_instant_inference=True,
        joint_spatiotemporal_windows=windows,overlap_identical_frame_disagreement=overlap_reports,
        fusion='Same-RGB-only agreement fusion; conflicting pairs remain flagged with first estimate retained; no mixing different video times',
        measured_camera_baseline_used_for_scale=True,independent_temporal_windows_concatenated=False,
        depth_is_estimated_not_measured=True,post_initial_GT_loaded=False,input_sha256=bindings,
        RUA1_accepted=False,RUA2_executed=False))


if __name__=='__main__':run(sys.argv[1],sys.argv[2])
