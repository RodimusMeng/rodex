"""Independent visual gravity estimates with declared, frozen intrinsics.

Official GeoCalib, CPU only. Geometry uses the declared, attributed full K.
RGB is rectified to GeoCalib's centered/isotropic pinhole convention without
changing camera axes. No motion truth, object trajectories or task scores.
"""
from pathlib import Path
from .rgbd_contract import intrinsics_at
import argparse,hashlib,json,subprocess,sys,time
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def estimate(manifests,output,weights,provider_source,provider_deps=None):
    provider_source=Path(provider_source).resolve()
    if provider_deps:sys.path.insert(0,str(Path(provider_deps).resolve()))
    sys.path.insert(0,str(provider_source))
    import torch,cv2
    from PIL import Image
    from geocalib import GeoCalib
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    model=GeoCalib(weights=str(weights)).to('cpu')
    commit=subprocess.check_output(['git','-C',str(provider_source),'rev-parse','HEAD'],text=True).strip()
    summaries=[]
    for path in manifests:
        path=Path(path).resolve();m=json.loads(path.read_text());folder=output/m['sequence_id']
        if folder.exists():raise FileExistsError('Gravity evidence is immutable')
        folder.mkdir()
        selected=np.unique(np.linspace(0,len(m['frames'])-1,min(8,len(m['frames'])),dtype=int))
        rows=[]
        for i in selected:
            K=intrinsics_at(m,int(i));w,h=m['camera']['width'],m['camera']['height']
            focal=float(np.sqrt(K[0,0]*K[1,1]));yy,xx=np.mgrid[:h,:w]
            mapx=(K[0,0]/focal*(xx-w/2)+K[0,2]).astype(np.float32)
            mapy=(K[1,1]/focal*(yy-h/2)+K[1,2]).astype(np.float32)
            image_path=path.parent/m['frames'][i]['rgb'];image=np.asarray(Image.open(image_path).convert('RGB'))
            rectified=cv2.remap(image,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            tensor=torch.from_numpy(rectified.copy()).permute(2,0,1).float()/255
            start=time.monotonic()
            result=model.calibrate(tensor,priors={'focal':torch.tensor(focal)})
            vector=result['gravity'].vec3d[0].detach().cpu().numpy()
            row=dict(frame_index=int(i),source_time_s=m['frames'][i]['source_time_s'],rgb_sha256=sha(image_path),
                direction_camera=vector.tolist(),roll_pitch_rad=result['gravity'].rp[0].tolist(),
                roll_uncertainty_rad=float(result['roll_uncertainty'].item()),
                pitch_uncertainty_rad=float(result['pitch_uncertainty'].item()),
                intrinsics=K.tolist(),calibration_source=m['frames'][i].get('calibration_source',m['camera']['calibration_source']),
                latency_s=time.monotonic()-start)
            rows.append(row)
            (folder/'PROGRESS.json').write_text(json.dumps(dict(done=len(rows),total=len(selected),last=row),indent=2))
        vectors=np.array([x['direction_camera'] for x in rows]);center=np.median(vectors,axis=0);center/=np.linalg.norm(center)
        angles=np.arccos(np.clip(vectors@center,-1,1))
        record=dict(schema='dex-visual-gravity-v1',sequence_id=m['sequence_id'],source_manifest_sha256=sha(path),
            source_frame_count=len(m['frames']),selected_frame_indices=selected.tolist(),selection='Uniform complete-source RGB sampling; no outcomes used',
            direction_camera=center.tolist(),sign_convention='Official GeoCalib vector: zero roll/pitch is [0,-1,0]; used as camera-space world-up direction',
            p95_sample_direction_deviation_deg=float(np.rad2deg(np.quantile(angles,.95))),
            per_frame=rows,input_intrinsics_unchanged=True,per_frame_intrinsics_used=True,
            calibration_sources=sorted({r['calibration_source'] for r in rows}),
            rectification='Full attributed K to centered isotropic pinhole, same camera axes; no Depth resampling',
            provider='GeoCalib',provider_source='https://github.com/cvg/GeoCalib',provider_commit=commit,
            checkpoint_sha256=sha(weights),device='cpu',dataset_motion_truth_loaded=False,object_estimates_used=False,
            robot_or_world_extrinsic_calibration_established=False,physical_scene_admission=False,
            uncertainty_authority='Model local uncertainty and cross-frame scatter are diagnostic, not independently calibrated confidence')
        (folder/'GRAVITY.json').write_text(json.dumps(record,indent=2));summaries.append({k:record[k] for k in ['sequence_id','direction_camera','p95_sample_direction_deviation_deg']})
        print(json.dumps(summaries[-1]),flush=True)
    (output/'SUMMARY.json').write_text(json.dumps(dict(rows=summaries,model_commit=commit,checkpoint_sha256=sha(weights)),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',action='append',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--weights',required=True,type=Path)
    p.add_argument('--provider-source',required=True,type=Path);p.add_argument('--provider-deps',type=Path)
    a=p.parse_args();estimate(a.manifest,a.output,a.weights,a.provider_source,a.provider_deps)
