"""Independent full-source ray/solid consistency, no scene fitting."""
from pathlib import Path
from .rgbd_contract import intrinsics_at
import argparse,json,sys,itertools
import numpy as np
from .rgbd_contract import load_manifest,read_frame
from .support_factors import sha

def check(manifest,scene,factors,output):
    manifest,scene,factors,output=map(Path,[manifest,scene,factors,output])
    if output.exists():raise FileExistsError('Independent audit is immutable')
    m=load_manifest(manifest);s=json.loads(scene.read_text());f=json.loads(factors.read_text())
    h,w=m['camera']['height'],m['camera']['width'];yy,xx=np.mgrid[:h:4,:w:4]
    rows=[]
    for component in s['supports']:
        factor=next(x for x in f['rows'] if x['support_id']==component['component_id'])
        x=np.array(factor['horizontal_axis_camera']);z=np.array(component['normal_camera']);y=np.cross(z,x);basis=np.stack([x,y,z],axis=1)
        v=np.array(component['solid_vertices_camera_m'])@basis;lo=v.min(0);hi=v.max(0)
        frames=[];errors=[]
        for i in range(len(m['frames'])):
            rays=np.linalg.solve(intrinsics_at(m,i),np.stack([xx.ravel(),yy.ravel(),np.ones(xx.size)])).T
            ray=rays@basis
            with np.errstate(divide='ignore',invalid='ignore'):
                a=lo/ray;b=hi/ray
            enter=np.maximum(np.minimum(a,b).max(1),0);leave=np.maximum(a,b).min(1)
            hits=(leave>=enter)&(leave>0)&(enter>0)
            _,depth=read_frame(manifest,m,i);observed=depth[::4,::4].ravel()
            valid=hits&np.isfinite(observed)&(observed>.1)&(observed<2.)
            difference=observed[valid]-enter[valid]
            # Positive: proposed solid appears in sensor-observed empty space.
            conflict=difference>.008
            frames.append(dict(frame_index=i,source_time_s=m['frames'][i]['source_time_s'],valid_comparison_rays=int(valid.sum()),
                free_space_conflict_rays=int(conflict.sum()),conflict_fraction=float(conflict.mean()) if len(conflict) else None,
                p95_positive_free_space_conflict_m=float(np.quantile(np.maximum(difference,0),.95)) if len(difference) else None))
            errors.extend(np.maximum(difference,0).tolist())
        rows.append(dict(support_id=component['component_id'],checked_frames=len(frames),per_frame=frames,
            total_rays=sum(v['valid_comparison_rays'] for v in frames),conflicting_rays=sum(v['free_space_conflict_rays'] for v in frames),
            p95_positive_free_space_conflict_m=float(np.quantile(errors,.95)),maximum_positive_free_space_conflict_m=float(np.max(errors))))
    result=dict(schema='dex-support-full-depth-audit-v1',scene_sha256=sha(scene),factors_sha256=sha(factors),manifest_sha256=sha(manifest),
        pixel_stride=4,source_frames=len(m['frames']),depth_tolerance_m=.008,rows=rows,
        source_frame_inputs=[dict(frame_index=i,source_time_s=v['source_time_s'],rgb_sha256=sha(manifest.parent/v['rgb']),depth_sha256=sha(manifest.parent/v['depth'])) for i,v in enumerate(m['frames'])],
        fitted_geometry_changed=False,physics_or_eval_threshold_changed=False,physical_admission=False,
        authority='Full registered Depth ray-vs-finite-solid check; invalid depth cannot establish occupied or empty space')
    output.write_text(json.dumps(result,indent=2))
    print(json.dumps([{k:v for k,v in r.items() if k!='per_frame'} for r in rows],indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['manifest','scene','factors','output']:p.add_argument('--'+n,type=Path,required=True)
    check(**vars(p.parse_args()))
