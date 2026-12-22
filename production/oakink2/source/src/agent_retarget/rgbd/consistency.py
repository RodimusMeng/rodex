"""Conservative depth preparation; no motion/physics acceptance or truth inputs.

Temporal filtering is NOT the default. Repeated estimates of one identical RGB
observation can be fused; different video instants must remain different data.
An optional tiny static-region repair requires explicit independent support and
preserves the original map, replacement mask and reason.
"""
from pathlib import Path
import json
import numpy as np
from agent_retarget.common import dump,digest


def fuse_identical(predictions,observation_ids,*,agreement_m=.01):
    a=np.asarray(predictions,dtype=np.float32)
    if a.ndim!=3 or len(a)<1 or len(observation_ids)!=len(a) or len(set(observation_ids))!=1:
        raise ValueError('Fuse only repeated predictions of the same camera/time/original RGB bytes')
    valid=np.isfinite(a)&(a>0);count=valid.sum(0)
    values=np.where(valid,a,np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        median=np.nanmedian(values,axis=0);lo=np.nanmin(values,axis=0);hi=np.nanmax(values,axis=0)
    disagreement=np.where(count>1,hi-lo,0.)
    # With two conflicting estimates no majority exists. Keep the first valid
    # estimate and flag uncertainty instead of silently averaging two surfaces.
    first=np.take_along_axis(a,valid.argmax(0)[None],axis=0)[0]
    fused=np.where(count>=3,median,np.where((count==2)&(disagreement<=agreement_m),
        np.nansum(values,axis=0)/np.maximum(count,1),first))
    fused=np.where(count>0,fused,0.).astype(np.float32)
    uncertain=(count>1)&(disagreement>agreement_m)
    return fused,dict(valid_count=count,spread_m=disagreement,uncertain=uncertain,
        different_video_times_mixed=False,conflicting_two_estimates_not_averaged=True)


def repair_static_spike(previous,current,following,*,static_region_mask,protected_mask,
                        cross_view_support_mask,photometric_static_mask,
                        neighbor_agreement_m=.002,anomaly_m=.008,max_correction_m=.02,
                        maximum_changed_fraction=.001):
    """Optional isolated pixel repair, never hand/object trajectory smoothing.

The caller must supply witnessed static background, foreground/edge protection,
independent same-time cross-view support and original-RGB temporal consistency.
Absent support is false, not guessed confidence. A large coherent drift aborts
automatic repair. Missing/invalid depth remains missing.
"""
    from scipy.ndimage import maximum_filter,minimum_filter,binary_erosion
    p,c,n=[np.asarray(x,dtype=np.float32) for x in (previous,current,following)]
    if c.ndim!=2 or p.shape!=c.shape or n.shape!=c.shape:raise ValueError('Three aligned same-grid maps required')
    masks=[]
    for value in (static_region_mask,protected_mask,cross_view_support_mask,photometric_static_mask):
        if value is None:raise ValueError('Explicit static/foreground/cross-view/RGB evidence required')
        mask=np.asarray(value)
        if mask.shape!=c.shape or mask.dtype!=bool:raise ValueError('Evidence masks must be explicit same-grid booleans')
        masks.append(mask)
    static,protected,cross_view,photo=masks
    finite=np.isfinite(p)&np.isfinite(c)&np.isfinite(n)&(p>0)&(c>0)&(n>0)
    target=(p+n)/2;delta=np.abs(c-target)
    interior=binary_erosion(static&~protected,iterations=1,border_value=0)
    # Preserve discontinuities and silhouettes even if adjacent RGB is flat.
    safe=np.where(np.isfinite(target),target,0.)
    edge=maximum_filter(safe,size=3)-minimum_filter(safe,size=3)>2*neighbor_agreement_m
    candidate=(finite&interior&cross_view&photo&~edge&(np.abs(p-n)<=neighbor_agreement_m)
        &(delta>=anomaly_m)&(delta<=max_correction_m))
    fraction=float(candidate.mean());aborted=fraction>maximum_changed_fraction
    changed=np.zeros_like(candidate) if aborted else candidate
    result=c.copy();result[changed]=target[changed]
    return result,changed,dict(changed_pixels=int(changed.sum()),candidate_fraction=fraction,
        coherent_change_aborted=aborted,invalid_depth_filled=False,
        foreground_or_contact_modified=False,original_map_required_to_be_retained=True,
        temporal_filter_applied_to_entire_video=False)


def _pair(first,second,depth_a,depth_b,rgb_a,rgb_b,*,stride=24):
    """Sparse same-time reprojection diagnostic; occlusion is not acceptance."""
    K=np.asarray(first['intrinsics']);L=np.asarray(second['intrinsics'])
    a=np.asarray(first['T_calibration_source_camera']);b=np.asarray(second['T_calibration_source_camera'])
    yy,xx=np.mgrid[0:depth_a.shape[0]:stride,0:depth_a.shape[1]:stride]
    pixels=np.c_[xx.ravel(),yy.ravel(),np.ones(xx.size)];z=depth_a[yy,xx].ravel()
    xyz=(pixels@np.linalg.inv(K).T)*z[:,None]
    other=(xyz@a[:3,:3].T+a[:3,3]-b[:3,3])@b[:3,:3]
    uv=other@L.T;uv=uv[:,:2]/np.maximum(uv[:,2:3],1e-12)
    valid=(np.isfinite(other).all(1)&(z>0)&(other[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<depth_b.shape[1]-.5)&(uv[:,1]>=0)&(uv[:,1]<depth_b.shape[0]-.5))
    take=np.flatnonzero(valid);xy=np.rint(uv[take]).astype(int);observed=depth_b[xy[:,1],xy[:,0]]
    delta=observed-other[take,2];good=np.isfinite(observed)&(observed>0)
    rgb_error=np.mean(np.abs(rgb_a[yy.ravel()[take],xx.ravel()[take]].astype(float)-rgb_b[xy[:,1],xy[:,0]].astype(float)),axis=1)
    matched=good&(rgb_error<=12.)
    values=np.abs(delta[matched])
    return dict(projected_pixels=len(take),valid_depth_pairs=int(good.sum()),photometric_matched_pairs=int(matched.sum()),
        median_absolute_residual_m=float(np.median(values)) if len(values) else None,
        p95_absolute_residual_m=float(np.percentile(values,95)) if len(values) else None,
        occlusion_disocclusion_or_view_dependent_appearance_remain_possible=True,
        metric_accuracy_or_contact_accepted=False)


def audit(seal_path,output,*,maximum_windows=12):
    """Full-clock/all-camera numeric scan; return a compact agent work queue."""
    from PIL import Image
    from .multiview_rgbd_sequence import load
    seal_path,output=Path(seal_path),Path(output);output.mkdir(parents=True,exist_ok=False)
    seal=json.loads(seal_path.read_text());assert seal['post_initial_GT_loaded'] is False
    data={};roots={}
    for name,row in seal['manifests'].items():
        p=Path(row['path'])
        if digest(p)!=row['sha256']:raise ValueError('RGB-D manifest changed before consistency analysis')
        data[name]=load(p);roots[name]=p.parent
    names=list(data);clock=[f['source_time_s'] for f in data[names[0]]['frames']]
    if any([f['source_time_s'] for f in m['frames']]!=clock for m in data.values()):raise ValueError('Cross-view observed clocks differ')
    prior={};rows=[]
    for i,t in enumerate(clock):
        dep={};rgb={};view_reports={}
        for name in names:
            f=data[name]['frames'][i];base=roots[name];dpath=base/f['depth'];rpath=base/f['rgb']
            for path in (dpath,rpath):
                if seal['output_sha256'].get(str(path))!=digest(path):raise ValueError('Sealed observed pixel/prediction changed')
            d=np.load(dpath).astype(np.float32);im=np.asarray(Image.open(rpath).convert('RGB'))
            dep[name]=d;rgb[name]=im;valid=np.isfinite(d)&(d>0)
            v=dict(invalid_fraction=float(1-valid.mean()),depth_percentiles_m=np.percentile(d[valid],[5,50,95]).tolist() if valid.any() else None)
            if name in prior:
                old,old_rgb,old_frame=prior[name]
                same_camera=(np.array_equal(old_frame['intrinsics'],f['intrinsics']) and np.allclose(old_frame['T_calibration_source_camera'],f['T_calibration_source_camera'],atol=1e-10,rtol=0))
                # This is an appearance-stability diagnostic, not proof of a
                # stationary hand or object. Moving ego camera needs geometry.
                stable=(np.max(np.abs(im.astype(np.int16)-old_rgb.astype(np.int16)),axis=2)<=3)
                keep=valid&np.isfinite(old)&(old>0)&stable
                values=np.abs(d[keep]-old[keep]) if same_camera else np.array([])
                v.update(unchanged_camera=same_camera,appearance_stable_pixels=int(keep.sum()) if same_camera else 0,
                    appearance_stable_depth_step_median_m=float(np.median(values)) if len(values) else None,
                    appearance_stable_depth_step_p95_m=float(np.percentile(values,95)) if len(values) else None)
            prior[name]=(d,im,f);view_reports[name]=v
        pairs={}
        for name in names[1:]:pairs[names[0]+'->'+name]=_pair(data[names[0]]['frames'][i],data[name]['frames'][i],dep[names[0]],dep[name],rgb[names[0]],rgb[name])
        score=max([v.get('appearance_stable_depth_step_p95_m') or 0. for v in view_reports.values()])
        rows.append(dict(frame_index=i,source_time_s=t,views=view_reports,cross_view=pairs,temporal_priority_m=score))
        if i%20==0:dump(output/'PROGRESS.json',dict(state='running',frames=i+1,total=len(clock)))
    selected=[]
    for r in sorted(rows,key=lambda x:x['temporal_priority_m'],reverse=True):
        if all(abs(r['frame_index']-x['frame_index'])>2 for x in selected):
            selected.append({k:r[k] for k in ('frame_index','source_time_s','temporal_priority_m')})
        if len(selected)>=maximum_windows:break
    report=dict(schema='dex-rgbd-consistency-audit-v1',source_seal=str(seal_path),source_seal_sha256=digest(seal_path),
        source_frames=len(clock),camera_ids=names,frames=rows,priority_windows=selected,
        maps_modified=False,automatic_temporal_repair=False,GT_loaded=False,
        note='Appearance stability and depth reprojection are diagnostics. Occlusion/texturelessness/shared model bias remain uncertain; no physical acceptance or absolute accuracy claim.')
    dump(output/'RGBD_QUALITY.json',report)
    dump(output/'AGENT_SUMMARY.json',{k:v for k,v in report.items() if k!='frames'})
    dump(output/'PROGRESS.json',dict(state='complete',frames=len(clock),total=len(clock)))
    return output/'AGENT_SUMMARY.json'
