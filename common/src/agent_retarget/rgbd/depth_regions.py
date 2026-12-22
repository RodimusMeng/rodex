"""Inspect local shape and relative depth without absolute ground truth."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from agent_retarget.common import digest, dump
from .rgbd_contract import load_manifest, read_frame


def bounds(box, shape):
    x0,y0,x1,y1=box
    h,w=shape
    if not 0<=x0<x1<=1 or not 0<=y0<y1<=1:
        raise ValueError('Select a nonempty normalized box on the original RGB grid')
    return int(x0*w),int(y0*h),int(np.ceil(x1*w)),int(np.ceil(y1*h))


def render(path, rgb, depth, title, before=None):
    # Share a meter range for before vs after. Provide a depth edge panel for cross-source interpretation.
    valid=[a[np.isfinite(a)&(a>0)] for a in ([before,depth] if before is not None else [depth])]
    values=np.concatenate(valid)
    lo,hi=np.quantile(values,[.02,.98]) if len(values) else (0.,1.)
    def color(a):
        t=np.clip((a-lo)/max(hi-lo,1e-6),0,1)
        t=np.where(np.isfinite(t),t,0)
        pixels=(255*np.stack([t,1-np.abs(2*t-1),1-t],axis=-1)).astype(np.uint8)
        pixels[~(np.isfinite(a)&(a>0))]=0
        return pixels
    if before is not None:
        changed=rgb.copy()
        changed[abs(depth-before)>1e-6]=(255,95,105)
        panels=(rgb,color(before),color(depth),changed)
        labels=('RGB','Before','Candidate','Changed pixels')
    else:
        z=np.where(np.isfinite(depth)&(depth>0),depth,0)
        dx=np.abs(np.diff(z,axis=1,prepend=z[:,:1]))
        dy=np.abs(np.diff(z,axis=0,prepend=z[:1]))
        e=np.maximum(dx,dy)
        edge=(255*np.clip(e/.08,0,1)).astype(np.uint8)
        panels=(rgb,color(depth),np.repeat(edge[:,:,None],3,axis=2))
        labels=('RGB','Local depth','Depth jumps (white = 80 mm/pixel)')
    pane=344
    canvas=Image.new('RGB',(pane*len(panels),pane+50),'#152332')
    draw=ImageDraw.Draw(canvas)
    draw.text((8,6),f'{title} | local meter range {lo:.3f}–{hi:.3f}',fill='white')
    for i,(panel,label) in enumerate(zip(panels,labels,strict=True)):
        img=ImageOps.contain(Image.fromarray(panel),(pane,pane))
        canvas.paste(img,(i*pane+(pane-img.width)//2,28))
        draw.text((i*pane+8,pane+31),label,fill='white')
    path=Path(path)
    canvas.save(path,quality=94)
    return dict(path=str(path),sha256=digest(path),depth_display_range_m=[float(lo),float(hi)])


def inspect(manifest, requested, output):
    """Each supplied box belongs to this frame. Never infer a static ROI across motion."""
    metric=load_manifest(manifest)
    results=[]
    output.mkdir()
    for index,request in enumerate(requested):
        frame=request['frame_index']
        if not 0<=frame<len(metric['frames']):
            raise ValueError('Select a valid source frame')
        rgb,depth=read_frame(manifest,metric,frame)
        rgb=rgb.copy()
        x0,y0,x1,y1=bounds(request['box_xyxy'],depth.shape)
        crops=request.get('patches',[])
        if len({p['label'] for p in crops})!=len(crops):
            raise ValueError('Use distinct patch labels')
        samples=[]
        for p in crops:
            a,b,c,d=bounds(p['box_xyxy'],depth.shape)
            if not (x0<=a<c<=x1 and y0<=b<d<=y1):
                raise ValueError('Keep the measured patches within their inspection crop')
            z=depth[b:d,a:c]
            keep=(z>0)&np.isfinite(z)
            q=np.quantile(z[keep],[.1,.5,.9]).tolist() if keep.any() else None
            samples.append(dict(label=p['label'],box_xyxy_pixels=[a,b,c,d],valid_fraction=float(keep.mean()),
                                depth_q10_q50_q90_m=q))
            rgb[b:d:2,a]=255
            rgb[b:d:2,c-1]=255
        gaps=[]
        for i,a in enumerate(samples):
            for b in samples[i+1:]:
                za,zb=(p['depth_q10_q50_q90_m'] for p in (a,b))
                gaps.append(dict(a=a['label'],b=b['label'],a_minus_b_m=(za[1]-zb[1]) if za and zb else None))
        image=render(output/f'focus_{index:02d}.jpg',rgb[y0:y1,x0:x1],depth[y0:y1,x0:x1],f'Frame {frame}')
        results.append(dict(frame_index=frame,source_time_s=metric['frames'][frame]['source_time_s'],
                            patches=samples,patch_depth_differences=gaps,image=image))
    dump(output/'REGIONS.json',dict(manifest_sha256=digest(manifest),rows=results))
    return results
