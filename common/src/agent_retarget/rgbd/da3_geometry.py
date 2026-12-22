"""Official DA3Nested metric depth, full source clock and measured calibration.

Supplied depth is preserved. Static camera poses cannot determine a similarity
scale: those windows use the metric branch and measured K without the API's
degenerate pose alignment. Measured E remains the reconstruction transform.
"""
from pathlib import Path
import json
import sys
import numpy as np
from . import observations
from .rgbd_contract import InputError, relative_file
from .monocular_geometry import estimate as materialize, assert_same_rgb
from agent_retarget.common import dump


def validate_prediction(prediction, count):
    depth=np.asarray(prediction.depth,dtype=np.float32)
    if not bool(getattr(prediction,'is_metric',False)):
        raise InputError('DA3 provider must actually return metric Nested depth')
    if depth.ndim!=3 or len(depth)!=count:
        raise InputError('DA3 changed frame correspondence')
    if not np.isfinite(depth).all() or not np.any(depth>0):
        raise InputError('DA3 returned nonfinite or entirely invalid metric depth')
    return depth


def original_grid(depth,K,width,height):
    """Invert the official resize-only pixel transform; never rescale depth."""
    h,w=depth.shape
    processed=np.diag([w/width,h/height,1.])@K
    y,x=np.mgrid[:height,:width]
    pixels=np.stack([x,y,np.ones_like(x)],axis=-1)
    uv=pixels@np.linalg.solve(K.T,processed.T)
    mx=(uv[...,0]/uv[...,2]).astype(np.float32)
    my=(uv[...,1]/uv[...,2]).astype(np.float32)
    mx=np.clip(mx,0,w-1);my=np.clip(my,0,h-1)
    x0=np.floor(mx).astype(int);y0=np.floor(my).astype(int)
    x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1)
    dx=mx-x0;dy=my-y0
    valid=np.isfinite(depth)&(depth>0)
    result=np.zeros((height,width),dtype=float);coverage=np.zeros_like(result)
    for yy,xx,weight in ((y0,x0,(1-dx)*(1-dy)),(y0,x1,dx*(1-dy)),
                         (y1,x0,(1-dx)*dy),(y1,x1,dx*dy)):
        result+=weight*np.where(valid[yy,xx],depth[yy,xx],0)
        coverage+=weight*valid[yy,xx]
    # Interpolation is only accepted where every contributing source sample is valid.
    return np.where(coverage>=1-1e-6,result,0).astype(np.float32)


class DA3Provider:
    def __init__(self,manifest,source,checkpoint,device,process_res,window_size,model=None):
        self.manifest=Path(manifest);self.data=observations.load(self.manifest)
        self.camera=self.data['camera'];self.width=self.camera['width'];self.height=self.camera['height']
        if (any(('intrinsics' not in f and 'intrinsics' not in self.camera)
                or f.get('calibration_source',self.camera.get('calibration_source'))!='measured'
                for f in self.data['frames'])
                or self.camera.get('extrinsic_source')!='measured' or 'T_world_camera' not in self.camera):
            raise InputError('This calibrated DA3 route requires actual measured K/E; no identity camera substitution')
        if type(window_size)is not int or not 2<=window_size<=16:
            raise InputError('Use a frozen bounded DA3 window size between2 and16')
        if type(process_res)is not int or process_res<14:
            raise InputError('Declare DA3 processing resolution')
        self.device=device;self.process_res=process_res;self.window_size=window_size
        self.index=0;self.cache={};self.windows=[]
        if model is None:
            import torch
            sys.path.insert(0,str(Path(source).resolve()/'src'))
            from depth_anything_3.api import DepthAnything3
            # Local model directory only; readiness must complete before admission.
            model=DepthAnything3.from_pretrained(str(Path(checkpoint).resolve().parent)).to(torch.device(device)).eval()
        self.model=model

    def __call__(self,rgb,K=None):
        index=self.index;self.index+=1
        # materialize() calls the predictor only for missing depth; follow that
        # exact original-frame axis, including any interspersed supplied frames.
        missing=[i for i in range(len(self.data['frames'])) if observations.depth_info(self.data,i) is None]
        if index>=len(missing):raise InputError('Unexpected duplicate depth inference')
        index=missing[index]
        if index not in self.cache:
            start=max(0,index-1);stop=min(len(self.data['frames']),start+self.window_size)
            if stop-start<2:start=max(0,stop-2)
            frames=self.data['frames'][start:stop]
            images=[str(relative_file(self.manifest.parent,f['rgb'])) for f in frames]
            intrinsics=np.asarray([f['intrinsics'] if 'intrinsics' in f else self.camera['intrinsics'] for f in frames],np.float32)
            if any(f.get('calibration_source',self.camera.get('calibration_source'))!='measured' for f in frames):
                raise InputError('Measured per-frame intrinsics must remain measured')
            # This manifest represents one measured fixed camera. Identical E
            # gives a zero translation baseline: do not invoke Umeyama scaling.
            pred=self.model.inference(images,extrinsics=None,intrinsics=intrinsics,
                align_to_input_ext_scale=False,process_res=self.process_res,
                process_res_method='upper_bound_resize',export_format='mini_npz')
            depth=validate_prediction(pred,len(frames))
            self.windows.append(dict(start=start,stop=stop,process_shape=list(depth.shape),
                measured_K_conditioned=True,measured_E_retained=True,extrinsics_passed_to_model=False,
                scale_source='Official DA3Nested metric branch; no zero-baseline pose alignment',
                predicted_intrinsics=np.asarray(pred.intrinsics).tolist() if getattr(pred,'intrinsics',None) is not None else None))
            for j,d in enumerate(depth):
                n=start+j
                if n>=index and observations.depth_info(self.data,n) is None:
                    self.cache[n]=original_grid(d,intrinsics[j],self.width,self.height)
        depth=self.cache.pop(index)
        return dict(depth=depth,mask=depth>0,intrinsics=K)


def estimate(manifest,output,*,source,checkpoint,device='cuda:0',process_res=504,window_size=8,predictor=None):
    provider=predictor or DA3Provider(manifest,source,checkpoint,device,process_res,window_size)
    metadata=dict(model='DA3NESTED-GIANT-LARGE-1.1',process_res=process_res,window_size=window_size,
        windows=provider.windows,measured_camera_preserved=True,
        scale_accuracy_certified=False,model_depth_not_sensor_measurement=True,
        downstream_object_pose_version_must_change=True)
    result=materialize(manifest,output,source=source,checkpoint=checkpoint,device=device,
        predictor=provider,provider_name='Official DA3Nested metric depth',provider_metadata=metadata)
    result.pop('resolution_level',None)
    dump(Path(output)/'GEOMETRY.json',result)
    assert_same_rgb(manifest,Path(output)/'METRIC_INPUT.json')
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for k in ('manifest','output','source','checkpoint'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--process-res',type=int,default=504)
    p.add_argument('--window-size',type=int,default=8)
    result=estimate(**vars(p.parse_args()))
    print(json.dumps({k:v for k,v in result.items() if k not in ('frames','input_sha256')}))
