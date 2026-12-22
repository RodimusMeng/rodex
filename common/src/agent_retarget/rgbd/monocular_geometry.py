"""Official MoGe metric depth for single-stream RGB.

Only missing depth/calibration is estimated. Supplied depth remains byte-for-byte
unchanged, every source frame/time remains present, and per-frame calibration
travels with its depth. Camera coordinates are an explicit local gauge, never a
measured robot/world extrinsic. No task trajectory or evaluation enters inference.
"""
from pathlib import Path
import json
import shutil
import sys
import time
import numpy as np

from . import observations
from .rgbd_contract import InputError, relative_file, load_manifest
from agent_retarget.common import dump


def assert_same_rgb(original, derived):
    """Allow new geometry, never a different video or a shortened clock."""
    original,derived=Path(original),Path(derived)
    a,b=observations.load(original),observations.load(derived)
    if (a['camera']['width'],a['camera']['height'])!=(b['camera']['width'],b['camera']['height']):
        raise InputError('Derived geometry changed the original pixel grid')
    if len(a['frames'])!=len(b['frames']):raise InputError('Derived geometry changed source coverage')
    for field in ('source_interval_s',):
        if a.get(field, [0, a['frames'][-1]['source_time_s']]) != b.get(field, [0, b['frames'][-1]['source_time_s']]):
            raise InputError('Derived geometry changed the complete source interval')
    for x,y in zip(a['frames'],b['frames']):
        if (x['source_time_s']!=y['source_time_s'] or
            observations.sha256(relative_file(original.parent,x['rgb']))!=observations.sha256(relative_file(derived.parent,y['rgb']))):
            raise InputError('Derived geometry changed original RGB or its clock')


def pixel_intrinsics(normalized, width, height):
    # utils3d uses pixel-centre UV ((x+.5)/W, (y+.5)/H); OpenCV uses (x,y).
    K=np.asarray(normalized,dtype=float).copy()
    K[0]*=width;K[1]*=height
    K[0,2]-=.5;K[1,2]-=.5
    return K


class MoGeProvider:
    def __init__(self, source, checkpoint, device, resolution_level, *, model_version=3):
        import torch
        sys.path.insert(0,str(Path(source).resolve()))
        if model_version == 3:
            from moge.model.v3 import MoGeModel
        elif model_version == 2:
            from moge.model.v2 import MoGeModel
        else:
            raise InputError('Expected MoGe model version 2 or 3')
        self.model_version=model_version
        self.torch=torch;self.device=device;self.resolution_level=resolution_level
        # Strict loading prevents optional/untrained heads from silently becoming geometry.
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.model=MoGeModel(**saved['model_config'])
        self.model.load_state_dict(saved['model'],strict=True)
        if not hasattr(self.model,'scale_head'):
            raise InputError('This checkpoint does not predict metric scale')
        self.model.to(device).eval()

    def __call__(self,rgb,K=None):
        import cv2
        torch=self.torch;h,w=rgb.shape[:2];fov=None
        image=rgb
        if K is not None:
            # Rectify to the provider's centred isotropic pinhole, keeping camera axes.
            # Reproject its depth back to the unmodified original pixel grid afterwards.
            focal=float(np.sqrt(K[0,0]*K[1,1]));cx=(w-1)/2;cy=(h-1)/2
            yy,xx=np.mgrid[:h,:w]
            virtual=np.array([[focal,0,cx],[0,focal,cy],[0,0,1.]])
            pixels=np.stack([xx,yy,np.ones_like(xx)],axis=-1)
            projected=pixels@np.linalg.solve(virtual.T,K.T)
            mx=(projected[...,0]/projected[...,2]).astype(np.float32)
            my=(projected[...,1]/projected[...,2]).astype(np.float32)
            image=cv2.remap(rgb,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            fov=float(np.rad2deg(2*np.arctan(w/(2*focal))))
        tensor=torch.from_numpy(image.copy()).permute(2,0,1).to(self.device,dtype=torch.float32)/255
        options=dict(resolution_level=self.resolution_level,fov_x=fov,
                     use_fp16=self.device.startswith('cuda'))
        if self.model_version == 3:
            # Keep the raw metric prediction on the full registered grid used by the downstream benchmark.
            options['apply_mask']=False
        result=self.model.infer(tensor,**options)
        depth=result['depth'].detach().cpu().numpy().astype(np.float32)
        valid=np.isfinite(depth)&(depth>0)
        if self.model_version == 2:
            valid &= result['mask'].detach().cpu().numpy().astype(bool)
        estimated_K=pixel_intrinsics(result['intrinsics'].detach().cpu().numpy(),w,h)
        depth=np.where(valid,depth,0).astype(np.float32)
        if K is not None:
            projected=pixels@np.linalg.solve(K.T,virtual.T)
            mx=(projected[...,0]/projected[...,2]).astype(np.float32)
            my=(projected[...,1]/projected[...,2]).astype(np.float32)
            depth=cv2.remap(depth,mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
            valid=cv2.remap(valid.astype(np.uint8),mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).astype(bool)
            estimated_K=K
        return dict(depth=depth,mask=valid,intrinsics=estimated_K)


def estimate(manifest,output,*,source=None,checkpoint=None,device='cuda:0',resolution_level=9,predictor=None,
             model_version=3,provider_name=None,provider_metadata=None):
    manifest,output=map(lambda p:Path(p).resolve(),(manifest,output))
    data=observations.load(manifest)
    if output.is_relative_to(manifest.parent) or manifest.is_relative_to(output):
        raise InputError('Original input and derived geometry must be separate')
    if type(resolution_level) is not int or not 0<=resolution_level<=9:
        raise InputError('Declare a valid provider resolution level')
    if model_version not in (2,3):
        raise InputError('Expected MoGe model version 2 or 3')
    camera=data['camera'];w,h=camera['width'],camera['height']
    needs_estimate=any(observations.depth_info(data,i) is None
                       or ('intrinsics' not in frame and 'intrinsics' not in camera)
                       for i,frame in enumerate(data['frames']))
    if needs_estimate and (source is None or checkpoint is None):
        raise InputError('A bound source and checkpoint are required to estimate missing geometry')
    checkpoint=Path(checkpoint).resolve() if checkpoint is not None else None
    signature=observations.sha256(manifest);weight_hash=observations.sha256(checkpoint) if checkpoint else None
    bindings={str(manifest):signature}
    if checkpoint:bindings[str(checkpoint)]=weight_hash
    output.mkdir(parents=True,exist_ok=False)
    for name in ('rgb','depth','assets','previews'):(output/name).mkdir()
    if needs_estimate and predictor is None:
        predictor=MoGeProvider(Path(source).resolve(),checkpoint,device,resolution_level,
                               model_version=model_version)
    frames=[];rows=[];started=time.monotonic()
    for i,frame in enumerate(data['frames']):
        rgb,provided=observations.read_frame(manifest,data,i)
        original_rgb=relative_file(manifest.parent,frame['rgb'])
        rgb_name=f'rgb/{i:08d}{original_rgb.suffix}'
        bindings[str(original_rgb)]=observations.sha256(original_rgb)
        shutil.copyfile(original_rgb,output/rgb_name)
        K=np.asarray(frame.get('intrinsics',camera.get('intrinsics'))) if ('intrinsics' in frame or 'intrinsics' in camera) else None
        calibration=frame.get('calibration_source',camera.get('calibration_source'))
        info=observations.depth_info(data,i);prediction=None
        if info is None or K is None:prediction=predictor(rgb,K)
        if K is None:
            K=prediction['intrinsics'];calibration='estimated'
        if info is not None:
            original_depth=relative_file(manifest.parent,info['file'])
            depth_name=f'depth/{i:08d}{original_depth.suffix}'
            bindings[str(original_depth)]=observations.sha256(original_depth)
            # Preserve each supplied value, invalid region and capture time, without filling holes.
            shutil.copyfile(original_depth,output/depth_name)
            scale=info['scale_m_per_unit'];depth_time=info['time_s'];depth_source=info['source']
            depth=provided
        else:
            depth=prediction['depth'];scale=1.;depth_time=frame['source_time_s'];depth_source='estimated'
            if depth.shape!=(h,w):raise InputError('Provider output changed the source grid')
            depth_name=f'depth/{i:08d}.npy';np.save(output/depth_name,depth)
        valid=np.isfinite(depth)&(depth>0)
        # Keep a visual-input contract while recording per-frame units. Conversion below
        # canonicalizes only the scale of newly written *copies* when mixed units occur.
        frames.append(dict(source_time_s=frame['source_time_s'],rgb=rgb_name,
            depth=dict(file=depth_name,time_s=depth_time,source=depth_source,scale_m_per_unit=scale,
                       registered_to_rgb=True,max_pair_skew_s=info['max_pair_skew_s'] if info else 0.),
            intrinsics=np.asarray(K).tolist(),calibration_source=calibration))
        rows.append(dict(frame_index=i,source_time_s=frame['source_time_s'],depth_source=depth_source,
            calibration_source=calibration,provider_ran=prediction is not None,
            valid_pixels=int(valid.sum()),total_pixels=int(valid.size),
            median_depth_m=float(np.median(depth[valid])) if valid.any() else None))
        if i in {0,len(data['frames'])//2,len(data['frames'])-1}:
            from PIL import Image,ImageDraw
            finite=depth[valid];lo,hi=np.quantile(finite,[.02,.98]) if len(finite) else (0,1)
            shown=np.zeros((h,w),dtype=np.uint8)
            if hi>lo:shown[valid]=(255*np.clip((depth[valid]-lo)/(hi-lo),0,1)).astype(np.uint8)
            canvas=Image.new('RGB',(w*2,h+36));canvas.paste(Image.fromarray(rgb),(0,36));canvas.paste(Image.fromarray(shown).convert('RGB'),(w,36))
            ImageDraw.Draw(canvas).text((6,9),f'Original RGB | {depth_source} Depth, t={frame["source_time_s"]:.3f}s',(255,255,255))
            canvas.save(output/'previews'/f'{i:08d}.jpg')
        dump(output/'PROGRESS.json',dict(status='running',frames=i+1,total_frames=len(data['frames']),wall_s=time.monotonic()-started))
    assets=[]
    for i,asset in enumerate(data.get('object_assets',[])):
        original=relative_file(manifest.parent,asset['mesh']);name=f'assets/{i:03d}{original.suffix}'
        shutil.copyfile(original,output/name);bindings[str(original)]=observations.sha256(original)
        assets.append(dict(asset,mesh=name))
    record=dict(schema_version=observations.SCHEMA,sequence_id=data['sequence_id'],
        prompt=data.get('prompt','Reproduce the observed complete manipulation'),
        camera=dict(width=w,height=h,intrinsics=frames[0]['intrinsics'],calibration_source=frames[0]['calibration_source'],
                    **({k:camera[k] for k in ('T_world_camera','extrinsic_source')} if 'extrinsic_source' in camera else {})),
        frames=frames,object_assets=assets)
    if 'source_interval_s' in data:record['source_interval_s']=data['source_interval_s']
    dump(output/'VISUAL_INPUT.json',record)
    # Existing numerical frontends require a metric manifest. All frames retain their K;
    # their scalar depth scale is unified explicitly, while original copies remain above.
    metric_frames=[]
    for i,frame in enumerate(frames):
        info=frame['depth'];name=info['file']
        if info['scale_m_per_unit']!=1:
            _,depth=observations.read_frame(output/'VISUAL_INPUT.json',record,i)
            name=f'depth/{i:08d}_meters.npy';np.save(output/name,depth)
        metric_frames.append(dict(source_time_s=frame['source_time_s'],rgb=frame['rgb'],depth=name,
            depth_time_s=info['time_s'],depth_source=info['source'],intrinsics=frame['intrinsics'],
            calibration_source=frame['calibration_source']))
    metric=dict(schema_version='dex-rgbd-input-v1',sequence_id=data['sequence_id'],frames=metric_frames,
        camera=dict({k:v for k,v in record['camera'].items() if k!='extrinsic_source'},T_world_camera=camera.get('T_world_camera',np.eye(4).tolist()),
            depth_scale_m_per_unit=1.,depth_registered_to_rgb=True,
            max_pair_skew_s=max(f['depth']['max_pair_skew_s'] for f in frames)),object_assets=assets)
    if 'clock_provenance' in data:metric['clock_provenance']=data['clock_provenance']
    if 'source_interval_s' in data:metric['source_interval_s']=data['source_interval_s']
    dump(output/'METRIC_INPUT.json',metric);load_manifest(output/'METRIC_INPUT.json')
    assert_same_rgb(manifest,output/'METRIC_INPUT.json')
    if any(observations.sha256(p)!=value for p,value in bindings.items()):raise InputError('An original input changed during estimation')
    result=dict(schema='dex-monocular-geometry-v1',status='complete',
        provider=(provider_name or f'MoGe-{model_version} official metric model') if needs_estimate else 'supplied_registered_rgbd',
        full_source_coverage=True,source_frames=len(frames),source_duration_s=data.get('source_interval_s',[0,frames[-1]['source_time_s']])[-1],
        observed_interval_s=[frames[0]['source_time_s'],frames[-1]['source_time_s']],boundary_observations_fabricated=False,
        input_sha256=bindings,metric_manifest_sha256=observations.sha256(output/'METRIC_INPUT.json'),
        source_manifest_sha256=signature,checkpoint_sha256=weight_hash,resolution_level=resolution_level,
        camera_coordinates_only='T_world_camera' not in camera,world_extrinsic_estimated=False,camera_motion_estimated=False,
        original_depth_preserved=True,per_frame_calibration_preserved=True,ground_truth_loaded=False,
        physical_trajectory_produced=False,wall_s=time.monotonic()-started,frames=rows)
    if provider_metadata is not None:result['provider_metadata']=provider_metadata
    dump(output/'GEOMETRY.json',result)
    dump(output/'PROGRESS.json',dict(status='complete',frames=len(frames),total_frames=len(frames),wall_s=result['wall_s']))
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for key in ('manifest','output','source','checkpoint'):p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--device',default='cuda:0');p.add_argument('--resolution-level',type=int,default=9)
    p.add_argument('--model-version',type=int,choices=(2,3),default=3)
    p.add_argument('--dependencies',type=Path)
    args=vars(p.parse_args())
    dependencies=args.pop('dependencies')
    if dependencies is not None:
        sys.path.insert(0,str(dependencies.resolve(strict=True)))
    result=estimate(**args)
    print(json.dumps({k:v for k,v in result.items() if k not in ('frames','input_sha256')}))
