"""RGB-D input and metric wrist geometry, independent of simulation/GT motion.

This module does not implement a learned hand estimator. It consumes declared
2D estimates plus registered depth and exposes their uncertainty explicitly.
Neither missing depth nor an occluded landmark falls back to MANO/mocap truth.
"""
from pathlib import Path
import os
import argparse
import hashlib
import json
import re
import numpy as np


class InputError(ValueError):
    pass


def intrinsics_at(manifest, index):
    """Pixel intrinsics for this frame; the original constant-K path is unchanged."""
    frame = manifest['frames'][index]
    return np.asarray(frame['intrinsics'] if 'intrinsics' in frame else manifest['camera']['intrinsics'], dtype=float)


def validate_frame_intrinsics(frame):
    if ('intrinsics' in frame) != ('calibration_source' in frame):
        raise InputError('Per-frame intrinsics require their own attribution')
    if 'intrinsics' in frame:
        K=np.asarray(frame['intrinsics'],dtype=float)
        if (K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0
                or not np.allclose(K[2],[0,0,1]) or frame['calibration_source'] not in ('measured','estimated')):
            raise InputError('Invalid per-frame pinhole intrinsics')


def geometry_sources(manifest):
    """Keep estimated geometry distinguishable all the way to solver inputs."""
    return dict(depth_sources=sorted({f['depth_source'] for f in manifest['frames']}),
        calibration_sources=sorted({f.get('calibration_source',manifest['camera']['calibration_source']) for f in manifest['frames']}),
        per_frame_intrinsics=any('intrinsics' in f for f in manifest['frames']))


def rigid_transform(value):
    a=np.asarray(value,dtype=float)
    if a.shape!=(4,4) or not np.isfinite(a).all():
        raise InputError('A finite 4x4 transform is required')
    if not np.allclose(a[3],[0,0,0,1],atol=1e-8) or not np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(a[:3,:3]),1,atol=1e-5):
        raise InputError('Transform must be rigid and right-handed; no scale/reflection')
    return a


def relative_file(root,value,*,check_exists=True):
    path=Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise InputError('Sensor files must stay inside the declared sequence directory')
    if not check_exists:
        # Only the manifest parser uses this. Every consumed file still uses
        # the normal resolved-path and existence check.
        return root/path
    result=(root/path).resolve()
    if not result.is_relative_to(root.resolve()) or not result.is_file():
        raise InputError('Missing sensor file or path outside the sequence root')
    return result


def relative_files(root, values):
    # Most source frame manifests contain ordinary direct files in one folder.
    # One directory read validates their existence and non-link identities.
    # Nested paths and symlinks use exactly the original secure resolver.
    root=Path(root).resolve(strict=True)
    values=list(values)
    requested={str(v) for v in values if Path(v).name==str(v)}
    with os.scandir(root) as entries:
        direct={e.name for e in entries if e.name in requested and e.is_file(follow_symlinks=False)}
    return [root/str(v) if str(v) in direct else relative_file(root,v) for v in values]


def load_manifest(path,*,check_sensor_files=True):
    path=Path(path)
    m=json.loads(path.read_text())
    allowed={'schema_version','sequence_id','camera','frames','object_assets','clock_provenance','source_interval_s'}
    if set(m)-allowed or m.get('schema_version')!='dex-rgbd-input-v1':
        raise InputError('Unexpected input fields or schema; annotation/GT motion inputs are not permitted')
    c=m['camera']
    expected={'intrinsics','width','height','T_world_camera','calibration_source',
              'depth_scale_m_per_unit','depth_registered_to_rgb','max_pair_skew_s'}
    if set(c)!=expected or c['calibration_source'] not in ['measured','estimated']:
        raise InputError('Camera/depth calibration must be complete and attributed')
    K=np.asarray(c['intrinsics'],dtype=float)
    if K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0 or not np.allclose(K[2],[0,0,1]):
        raise InputError('Invalid pinhole intrinsics')
    rigid_transform(c['T_world_camera'])
    if not c['depth_registered_to_rgb']:
        raise InputError('Depth requires an explicit calibrated RGB registration before fusion')
    if not np.isfinite([c['depth_scale_m_per_unit'],c['max_pair_skew_s']]).all() or c['depth_scale_m_per_unit']<=0 or not 0<=c['max_pair_skew_s']<=.05:
        raise InputError('Explicit metric depth scale and capture skew bound required')
    times=[]
    for f in m['frames']:
        required={'source_time_s','depth_time_s','rgb','depth','depth_source'}
        if not required<=set(f) or set(f)-required-{'intrinsics','calibration_source'} or f['depth_source'] not in ['measured','estimated']:
            raise InputError('Frames must contain only attributed sensor inputs')
        validate_frame_intrinsics(f)
        if not np.isfinite([f['source_time_s'],f['depth_time_s']]).all() or abs(f['source_time_s']-f['depth_time_s'])>c['max_pair_skew_s']:
            raise InputError('RGB/depth pairing exceeds the declared capture skew')
        times.append(f['source_time_s'])
    sensor_paths=[f[k] for f in m['frames'] for k in ('rgb','depth')]
    if check_sensor_files:
        relative_files(path.parent,sensor_paths)
    else:
        for name in sensor_paths:relative_file(path.parent,name,check_exists=False)
    interval=m.get('source_interval_s')
    if interval is not None and (not isinstance(interval,list) or len(interval)!=2
            or not np.isfinite(interval).all() or interval[0]!=0 or interval[1]<=0
            or not times or times[0]<0 or times[-1]>interval[1]):
        raise InputError('Observed RGB/depth timestamps must lie inside the declared full source interval')
    if len(times)<2 or not np.isfinite(times).all() or (times[0]!=0 and interval is None) or not np.all(np.diff(times)>0):
        raise InputError('At least two increasing source timestamps and an explicit origin are required')
    if 'clock_provenance' in m:
        clock=m['clock_provenance']
        if set(clock)!={'kind','nominal_fps','metric_time_verified','native_frame_indices'} or clock['kind'] not in ['sensor_timestamp','nominal_frame_index']:
            raise InputError('Explicit clock origin required')
        if len(clock['native_frame_indices'])!=len(times) or not np.isfinite(clock['nominal_fps']) or clock['nominal_fps']<=0:
            raise InputError('Clock/frame correspondence is incomplete')
    ids=[]
    for item in m['object_assets']:
        if set(item)!={'object_id','mesh','source'} or item['source'] not in ['known_asset','reconstructed']:
            raise InputError('Geometry must be declared separately from a pose/motion truth')
        relative_file(path.parent,item['mesh'])
        ids.append(item['object_id'])
    if len(ids)!=len(set(ids)):
        raise InputError('Duplicate tracked object identities')
    return m


def read_rgb(manifest_path, manifest, index):
    from PIL import Image
    path=relative_file(Path(manifest_path).parent,manifest['frames'][index]['rgb'])
    with Image.open(path) as image:
        rgb=np.asarray(image.convert('RGB'))
    if rgb.shape[:2]!=(manifest['camera']['height'],manifest['camera']['width']):
        raise InputError('RGB differs from the declared pixel grid')
    return rgb


def read_frame(manifest_path,manifest,index):
    from PIL import Image
    root=Path(manifest_path).parent
    frame=manifest['frames'][index]
    rgb=read_rgb(manifest_path,manifest,index)
    path=relative_file(root,frame['depth'])
    depth=np.load(path,allow_pickle=False) if path.suffix=='.npy' else np.asarray(Image.open(path))
    expected=(manifest['camera']['height'],manifest['camera']['width'])
    if depth.shape!=expected:
        raise InputError('Depth and RGB must share the declared registered pixel grid')
    return rgb,depth.astype(float)*manifest['camera']['depth_scale_m_per_unit']


def lift_landmarks(uv,confidence,depth_m,K,*,radius=2,minimum_confidence=.5):
    uv=np.asarray(uv,dtype=float)
    scores_provided=confidence is not None
    confidence=np.asarray(confidence,dtype=float) if scores_provided else np.ones(21)
    depth=np.asarray(depth_m,dtype=float)
    K=np.asarray(K,dtype=float)
    if uv.shape!=(21,2) or confidence.shape!=(21,) or depth.ndim!=2:
        raise InputError('Expected 21 ordered hand landmarks with confidence and registered metric depth')
    if not np.isfinite(confidence).all() or np.any((confidence<0)|(confidence>1)):
        raise InputError('Landmark confidence must be a finite probability')
    xyz=np.full((21,3),np.nan)
    counts=np.zeros(21,dtype=int)
    for i,((u,v),score) in enumerate(zip(uv,confidence)):
        if score<minimum_confidence or not np.isfinite([u,v]).all() or not (0<=u<depth.shape[1] and 0<=v<depth.shape[0]):
            continue
        x,y=int(round(u)),int(round(v))
        patch=depth[max(0,y-radius):min(depth.shape[0],y+radius+1),max(0,x-radius):min(depth.shape[1],x+radius+1)]
        values=patch[np.isfinite(patch)&(patch>0)]
        counts[i]=len(values)
        if not len(values):
            continue
        z=float(np.median(values))
        xyz[i]=np.linalg.solve(K,np.array([u,v,1.]))*z
    return xyz,dict(valid=np.isfinite(xyz).all(1).tolist(),depth_support_pixels=counts.tolist(),
        landmark_confidence_available=scores_provided,
        kind='Estimated 2D landmarks lifted using observed registered surface depth',
        caveat='Occlusion/object contamination can bias surface depth; missing values are not repaired with GT',
        temporal_smoothing_applied=False)


def wrist_frame(joints_camera,T_world_camera):
    joints=np.asarray(joints_camera,dtype=float)
    if joints.shape!=(21,3) or not np.isfinite(joints[[0,5,9,17]]).all():
        raise InputError('Wrist, index/middle/pinky MCP geometry is not observed')
    x=joints[5]-joints[17]
    y=joints[9]-joints[0]
    if np.linalg.norm(x)<1e-6 or np.linalg.norm(y)<1e-6:
        raise InputError('Degenerate wrist geometry')
    x/=np.linalg.norm(x)
    y-=np.dot(x,y)*x
    if np.linalg.norm(y)<1e-6:
        raise InputError('Collinear MCP geometry cannot define wrist orientation')
    y/=np.linalg.norm(y)
    z=np.cross(x,y)
    pose=np.eye(4)
    pose[:3,:3]=np.column_stack([x,y,z])
    pose[:3,3]=joints[0]
    result=rigid_transform(T_world_camera)@pose
    return rigid_transform(result)


def validate_object_estimate(estimate,known_ids):
    if set(estimate)!={'object_id','T_camera_object','source','checkpoint_sha256','mask_source'}:
        raise InputError('Object pose estimate must carry exact estimation provenance')
    if estimate['object_id'] not in known_ids or estimate['source']!='estimated':
        raise InputError('Object pose identity/source mismatch; GT fallback forbidden')
    if estimate['mask_source'] not in ['estimated','manual_seed']:
        raise InputError('GT initial masks must not be hidden in a perception-reference experiment')
    if not re.fullmatch('[0-9a-f]{64}',str(estimate['checkpoint_sha256'])):
        raise InputError('Pose model checkpoint identity required')
    return rigid_transform(estimate['T_camera_object'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    a=p.parse_args()
    m=load_manifest(a.manifest)
    for i in range(len(m['frames'])):
        read_frame(a.manifest,m,i)
    print(json.dumps(dict(state='sensor_contract_valid',frames=len(m['frames']),
        manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        learned_inference_performed=False,retargeting_performed=False)))
