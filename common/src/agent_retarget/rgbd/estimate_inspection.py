"""Inspect attributed estimates against original RGB/Depth, on request.

No fitting, simulation or acceptance decision happens here. Missing/occluded
depth and off-image estimates remain explicit rather than becoming confidence
scores. The caller controls source-frame access and the inspection budget.
"""
from pathlib import Path
from .rgbd_contract import intrinsics_at
import itertools
import json
import numpy as np
from PIL import Image, ImageDraw

from .rgbd_contract import load_manifest, read_frame, relative_file, rigid_transform
from .visual_evidence import digest, write


def hand_binding(manifest_path, manifest, hand_path, hand):
    """Honor the existing byte-identical sensor-cache contract, not filename identity."""
    if hand.get('depth_independent_multiview') is True:
        from .hand_input_binding import multiview_binding
        return multiview_binding(manifest_path,hand_path,hand)
    if hand['camera']!=manifest['camera']:raise ValueError('Hand/source camera differs')
    if hand.get('input_manifest_sha256')==digest(manifest_path):return None
    receipt_path=hand_path.parent/'CACHE_REUSE.json'
    receipt=json.loads(receipt_path.read_text())
    if (receipt.get('schema')!='dex-hand-cache-reuse-v1' or receipt.get('gt_or_evaluation_copied') is not False
        or receipt['target_manifest_sha256']!=digest(manifest_path)
        or receipt['source_manifest_sha256']!=hand.get('input_manifest_sha256')
        or receipt['files'][hand_path.name]['sha256']!=digest(hand_path)
        or digest(receipt['source_manifest'])!=receipt['source_manifest_sha256']
        or len(receipt['frames'])!=len(manifest['frames'])):
        raise ValueError('Hand cache binding changed')
    for i,(frame,leaf) in enumerate(zip(manifest['frames'],receipt['frames'])):
        if (leaf['index']!=i or leaf['time_s']!=frame['source_time_s']
            or digest(relative_file(manifest_path.parent,frame['rgb']))!=leaf['rgb_sha256']
            or digest(relative_file(manifest_path.parent,frame['depth']))!=leaf['depth_sha256']):
            raise ValueError('Cached hand sensor frame changed')
    return receipt_path


def project(points, intrinsics, depth):
    points=np.asarray(points,dtype=float);K=np.asarray(intrinsics,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Finite camera-frame points required')
    height,width=depth.shape;rows=[]
    for point in points:
        uv=None;inside=False;measured=None
        if point[2]>0:
            pixel=K@point;pixel=pixel[:2]/pixel[2]
            uv=pixel.tolist()
            inside=bool(0<=pixel[0]<=width-1 and 0<=pixel[1]<=height-1)
            if inside:
                u,v=np.rint(pixel).astype(int);z=float(depth[v,u])
                if np.isfinite(z) and z>0:measured=z
        rows.append(dict(pixel=uv,inside_image=inside,camera_z_m=float(point[2]),
            sensor_depth_m=measured,
            estimate_minus_sensor_depth_m=float(point[2]-measured) if measured is not None else None))
    return rows


def inspect(manifest_path, hand_path, object_path, indices, output, *, visual_map=None):
    """Return only selected, clock-matched estimates with source-grid overlays."""
    import trimesh
    manifest_path,output=map(Path,(manifest_path,output))
    hand_path=Path(hand_path) if hand_path is not None else None
    object_path=Path(object_path) if object_path is not None else None
    if hand_path is None and object_path is None:
        raise ValueError('At least one actual estimate is required')
    manifest=load_manifest(manifest_path)
    from .object_tracks import load as load_objects
    hand=json.loads(hand_path.read_text()) if hand_path is not None else None
    objects,object_bindings=load_objects(object_path,manifest_path) if object_path is not None else (None,[])
    if hand is not None and (hand.get('source')!='estimated' or hand.get('mano_or_mocap_truth_loaded') is not False
        or hand.get('object_truth_loaded') is not False
        or (hand.get('depth_independent_multiview') is not True and
            (hand.get('truth_boxes_used') is not False or hand.get('robot_world_alignment_applied') is not False))):
        raise ValueError('Same-source estimated-only hand provenance required')
    cache=hand_binding(manifest_path,manifest,hand_path,hand) if hand is not None else None
    clock=np.asarray([f['source_time_s'] for f in manifest['frames']])
    for record in (hand,objects):
        if record is None:continue
        if len(record['frames'])!=len(clock) or not np.allclose([f['source_time_s'] for f in record['frames']],clock,rtol=0,atol=1e-9):
            raise ValueError('Sensor and estimate clocks differ')
    if (not isinstance(indices,list) or not indices or len(set(indices))!=len(indices)
        or any(type(i) is not int or not 0<=i<len(clock) for i in indices)):
        raise ValueError('Unique original source indices required')
    output.mkdir(parents=True,exist_ok=False)
    assets={};asset_hashes={}
    for item in manifest['object_assets']:
        path=relative_file(manifest_path.parent,item['mesh'])
        mesh=trimesh.load(path,force='mesh');bounds=np.asarray(mesh.bounds)
        assets[item['object_id']]=(bounds,np.array(list(itertools.product(*bounds.T))))
        asset_hashes[item['object_id']]=digest(path)
    frames=[];images=[]
    for index in indices:
        if visual_map is None:
            K=intrinsics_at(manifest,index)
            rgb,depth=read_frame(manifest_path,manifest,index)
        else:
            K=visual_map.K
            with Image.open(visual_map.image(index)) as original:
                rgb=np.asarray(original.convert('RGB'))
            depth=np.zeros(rgb.shape[:2],dtype=np.uint8)
        height,width=rgb.shape[:2]
        canvas=Image.new('RGB',(width,height+40),(20,20,20));canvas.paste(Image.fromarray(rgb),(0,0));draw=ImageDraw.Draw(canvas)
        hands=[];object_rows=[]
        for estimate in hand['frames'][index]['hands'] if hand is not None else []:
            samples=project(estimate['joints_camera_m'],K,depth)
            for number,sample in enumerate(samples):
                if not sample['inside_image']:continue
                u,v=sample['pixel'];draw.ellipse((u-2,v-2,u+2,v+2),fill=(30,255,100))
                draw.text((u+3,v),str(number),fill=(30,255,100))
            hands.append(dict(side_estimate=estimate['side_estimate'],
                wrist_valid=estimate['wrist_valid'],joints_camera_m=estimate['joints_camera_m'],
                mano_parameters=estimate.get('mano_parameters'),quality=estimate['quality'],
                projected_joint_samples=samples,source='third_party_prediction_not_GT'))
        for estimate in objects['frames'][index]['object_estimates'] if objects is not None else []:
            oid=estimate['object_id'];bounds,corners=assets[oid]
            T=rigid_transform(estimate['T_camera_object'])
            samples=project(corners@T[:3,:3].T+T[:3,3],K,depth)
            for a,b in itertools.combinations(range(8),2):
                if (a^b) in (1,2,4) and samples[a]['inside_image'] and samples[b]['inside_image']:
                    draw.line([tuple(samples[a]['pixel']),tuple(samples[b]['pixel'])],fill=(255,170,30),width=2)
            object_rows.append(dict(object_id=oid,T_camera_object=T.tolist(),bounds_object_m=bounds.tolist(),
                projected_box_samples=samples,source='third_party_prediction_not_GT'))
        draw.text((6,height+4),'ESTIMATES, NOT GT: green hand joints; orange asset box (not silhouette)',fill='white')
        coordinate_stream='rectified RGB' if visual_map is not None else 'original RGB'
        draw.text((6,height+22),f'Source frame {index}; t={clock[index]:.6f}s; {coordinate_stream} at (0,0)',fill='white')
        path=output/f'estimates_{index:06d}.png';canvas.save(path)
        images.append(dict(path=path.name,sha256=digest(path),frame_index=index,source_time_s=float(clock[index])))
        frames.append(dict(frame_index=index,source_time_s=float(clock[index]),hands=hands,objects=object_rows,
            hand_identity_unambiguous=hand['frames'][index].get('side_assignment_valid') if hand is not None else None,
            missing_hand_estimate=not hands,missing_object_estimate=not object_rows))
    result=dict(schema='dex-estimate-inspection-v1',frames=frames,units='metres; OpenCV camera axes',
        depth_residual_interpretation='Nearest registered pixel; can be occluder/background. Not contact, fit acceptance, visibility or confidence.',
        overlay_coordinates=f'{coordinate_stream} at (0,0); legend below',
        estimates_modified=False,physics_executed=False,ground_truth_loaded=False)
    write(output/'RESULT.json',result);write(output/'IMAGES.json',images)
    if hand is None or objects is None:
        result['available_estimates']=dict(hands=hand is not None,objects=objects is not None)
        write(output/'RESULT.json',result)
    inputs=[p for p in (manifest_path,hand_path,object_path) if p is not None]+([cache] if cache is not None else [])+[Path(p) for p in object_bindings]
    if visual_map is not None:
        inputs.extend([visual_map.receipt,visual_map.archive,visual_map.rectified])
    write(output/'PROVENANCE.json',dict(inputs={str(p.resolve()):digest(p) for p in inputs},
        assets=asset_hashes,source_frames=[dict(index=i,rgb_sha256=digest(relative_file(manifest_path.parent,manifest['frames'][i]['rgb'])),
          depth_sha256=digest(relative_file(manifest_path.parent,manifest['frames'][i]['depth']))) for i in indices]))
    return result,images
