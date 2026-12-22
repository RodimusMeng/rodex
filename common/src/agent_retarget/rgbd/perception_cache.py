"""Reuse attributed hand estimates only for identical sensor input.

Copy raw third-party estimates, never wrist critics, evaluation or GT records.
This is cache reuse, not a new inference run or a claim of geometric accuracy.
"""
from pathlib import Path
import json
import shutil

from . import observations
from .rgbd_contract import relative_file
from .visual_evidence import digest, write


def reuse_hand_estimate(source_manifest, target_manifest, estimate, output):
    source_manifest,target_manifest,estimate,output=map(lambda p:Path(p).resolve(),
        (source_manifest,target_manifest,estimate,output))
    source=observations.load(source_manifest);target=observations.load(target_manifest)
    hand=json.loads(estimate.read_text())
    if hand.get('input_manifest_sha256')!=digest(source_manifest):raise ValueError('Cached source manifest changed')
    if hand.get('source')!='estimated' or any(hand.get(k) is not False for k in (
            'mano_or_mocap_truth_loaded','object_truth_loaded','truth_boxes_used',
            'robot_palm_calibration_applied','robot_world_alignment_applied')):
        raise ValueError('Only raw estimated hand geometry is reusable here')
    if hand.get('full_backbone_and_refinement') is not True or hand.get('block_dropping') is not False:
        raise ValueError('Incomplete perception backbone is not the declared cached provider')
    if source['camera']!=target['camera'] or hand['camera']!=source['camera']:
        raise ValueError('Sensor calibration differs')
    if len(hand['frames'])!=len(source['frames']) or len(source['frames'])!=len(target['frames']):
        raise ValueError('Whole source coverage differs')
    leaves=[]
    for i,(a,b,h) in enumerate(zip(source['frames'],target['frames'],hand['frames'])):
        if a['source_time_s']!=b['source_time_s'] or h['source_time_s']!=a['source_time_s']:
            raise ValueError('Full source clock differs')
        rgb_a=relative_file(source_manifest.parent,a['rgb']);rgb_b=relative_file(target_manifest.parent,b['rgb'])
        if digest(rgb_a)!=digest(rgb_b):raise ValueError('Source RGB bytes differ')
        da,db=observations.depth_info(source,i),observations.depth_info(target,i)
        if (da is None)!=(db is None):raise ValueError('Depth availability differs')
        depth_sha=None
        if da is not None:
            if {k:v for k,v in da.items() if k!='file'}!={k:v for k,v in db.items() if k!='file'}:
                raise ValueError('Depth calibration, attribution or timing differs')
            depth_sha=digest(relative_file(source_manifest.parent,da['file']))
            if depth_sha!=digest(relative_file(target_manifest.parent,db['file'])):raise ValueError('Depth bytes differ')
        leaves.append(dict(index=i,time_s=a['source_time_s'],rgb_sha256=digest(rgb_a),depth_sha256=depth_sha))
    mesh=estimate.parent/'MANO_MESHES_CAMERA.npz'
    if not mesh.is_file():raise ValueError('Cached predicted hand meshes missing')
    if output.is_relative_to(estimate.parent) or estimate.is_relative_to(output):
        raise ValueError('Cache export must be separate from the source')
    output.mkdir(parents=True,exist_ok=False)
    files={}
    for original in (estimate,mesh):
        destination=output/original.name
        signature=digest(original);shutil.copyfile(original,destination)
        if digest(destination)!=signature:raise ValueError('Cache copy differs')
        files[original.name]=dict(source=str(original),sha256=signature)
    receipt=dict(schema='dex-hand-cache-reuse-v1',source_manifest=str(source_manifest),
        source_manifest_sha256=digest(source_manifest),target_manifest_sha256=digest(target_manifest),
        files=files,frames=leaves,new_inference=False,gt_or_evaluation_copied=False,
        provider=hand['hand_backend'],coordinate_authority='Predicted camera geometry; no robot/world calibration established',
        physical_reference_complete=False)
    write(output/'CACHE_REUSE.json',receipt)
    return receipt


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    for key in ('source_manifest','target_manifest','estimate','output'):parser.add_argument('--'+key.replace('_','-'),type=Path,required=True)
    result=reuse_hand_estimate(**vars(parser.parse_args()))
    print(json.dumps(dict(frames=len(result['frames']),new_inference=False,physical_reference_complete=False),indent=2))
