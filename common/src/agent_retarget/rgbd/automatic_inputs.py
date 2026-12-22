"""Create attributed sensor inputs using agent ROIs and unchanged SAM2.

Original sensor files and known CAD bytes are retained. No old mask, manual
box, official annotation, hand-side override or pose estimate is copied.
"""
from pathlib import Path
import json
import os
import shutil
import numpy as np
from .rgbd_contract import load_manifest, relative_file
from .visual_evidence import digest, write


def prepare_inputs(manifest_path, observation_path, checkpoint, output):
    from PIL import Image
    from ultralytics import SAM,__version__
    manifest_path=Path(manifest_path);m=load_manifest(manifest_path)
    observation=json.loads(Path(observation_path).read_text())
    if not observation['admitted'] or observation['source_manifest_sha256']!=digest(manifest_path):
        raise ValueError('A matching admitted observation is required before segmentation')
    output=Path(output)
    if output.exists():
        if not (output/'AUTOMATIC_INPUTS.json').is_file():
            raise ValueError('Incomplete automatic segmentation directory; preserve it and use a new preparation output')
        receipt=json.loads((output/'AUTOMATIC_INPUTS.json').read_text())
        if receipt['observation_sha256']!=digest(observation_path) or receipt['sam_sha256']!=digest(checkpoint):
            raise ValueError('Automatic segmentation input changed; use a new attempt')
        for name,expected in receipt['generated_sha256'].items():
            if digest(output/name)!=expected:raise ValueError('Generated input modified: '+name)
        return output/'OBJECT_INPUT.json'
    output.mkdir(parents=True)
    files={f[k] for f in m['frames'] for k in ['rgb','depth']}|{x['mesh'] for x in m['object_assets']}
    for name in files:
        source=relative_file(manifest_path.parent,name);target=output/name
        target.parent.mkdir(exist_ok=True,parents=True)
        try:os.link(source,target)
        except OSError:shutil.copy2(source,target)
    sam=SAM(str(checkpoint));first=output/m['frames'][0]['rgb'];w=m['camera']['width'];h=m['camera']['height']
    regions={x['object_id']:x for x in observation['observation']['target_regions']}
    masks={}
    for i,asset in enumerate(m['object_assets']):
        oid=asset['object_id'];roi=regions[oid]
        if roi['certainty']!='visible' or roi['frame_index']!=0:raise ValueError('Initial target identity unresolved')
        box=(np.asarray(roi['box_xyxy_normalized'])*[w,h,w,h]).tolist()
        result=sam(str(first),bboxes=[box],device='cpu',verbose=False)[0]
        if result.masks is None or len(result.masks.data)!=1:raise ValueError('Segmentation missing or ambiguous')
        mask=result.masks.data[0].cpu().numpy()>0
        if mask.shape!=(h,w) or not mask.any():raise ValueError('Invalid segmentation grid or empty target')
        name='INITIAL_MASK.png' if len(m['object_assets'])==1 else f'MASK_{i:03d}.png'
        Image.fromarray(mask.astype('uint8')*255).save(output/name)
        provenance=dict(source='estimated',method='Frozen SAM2 from evidence-indexed Astra RGB ROI',
            initialization='agent_predicted_first_frame_RGB_box',bbox_xyxy=box,
            object_id=oid,input_rgb_sha256=digest(first),model_sha256=digest(checkpoint),
            ultralytics_version=__version__,observation_sha256=digest(observation_path),
            manual_box_used=False,dataset_mask_used=False,ground_truth_motion_loaded=False,
            mask_pixels=int(mask.sum()))
        write(output/Path(name).with_suffix('.json'),provenance)
        masks[oid]=name
    write(output/'OBJECT_INPUT.json',m)
    generated=['OBJECT_INPUT.json']+[name for v in masks.values() for name in [v,str(Path(v).with_suffix('.json'))]]
    write(output/'AUTOMATIC_INPUTS.json',dict(source_manifest_sha256=digest(manifest_path),
        observation_sha256=digest(observation_path),sam_sha256=digest(checkpoint),
        masks=masks,active_hands=observation['observation']['active_hands'],
        source_files_unchanged=True,manual_box_used=False,default_hand_used=False,
        generated_sha256={name:digest(output/name) for name in generated}))
    return output/'OBJECT_INPUT.json'


if __name__=='__main__':
    import argparse,sys
    p=argparse.ArgumentParser()
    for name in ['manifest','observation','checkpoint','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--sam-lib',type=Path)
    a=p.parse_args()
    if a.sam_lib:sys.path.insert(0,str(a.sam_lib.resolve()))
    print(prepare_inputs(a.manifest,a.observation,a.checkpoint,a.output))
