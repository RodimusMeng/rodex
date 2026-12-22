"""Two bounded same-image MoGe-3 checks with no evaluation inputs."""
import argparse
from pathlib import Path
import sys

import numpy as np

from agent_retarget.common import digest, dump
from . import observations
from .monocular_geometry import MoGeProvider
from .rgbd_contract import intrinsics_at, relative_file


def probe(manifest, index, output, **config):
    source=observations.load(manifest)
    if not 0<=index<len(source['frames']):
        raise ValueError('Select a frame on the original source clock')
    row=source['frames'][index]
    depth=observations.depth_info(source,index)
    if depth['source']!='estimated':
        raise ValueError('Measured depth is reused')
    rgb,_=observations.read_frame(manifest,source,index)
    calibration=row.get('calibration_source',source['camera']['calibration_source'])
    k=intrinsics_at(source,index) if calibration=='measured' else None
    model=MoGeProvider(**config,resolution_level=5)
    output.mkdir()
    variants=[]
    for level in (5,7):
        model.resolution_level=level
        predicted=model(rgb,k)['depth']
        if predicted.shape!=rgb.shape[:2] or not np.isfinite(predicted).all():
            raise ValueError('Probe left the registered depth grid')
        leaf=output/f'repeat_{len(variants)}.npy'
        np.save(leaf,predicted)
        variants.append(dict(resolution_level=level,name=leaf.name,sha256=digest(leaf)))
    result=dict(provider='MoGe-3',frame=index,source_time_s=row['source_time_s'],
        source_rgb_sha256=digest(relative_file(manifest.parent,row['rgb'])),
        depth_manifest_sha256=digest(manifest),predictions=variants)
    dump(output/'REPEAT.json',result)
    return result


def verify(manifest, frame, directory):
    import json
    result=json.loads((directory/'REPEAT.json').read_text())
    source=observations.load(manifest)
    row=source['frames'][frame]
    if (result['provider']!='MoGe-3' or result['frame']!=frame
        or result['depth_manifest_sha256']!=digest(manifest)
        or result['source_time_s']!=row['source_time_s']
        or result['source_rgb_sha256']!=digest(relative_file(manifest.parent,row['rgb']))
        or [r['resolution_level'] for r in result['predictions']]!=[5,7]):
        raise ValueError('Re-estimates are from another source observation or model')
    arrays=[]
    for record in result['predictions']:
        path=relative_file(directory,record['name'])
        if digest(path)!=record['sha256']:
            raise ValueError('Depth probe changed after inference')
        arrays.append(np.load(path,allow_pickle=False))
    return arrays


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('manifest','output','dependencies','source','checkpoint'):
        p.add_argument('--'+field,required=True,type=Path)
    p.add_argument('--device',required=True)
    p.add_argument('--index',required=True,type=int)
    args=vars(p.parse_args())
    sys.path.insert(0,str(args.pop('dependencies').resolve(strict=True)))
    probe(**args)
