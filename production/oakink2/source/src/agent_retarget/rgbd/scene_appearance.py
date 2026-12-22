"""Source-attributed material changes on an unchanged scene geometry."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from agent_retarget.rgbd import observations
from agent_retarget.rgbd.rgbd_contract import relative_file
from agent_retarget.rgbd.visual_evidence import digest, write


def _read(binding):
    path=Path(binding['path']).resolve()
    if digest(path)!=binding['sha256']:
        raise ValueError('The source-acquired material or parent scene changed')
    return path


def _bind(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=digest(path))


def _build(scene, request, output, *, writing):
    source_path=_read(request['source'])
    source=observations.load(source_path)
    supports={row['component_id']:row for row in scene['supports']}
    colors=scene.setdefault('tracked_asset_appearance',{})
    for mark in request['samples']:
        idx=mark['frame_index']
        if not 0<=idx<len(source['frames']):
            raise ValueError('Material sample must be on the original source clock')
        file=relative_file(source_path.parent,source['frames'][idx]['rgb'])
        if mark['rgb']!=_bind(file):
            raise ValueError('Material sample pixels are from a different source frame')
        with Image.open(file) as original:
            image=original.convert('RGB')
            dimensions=[image.width,image.height,image.width,image.height]
            x0,y0,x1,y1=np.rint(np.asarray(mark['box_xyxy'])*dimensions).astype(int)
            if x1-x0<5 or y1-y0<5 or min(x0,y0)<0 or x1>image.width or y1>image.height:
                raise ValueError('Sample a visible interior patch on one material')
            values=np.asarray(image.crop((x0,y0,x1,y1))).reshape(-1,3)
        rgb=(np.median(values,axis=0)/255).tolist()
        appearance=dict(rgb=rgb,source_frame=idx,source_crop_xyxy=[int(x) for x in (x0,y0,x1,y1)],
                        sample=mark['rgb'],basis=mark['reason'],finish=mark['finish'])
        identity=mark['identity']
        if mark['role']=='tracked_object':
            colors[identity]=appearance
            continue
        support=supports.get(identity)
        if support is None:
            raise ValueError(f'{identity} is not in the selected support geometry')
        if mark['finish']=='wood':
            from scipy.ndimage import gaussian_filter

            seed=int(mark['rgb']['sha256'][:8],16)
            noise=gaussian_filter(np.random.default_rng(seed).normal(size=(128,128)),(.65,11.))
            noise/=np.std(noise)
            y,x=np.mgrid[:128,:128]/128.
            grain=.055*noise+.047*np.sin(2*np.pi*(10*y+.045*np.sin(10*x)))
            pixels=np.uint8(np.round(255*np.clip(np.asarray(rgb)*(1+grain[...,None]),0,1)))
            path=output/f'work_surface_{list(supports).index(identity)}.png'
            if writing:
                Image.fromarray(pixels).save(path)
            else:
                with Image.open(path) as saved:
                    if not np.array_equal(np.asarray(saved.convert('RGB')),pixels):
                        raise ValueError('The reviewed coarse wood texture changed')
            appearance['texture']=_bind(path)
        support['appearance']=appearance
    return scene


def revise(parent, marks, source, output):
    from .scene_geometry import check_path, validate_scene

    parent, output=Path(parent).resolve(),Path(output).resolve()
    scene=validate_scene(parent)
    request=dict(source=source,samples=marks)
    output.mkdir()
    updated=_build(scene,request,output,writing=True)
    data_path=output/'SCENE.json'
    original=check_path(parent)
    write(data_path,updated)
    evidence=json.loads(original.read_text())
    evidence.update(scene_sha256=digest(data_path),appearance_revision=dict(
        parent=_bind(parent),request=request))
    write(output/original.name,evidence)
    return data_path


def verify_revision(path, scene, check, require_consistent):
    from .scene_geometry import validate_scene

    record=check['appearance_revision']
    parent=validate_scene(_read(record['parent']),require_consistent=require_consistent)
    expected=_build(parent,record['request'],path.parent,writing=False)
    if expected!=scene or check['scene_sha256']!=digest(path):
        raise ValueError('Appearance revisions must retain exactly the original geometry and calibration')
    return scene


def geometry_ancestor(current, expected):
    """Allow a retained placement to use the same geometry after recoloring."""
    from .scene_geometry import check_path, validate_scene

    scene=Path(current).resolve()
    if _bind(scene)==expected:
        return True
    selected=scene
    while True:
        path=check_path(scene)
        if not path.is_file():
            return False
        receipt=json.loads(path.read_text())
        revision=receipt.get('appearance_revision')
        if not revision:
            return False
        if revision['parent']==expected:
            validate_scene(selected)
            return True
        scene=_read(revision['parent'])
