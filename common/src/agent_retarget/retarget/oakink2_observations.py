"""Camera-only access to an explicitly bound, audited original RGB archive.

This deliberately does not instantiate the interaction dataset: its RGB reader
also loads motion/hand labels. A revised hand reference must retain this binding
even when its motion file moves away from the original sequence directory.
"""
from pathlib import Path
import hashlib
import io
import json
import tarfile

import numpy as np
from PIL import Image

from agent_retarget.common import digest, dump

SCHEMA = 'dex-oakink2-camera-only-source-v1'


def bind(dataset_root, source_id, camera_path, output):
    """Host-only binding; no source identity or root is inferred from estimates."""
    root = Path(dataset_root).resolve()
    camera = Path(camera_path).resolve()
    sequence = root/'sequences'/source_id
    index = sequence/'rgb_archive_index.json'
    archive = root/'raw/data'/(source_id+'.tar')
    release = archive.with_suffix('.tar.RELEASE_AUDIT.json')
    key = hashlib.sha256(source_id.encode()).hexdigest()[:16]
    audit = root.parents[1]/'outputs/archive/datasets/oakink2/preparation_20261009/full_release/rgb'/key/'AUDIT.json'
    verification = json.loads(audit.read_text())
    if digest(index) != verification['image_index_sha256']:
        raise ValueError('Original RGB index differs from release verification')
    if digest(camera) != digest(sequence/'camera.npz'):
        raise ValueError('Bound camera differs from the original camera-only release')
    record = dict(schema=SCHEMA, source_id=source_id, camera=str(camera),
                  index=str(index), archive=str(archive), release_audit=str(release),
                  input_sha256={str(p):digest(p) for p in (camera,index,release,audit)},
                  original_hand_labels_loaded=False)
    _read(record)
    dump(output,record)
    return Path(output)


def _read(record):
    if record.get('schema') != SCHEMA or record.get('original_hand_labels_loaded') is not False:
        raise ValueError('Explicit camera-only original observation binding required')
    for path, sha in record['input_sha256'].items():
        if digest(path) != sha:
            raise ValueError('Bound original camera/archive metadata changed')
    for name in ('camera','index','release_audit'):
        if record[name] not in record['input_sha256']:
            raise ValueError('Original observation metadata is not hash-bound')
    index=json.loads(Path(record['index']).read_text())
    audit=json.loads(Path(record['release_audit']).read_text())
    archive=Path(record['archive'])
    if (index['source_sequence'] != record['source_id']
            or audit['sha256'] != index['archive_sha256']
            or archive.stat().st_size != audit['bytes'] or audit['bytes'] != index['archive_bytes']):
        raise ValueError('Original archive identity/length differs from its release audit')
    with np.load(record['camera'],allow_pickle=False) as z:
        required={'image_frame_ids','camera_names','source_time_s','intrinsics','extrinsics'}
        if not required <= set(z.files):raise ValueError('Incomplete original multiview camera')
        camera={key:z[key].copy() for key in required}
    times=camera['source_time_s'];names=list(map(str,camera['camera_names']))
    if (times.ndim!=1 or len(times)<1 or not np.isfinite(times).all() or np.any(np.diff(times)<=0)
            or camera['image_frame_ids'].shape!=times.shape or len(set(names))!=len(names)
            or camera['intrinsics'].shape!=(len(times),len(names),3,3)
            or camera['extrinsics'].shape!=(len(times),len(names),4,4)):
        raise ValueError('Original multiview frame/clock/calibration shape mismatch')
    if not np.isfinite(camera['intrinsics']).all() or not np.isfinite(camera['extrinsics']).all():
        raise ValueError('Non-finite original camera calibration')
    return index,camera


def load(path):
    record=json.loads(Path(path).read_text());index,camera=_read(record)
    return record,index,camera


def inventory(path):
    record,index,camera=load(path)
    return dict(kind='bound_original_archive_cameras',source_id=record['source_id'],
        frames=len(camera['source_time_s']),cameras=list(map(str,camera['camera_names'])),
        original_hand_labels_loaded=False,depth_available=False,
        scope='Camera-only audited release; frame/view bytes verified when requested')


def export(source,path,output,frame_index,camera_names=None):
    from agent_retarget.scene_init.source import world_from_source,source_times
    from agent_retarget.scene_init.multiview_registration import rigid
    record,index,camera=load(path)
    if record['source_id']!=source.original_source_id:
        raise ValueError('Original observation binding belongs to another source')
    if type(frame_index) is not int or not 0<=frame_index<len(camera['source_time_s']):
        raise ValueError('Original image frame index outside source')
    clock=(np.asarray(source.observation_clock,float) if hasattr(source,'observation_clock') else source_times(source.motion))
    if clock.ndim!=1 or len(clock)<2 or not np.isfinite(clock).all() or np.any(np.diff(clock)<=0):
        raise ValueError('An explicit valid observation or reference clock is required')
    stamp=float(camera['source_time_s'][frame_index])
    if stamp<clock[0]-1e-8 or stamp>clock[-1]+1e-8:
        raise ValueError('Image lies outside the unchanged motion clock')
    names=list(map(str,camera['camera_names']))
    requested=names if camera_names is None else camera_names
    if not requested or len(set(requested))!=len(requested) or not set(requested)<=set(names):
        raise ValueError('Requested original camera is not present')
    frame=int(camera['image_frame_ids'][frame_index]);entry=index['frames'][str(frame)]
    if entry['camera_array_index']!=frame_index:
        raise ValueError('Original archive and camera frame indexing differ')
    world=world_from_source(source.motion);output=Path(output).resolve()
    relation=np.asarray(getattr(source,'record',{}).get('observation_source_from_reference_source',np.eye(4)),float)
    rigid(relation,'Measured calibration-source from reference-source')
    if output.is_relative_to(Path(record['archive']).parent):
        raise ValueError('Original archive storage is read-only')
    output.mkdir(parents=True,exist_ok=False);views=[]
    with Path(record['archive']).open('rb') as stream:
        for name in requested:
            member=entry['views'][name];offset=member['offset_data'];count=member['bytes']
            if type(offset) is not int or type(count) is not int or offset<512 or count<=0 or offset+count>index['archive_bytes']:
                raise ValueError('Invalid original tar member bounds')
            stream.seek(offset-512);header=tarfile.TarInfo.frombuf(stream.read(512),'utf-8','strict')
            if not header.isfile() or header.name!=member['archive_member'] or header.size!=count:
                raise ValueError('Original tar member header differs from the audited index')
            encoded=stream.read(count)
            if len(encoded)!=count:raise ValueError('Truncated original image member')
            image=output/(name+'.jpg')
            # Preserve encoded source bytes; the original extension can vary.
            image=image.with_suffix(Path(header.name).suffix)
            image.write_bytes(encoded)
            with Image.open(io.BytesIO(encoded)) as pixels:
                pixels.load();size=list(pixels.size)
            view=names.index(name);extrinsic=np.asarray(camera['extrinsics'][frame_index,view],float)
            rigid(extrinsic,'Original camera_from_source')
            original_extrinsic=extrinsic.copy();extrinsic=extrinsic@relation
            k=camera['intrinsics'][frame_index,view]
            if abs(np.linalg.det(k))<1e-12:raise ValueError('Singular original camera')
            views.append(dict(view_id=name,image=str(image),image_sha256=digest(image),image_size=size,
                intrinsics=k.tolist(),camera_from_source=extrinsic.tolist(),
                original_camera_from_calibration_source=original_extrinsic.tolist(),
                calibration_source_from_reference_source=relation.tolist(),
                camera_from_world=(extrinsic@np.linalg.inv(world)).tolist(),
                source_frame_id=frame,source_frame_index=frame_index,source_time_s=stamp,
                original_rgb=True,archive_member=header.name,
                archive_encoded_sha256=hashlib.sha256(encoded).hexdigest()))
    fixed=dict(record['input_sha256']);fixed[str(Path(path).resolve())]=digest(path)
    dump(output/'VIEWS.json',dict(schema='dex-calibrated-multiview-source-v1',
        source_id=record['source_id'],source_dataset=source.dataset,views=views,
        available_view_count=len(names),simultaneous_multiview_available=len(names)>1,
        world_from_source=world.tolist(),depth_available=False,estimated_camera=False,
        source_clock_unchanged=True,original_hand_labels_loaded=False,input_sha256=fixed,
        coordinate_policy='Original camera_from_source composed once with inverse explicit world_from_source'))
    return output/'VIEWS.json'
