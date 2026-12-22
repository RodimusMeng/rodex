"""Read an explicitly bound PRO OakInk2 source-clock frame on demand."""
import hashlib
import io
import os
import json
from pathlib import Path
import numpy as np
from PIL import Image
from agent_retarget.common import dump,digest
from agent_retarget.oakink2_remote import OakInk2Remote
from agent_retarget.scene_init.multiview_registration import rigid
from agent_retarget.scene_init.source import world_from_source

def cached_index(spec, clock):
    folder = os.environ.get('OAKINK2_RELEASE_INDEX_CACHE')
    if not folder:
        return None
    root = Path(folder)
    receipt = json.loads((root/'dataset.receipt').read_bytes())
    raw = (root/'dataset.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt['sha256'] or receipt['release'] != clock['archive_revision']:
        raise ValueError('Official release registry differs from bound clock')
    registry = json.loads(raw)
    if registry['official_release_revision'] != clock['archive_revision']:
        raise ValueError('Official release revision differs from bound clock')
    rows = [row for row in registry['sources'] if row['source_sequence'] == spec['source']]
    if len(rows) != 1:
        raise ValueError('Missing unique official source entry')
    expected = rows[0]['file_hashes']['rgb_image_index']
    if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('Invalid official image index digest')
    path = root/expected
    return (path, expected) if path.is_file() else None


def _export(source,binding,output,index,requested):
    spec=json.loads(Path(binding).read_text())
    if source.original_source_id!=spec['source'] or any(digest(p)!=h for p,h in spec['input_sha256'].items()):
        raise ValueError('Remote camera binding changed')
    proof=json.loads(Path(spec['clock']).read_text())
    archive=None
    explicit = os.environ.get('OAKINK2_CALIBRATED_INDEX')
    local_only = os.environ.get('OAKINK2_LOCAL_ONLY') == '1'
    binding_index = None
    if explicit:
        binding_index = (Path(explicit), os.environ['OAKINK2_CALIBRATED_INDEX_SHA256'])
    elif not local_only:
        binding_index = cached_index(spec, proof)
    if binding_index:
        index_path, expected = binding_index
        raw=index_path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError('Calibrated RGB index digest changed')
        archive=json.loads(raw)
        if archive['source_sequence']!=spec['source'] or archive['archive_sha256']!=proof['archive_sha256']:
            raise ValueError('Calibrated RGB index differs from bound archive')
    with np.load(spec['camera'],allow_pickle=False) as c:
        names=list(map(str,c['camera_names']))
        times=c['source_time_s'];ids=c['image_frame_ids']
        if proof['source']!=spec['source'] or not np.array_equal(times,[r['source_time_s'] for r in proof['frames']]) or not np.array_equal(ids,[r['source_frame_id'] for r in proof['frames']]):
            raise ValueError('Remote archive clock differs from the bound camera')
        if type(index)!=int or not 0<=index<len(times):raise ValueError('Unknown source frame')
        targets=names if requested is None else requested
        if not targets or set(targets)-set(names) or len(set(targets))!=len(targets):raise ValueError('Unknown or repeated camera')
        world=world_from_source(source.motion)
        out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
        views=[]
        for name in targets:
            frame=int(ids[index]); member=f"{spec['source']}/{frame}/{name}"
            if local_only:
                from .oakink2_local_views import local_frame
                info,encoded=local_frame(spec['source'],name,index,frame,proof, camera_metadata=spec.get('camera_metadata'))
            elif archive is None:
                info=OakInk2Remote.image_info(member)
                encoded=OakInk2Remote.fetch('rgb',member)
            else:
                from .oakink2_range import archive_frame_bytes
                entry=archive['frames'][str(frame)]
                info=dict(entry['views'][name],camera_array_index=entry['camera_array_index'])
                if info['camera_array_index']!=index:
                    raise ValueError('Verified member differs from camera clock')
                encoded=archive_frame_bytes('data/'+spec['source']+'.tar',info['offset_data'],
                                            info['bytes'],archive['archive_bytes'])
            sha=hashlib.sha256(encoded).hexdigest()
            if info['bytes']!=len(encoded) or info['camera_array_index']!=index or (name==proof['view'] and sha!=proof['frames'][index]['original_sha256']):
                raise ValueError('Remote member differs from its bound frame')
            extrinsic=c['extrinsics'][index,names.index(name)];rigid(extrinsic,'original camera_from_source')
            K=c['intrinsics'][index,names.index(name)]
            if not np.isfinite(K).all() or abs(np.linalg.det(K))<1e-12:raise ValueError('Invalid original intrinsics')
            image=out/(name+'.png')
            with Image.open(io.BytesIO(encoded)) as orig:
                rgb=orig.convert('RGB');rgb.save(image);size=list(rgb.size)
            views.append(dict(view_id=name,image=str(image),image_sha256=digest(image),image_size=size,intrinsics=K.tolist(),camera_from_source=extrinsic.tolist(),camera_from_world=(extrinsic@np.linalg.inv(world)).tolist(),source_frame_id=frame,source_frame_index=index,source_time_s=float(times[index]),original_rgb=True,archive_encoded_sha256=sha,archive_member=info['archive_member']))
    dump(out/'VIEWS.json',dict(schema='dex-calibrated-multiview-source-v1',source_id=spec['source'],source_dataset=source.dataset,views=views,available_view_count=len(names),simultaneous_multiview_available=len(names)>1,world_from_source=world.tolist(),depth_available=False,estimated_camera=False,source_clock_unchanged=True,input_sha256={**spec['input_sha256'],str(binding):digest(binding)}))
    return out/'VIEWS.json'


def export(source, binding, output, index, requested):
    import os
    import fcntl
    import tempfile
    cache = os.environ.get('OAKINK2_VERIFIED_VIEW_CACHE')
    if not cache:
        return _export(source, binding, output, index, requested)
    spec = json.loads(Path(binding).read_text())
    if spec['source'] != source.original_source_id or any(digest(p)!=h for p,h in spec['input_sha256'].items()):
        raise ValueError('Changed remote camera or clock')
    with np.load(spec['camera'], allow_pickle=False) as camera:
        names = list(map(str, camera['camera_names']))
    targets = names if requested is None else requested
    if not targets or len(set(targets))!=len(targets) or set(targets)-set(names):
        raise ValueError('Unknown or repeated camera')
    # A fresh bound packet may use a new path for identical camera bytes.
    key = hashlib.sha256(json.dumps([spec['source'],digest(spec['clock']),digest(spec['camera']),index,
        world_from_source(source.motion).tolist()],separators=(',',':')).encode()).hexdigest()
    root = Path(cache)/key
    root.mkdir(parents=True,exist_ok=True)
    out = Path(output).resolve()
    out.mkdir(parents=True,exist_ok=False)
    views=[]
    for name in targets:
        slot=root/str(names.index(name))
        with (root/(slot.name+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not slot.exists():
                with tempfile.TemporaryDirectory(dir=root) as work:
                    packet=_export(source,binding,Path(work)/'view',index,[name])
                    record=json.loads(packet.read_text())
                    single=record['views'][0]
                    single['image']=str(slot/(name+'.png'))
                    dump(packet,record)
                    packet.parent.rename(slot)
            record=json.loads((slot/'VIEWS.json').read_text())
            single=dict(record['views'][0])
            if (record['source_id']!=spec['source'] or single['view_id']!=name or single['source_frame_index']!=index
                    or digest(slot/(name+'.png'))!=single['image_sha256']):
                raise ValueError('Stored calibrated view failed its source identity check')
            image=out/(name+'.png')
            os.link(slot/(name+'.png'),image)
            single['image']=str(image)
            views.append(single)
    dump(out/'VIEWS.json',dict(record,views=views,input_sha256={**spec['input_sha256'],str(binding):digest(binding)}))
    return out/'VIEWS.json'
