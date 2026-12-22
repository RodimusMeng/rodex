"""Object seed segmentation from RUA-observed frames, using official SAM3.1.

The host exports only cited RGB frames for an isolated perception provider.
No object category/CAD lookup, first-frame assumption or GT mask is involved.
SAM remains a perception estimate, never evidence of physical feasibility.
"""
from pathlib import Path
import json
import os
import re
import shutil

from . import observations
from .rgbd_contract import InputError, relative_file
from .visual_evidence import write, digest


def observed_seed_indices(seen, original_rgb_sha256):
    """Resolve raw primary pixels in mixed, actually attached image records.

    Primary ObservationTools records retain their existing attribution. Dense
    sequences and details must bind each original primary RGB's exact bytes;
    another calibrated camera or a simulated/predicted image is insufficient.
    """
    indices=set()
    for row in seen or []:
        kind=row.get('kind');index=row.get('frame_index')
        if kind is None and type(index) is int:
            if isinstance(original_rgb_sha256.get(index),str) and original_rgb_sha256[index]:indices.add(index)
        elif kind=='original_calibrated_sequence' and row.get('overlays') is False:
            declared=set(row.get('frame_indices',[]))
            for item in row.get('originals',[]):
                i=item.get('frame_index')
                if (type(i) is int and i in declared and isinstance(original_rgb_sha256.get(i),str) and original_rgb_sha256[i]
                        and item.get('sha256')==original_rgb_sha256[i]):indices.add(i)
        elif kind=='original_calibrated_detail' and row.get('overlays') is False:
            if (type(index) is int and isinstance(original_rgb_sha256.get(index),str) and original_rgb_sha256[index]
                    and row.get('original_image_sha256')==original_rgb_sha256[index]):indices.add(index)
    return indices


def export_seeds(manifest, session, output):
    manifest,session,output=Path(manifest).resolve(),Path(session).resolve(),Path(output).resolve()
    if output.is_relative_to(manifest.parent) or manifest.is_relative_to(output) or session.is_relative_to(output):
        raise ValueError('Export must not overlap raw observations or the completed session')
    data=observations.load(manifest)
    result=json.loads(session.read_text())
    if result.get('stage')!='reference.observation' or result.get('status')!='stage_complete':
        raise ValueError('Completed observation substage required, not a provisional model answer')
    last=result['rounds'][-1]
    if not last['accepted_by_host'] or not last['execution']['ok'] or last['execution']['value']!=result['value']:
        raise ValueError('Observation is not the accepted generated-program output')
    binding=json.loads((session.parent.parent/'tools/INPUT_BINDING.json').read_text())
    if binding['manifest_sha256']!=digest(manifest):raise ValueError('Observation/source identity differs')
    call=session.parent/f'round_{last["round"]:03d}'/'model'
    from agent_retarget.decision_call import audit_provenance
    audit_provenance(call,json.loads((call/'call.json').read_text()))
    program=call.parent/'program'
    if (json.loads((program/'RESULT.json').read_text())!=last['execution']
            or digest(program/'program.py')!=last['execution']['program_sha256']):
        raise ValueError('Completed observation program evidence changed')
    public=json.loads((call/'input.json').read_text())
    seen=public.get('attached_images',public['context'].get('attached_images'))
    indices=observed_seed_indices(seen,{i:f['rgb'] for i,f in enumerate(binding['frames'])})
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for obj in result['value']['objects']:
        handle=obj['handle'];index=obj['frame_index']
        if not re.fullmatch('object_[0-9]+',handle) or index not in indices:
            raise ValueError('Object seed must name an actually viewed frame')
        source=relative_file(manifest.parent,data['frames'][index]['rgb'])
        signature=digest(source)
        if signature!=binding['frames'][index]['rgb']:raise ValueError('Original RGB changed after observation')
        # Preserve original encoded pixels, no evidence header or depth pane.
        target=output/(handle+source.suffix)
        shutil.copyfile(source,target)
        if digest(target)!=signature:raise ValueError('Seed image copy differs')
        rows.append(dict(handle=handle,description=obj['description'],frame_index=index,
                         source_time_s=data['frames'][index]['source_time_s'],image=target.name,
                         rgb_sha256=signature,box_xyxy=obj['box_xyxy']))
    if len({r['handle'] for r in rows})!=len(rows):raise ValueError('Duplicate seed handles')
    receipt=dict(schema='dex-observed-object-seeds-v1',source_manifest_sha256=digest(manifest),
                 observation_session_sha256=digest(session),objects=rows,
                 image_size=[data['camera']['width'],data['camera']['height']],
                 authority='RUA visual seed estimate; no ground-truth boxes, poses or masks')
    write(output/'SEEDS.json',receipt)
    return receipt


def export_reference_seed(manifest, observation, handle, index, box, model_input,
                          input_binding, output, reason, *, point_prompts=None, description=None):
    """A new seed proposed inside RUA1, tied to its actual visible model input.

    Original identities remain immutable. A newly noticed instance requires a
    description and a frame actually attached to the current model call.
    """
    manifest,observation,model_input,output=map(lambda p:Path(p).resolve(),
        (manifest,observation,model_input,output))
    data=observations.load(manifest)
    hypothesis=json.loads(observation.read_text())
    if hypothesis.get('stage')!='reference.observation' or hypothesis.get('status')!='stage_complete':
        raise ValueError('An attributed observation hypothesis is required')
    objects=[o for o in hypothesis['value']['objects'] if o['handle']==handle]
    if len(objects)>1 or not re.fullmatch('object_[0-9]+',handle):
        raise ValueError('A unique object_N identity is required')
    if objects:
        if description is not None and description != objects[0]['description']:
            raise ValueError('Do not reassign an existing observed object identity')
        description=objects[0]['description']
    elif not isinstance(description,str) or not description.strip():
        raise ValueError('A newly observed object requires a visual description and an unused object_N handle')
    from agent_retarget.decision_call import audit_provenance
    audit_provenance(model_input.parent,json.loads((model_input.parent/'call.json').read_text()))
    public=json.loads(model_input.read_text())
    seen=public.get('attached_images',public['context'].get('attached_images',[]))
    if type(index) is not int or not 0<=index<len(data['frames']):
        raise ValueError('Seed frame is outside the original source')
    rgb=relative_file(manifest.parent,data['frames'][index]['rgb'])
    if index not in observed_seed_indices(seen,{index:input_binding.get(str(rgb))}):
        raise ValueError('Seed frame was not attached to the current model call')
    import numpy as np
    b=np.asarray(box,dtype=float)
    if b.shape!=(4,) or not np.isfinite(b).all() or (b<0).any() or (b>1).any() or b[2]<=b[0] or b[3]<=b[1]:
        raise ValueError('Nondegenerate normalized box required')
    points = [] if point_prompts is None else point_prompts
    sam_prompts(dict(box_xyxy=b.tolist(),point_prompts=points),data['camera']['width'],data['camera']['height'])
    rgb=relative_file(manifest.parent,data['frames'][index]['rgb'])
    if digest(rgb)!=input_binding[str(rgb)] or digest(manifest)!=input_binding[str(manifest)]:
        raise ValueError('Bound source observation changed')
    if output.is_relative_to(manifest.parent) or manifest.is_relative_to(output) or observation.is_relative_to(output):
        raise ValueError('Seed output must be separate from raw inputs')
    output.mkdir(parents=True,exist_ok=False)
    target=output/(handle+rgb.suffix);shutil.copyfile(rgb,target)
    if digest(target)!=digest(rgb):raise ValueError('Seed export changed original pixels')
    result=dict(schema='dex-observed-object-seeds-v1',source_manifest_sha256=digest(manifest),
        observation_session_sha256=digest(observation),
        objects=[dict(handle=handle,description=description,frame_index=index,
            source_time_s=data['frames'][index]['source_time_s'],image=target.name,
            rgb_sha256=digest(rgb),box_xyxy=b.tolist(),point_prompts=points,
            prompt_origin='rua_observation')],
        image_size=[data['camera']['width'],data['camera']['height']],
        proposal=dict(stage='reference',model_input=str(model_input),model_input_sha256=digest(model_input),
            model_call_sha256=digest(model_input.parent/'call.json'),reason=reason),
        authority='Attributed RUA1 visual seed; new identities supplement the original observation without editing it. No GT or manual box.')
    write(output/'SEEDS.json',result)
    return result


def validate_observed_identity(observation, seeds, handle):
    """Resolve an original identity or verify its later source-view observation."""
    observation,seeds=Path(observation),Path(seeds)
    raw=json.loads(observation.read_text());seed=json.loads(seeds.read_text())
    if seed['observation_session_sha256']!=digest(observation):
        raise ValueError('Object identity belongs to another observation')
    originals=[o for o in raw['value']['objects'] if o['handle']==handle]
    if len(originals)==1:return originals[0]
    rows=[o for o in seed['objects'] if o['handle']==handle]
    if originals or len(rows)!=1 or not re.fullmatch('object_[0-9]+',handle):
        raise ValueError('Track lacks a unique observed object identity')
    row=rows[0];proposal=seed.get('proposal',{})
    if not isinstance(row.get('description'),str) or not row['description'].strip():
        raise ValueError('New identity lacks its visual description')
    if proposal.get('stage')!='reference' or not proposal.get('model_input'):
        raise ValueError('New identity lacks its actual RUA1 observation')
    request=Path(proposal['model_input']);call=request.parent/'call.json'
    if digest(request)!=proposal['model_input_sha256'] or digest(call)!=proposal['model_call_sha256']:
        raise ValueError('New identity model observation changed')
    from agent_retarget.decision_call import audit_provenance
    audit_provenance(request.parent,json.loads(call.read_text()))
    public=json.loads(request.read_text())
    seen=public.get('attached_images',public.get('context',{}).get('attached_images',[]))
    if row['frame_index'] not in observed_seed_indices(seen,{row['frame_index']:row['rgb_sha256']}):
        raise ValueError('New identity frame was not observed by its author')
    return row


def sam_prompts(item, width, height):
    """Convert attributed normalized prompts to SAM's single-object API.

    Multiple points belong to ONE object (shape 1,N,2), rather than N objects.
    This is shared by source tracking and multi-view background registration;
    identity, colour, camera orientation and dataset names play no role.
    """
    import numpy as np
    result={}
    if item.get('box_xyxy') is not None:
        box=np.asarray(item['box_xyxy'],dtype=float)
        if (box.shape!=(4,) or not np.isfinite(box).all() or np.any(box<0) or np.any(box>1) or box[2]<=box[0] or box[3]<=box[1]):
            raise ValueError('box_xyxy must be null or normalized [left,top,right,bottom] with positive area')
        result['bboxes']=[(box*[width,height,width,height]).tolist()]
    points = item.get('point_prompts', [])
    if points:
        xy = np.asarray([p['xy'] for p in points], dtype=float)
        labels = [p['label'] for p in points]
        if (xy.shape != (len(points), 2) or not np.isfinite(xy).all()
                or np.any(xy < 0) or np.any(xy > 1)
                or any(type(v) is not int or v not in (0, 1) for v in labels)
                or 1 not in labels):
            raise ValueError('Point prompts require normalized XY and foreground/background labels')
        result.update(points=[(xy * [width, height]).tolist()], labels=[labels])
    if not result:raise ValueError('SAM requires a valid box or at least one positive normalized point')
    return result


def validate_source_prompt(rgb, width, height, box_xyxy, point_prompts):
    """Check the source grid and rasterizable prompt before dispatching SAM."""
    from math import ceil, floor
    from PIL import Image

    prompts = sam_prompts(dict(box_xyxy=box_xyxy, point_prompts=point_prompts), width, height)
    with Image.open(rgb) as image:
        if image.size != (width, height):
            raise ValueError('SAM seed RGB differs from the declared pixel grid')
    for left, top, right, bottom in prompts.get('bboxes', []):
        if ceil(left - .5) >= ceil(right - .5) or ceil(top - .5) >= ceil(bottom - .5):
            raise ValueError('SAM box contains no source pixel center; choose a visible region')
    labels_by_pixel = {}
    for (x, y), label in zip(prompts.get('points', [[]])[0], prompts.get('labels', [[]])[0]):
        pixel = (floor(x), floor(y))
        if not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
            raise ValueError('SAM point lies outside the source pixel grid')
        if labels_by_pixel.setdefault(pixel, label) != label:
            raise ValueError('SAM foreground and background points select the same source pixel')


def load_binary_mask(path, width, height):
    """Read the foreground exactly as the pose adapter does."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.shape != (height, width) or not np.isin(mask, [0, 1, 255]).all():
        raise InputError('Initial mask must be binary on the registered RGB grid')
    foreground = mask > 0
    if not foreground.any():
        raise InputError('Seed mask is empty; choose a clear source frame or refine the SAM prompt')
    return foreground


def _predictor(source, checkpoint, bpe, version):
    if version!='sam3.1':raise ValueError('New RUA1 segmentation requires SAM3.1')
    import sys
    source,checkpoint,bpe=map(lambda p:Path(p).resolve(),(source,checkpoint,bpe))
    if not checkpoint.is_file() or not bpe.is_file() or not (source/'sam3').is_dir():
        raise ValueError('Bind the official SAM3.1 source, checkpoint and tokenizer')
    if not os.environ.get('DEX_RGBD_GPU_LEASE'):raise ValueError('SAM3.1 requires a managed GPU lease')
    sys.path.insert(0,str(source))
    from sam3.model_builder import build_sam3_predictor
    return build_sam3_predictor(checkpoint_path=str(checkpoint),version=version,bpe_path=str(bpe),
        use_fa3=False,compile=False,warm_up=False)


def _prompt(model, state, item, width, height, index):
    import torch
    prompts=sam_prompts(item,width,height)
    points=[];labels=[]
    if 'bboxes' in prompts:
        x0,y0,x1,y1=prompts['bboxes'][0]
        points.extend([[x0/width,y0/height],[x1/width,y1/height]]);labels.extend([2,3])
    if 'points' in prompts:
        points.extend([[x/width,y/height] for x,y in prompts['points'][0]])
        labels.extend(prompts['labels'][0])
    model.add_prompt(inference_state=state,frame_idx=index,
        points=torch.tensor(points,dtype=torch.float32,device='cuda'),
        point_labels=torch.tensor(labels,dtype=torch.int32,device='cuda'),
        obj_id=1,rel_coordinates=True)


def _instance_mask(value, width, height):
    import numpy as np
    import torch
    ids=value['out_obj_ids']; masks=value['out_binary_masks']
    if torch.is_tensor(ids):ids=ids.cpu().numpy()
    if torch.is_tensor(masks):masks=masks.cpu().numpy()
    matches=np.flatnonzero(np.asarray(ids)==1)
    if not len(matches):
        return None
    if len(matches)!=1:
        raise ValueError('Caller seed identity is ambiguous')
    mask=np.asarray(masks)[matches[0]].astype(bool)
    if mask.shape!=(height,width):
        raise ValueError('Wrong-grid segmentation')
    return mask if mask.any() else None


def segment(seeds, checkpoint, output, *, source, bpe, version='sam3.1'):
    """Official SAM3.1 spatial prompting; no legacy fallback or identity guessing."""
    import numpy as np
    import torch
    from PIL import Image
    seeds,checkpoint,output=map(lambda p:Path(p).resolve(),(seeds,checkpoint,output))
    record=json.loads(seeds.read_text())
    if record.get('schema')!='dex-observed-object-seeds-v1':raise ValueError('Observed seed contract required')
    if output.is_relative_to(seeds.parent):raise ValueError('Segmentation cannot overwrite seed evidence')
    output.mkdir(parents=True,exist_ok=False)
    predictor=_predictor(source,checkpoint,bpe,version)
    width,height=record['image_size'];rows=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for item in record['objects']:
            if not re.fullmatch('object_[0-9]+',item['handle']):raise ValueError('Invalid object handle')
            image=relative_file(seeds.parent,item['image'])
            if digest(image)!=item['rgb_sha256']:raise ValueError('Seed image changed')
            with Image.open(image) as im:
                if im.size!=(width,height):raise ValueError('Image grid differs')
            frames=output/(item['handle']+'_input');frames.mkdir()
            # Copy the encoded source unchanged. The decoder detects its format
            # from bytes; the official video reader inventories JPG filenames.
            shutil.copyfile(image,frames/'000000.jpg')
            state=predictor.model.init_state(resource_path=str(frames),offload_video_to_cpu=True)
            try:
                _prompt(predictor.model,state,item,width,height,0)
                result=list(predictor.model.propagate_in_video(inference_state=state,start_frame_idx=0))
                if len(result)!=1:raise ValueError('Single seed must produce one source frame')
                mask=_instance_mask(result[0][1],width,height)
                if mask is None:
                    write(output/'SEED_REJECTION.json',dict(seeds_sha256=digest(seeds),
                        object_handle=item['handle'],reason='empty_mask'))
                    raise ValueError('Missing seed segmentation')
            finally:predictor.model.reset_state(state)
            name=item['handle']+'.png';Image.fromarray(mask.astype(np.uint8)*255).save(output/name)
            with Image.open(image) as im:rgb=np.asarray(im.convert('RGB')).copy()
            rgb[mask]=(rgb[mask]*.6+np.asarray([0,220,120])*.4).astype(np.uint8)
            Image.fromarray(rgb).save(output/(item['handle']+'_overlay.jpg'),quality=94)
            rows.append(dict(handle=item['handle'],frame_index=item['frame_index'],rgb_sha256=item['rgb_sha256'],
                box_xyxy=item['box_xyxy'],point_prompts=item.get('point_prompts',[]),
                prompt_origin=item.get('prompt_origin','rua_observation'),mask=name,mask_sha256=digest(output/name),
                mask_pixels=int(mask.sum()),tracking_id=1,tracking_id_is_semantic_identity=False))
    value=dict(schema='dex-observed-object-masks-v1',seeds_sha256=digest(seeds),objects=rows,
        checkpoint_sha256=digest(checkpoint),bpe_sha256=digest(bpe),provider='official.sam3',provider_version=version,
        device='cuda',fallback_allowed=False,manual_box_used=any(r['prompt_origin']=='human' for r in rows),
        ground_truth_mask_used=False,physical_reference_complete=False,
        authority='Attributed current-image seed; no motion GT, metric pose or contact certification')
    write(output/'MASKS.json',value)
    return value


def _appearance(rgb, mask):
    import cv2
    from PIL import Image
    import numpy as np

    with Image.open(rgb) as image:
        hsv=cv2.cvtColor(np.asarray(image.convert('RGB')),cv2.COLOR_RGB2HSV)
    hist=cv2.calcHist([hsv],[0,1,2],mask.astype(np.uint8),[12,5,5],[0,180,0,256,0,256])
    return hist/max(float(hist.sum()),1.)


def _redetect(model, state, index, prompt, rgb, width, height, original_appearance, original_size):
    import numpy as np
    import torch

    frame,value=model.add_prompt(inference_state=state,frame_idx=index,text_str=prompt)
    if frame!=index:
        raise ValueError('SAM redetection produced another source frame')
    masks=value['out_binary_masks']
    if torch.is_tensor(masks):masks=masks.cpu().numpy()
    matches=[]
    for mask in masks:
        mask=np.asarray(mask,dtype=bool)
        if mask.shape!=(height,width):
            raise ValueError('Wrong-grid segmentation')
        pixels=int(mask.sum())
        if not max(64,original_size*.10)<=pixels<=original_size*4:
            continue
        overlap=float(np.sqrt(_appearance(rgb,mask)*original_appearance).sum())
        if overlap>=.45:
            matches.append((overlap,mask))
    matches.sort(key=lambda row:row[0],reverse=True)
    if not matches or (len(matches)>1 and matches[0][0]-matches[1][0]<.10):
        return None
    return matches[0][1]


def _appearance_candidates(reference_rgb, reference_mask, frames):
    """Propose reappearances when the observed foreground has distinctive pixels."""
    import cv2
    import numpy as np
    from PIL import Image

    def bins(path):
        with Image.open(path) as image:
            size=(max(1,image.width//3),max(1,image.height//3))
            hsv=cv2.cvtColor(np.asarray(image.convert('RGB').resize(size)),cv2.COLOR_RGB2HSV)
        h,s,v=np.moveaxis(hsv.astype(np.int16),2,0)
        return (h//15)*25+(s//52)*5+v//52

    origin=bins(reference_rgb)
    foreground=cv2.resize(reference_mask.astype(np.uint8),origin.shape[::-1],
                          interpolation=cv2.INTER_NEAREST)>0
    if foreground.sum()<24:
        return
    inside=np.bincount(origin[foreground],minlength=300)
    outside=np.bincount(origin[~foreground],minlength=300)
    distinctive=(inside>=3) & (inside/foreground.sum()>7*(outside+1)/(1+(~foreground).sum()))
    if np.mean(distinctive[origin[foreground]])<.6:
        return
    reference_area=int(foreground.sum())
    reference_hist=inside/inside.sum()
    kernel=np.ones((3,3),np.uint8)
    for index,image in frames:
        pixels=bins(image)
        likely=cv2.morphologyEx(distinctive[pixels].astype(np.uint8),cv2.MORPH_CLOSE,kernel)
        count, labels, geometry, _=cv2.connectedComponentsWithStats(likely)
        ranked=[]
        for label in range(1,count):
            area=geometry[label,cv2.CC_STAT_AREA]
            if not max(20,.17*reference_area)<=area<=2.7*reference_area:
                continue
            selected=labels==label
            hist=np.bincount(pixels[selected],minlength=300)/area
            score=float(np.sqrt(hist*reference_hist).sum())-.15*abs(np.log(area/reference_area))
            ranked.append((score,selected))
        ranked.sort(key=lambda pair:pair[0],reverse=True)
        if ranked and ranked[0][0]>=.55 and (len(ranked)==1 or ranked[0][0]-ranked[1][0]>=.12):
            yield index,cv2.resize(ranked[0][1].astype(np.uint8),reference_mask.shape[::-1],
                                   interpolation=cv2.INTER_NEAREST)>0


def _transport_spatial_prompt(item, before, after, width, height):
    """Offer a new prompt only if the distinguishing pixels survive a round trip."""
    import cv2
    import numpy as np
    from .fp_tracking_evidence import track_roundtrip

    prompts=item.get('point_prompts', [])
    positives=np.array([row['label']==1 for row in prompts],dtype=bool)
    if positives.sum()<2:
        return None
    pixels=np.array([row['xy'] for row in prompts],dtype=np.float32)*[width,height]
    followed,valid=track_roundtrip(cv2.imread(str(before),cv2.IMREAD_GRAYSCALE),
        cv2.imread(str(after),cv2.IMREAD_GRAYSCALE),pixels.astype(np.float32)[:,None,:])
    if followed is None or not valid[positives].all():
        return None
    normalized=followed[:,0]/[width,height]
    valid=valid & ((normalized>=0)&(normalized<1)).all(axis=1)
    if not valid[positives].all():
        return None
    shifts=normalized[positives]-pixels[positives]/[width,height]
    if np.linalg.norm((shifts-shifts.mean(axis=0))*[width,height],axis=1).max()>6:
        return None
    box=item.get('box_xyxy')
    if box is not None:
        box=np.clip(np.asarray(box)+np.tile(np.median(shifts,axis=0),2),0,1).tolist()
    return dict(box_xyxy=box,point_prompts=[dict(xy=xy.tolist(),label=point['label'])
                for xy,point,keep in zip(normalized,prompts,valid,strict=True) if keep])


def propagate_recovery(manifest, seeds, masks, handle, checkpoint, output, *, source, bpe, version='sam3.1',
                       sample_indices=(), frame_window=None):
    """Propagate an attributed prompt in both directions as candidate masks."""
    import tempfile
    import numpy as np
    import torch
    from PIL import Image

    seed=observed_mask(manifest,seeds,masks,handle)
    record=observations.load(manifest)
    item=next(row for row in json.loads(seeds.read_text())['objects'] if row['handle']==handle)
    index=seed['seed_index']
    first,last=frame_window or (0,len(record['frames'])-1)
    if not 0<=first<=index<=last<len(record['frames']):
        raise ValueError('Mask recovery window must contain its observed original seed frame')
    width,height=(record['camera'][key] for key in ('width','height'))
    output.mkdir(parents=True,exist_ok=False)
    predictor=_predictor(source,checkpoint,bpe,version)
    rows={}
    def save(index, mask, method):
        name=f'{index:08d}.png'
        Image.fromarray(mask.astype(np.uint8)*255).save(output/name)
        rgb=relative_file(manifest.parent,record['frames'][index]['rgb'])
        rows[index]=dict(frame_index=index,mask=name,mask_sha256=digest(output/name),
                         rgb_sha256=digest(rgb),pixels=int(mask.sum()),method=method)

    with tempfile.TemporaryDirectory(dir=output) as directory, torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(first,last+1):
            frame=record['frames'][i]
            path=relative_file(manifest.parent,frame['rgb'])
            target=Path(directory)/f'{i-first:08d}.jpg'
            try:
                os.link(path,target)
            except OSError:
                shutil.copyfile(path,target)
        for reverse in (False,True):
            state=predictor.model.init_state(resource_path=directory,offload_video_to_cpu=True)
            try:
                _prompt(predictor.model,state,item,width,height,index-first)
                for i,value in predictor.model.propagate_in_video(
                        inference_state=state,start_frame_idx=index-first,reverse=reverse,is_last_batch=True):
                    i+=first
                    if not first<=i<=last or i in rows:
                        continue
                    mask=_instance_mask(value,width,height)
                    if mask is None:
                        continue
                    save(i,mask,'spatial_prompt_propagation')
            finally:
                predictor.model.reset_state(state)
        prompt=re.split(r'\s+(?:with|held|that|whose)\b|[.,;]',item.get('description',''),maxsplit=1,
                        flags=re.IGNORECASE)[0].strip()
        requested=[i for i in dict.fromkeys(sample_indices) if first<=i<=last and i not in rows]
        reference=relative_file(manifest.parent,record['frames'][index]['rgb'])
        for i in [i for i in requested if abs(i-index)<=3][:4]:
            rgb=relative_file(manifest.parent,record['frames'][i]['rgb'])
            spatial=_transport_spatial_prompt(item,reference,rgb,width,height)
            if spatial is None:
                continue
            with tempfile.TemporaryDirectory(dir=output) as single:
                shutil.copyfile(rgb,Path(single)/'000000.jpg')
                state=predictor.model.init_state(resource_path=single,offload_video_to_cpu=True)
                try:
                    _prompt(predictor.model,state,spatial,width,height,0)
                    found=list(predictor.model.propagate_in_video(inference_state=state,start_frame_idx=0))
                    mask=_instance_mask(found[0][1],width,height) if len(found)==1 else None
                    if mask is not None and all(bool(mask[int(p['xy'][1]*height),int(p['xy'][0]*width)])==bool(p['label'])
                                                for p in spatial['point_prompts']):
                        save(i,mask,'roundtrip_spatial_redetection')
                finally:
                    predictor.model.reset_state(state)
        requested=[i for i in requested if i not in rows]
        if prompt and requested:
            known=load_binary_mask(seed['mask_root']/seed['initial_mask'],width,height)
            model=predictor.model
            ref=relative_file(manifest.parent,record['frames'][index]['rgb'])
            appearance=_appearance(ref,known)
            state=model.init_state(resource_path=directory,offload_video_to_cpu=True)
            try:
                for i in requested[:16]:
                    rgb=relative_file(manifest.parent,record['frames'][i]['rgb'])
                    mask=_redetect(model,state,i-first,prompt,rgb,width,height,appearance,int(known.sum()))
                    if mask is not None:
                        save(i,mask,'independent_semantic_redetection')
            finally:
                model.reset_state(state)
            missing=range(first,last+1) if last-first<240 else sorted({
                i for centre in requested for i in range(centre-2,centre+3) if first<=i<=last})
            images=((i,relative_file(manifest.parent,record['frames'][i]['rgb'])) for i in missing if i not in rows)
            for i,mask in _appearance_candidates(ref,known,images):
                save(i,mask,'distinctive_appearance_redetection')
    result=dict(schema='dex-recovery-masks-v1',source_manifest_sha256=digest(manifest),
                object_handle=handle,origin_frame=index,seed=seed['mask_provenance'],
                source_window=[first,last],
                frames=[rows[i] for i in sorted(rows)])
    write(output/'RECOVERY_MASKS.json',result)
    return result


def observed_mask(manifest, seeds, masks, handle):
    """Resolve an attributed RUA/SAM seed for a downstream pose provider."""
    manifest,seeds,masks=map(lambda p:Path(p).resolve(),(manifest,seeds,masks))
    source=json.loads(seeds.read_text());result=json.loads(masks.read_text())
    if source.get('schema')!='dex-observed-object-seeds-v1' or result.get('schema')!='dex-observed-object-masks-v1':
        raise ValueError('Observed seed and mask contracts required')
    if source['source_manifest_sha256']!=digest(manifest) or result['seeds_sha256']!=digest(seeds):
        raise ValueError('Segmentation and source identities differ')
    chosen=[row for row in source['objects'] if row['handle']==handle]
    segmented=[row for row in result['objects'] if row['handle']==handle]
    if len(chosen)!=1 or len(segmented)!=1:raise ValueError('One matching object handle required')
    seed,mask=chosen[0],segmented[0]
    for key in ('frame_index','rgb_sha256','box_xyxy'):
        if seed[key]!=mask[key]:raise ValueError('Mask and visual seed disagree: '+key)
    if seed.get('point_prompts',[]) != mask.get('point_prompts',[]):
        raise ValueError('Mask and visual point prompts disagree')
    if seed.get('prompt_origin','rua_observation') != mask.get('prompt_origin','rua_observation'):
        raise ValueError('Mask prompt authorship differs')
    data=observations.load(manifest);index=seed['frame_index']
    if type(index) is not int or not 0<=index<len(data['frames']):raise ValueError('Seed frame outside source')
    rgb=relative_file(manifest.parent,data['frames'][index]['rgb'])
    if digest(rgb)!=seed['rgb_sha256']:raise ValueError('Seed RGB changed')
    path=relative_file(masks.parent,mask['mask'])
    if digest(path)!=mask['mask_sha256']:raise ValueError('Segmentation bytes changed')
    return dict(seed_index=index,initial_mask=path.name,mask_root=path.parent,
                mask_provenance=dict(source='estimated',input_rgb_sha256=digest(rgb),
                    mask_sha256=digest(path),seeds_sha256=digest(seeds),masks_sha256=digest(masks),
                    object_handle=handle,prompt_origin=mask.get('prompt_origin','rua_observation'),
                    manual_box_used=mask.get('prompt_origin')=='human',ground_truth_mask_used=False))


def verify_sam_seed_output(manifest, seeds, masks, handle, width, height):
    seed = observed_mask(manifest, seeds, masks, handle)
    foreground = load_binary_mask(seed['mask_root']/seed['initial_mask'], width, height)
    return int(foreground.sum())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='command',required=True)
    export=sub.add_parser('export');export.add_argument('--manifest',type=Path,required=True);export.add_argument('--session',type=Path,required=True);export.add_argument('--output',type=Path,required=True)
    predict=sub.add_parser('segment');predict.add_argument('--seeds',type=Path,required=True);predict.add_argument('--checkpoint',type=Path,required=True);predict.add_argument('--output',type=Path,required=True);predict.add_argument('--source',type=Path,required=True);predict.add_argument('--bpe',type=Path,required=True);predict.add_argument('--version',choices=['sam3.1'],default='sam3.1')
    recovery=sub.add_parser('recover')
    for name in ('manifest','seeds','masks','checkpoint','output','source','bpe'):
        recovery.add_argument('--'+name,type=Path,required=True)
    recovery.add_argument('--handle',required=True)
    recovery.add_argument('--sample-indices',type=int,nargs='*',default=[])
    recovery.add_argument('--frame-window',type=int,nargs=2)
    args=parser.parse_args()
    if args.command=='export':
        result=export_seeds(args.manifest,args.session,args.output)
    elif args.command=='segment':
        result=segment(args.seeds,args.checkpoint,args.output,source=args.source,bpe=args.bpe,version=args.version)
    else:
        result=propagate_recovery(args.manifest,args.seeds,args.masks,args.handle,args.checkpoint,args.output,
                                  source=args.source,bpe=args.bpe,sample_indices=args.sample_indices,frame_window=args.frame_window)
    print(json.dumps(result,indent=2))
