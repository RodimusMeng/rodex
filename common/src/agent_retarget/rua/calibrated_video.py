"""RUA1 source observation before any reconstructed hand/object trajectory."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from PIL import Image,ImageDraw
from agent_retarget.common import dump,digest
from agent_retarget.retarget.oakink2_observations import load,export
from .program import Tool,ToolFeedbackError
from .observe import obj


class CalibratedVideo:
    def __init__(self,binding,output,*,max_queries=8,resume=False):
        self.binding=Path(binding);self.output=Path(output);self.output.mkdir(parents=True,exist_ok=resume)
        record,_,camera=load(binding)
        self.source_camera_ids=list(map(str,camera['camera_names']))
        # The identity denotes the supplied calibration's own reference frame.
        # There is no hand/object motion, scene or initial state in this adapter.
        self.source=SimpleNamespace(original_source_id=record['source_id'],dataset='Calibrated original RGB',
            observation_clock=np.asarray(camera['source_time_s']),
            motion=dict(source_time_s=np.asarray(camera['source_time_s']),world_from_source=np.eye(4)))
        self.max_queries=max_queries;self.queries=0;self.images={}
        self.feature_queries=len(set(p.stem for p in self.output.glob('features_*')))
        self.witnessed=set()
        if resume:
            folders=sorted(self.output.glob('query_*'));self.queries=len(folders)
            for folder in folders:
                receipt=folder/'QUERY.json'
                if not receipt.exists():continue  # Keep a failed reservation, not an invented observation.
                for row in json.loads(receipt.read_text())['images']:
                    name=row.get('file') or f"original_{row['frame_index']:06d}.jpg"
                    path=folder/name
                    if digest(path)!=row['image_sha256']:raise ValueError('Original query evidence changed')
                    self.images[row['image_handle']]=dict(path=path,record=row)
            if (self.output/'RECEIVED_IMAGES.json').is_file():
                self.witnessed=set(json.loads((self.output/'RECEIVED_IMAGES.json').read_text())['handles'])
            if (self.output/'FOREIGN_IMAGES.json').is_file():
                for value in json.loads((self.output/'FOREIGN_IMAGES.json').read_text()).values():
                    self.import_received(value['record'],value['path'])

    def import_received(self,row,path):
        """A handed-off raw image remains usable for calibrated measurement."""
        if not row.get('kind','').startswith('original_calibrated_'):raise ValueError('Generated evidence cannot become an original camera observation')
        if row.get('calibration_binding_sha256')!=digest(self.binding):raise ValueError('Foreign image calibration binding differs')
        path=Path(path)
        if digest(path)!=row['image_sha256']:raise ValueError('Foreign original image bytes changed')
        frames=row.get('frame_indices',[row.get('frame_index')]);times=row['source_time_s']
        times=times if isinstance(times,list) else [times]
        _,_,camera=load(self.binding)
        if (len(times)!=len(frames) or not set(row['camera_ids'])<=set(self.source_camera_ids)
                or any(type(i)is not int or i<0 or i>=len(camera['source_time_s']) for i in frames)
                or not np.allclose(times,np.asarray(camera['source_time_s'])[frames],atol=1e-9,rtol=0)):
            raise ValueError('Foreign image camera/time differs from original measured source')
        h=row['image_handle']
        if h in self.images and self.images[h]['record']!=row:raise ValueError('Foreign image name collision')
        self.images[h]=dict(path=path,record=row)
        foreign={k:dict(path=str(v['path']),record=v['record']) for k,v in self.images.items() if not k.startswith('calibrated_video_')}
        dump(self.output/'FOREIGN_IMAGES.json',foreign)

    def inspect(self,indices,reason):
        if self.queries>=self.max_queries or not reason.strip() or not 1<=len(indices)<=6:
            raise ToolFeedbackError('Use one to six original image instants and a precise observation question within the fixed query budget')
        folder=self.output/f'query_{self.queries:02d}';folder.mkdir();self.queries+=1;rows=[]
        for index in indices:
            packet=json.loads(export(self.source,self.binding,folder/f'frame_{index:06d}',index).read_text())
            canvas=Image.new('RGB',(1280,760),(14,20,28));draw=ImageDraw.Draw(canvas)
            for i,v in enumerate(packet['views']):
                image=Image.open(v['image']).convert('RGB');image.thumbnail((640,350));x=(i%2)*640;y=(i//2)*380
                canvas.paste(image,(x,y+26));draw.text((x+5,y+5),v['view_id']+' | ORIGINAL RGB',fill='white')
            target=folder/f'original_{index:06d}.jpg';canvas.save(target,quality=94)
            handle='calibrated_video_'+str(len(self.images)).zfill(4)
            row=dict(image_handle=handle,image_sha256=digest(target),frame_index=index,
                source_time_s=packet['views'][0]['source_time_s'],kind='original_calibrated_multiview',
                camera_ids=[v['view_id'] for v in packet['views']],
                original_image_sizes={v['view_id']:v['image_size'] for v in packet['views']})
            row['calibration_binding_sha256']=digest(self.binding)
            self.images[handle]=dict(path=target,record=row);rows.append(row)
        dump(folder/'QUERY.json',dict(reason=reason,images=rows,trajectory_loaded=False,ground_truth_loaded=False))
        return dict(images=rows,available_next_request=True,remaining_queries=self.max_queries-self.queries,
            calibration='Supplied intrinsics/extrinsics; no trajectory or pose truth',question=reason)

    def records(self):
        # Foreign bytes are delivered by their owner bridge, not a second time
        # through this original-query broker. They remain measurable here.
        return [r['record'] for h,r in self.images.items() if h.startswith('calibrated_video_')]

    def mark_received(self,seen):
        for row in seen:
            handle=row['image_handle']
            if handle in self.images:
                if row['image_sha256']!=self.images[handle]['record']['image_sha256']:
                    raise ValueError('Received original image identity differs from its actual camera query')
                self.witnessed.add(handle)
        dump(self.output/'RECEIVED_IMAGES.json',dict(handles=sorted(self.witnessed),source='Successful model response before executing its program'))

    def detail(self,camera_id,indices,box,reason):
        """Agent-selected ORIGINAL camera pixels, independent of any 3D estimate."""
        region=np.asarray(box,float)
        if (self.queries>=self.max_queries or not reason.strip() or not 1<=len(indices)<=3
                or region.shape!=(4,) or not np.isfinite(region).all()
                or not (0<=region[0]<region[2]<=1 and 0<=region[1]<region[3]<=1)):
            raise ToolFeedbackError('Choose a precise question, one to three original instants, and normalized original-camera [left,top,right,bottom] within the observation budget')
        record,_,camera=load(self.binding)
        if camera_id not in list(map(str,camera['camera_names'])):
            raise ToolFeedbackError('Select an actual camera ID from inspect_multiview_frames')
        if any(type(i) is not int or not 0<=i<len(camera['source_time_s']) for i in indices):
            raise ToolFeedbackError('Choose original RGB frame indices within the full source clock')
        folder=self.output/f'query_{self.queries:02d}';folder.mkdir();self.queries+=1;rows=[]
        for index in indices:
            packet=json.loads(export(self.source,self.binding,folder/f'frame_{index:06d}',index).read_text())
            view=next(v for v in packet['views'] if v['view_id']==camera_id)
            original=Image.open(view['image']).convert('RGB')
            bounds=[int(np.floor(region[0]*original.width)),int(np.floor(region[1]*original.height)),
                    int(np.ceil(region[2]*original.width)),int(np.ceil(region[3]*original.height))]
            crop=original.crop(bounds)
            scale=min(960/crop.width,720/crop.height)
            crop=crop.resize((max(1,round(crop.width*scale)),max(1,round(crop.height*scale))),Image.Resampling.LANCZOS)
            canvas=Image.new('RGB',(1280,780),(14,20,28));draw=ImageDraw.Draw(canvas)
            canvas.paste(crop,(0,52));full=original.copy();full.thumbnail((310,650));canvas.paste(full,(965,52))
            draw.text((4,4),camera_id+' | ORIGINAL RGB DETAIL | NO ESTIMATE OVERLAY',fill='white')
            draw.text((4,23),'Frame '+str(index)+' | source t='+str(view['source_time_s'])+' | box='+str(bounds),fill='white')
            draw.text((968,30),'SAME ORIGINAL FULL FRAME',fill='white')
            target=folder/f'detail_{index:06d}.jpg';canvas.save(target,quality=96)
            handle='calibrated_video_'+str(len(self.images)).zfill(4)
            row=dict(image_handle=handle,image_sha256=digest(target),frame_index=index,file=target.name,
                source_time_s=view['source_time_s'],kind='original_calibrated_detail',camera_ids=[camera_id],
                box_original_pixels=bounds,box_normalized=region.tolist(),estimate_selected=False,overlays=False,
                original_image_size=list(original.size),display_crop_rect=[0,52,crop.width,crop.height],
                original_image_sha256=digest(view['image']))
            row['calibration_binding_sha256']=digest(self.binding)
            self.images[handle]=dict(path=target,record=row);rows.append(row)
        dump(folder/'QUERY.json',dict(reason=reason,images=rows,trajectory_loaded=False,ground_truth_loaded=False))
        return dict(images=rows,available_next_request=True,remaining_queries=self.max_queries-self.queries,
                    visibility='Original pixels only: unresolved occlusion is not contact evidence. Select another camera or time if needed.')

    def detail_tool(self):
        return Tool('inspect_original_detail','Select a real original camera, frame indices and normalized pixel rectangle independently of any hand/object estimate. Returns unobscured raw RGB close-ups with the same full frame. Use to resolve occlusion, off-target automatic crops and apparent image-plane contact; images arrive next model request.',
            self.detail,obj(dict(camera_id=dict(type='string'),indices=dict(type='array',minItems=1,maxItems=3,items=dict(type='integer',minimum=0)),
                box=dict(type='array',minItems=4,maxItems=4,items=dict(type='number',minimum=0,maximum=1)),reason=dict(type='string',minLength=1))),dict(type='object'))

    def sequence(self,camera_ids,indices,box,reason):
        """Event-dense temporal evidence, not a claim from three snapshots."""
        _,_,camera=load(self.binding);available=list(map(str,camera['camera_names']))
        region=np.asarray(box,float) if box is not None else np.array([0.,0.,1.,1.])
        if (self.queries>=self.max_queries or not reason.strip() or not 2<=len(indices)<=12
                or len(set(indices))!=len(indices) or sorted(indices)!=indices
                or any(type(i)is not int or not 0<=i<len(camera['source_time_s']) for i in indices)
                or not camera_ids or len(set(camera_ids))!=len(camera_ids) or not set(camera_ids)<=set(available)
                or region.shape!=(4,) or not np.isfinite(region).all()
                or not (0<=region[0]<region[2]<=1 and 0<=region[1]<region[3]<=1)):
            raise ToolFeedbackError('Choose 2–12 ordered original instants, actual cameras, and an optional normalized raw-pixel crop within the shared observation budget')
        folder=self.output/f'query_{self.queries:02d}';folder.mkdir();self.queries+=1
        packets=[json.loads(export(self.source,self.binding,folder/f'frame_{i:06d}',i).read_text()) for i in indices]
        rows=[]
        for camera_id in camera_ids:
            canvas=Image.new('RGB',(1440,300*((len(indices)+3)//4)),(14,20,28));draw=ImageDraw.Draw(canvas)
            originals=[]
            for n,packet in enumerate(packets):
                view=next(v for v in packet['views'] if v['view_id']==camera_id)
                image=Image.open(view['image']).convert('RGB');w,h=image.size
                crop=image.crop((int(region[0]*w),int(region[1]*h),int(np.ceil(region[2]*w)),int(np.ceil(region[3]*h))))
                factor=min(355/crop.width,260/crop.height);crop=crop.resize((max(1,round(crop.width*factor)),max(1,round(crop.height*factor))),Image.Resampling.LANCZOS)
                x,y=(n%4)*360,(n//4)*300;canvas.paste(crop,(x,y+38))
                draw.text((x+2,y+3),camera_id+' | frame '+str(indices[n]),fill='white')
                draw.text((x+2,y+19),'t='+str(view['source_time_s'])+' | RAW RGB',fill='white')
                originals.append(dict(frame_index=indices[n],source_time_s=view['source_time_s'],sha256=digest(view['image']),
                    original_image_size=[w,h],box_original_pixels=[int(region[0]*w),int(region[1]*h),int(np.ceil(region[2]*w)),int(np.ceil(region[3]*h))],
                    display_crop_rect=[x,y+38,crop.width,crop.height]))
            target=folder/(camera_id+'_sequence.jpg');canvas.save(target,quality=96)
            handle='calibrated_video_'+str(len(self.images)).zfill(4)
            row=dict(image_handle=handle,image_sha256=digest(target),file=target.name,
                frame_indices=indices,source_time_s=[r['source_time_s'] for r in originals],kind='original_calibrated_sequence',
                camera_ids=[camera_id],originals=originals,box_normalized=region.tolist(),overlays=False,estimate_selected=False)
            row['calibration_binding_sha256']=digest(self.binding)
            self.images[handle]=dict(path=target,record=row);rows.append(row)
        dump(folder/'QUERY.json',dict(reason=reason,images=rows,trajectory_loaded=False,ground_truth_loaded=False))
        return dict(images=rows,available_next_request=True,remaining_queries=self.max_queries-self.queries,
            scope='Dense original event evidence: inspect approach/acquisition/release boundaries and part identity, then compare current 3D kinematics. No pose or contact GT.')

    def measure_features(self,frame_index,features,reason):
        from .contact_features import measure
        if self.feature_queries>=self.max_queries*2 or not reason.strip():
            raise ToolFeedbackError('Use bounded precise original-feature measurement questions')
        for feature in features:
            for view in feature['observations']:
                if view['visibility']!='visible':continue
                row=self.images.get(view['image_handle'],{}).get('record',{})
                frames=row.get('frame_indices',[row.get('frame_index')])
                if frame_index not in frames or view['camera_id'] not in row.get('camera_ids',[]):
                    raise ToolFeedbackError('Label features in original camera frames actually requested here, using their issued image handle')
                if view['image_handle'] not in self.witnessed:
                    raise ToolFeedbackError('Receive these original images in a model request before labelling their visible features; issued handles alone are insufficient')
                self.paths([view['image_handle']])
        folder=self.output/f'features_{self.feature_queries:03d}';self.feature_queries+=1
        packet=json.loads(export(self.source,self.binding,folder/'original',frame_index).read_text())
        result=measure(features,packet['views'])
        result.update(frame_index=frame_index,source_time_s=packet['views'][0]['source_time_s'],reason=reason,
                      input_binding_sha256=digest(self.binding),annotations=features)
        dump(self.output/f'features_{self.feature_queries-1:03d}.json',result)
        return result

    def extra_tools(self):
        feature=obj(dict(feature_id=dict(type='string',minLength=1),description=dict(type='string',minLength=1),
            observations=dict(type='array',minItems=1,maxItems=4,items=obj(dict(camera_id=dict(type='string'),image_handle=dict(type='string'),
                visibility=dict(enum=['visible','occluded','unknown']),uv_original_pixels=dict(type='array',minItems=2,maxItems=2,items=dict(type='number')))))))
        return [self.detail_tool(),Tool('inspect_event_sequence','Inspect a dense ordered event window from all or selected original cameras. Choose 2–12 instants to resolve brief acquisition, finger change, co-motion or release; optionally crop original pixels. Raw temporal evidence supplements, not replaces, current Sharpa before/during/after checks.',
            self.sequence,obj(dict(camera_ids=dict(type='array',minItems=1,maxItems=4,items=dict(type='string')),
                indices=dict(type='array',minItems=2,maxItems=12,items=dict(type='integer',minimum=0)),
                box=dict(anyOf=[dict(type='null'),dict(type='array',minItems=4,maxItems=4,items=dict(type='number',minimum=0,maximum=1))]),reason=dict(type='string',minLength=1))),dict(type='object')),
            Tool('measure_contact_features','Reconstruct named hand/asset-part features labelled in the same original frame from two or more visible calibrated views. Returns observed relative vectors, reprojection residuals and local pixel sensitivity independently of FP/object pose. Occlusion/degenerate rays stay unknown. Use to derive corrections and compare part identity across time, not to self-certify contact.',
                self.measure_features,obj(dict(frame_index=dict(type='integer',minimum=0),features=dict(type='array',minItems=1,maxItems=8,items=feature),reason=dict(type='string',minLength=1))),dict(type='object'))]

    def paths(self,handles):
        paths=[]
        for h in handles:
            row=self.images[h]
            if digest(row['path'])!=row['record']['image_sha256']:raise ValueError('Original multiview evidence changed')
            paths.append(row['path'])
        return paths

    def tool(self):
        return Tool('inspect_multiview_frames','Inspect simultaneous original calibrated views before scene or trajectory construction. Choose actual event times/visibility questions; images arrive next model request. No motion or interaction GT is loaded.',
            self.inspect,obj(dict(indices=dict(type='array',minItems=1,maxItems=6,items=dict(type='integer',minimum=0)),reason=dict(type='string',minLength=1))),dict(type='object'))
