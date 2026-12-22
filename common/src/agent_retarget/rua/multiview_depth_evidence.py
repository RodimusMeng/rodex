"""Expose sealed estimated RGB-D to both RUA1 owners as estimated evidence."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw
from agent_retarget.common import dump,digest
from .program import Tool,ToolFeedbackError
from .observe import obj


class DepthEvidence:
    def __init__(self,seal,output,maximum_queries=8):
        self.seal=Path(seal);self.record=json.loads(self.seal.read_text());self.output=Path(output)
        self.output.mkdir(parents=True,exist_ok=True);self.maximum_queries=maximum_queries
        if self.record.get('schema')!='dex-estimated-multiview-rgbd-evidence-v1' or self.record.get('post_initial_GT_loaded') is not False:
            raise ValueError('Explicit attributed estimated multiview RGB-D seal required')
        self.manifests={name:Path(row['path']) for name,row in self.record['manifests'].items()}
        self.data={name:json.loads(p.read_text()) for name,p in self.manifests.items()}
        self.images=[]
        for p in sorted(self.output.glob('query_*/IMAGE.json')):
            r=json.loads(p.read_text());self.images.append(dict(path=p.parent/'rgbd.jpg',record=r))
        self.count=len(self.images)
        samples=[]
        for name,m in self.data.items():
            self.verify(self.manifests[name]);p=self.manifests[name].parent/m['frames'][0]['depth'];self.verify(p)
            d=np.load(p,mmap_mode='r')[::16,::16];samples.extend(d[np.isfinite(d)&(d>0)].tolist())
        self.range=np.percentile(samples,[2,98])

    def verify(self,path):
        if self.record['output_sha256'].get(str(Path(path)))!=digest(path):raise ValueError('Sealed RGB-D evidence changed')

    def inspect(self,frame_index,camera_ids,question):
        if (self.count>=self.maximum_queries or not camera_ids or len(set(camera_ids))!=len(camera_ids)
                or not set(camera_ids)<=set(self.data) or not question.strip()):
            raise ToolFeedbackError('Choose actual RGB-D cameras and a precise question within the observation allocation')
        if type(frame_index)is not int or not 0<=frame_index<len(next(iter(self.data.values()))['frames']):
            raise ToolFeedbackError('Use an original synchronized RGB frame index')
        folder=self.output/f'query_{self.count:03d}';folder.mkdir(exist_ok=False)
        canvas=Image.new('RGB',(960,300*len(camera_ids)),(12,20,28));draw=ImageDraw.Draw(canvas)
        stats=[];times=[]
        for i,name in enumerate(camera_ids):
            m=self.data[name];f=m['frames'][frame_index];base=self.manifests[name].parent
            rgb=base/f['rgb'];dep=base/f['depth'];self.verify(rgb);self.verify(dep)
            d=np.load(dep);valid=np.isfinite(d)&(d>0);lo,hi=self.range
            image=Image.open(rgb).convert('RGB')
            # Host Python intentionally has no OpenCV dependency. Keep one
            # fixed monotonic palette; raw metric maps remain unchanged.
            normalized=np.clip(np.where(valid,(d-lo)/max(hi-lo,1e-8),0.),0,1)
            anchors=np.array([[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]])
            color=np.stack([np.interp(normalized,np.linspace(0,1,len(anchors)),anchors[:,c]) for c in range(3)],axis=-1).astype(np.uint8)
            color[~valid]=0
            canvas.paste(image.resize((480,270)),(0,300*i+30));canvas.paste(Image.fromarray(color).resize((480,270)),(480,300*i+30))
            draw.text((4,300*i+5),name+' | ORIGINAL RGB / ESTIMATED DEPTH | t='+str(f['source_time_s']),fill='white')
            values=d[valid];stats.append(dict(camera_id=name,depth_percentiles_m=np.percentile(values,[5,50,95]).tolist() if len(values) else None,invalid_fraction=float(1-valid.mean())))
            times.append(f['source_time_s'])
        if len(set(times))!=1:raise ValueError('RGB-D camera times differ')
        path=folder/'rgbd.jpg';canvas.save(path,quality=93)
        row=dict(image_handle='estimated_rgbd_'+str(self.count).zfill(3),image_sha256=digest(path),
            kind='estimated_multiview_RGBD_not_sensor_depth',camera_ids=camera_ids,frame_index=frame_index,
            source_time_s=times[0],fixed_depth_color_range_m=self.range.tolist(),calibration='Measured K/E retained',
            depth_is_not_GT=True,contact_or_task_accepted=False)
        dump(folder/'IMAGE.json',row);self.images.append(dict(path=path,record=row));self.count+=1
        return dict(image=row,depth_statistics=stats,question=question,available_next_request=True,
            interpretation='Depth colors use the same fixed metric range at every time/view. Unknown pixels are black. These are predictions; original calibrated feature triangulation and native contact remain independent checks.')

    def tools(self):
        tools=[Tool('inspect_multiview_rgbd','Inspect one synchronized instant as original RGB paired with estimated depth for all or selected cameras. Fixed color scale across time/views exposes jumping; returns raw metric statistics. Predictions are never original contact observations or measured sensor depth.',self.inspect,
            obj(dict(frame_index=dict(type='integer',minimum=0),camera_ids=dict(type='array',minItems=1,maxItems=4,items=dict(type='string')),question=dict(type='string',minLength=1))),dict(type='object'))]
        if self.record.get('consistency_audit'):
            def inspect_consistency(frame_indices):
                if (not isinstance(frame_indices,list) or len(frame_indices)>8
                        or any(type(i)is not int for i in frame_indices)):
                    raise ToolFeedbackError('Choose at most eight actual frame indices; empty returns the compact work queue')
                binding=self.record['consistency_audit'];path=Path(binding['path'])
                if digest(path)!=binding['sha256']:raise ValueError('Depth-quality evidence changed')
                report=json.loads(path.read_text())
                if any(not 0<=i<len(report['frames']) for i in frame_indices):raise ToolFeedbackError('Unknown original frame')
                return {**{k:v for k,v in report.items() if k!='frames'},
                    'selected_frames':[report['frames'][i] for i in frame_indices],
                    'next':'Choose a suspicious time and inspect original RGB plus depth; diagnose depth versus pose tracking before any correction.'}
            tools.append(Tool('inspect_rgbd_consistency','Read the precomputed all-view/full-clock depth-quality work queue or at most eight detailed frames. No repeated model inference or large map dump. Appearance stability/reprojection are diagnostics, never task acceptance.',
                inspect_consistency,obj(dict(frame_indices=dict(type='array',maxItems=8,uniqueItems=True,items=dict(type='integer',minimum=0)))),dict(type='object')))
        return tools

    def records(self):return [r['record'] for r in self.images]
    def paths(self,handles):
        by_handle={r['record']['image_handle']:r for r in self.images};result=[]
        for h in handles:
            if h not in by_handle:raise ToolFeedbackError('Unknown estimated RGB-D image handle')
            r=by_handle[h]
            if digest(r['path'])!=r['record']['image_sha256']:raise ValueError('RGB-D display changed')
            result.append(r['path'])
        return result
