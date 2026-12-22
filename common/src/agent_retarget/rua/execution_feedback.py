"""Version-bound public execution evidence for repairing a source reference.

Historical dynamics images are never current-reference preview approvals.
"""
from pathlib import Path
import json
import numpy as np
from agent_retarget.common import digest,dump
from .program import Tool
from .observe import obj


class ExecutionFeedback:
    def __init__(self,binding,output):
        self.binding=Path(binding);self.output=Path(output);self.value=json.loads(self.binding.read_text())
        assert self.value['no_gt'] is True
        self.hashes=self.value['evidence_sha256'];self.images={};self.received=set()
        candidate=Path(self.value['candidate']);self.execution=candidate/'execution/execution.npz'
        self.model=candidate/'execution/model.mjb';self.selected={}
        assert str(self.execution)in self.hashes and str(self.model)in self.hashes
        self.verify()
        records={}
        for p in (self.binding.parent/'source_review/session').glob('round_*/model/input.json'):
            for row in json.loads(p.read_text())['context'].get('attached_images',[]):
                records[row['image_sha256']]=row
        for name,sha in self.hashes.items():
            p=Path(name)
            if p.suffix.lower() not in ('.jpg','.png'):continue
            prior=records[sha];handle='execution_feedback_%04d'%len(self.images)
            row=dict(prior,image_handle=handle,kind='historical_actual_execution_vs_original_RGB',
                generation_GT=False,current_reference_approval=False,
                feedback_binding_sha256=digest(self.binding),execution_sha256=self.hashes[str(self.execution)])
            self.images[handle]=(p,row);self.selected[handle]=(p,row)
        assert self.images
        self.output.mkdir(exist_ok=True,parents=True)
        dump(self.output/'BINDING.json',dict(path=str(self.binding),sha256=digest(self.binding),
            evidence_sha256=self.hashes,historical_execution_only=True,GT_used=False))
    def verify(self):
        for path,sha in self.hashes.items():
            if digest(path)!=sha:raise ValueError('Historical execution feedback evidence changed')
    def inventory(self):
        self.verify()
        with np.load(self.execution,allow_pickle=False)as z:
            fields={k:dict(shape=list(z[k].shape),dtype=str(z[k].dtype))for k in ('ctrl','qpos','qvel','time_s','reference_source_time_s')}
        return dict(review_outcome=self.value['review_outcome'],findings=self.value['findings'],
            limitations=self.value['limitations'],images=[r for p,r in self.images.values()],
            arrays=fields,compiled_model_sha256=self.hashes[str(self.model)],
            authority='Actual archived dynamics with original RGB. Not GT, not a current proposal, and not a contact-force certificate.')
    def read_window(self,times_s,fields):
        self.verify();assert 1<=len(times_s)<=8 and set(fields)<=set(('ctrl','qpos','qvel','time_s','reference_source_time_s'))
        with np.load(self.execution,allow_pickle=False)as z:
            clock=z['reference_source_time_s'];assert all(clock[0]<=t<=clock[-1]for t in times_s)
            ids=[int(np.argmin(abs(clock-t)))for t in times_s]
            result=dict(requested_source_times_s=times_s,actual_source_times_s=clock[ids].tolist(),
                control_indices=ids,values={k:z[k][ids].tolist()for k in fields},
                execution_sha256=self.hashes[str(self.execution)],contact_force_not_in_these_channels=True)
        return result
    def request(self,image_handles,question):
        assert len(question)>5 and 1<=len(image_handles)<=15
        for h in image_handles:self.selected[h]=self.images[h]
        return dict(images=[self.images[h][1]for h in image_handles],question=question,seen_next_successful_response=True)
    def records(self):return [r for p,r in self.selected.values()]
    def paths(self,handles):return [self.images[h][0]for h in handles]
    def mark_received(self,seen):
        for row in seen:
            h=row['image_handle']
            if h in self.images:
                assert row==self.images[h][1] and digest(self.images[h][0])==row['image_sha256']
                self.received.add(h)
        dump(self.output/'RECEIVED.json',dict(handles=sorted(self.received),
            historical_execution_only=True,current_reference_approval=False))
    def tools(self):
        return [Tool('inspect_execution_feedback','Read immutable archived execution/source-review failures, exact image times, model identity and numeric channel inventory. These are historical execution observations, not current-reference approvals.',self.inventory,obj({}),dict(type='object')),
            Tool('read_execution_feedback_window','Read actual archived controls/qpos/qvel/source clock at requested source times. Compare command and actual wrist/finger response using the inspected compiled joint layout; no contact-force or grasp claim is inferred.',self.read_window,obj(dict(times_s=dict(type='array',minItems=1,maxItems=8,items=dict(type='number')),fields=dict(type='array',minItems=1,items=dict(enum=['ctrl','qpos','qvel','time_s','reference_source_time_s'])))),dict(type='object')),
            Tool('request_execution_feedback_images','Reattach selected original/actual-execution comparisons for a named historical failure question. New current-reference views remain separately required after repairs.',self.request,obj(dict(image_handles=dict(type='array',minItems=1,maxItems=15,items=dict(type='string')),question=dict(type='string'))),dict(type='object'))]
