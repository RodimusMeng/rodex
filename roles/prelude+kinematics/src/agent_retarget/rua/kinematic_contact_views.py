"""Owner-selected FK camera workbench using the existing contact evidence tools."""
from copy import deepcopy
from pathlib import Path
import numpy as np
from agent_retarget.common import verified_digest
from .contact_observations import ContactObservations
from .round_contact_observation import RoundContactObservation
from .program import Tool, ToolFeedbackError


class KinematicContactViews:
    def __init__(self, operation, adapter, output, candidate):
        self.operation=operation
        self.candidate=candidate
        self.selected='parent'
        self.phase=None
        intervals={key:(float(operation.clock[p['start']]),float(operation.clock[p['end']]))
                   for key,p in operation.phases.items()}
        self.observations=ContactObservations(self.current,Path(output),source_phase_intervals=intervals,
                                              source_adapter=lambda:adapter)
        self.round_plan=RoundContactObservation(operation,self.observations,lambda:(self.phase,None,{}))
        # Recover the last camera focus from the actual existing evidence,
        # not from a host-selected trajectory. The original handoff is untouched.
        for row in reversed(tuple(self.observations.images.values())):
            path=Path(row['prepared'])
            key='parent' if path==candidate('parent') else path.name
            try:
                if candidate(key)==path:
                    self.selected=key;self.phase=row['event_id'];break
            except (ToolFeedbackError,ValueError,OSError):pass

    def current(self):
        directory=self.candidate(self.selected)
        return dict(prepared=str(directory),reference_version=verified_digest(directory/'reference.npz'))

    def focus(self,candidate_id=None,phase_id=None):
        if candidate_id is not None:
            self.candidate(candidate_id)
            self.selected=candidate_id
        if phase_id is not None:
            if phase_id not in self.operation.phases:raise ToolFeedbackError('Choose an original source node.')
            self.phase=phase_id

    def query(self,query,*,assessment=False):
        query=dict(query)
        key=query.get('candidate_id')
        if assessment and key is None:
            handles=[a['handle'] for a in query.get('assessments',[]) if 'handle' in a]
            rows=[self.observations.images[h] for h in handles if h in self.observations.images]
            paths={r['prepared'] for r in rows}
            if len(paths)==1:
                path=Path(next(iter(paths)));key='parent' if path==self.candidate('parent') else path.name
        self.focus(key,query.get('event_id'))
        query['candidate_id']=self.selected
        return query

    def tools(self):
        result=[]
        for old in self.observations.tools():
            schema=deepcopy(old.arguments)
            properties=schema['properties']['query'].setdefault('properties',{})
            properties['candidate_id']=dict(type='string',description='Parent or exact staged FK candidate ID')
            if old.name=='request_operation_contact_images':
                for prop in ('probe_id','execution_source'):properties.pop(prop,None)
                description='Use the same three-scale camera tool on the owner-chosen kinematic FK candidate. Zero simulation steps. '+old.description
                def call(query,old=old):
                    return old.function(self.query(query))
            else:
                description='Assess the actual delivered images of the exact owner-chosen FK candidate. '+old.description
                def call(query,old=old):
                    return old.function(self.query(query,assessment=True))
            result.append(Tool(old.name,description,call,schema,old.returns))
        return result

    def __call__(self,index):
        out=self.round_plan(index)
        if q:=out.get('default_camera_request'):
            q['candidate_id']=self.selected
        card=out.get('multiscale_workbench',{})
        for field in ('routine_245_request','single_registered_request','opposing_sides_request','finger_focus_base'):
            if request:=card.get(field):request['candidate_id']=self.selected
        for field in ('detail_focus_options','single_group_requests'):
            for q in out.get('multiscale_workbench',{}).get(field,{}).values():
                q['candidate_id']=self.selected
        out['candidate_id']=self.selected
        return out

    def records(self):return self.observations.records()
    def path(self,handle):return self.observations.path(handle)
    def received(self,rows):return self.observations.received(rows)
