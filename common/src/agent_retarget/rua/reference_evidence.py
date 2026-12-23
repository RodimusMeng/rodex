"""Read-only cross-owner access to images already bought by this reference.

A typed repair request must preserve the actual pixels, camera/time metadata
and reference version, not only a diagnosis in a large JSON history. These
views are never a new observation or an approval of changed geometry/motion.
"""
from pathlib import Path
import hashlib,json
from agent_retarget.common import digest,dump
from .program import ToolFeedbackError


def retained_hand_roots(work):
    """Follow sealed hand-construction carries to their actual evidence roots."""
    work=Path(work).resolve()
    visited = []
    evidence_roots = []
    while work not in visited:
        visited.append(work)
        if work not in evidence_roots:
            evidence_roots.append(work)
        carry=work/'CONSTRUCTION_CARRY.json'
        if not carry.is_file():
            break
        state=json.loads(carry.read_text())
        prior=Path(state['prior_session']).resolve()
        ledger=prior/'SESSION.json'
        signature=state['input_sha256'].get(str(ledger))
        if (prior.name!='session' or not signature or not ledger.is_file()
                or digest(ledger)!=signature):
            break
        if live_session := state.get('prior_live_session'):
            live = Path(live_session).resolve()
            live_policy, snapshot_policy = live/'SESSION_POLICY.json', prior/'SESSION_POLICY.json'
            if (live.name == 'session' and live_policy.is_file() and snapshot_policy.is_file()
                    and digest(live_policy) == digest(snapshot_policy) and live.parent not in evidence_roots):
                evidence_roots.append(live.parent)
        work=prior.parent
    return evidence_roots


def retained_native_preview(item):
    """Locate a sealed read-only preview for the exact retained reference."""
    work = item.get('hand_work')
    if not work:
        return None
    from .reference_checkpoints import version
    from .reference_preview import read_prepared

    source = item['adapter']
    key = f'preview_{version(source)[:16]}'
    for root in retained_hand_roots(work):
        receipt = root/'checkpoints'/key/'PREVIEW.json'
        if receipt.is_file():
            return read_prepared(source, receipt)
    return None


class ReferenceEvidence:
    def __init__(self,output,allowed_roots):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.allowed_roots=[Path(p).resolve() for p in allowed_roots]
        if not self.allowed_roots:raise ValueError('Bind the existing case reference roots')
        self.images={};self.selected={};self.witnessed=set();self.requests=0
        state=self.output/'STATE.json'
        if state.exists():
            data=json.loads(state.read_text())
            if not set(data['allowed_roots'])<=set(map(str,self.allowed_roots)):
                raise ValueError('A previously authorized evidence root is missing on restoration')
            self.images=data['images'];self.selected={h:self.images[h] for h in data['selected']}
            self.witnessed=set(data['witnessed']);self.requests=data['requests']
            self.paths(list(self.selected))
    def save(self):
        dump(self.output/'STATE.json',dict(allowed_roots=list(map(str,self.allowed_roots)),
            images={h:dict(path=str(v['path']),record=v['record']) for h,v in self.images.items()},
            selected=list(self.selected),witnessed=sorted(self.witnessed),requests=self.requests))
    def verified_path(self,path):
        p=Path(path).resolve()
        if not any(p.is_relative_to(r) for r in self.allowed_roots):raise ValueError('Retained reference evidence escaped its bound case roots')
        if not p.is_file():raise ValueError('Retained reference evidence is missing')
        return p
    def inventory(self,item):
        from .reference_checkpoints import version
        current=version(item['adapter']);work=Path(item['hand_work']).resolve()
        if not any(work.is_relative_to(root) for root in self.allowed_roots):
            raise ValueError('Retained reference evidence escaped its bound case roots')
        # A hand candidate can finish after the outer owner is initialized.
        # Adopt only that workbench's sealed construction ancestry.
        self.allowed_roots=list(dict.fromkeys([*self.allowed_roots,*retained_hand_roots(work)]))
        index=work/'checkpoints/CHECKPOINTS.json';rows=[]
        def add(path,sha,metadata):
            p=self.verified_path(path)
            if digest(p)!=sha:raise ValueError('Retained reference image changed')
            identity=hashlib.sha256(json.dumps(dict(sha256=sha,metadata=metadata),sort_keys=True).encode()).hexdigest()[:24]
            key='retained_reference_'+identity;row=dict(image_handle=key,image_sha256=sha,**metadata)
            if key in self.images and self.images[key]['record']!=row:raise ValueError('Retained evidence identity collision')
            self.images[key]=dict(path=p,record=row);rows.append(dict(row,current_reference=(row.get('kind')!='reference_event_comparison' or row.get('reference_version')==current)))
        checkpoint=None
        if index.is_file():
            index=self.verified_path(index);checkpoint=json.loads(index.read_text())
            checkpoint_sha256=digest(index)
            for handle,v in checkpoint.get('images',{}).items():
                metadata=dict(kind=v.get('kind','reference_event_comparison'),original_image_handle=handle,reference_version=v['reference_version'],event_id=v.get('event_id'),source_time_s=v.get('source_time_s'),camera_ids=v.get('camera_ids',[]),origin_checkpoint_sha256=checkpoint_sha256,reference_approved=False)
                if pair := v.get('source_camera_pair'):
                    metadata.update(pose_comparison_view='registered_source_camera', source_frame=pair['frame'])
                packet_path=Path(v['path']).parent/'EVIDENCE.json'
                if packet_path.is_file():
                    packet_path=self.verified_path(packet_path);packet=json.loads(packet_path.read_text())
                    if not any(row.get('sha256')==v['sha256'] and Path(row['path']).resolve()==Path(v['path']).resolve() for row in packet['images']):raise ValueError('Image no longer belongs to its native packet')
                    matching=[row for row in packet['measurements'] if row['source_time_s']==v.get('source_time_s')]
                    metadata.update(origin_evidence_sha256=digest(packet_path),native_measurement_times=[{k:row.get(k) for k in ('source_time_s','requested_time_s','robot_reference_time_s','original_frame_index')} for row in matching])
                    angles=[row.get('native_viewpoints') for row in matching]
                    if angles and all(a==angles[0] for a in angles):metadata['native_viewpoints']=angles[0]
                add(v['path'],v['sha256'],metadata)
        for q in sorted((work/'original_detail').glob('query_*/QUERY.json')):
            q=self.verified_path(q)
            for row in json.loads(q.read_text()).get('images',[]):
                path=q.parent/(row.get('file') or f"original_{row['frame_index']:06d}.jpg")
                metadata={k:v for k,v in row.items() if k not in ('image_handle','image_sha256','file')}
                metadata.update(original_image_handle=row['image_handle'],origin_query_sha256=digest(q),reference_approved=False)
                binding=item['adapter'].record.get('additional_original_inputs',{}).get('calibrated_observation_source.json') if hasattr(item['adapter'],'record') else None
                if binding:
                    original_packets=[json.loads(v.read_text()) for v in q.parent.rglob('VIEWS.json')]
                    if original_packets and all(v.get('input_sha256',{}).get(str(binding))==digest(binding) for v in original_packets):
                        metadata['calibration_binding_sha256']=digest(binding)
                add(path,row['image_sha256'],metadata)
        request=item.get('estimate_evidence') or item.get('upstream_repair') or {};mentioned=set(request.get('image_handles',[]))
        rows.sort(key=lambda x:(x['original_image_handle'] not in mentioned,x.get('kind')!='reference_event_comparison',x['image_handle']))
        environment_witnesses=[]
        if request.get('object_ids') and checkpoint:
            from .contact_coordination import read_environment

            plan=checkpoint.get('interaction_plan') or {}
            input_hashes={}
            for event_id,event in plan.get('interactions',{}).items():
                for object_id in sorted(set(event['object_ids']).intersection(request['object_ids'])):
                    for hand in event['hands']:
                        key=hashlib.sha256(json.dumps([current,event_id,hand,object_id,event['times_s']]).encode()).hexdigest()[:20]
                        report_file=work/'checkpoints'/f'coordination_{key}'/'REPORT.json'
                        if not report_file.is_file():
                            continue
                        report_file=self.verified_path(report_file)
                        report=json.loads(report_file.read_text())
                        inputs=report['input_sha256']
                        for path in inputs:
                            if path not in input_hashes:
                                input_hashes[path]=digest(path) if Path(path).is_file() else None
                        if any(input_hashes[path]!=signature for path,signature in inputs.items()):
                            continue
                        measurement_file=report_file.with_name('MEASUREMENTS.npz')
                        if measurement_file.is_file():
                            measurement_file=self.verified_path(measurement_file)
                        if witness := read_environment(report, measurement_file).get('minimum_witness'):
                            environment_witnesses.append(dict(witness,object_id=object_id,event_id=event_id,
                                reference_version=current,report_sha256=digest(report_file)))
        self.save()
        return dict(current_reference_version=current,retained_hand_stage=str(work),owner_diagnosis=request.get('diagnosis'),images=rows,images_received_by_this_agent=[h for h in self.witnessed if h in {r['image_handle'] for r in rows}],new_rendering=False,new_original_camera_queries=0,observation_counters_refunded=False,reference_accepted=False,
            current_environment_witnesses=sorted(environment_witnesses,key=lambda row:row['signed_distance_m'])[:8],
            next_action='Select the useful original/native images with request_retained_reference_views. Native images of another version are historical diagnosis only; any changed reference still needs its current complete target-hand preview and witnessed interaction checks.')
    def request(self,image_handles,question):
        if not question.strip() or not 1<=len(image_handles)<=12 or len(set(image_handles))!=len(image_handles):raise ToolFeedbackError('Choose up to12 distinct inventoried images and the exact geometric/observation question')
        if self.requests>=32:raise ToolFeedbackError('Retained-image request batch exhausted; it does not grant new source or model allowance')
        rows=[]
        for handle in image_handles:
            if handle not in self.images:raise ToolFeedbackError('Inventory the current reference evidence first; arbitrary paths are not capabilities')
            v=self.images[handle];p=self.verified_path(v['path'])
            if digest(p)!=v['record']['image_sha256']:raise ValueError('Retained reference pixels changed before delivery')
            self.selected[handle]=v;rows.append(v['record'])
        dump(self.output/f'REQUEST_{self.requests:03d}.json',dict(question=question,images=rows,source_camera_query_count=0,new_rendering=False,reference_accepted=False));self.requests+=1
        self.save()
        return dict(images=rows,available_next_request=True,new_original_observations=0,new_rendering=False,reference_accepted=False)
    def records(self):return [v['record'] for h,v in self.selected.items() if h not in self.witnessed]
    def paths(self,handles):
        result=[]
        for h in handles:
            v=self.selected[h];p=self.verified_path(v['path'])
            if digest(p)!=v['record']['image_sha256']:raise ValueError('Retained evidence changed before model attachment')
            result.append(p)
        return result
    def mark_received(self,seen):
        for row in seen:
            h=row['image_handle']
            if h in self.selected:
                if row!=self.selected[h]['record']:raise ValueError('Model receipt differs from selected retained evidence')
                self.witnessed.add(h)
        dump(self.output/'RECEIVED_IMAGES.json',dict(handles=sorted(self.witnessed),authority='Model request receipt, never scene/reference approval'))
        self.save()
