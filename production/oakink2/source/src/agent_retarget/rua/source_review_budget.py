"""Durable candidate-scoped source-review request limit and progress ledger."""
from pathlib import Path
import fcntl, hashlib, json, os, re
from contextlib import contextmanager

MAX_ADDITIONAL_CALLS=5


class ReviewStop(Exception):
    def __init__(self,status,reason):
        self.status=status;self.reason=reason
        super().__init__(reason)


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def candidate_identity(manifest, candidate, source_card):
    from .perception import digest
    path=Path(candidate)/'execution'
    return dict(source_sha256=digest(manifest),source_task_sha256=source_card['sha256'] if source_card else None,
                model_sha256=digest(path/'model.mjb'),execution_sha256=digest(path/'execution.npz'),
                protocol_sha256=digest(path/'protocol.json'))


def root_for(candidate):
    explicit=os.environ.get('DEX_SOURCE_REVIEW_BUDGET_ROOT')
    if explicit:
        return Path(explicit).resolve()
    work=os.environ.get('DEX_STAGE_GPU_WORK')
    if work:
        return Path(work).resolve()/'releases'/'source_review_budget'
    return Path(candidate).resolve().parent.parent/'source_review_budget'


def legacy_paid_requests(report_path):
    """Read a sealed prior review and its real request identities; do not rerun programs."""
    from .perception import digest
    from .session_continuation import round_folder
    report_path=Path(report_path).resolve(); report=json.loads(report_path.read_bytes())
    session=report_path.parent/'session/SESSION.json'
    if digest(session)!=report['session_sha256']:
        raise ValueError('Historic source review session changed')
    state=json.loads(session.read_bytes())
    if state.get('stage')!='reference.source_review' or type(state.get('model_calls')) is not int:
        raise ValueError('Historic source review has no auditable request count')
    identities=set()
    for rnd in state.get('rounds',[]):
        folder=round_folder(session.parent,rnd['round'])/'model'
        call=folder/'call.json'
        if not call.is_file(): continue
        value=json.loads(call.read_bytes())
        identities.add(value.get('request_uid') or digest(call))
        for error in (folder/'transport').glob('failure_*.json'):
            if error.name.endswith('_stream_events.json'):continue
            row=json.loads(error.read_bytes()).get('original_call',{})
            if row:
                identities.add(row.get('request_uid') or _digest(row))
    if len(identities)>state['model_calls']:
        raise ValueError('Historic reviewer request identities exceed the signed session count')
    if len(identities)<state['model_calls']:
        # A terminated request may have a charged reservation but no completed
        # program. Preserve the conservative spent count without inventing a paid response.
        for i in range(state['model_calls']-len(identities)):
            identities.add('historic-unresolved:'+str(report['session_sha256'])+':'+str(i))
    return identities,report


class CandidateBudget:
    def __init__(self,root,identity):
        self.identity=identity
        self.folder=Path(root)/_digest(identity)
        self.folder.mkdir(parents=True,exist_ok=True)
        self.path=self.folder/'LEDGER.json'

    @contextmanager
    def _locked(self):
        from ..common import atomic_text
        with (self.folder/'ledger.lock').open('a') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            state=json.loads(self.path.read_bytes()) if self.path.exists() else dict(
                schema='dex-source-review-budget-v1',candidate=self.identity,initial_legacy_calls=0,
                historical_requests=[],historical_reviews=[],requests={},progress={})
            if state['candidate']!=self.identity: raise ValueError('Review budget candidate identity changed')
            try:yield state
            finally:atomic_text(self.path,json.dumps(state,sort_keys=True,indent=2)+'\n')

    @staticmethod
    def _spent(state):
        requests=state['requests'].values()
        named=set(state['historical_requests'])
        named.update(r['request_uid'] for r in requests if r.get('request_uid'))
        return len(named)+sum(not r.get('request_uid') for r in requests)

    @staticmethod
    def _limit(state):
        return max(1,state['initial_legacy_calls'])+MAX_ADDITIONAL_CALLS

    def import_history(self,report_path,*,initial_path=None,initial_legacy_baseline=None):
        """Import an original and every retained reassessment in the signed chain once."""
        from .perception import digest
        reports=[]; seen=set()
        def walk(path):
            path=Path(path).resolve()
            if path in seen:return
            seen.add(path)
            ids,report=legacy_paid_requests(path)
            prior=report.get('independent_reassessment')
            if prior:
                p=Path(prior['path']).resolve()
                if digest(p)!=prior['sha256']:raise ValueError('Historical review chain changed')
                walk(p)
            reports.append((path,ids,report))
        walk(report_path)
        if initial_legacy_baseline is not None and (type(initial_legacy_baseline) is not int or initial_legacy_baseline!=1):
            raise ValueError('An explicit modern review baseline can only tighten a legacy allocation to one initial call')
        # Every historic review must refer to the exact candidate identities, not just a scenario name.
        for path,ids,report in reports:
            values=set(report.get('input_sha256',{}).values())
            required={self.identity[x] for x in ('source_sha256','model_sha256','execution_sha256','protocol_sha256')}
            if self.identity['source_task_sha256']:required.add(self.identity['source_task_sha256'])
            if not required<=values:raise ValueError('Historical reviewer belongs to a different execution or source task')
        with self._locked() as state:
            initial=Path(initial_path).resolve() if initial_path else reports[0][0]
            if not state['requests'] and not state['historical_reviews']:
                state['initial_legacy_calls']=len(next(ids for p,ids,r in reports if p==initial))
            if initial_legacy_baseline is not None:
                state['initial_legacy_calls']=min(state['initial_legacy_calls'],initial_legacy_baseline)
            historical=set(state['historical_requests'])
            # For modern reviews already tracked in this ledger, reservations
            # are the authority. Do not count the same session again on import.
            active_sessions={r['session'] for r in state['requests'].values()}
            known={r['path'] for r in state['historical_reviews']}
            already_observed={i for values in state.get('completed_session_requests',{}).values() for i in values}
            for path,ids,report in reports:
                session=str(path.parent/'session')
                if session in active_sessions or str(path) in known:continue
                historical.update(ids-already_observed)
                state['historical_reviews'].append(dict(path=str(path),sha256=digest(path),requests=len(ids)))
                if report.get('passed') is True and report.get('outcome')=='preserved':
                    state['qualified_review']=dict(path=str(path),sha256=digest(path))
            state['historical_requests']=sorted(historical)
        return self.snapshot()

    def complete_session(self,report_path):
        ids,report=legacy_paid_requests(report_path)
        session=str(Path(report_path).resolve().parent/'session')
        required=set(self.identity.values())-{None}
        if not required<=set(report.get('input_sha256',{}).values()):
            raise ValueError('Completed reviewer belongs to a different actual candidate')
        from .session_continuation import round_folder
        state_path=Path(session)/'SESSION.json'
        state_record=json.loads(state_path.read_bytes())
        ordered=[]
        for row in state_record['rounds']:
            model=round_folder(Path(session),row['round'])/'model'
            physical=[]
            for path in (model/'requests').glob('*.json'):
                req=json.loads(path.read_bytes())
                if req.get('request_uid')==path.stem and type(req.get('request_started_at_unix_s')) in (float,int):
                    physical.append((req['request_started_at_unix_s'],path.stem))
            ordered.extend(uid for _,uid in sorted(physical))
        exact=len(ordered)==state_record['model_calls'] and set(ordered)==ids and len(set(ordered))==len(ordered)
        with self._locked() as state:
            records=[r for r in state['requests'].values() if r['session']==session]
            # The original pre-ledger session may have legacy history; separate it
            # from new reservations rather than resetting or charging twice.
            state.setdefault('completed_session_requests',{})[session]=sorted(ids)
            if exact and all(type(r['ordinal']) is int and 0<=r['ordinal']<len(ordered) for r in records):
                # The physical request UID is the same whether seen on resume,
                # in a historic report, or through its pre-dispatch reservation.
                if any(r.get('request_uid',ordered[r['ordinal']])!=ordered[r['ordinal']] for r in records):
                    raise ValueError('A previously reconciled request changed identity')
                for r in records:
                    r['request_uid']=ordered[r['ordinal']]
                state['historical_requests']=sorted(set(state['historical_requests']) | (ids-{r['request_uid'] for r in records}))
            elif len(records)<len(ids):
                represented={x for other,values in state.get('completed_session_requests',{}).items()
                             if other!=session for x in values}
                missing=sorted(ids-represented-set(state['historical_requests']))
                unreserved=max(0,len(ids)-len(records))
                state['historical_requests']=sorted(set(state['historical_requests'])|set(missing[:unreserved]))
            if report.get('passed') is True and report.get('outcome')=='preserved':
                from .perception import digest
                state['qualified_review']=dict(path=str(Path(report_path).resolve()),sha256=digest(report_path))
            if state.get('active_session')==session:
                state['active_session']=None

    def snapshot(self):
        with self._locked() as state:
            return dict(candidate=self.identity,ledger=str(self.path),spent=self._spent(state),
                        maximum=self._limit(state),remaining=max(0,self._limit(state)-self._spent(state)),
                        historical_reviews=list(state['historical_reviews']))

    def reserve(self,session,ordinal,*,progress=None,before=None):
        session=str(Path(session).resolve()); key=_digest([session,ordinal])
        with self._locked() as state:
            # A reservation is a request attempt, not another model answer.
            if key in state['requests']:
                return dict(reused=True,spent=self._spent(state),maximum=self._limit(state))
            owner=state.get('active_session')
            if owner and owner!=session:
                existing=Path(owner)/'SESSION.json'
                existing_status=json.loads(existing.read_bytes()).get('status') if existing.is_file() else None
                if existing_status not in ('stage_complete','budget_exhausted','no_actionable_progress','infrastructure_or_transport_error'):
                    raise ReviewStop('no_actionable_progress','A different reviewer already owns this exact candidate; reuse its active review.')
            if self._spent(state)>=self._limit(state):
                state.setdefault('stops',[]).append(dict(session=session,status='budget_exhausted'))
                raise ReviewStop('budget_exhausted','Same actual candidate has consumed its independent review allocation.')
            if state.get('qualified_review'):
                raise ReviewStop('no_actionable_progress','This exact candidate already has a verified independent positive review.')
            if progress and progress.get('stop') is True:
                state.setdefault('stops',[]).append(dict(session=session,status='no_actionable_progress',progress=progress))
                raise ReviewStop('no_actionable_progress',progress['reason'])
            if before:before()
            state['active_session']=session
            state['requests'][key]=dict(session=session,ordinal=ordinal)
            if progress:state['progress'][key]=progress
            return dict(reused=False,spent=self._spent(state),maximum=self._limit(state))


def review_progress(session):
    """Use actual new evidence, unresolved clauses and host errors, not prose changes."""
    from .session_continuation import round_folder
    path=Path(session); state_file=path/'SESSION.json'
    if not state_file.is_file():return dict(stop=False,reason='initial independent review')
    state=json.loads(state_file.read_bytes()); rounds=state.get('rounds',[])
    if not rounds:return dict(stop=False,reason='initial independent review')
    evidence=set(); resolved=set(); prior_feedback=None; history=[]
    for row in rounds:
        model=round_folder(path,row['round'])/'model'
        call=model/'call.json'; seen_now=set()
        if call.is_file():
            value=json.loads(call.read_bytes())
            seen_now.update('image:'+str(x['sha256']) for x in value.get('evidence_images',[])
                            if x.get('sha256'))
        execution=row.get('execution') or {}
        for tool in execution.get('tool_calls',[]):
            feedback=tool.get('feedback') or {}
            if not feedback.get('ok'):continue
            name=tool.get('name','')
            if not (name.startswith(('inspect_','read_','compare_','observe_'))):continue
            if name in ('read_operation_method','read_case_workbench_method','inspect_case_workspace'):continue
            value=feedback.get('value') or {}
            if isinstance(value,dict) and value.get('evidence_id'):
                seen_now.add('evidence:'+str(value['evidence_id']))
            elif name in ('read_source_operation','read_source_hand_state','inspect_comparison','inspect_comparison_detail',
                         'inspect_execution_contacts','inspect_replay_contact_pairs','observe_case_artifact'):
                seen_now.add('query:'+_digest([name,tool.get('args'),tool.get('kwargs')]))
        new=sorted(seen_now-evidence);evidence.update(seen_now)
        value=execution.get('value') or {}
        if not isinstance(value,dict):value={}
        unresolved=[];this_resolved=set()
        for finding in value.get('findings',[]) or []:
            if finding.get('verdict')!='preserved':
                unresolved.append(str(finding.get('interval_id')))
            for check in finding.get('source_checks',[]) or []:
                ident=str(finding.get('interval_id'))+'/'+str(check.get('check_id'))
                if check.get('verdict')=='preserved':this_resolved.add(ident)
                else:unresolved.append(ident)
        # A new verdict without an actual new observation does not count as evidence progress.
        newly_resolved=sorted(this_resolved-resolved) if new else []
        resolved.update(this_resolved if new else ())
        feedback=str(row.get('host_feedback',''))+' '+str(execution.get('error',''))
        normalized=re.sub(r'\b[a-f0-9]{16,}\b|\bF?\d+(?:\.\d+)?\b','<value>',feedback)
        host_issue=feedback if normalized!=prior_feedback else None
        prior_feedback=normalized
        history.append(dict(round=row['round'],new_evidence=new,newly_resolved=newly_resolved,unresolved=sorted(set(unresolved)),
                            new_host_issue=host_issue,program_ok=bool(execution.get('ok'))))
    last=history[-1]
    # One retry can correct a specific program/host/schema fault without new visual evidence.
    # Two unaccepted rounds with no evidence and the same issue are not useful work.
    stalled=(len(history)>=2 and not last['new_evidence'] and not last['newly_resolved']
             and not last['new_host_issue'] and not history[-2]['new_evidence'])
    return dict(stop=stalled,reason='No new discriminating evidence or changed host issue in two unaccepted review rounds.'
                if stalled else 'Review remaining unresolved clauses using specific evidence or fix current host feedback.',
                **last)


def verify_completed_reassessment(prior_path,review_path,manifest,candidate,source_card):
    """Authenticate the old/final report chain and the actual role programs at publication."""
    from .perception import digest
    from .session_continuation import round_folder
    from .image_delivery import verify_received_images
    from .. import decision_call
    prior_path=Path(prior_path).resolve();review_path=Path(review_path).resolve()
    old=json.loads(prior_path.read_bytes());new=json.loads(review_path.read_bytes())
    prior=new.get('independent_reassessment') or {}
    if Path(prior.get('path','')).resolve()!=prior_path or prior.get('sha256')!=digest(prior_path):
        raise ValueError('The independent reviewer does not bind the original incomplete review.')
    if new.get('status')!='stage_complete' or new.get('passed') is not True or new.get('outcome')!='preserved':
        raise ValueError('Incomplete or violated evidence cannot authorize action publication.')
    identity=candidate_identity(manifest,candidate,source_card)
    required=set(identity.values())-{None}
    paths=[];next_path=review_path
    while next_path not in paths:
        paths.append(next_path)
        report=json.loads(next_path.read_bytes())
        if not required<=set(report.get('input_sha256',{}).values()):
            raise ValueError('Independent review chain changed its actual candidate.')
        prev=report.get('independent_reassessment')
        if not prev:break
        next_path=Path(prev['path']).resolve()
        if digest(next_path)!=prev['sha256']:raise ValueError('Historic independent review changed')
    if prior_path not in paths:raise ValueError('Missing original independent reviewer')
    for path in paths:
        report=json.loads(path.read_bytes());session=path.parent/'session/SESSION.json'
        if digest(session)!=report['session_sha256']:raise ValueError('Historic review session changed')
        state=json.loads(session.read_bytes())
        for row in state.get('rounds',[]):
            folder=round_folder(session.parent,row['round'])
            model=folder/'model';program=folder/'program'
            receipt=json.loads((model/'call.json').read_bytes())
            result=decision_call.audit_provenance(model,receipt)
            verify_received_images(model/'RECEIVED_IMAGES.json')
            actual=json.loads((program/'RESULT.json').read_bytes())
            if actual!=row['execution'] or result['program']!=row['program'] or digest(program/'program.py')!=actual['program_sha256']:
                raise ValueError('A historical independent model/program receipt changed')
    root=root_for(candidate)
    budget=CandidateBudget(root,identity)
    snapshot=budget.import_history(review_path)
    if snapshot['spent']>snapshot['maximum']:
        raise ValueError('The identical candidate exceeded its independent-review request allocation')
    return snapshot
