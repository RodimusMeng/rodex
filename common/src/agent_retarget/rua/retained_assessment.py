"""Read and validate sealed assessments without spending calls or writing a review ledger."""
from pathlib import Path
import hashlib, json, os, re

HISTORICAL_EXTRA_CALLS=5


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


class _RecordedUsage:
    def __init__(self,root,identity):
        self.identity=identity
        self.folder=Path(root)/_digest(identity)
        self.path=self.folder/'LEDGER.json'

    def _read(self):
        try:
            state = json.loads(self.path.read_bytes())
        except FileNotFoundError:
            return dict(schema='dex-source-review-budget-v1',candidate=self.identity,initial_legacy_calls=0,
                        historical_requests=[],historical_reviews=[],requests={},progress={})
        if state['candidate'] != self.identity:
            raise ValueError('Review budget candidate identity changed')
        return state

    @staticmethod
    def _spent(state):
        requests=state['requests'].values()
        named=set(state['historical_requests'])
        named.update(r['request_uid'] for r in requests if r.get('request_uid'))
        return len(named)+sum(not r.get('request_uid') for r in requests)

    @staticmethod
    def _limit(state):
        return max(1,state['initial_legacy_calls'])+HISTORICAL_EXTRA_CALLS

    def check(self,report_path):
        """Check an original and every retained reassessment in the signed chain once."""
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
        # Every historic review must refer to the exact candidate identities, not just a scenario name.
        for path,ids,report in reports:
            values=set(report.get('input_sha256',{}).values())
            required={self.identity[x] for x in ('source_sha256','model_sha256','execution_sha256','protocol_sha256')}
            if self.identity['source_task_sha256']:required.add(self.identity['source_task_sha256'])
            if not required<=values:raise ValueError('Historical reviewer belongs to a different execution or source task')
        state = self._read()
        if not state['requests'] and not state['historical_reviews']:
            state['initial_legacy_calls'] = len(reports[0][1])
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
        spent, maximum = self._spent(state), self._limit(state)
        return dict(candidate=self.identity, ledger=str(self.path), spent=spent, maximum=maximum,
                    remaining=max(0,maximum-spent), historical_reviews=list(state['historical_reviews']))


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
    snapshot=_RecordedUsage(root,identity).check(review_path)
    if snapshot['spent']>snapshot['maximum']:
        raise ValueError('The identical candidate exceeded its independent-review request allocation')
    return snapshot
