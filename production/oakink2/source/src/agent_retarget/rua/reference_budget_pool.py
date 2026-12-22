"""Explicit child engineering allocations debit one retained outer reference budget."""
from pathlib import Path
import json
from agent_retarget.common import digest
from .hand_allocation import allocation as original_allocation


def allocation(receipt, prior_session):
    value=json.loads(Path(receipt).read_text())
    if value.get('schema')!='dex-reference-suballocation-pool-v1':raise ValueError('Explicit host suballocation receipt required')
    for p,h in value['input_sha256'].items():
        if digest(p)!=h:raise ValueError('Original budget pool evidence changed')
    parent=Path(value['parent_outer_session']).resolve()
    base=original_allocation(parent);completed=calls=reserved=0;seen=set()
    for row in value['suballocations']:
        session=Path(row['session']).resolve()
        if session in seen or session==parent:raise ValueError('Duplicated or cyclic budget pool debit')
        seen.add(session)
        for name in ('SESSION.json','SESSION_POLICY.json'):
            p=session/name
            if value['input_sha256'].get(str(p))!=digest(p):raise ValueError('Bind each actual child session and policy')
        state=json.loads((session/'SESSION.json').read_text());policy=json.loads((session/'SESSION_POLICY.json').read_text())
        n=len(state['rounds']);used=state['model_calls'];limit=row['maximum_reserved_logical_rounds']
        if (state['stage']!='reference' or type(limit) is not int or limit<1 or policy['max_rounds']!=limit
                or n>limit or type(used) is not int or used<n or state['status']=='running'):
            raise ValueError('Only real terminal bounded child allocations may be debited')
        completed+=n;calls+=used;reserved+=limit
    if Path(prior_session).resolve() not in seen:raise ValueError('Current prior child must remain charged')
    remaining=base['remaining_rounds']-completed
    transport=base['remaining_transport_allowance']-(calls-completed)
    if reserved>base['remaining_rounds'] or remaining<1 or transport<0:
        raise ValueError('Original outer logical or transport budget exhausted')
    return dict(base,completed_logical_rounds=base['completed_logical_rounds']+completed,
        charged_prior_model_calls=base['charged_prior_model_calls']+calls,remaining_rounds=remaining,
        remaining_transport_allowance=transport,
        input_sha256={**base['input_sha256'],**value['input_sha256'],str(Path(receipt).resolve()):digest(receipt)})
