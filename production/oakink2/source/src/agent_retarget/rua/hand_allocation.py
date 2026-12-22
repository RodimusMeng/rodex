"""Cumulative limits across same-reference owner/transport construction carries."""
from pathlib import Path
import json
from agent_retarget.common import digest


def allocation(prior_session, *, extra_rounds=0, extend_if_needed=False):
    if type(extra_rounds) is not int or extra_rounds<0:
        raise ValueError('Explicit nonnegative host round extension required')
    session=Path(prior_session).resolve();seen=set();rounds=calls=0;bindings={};policies=[]
    while True:
        if session in seen:raise ValueError('Cyclic hand construction history')
        seen.add(session)
        state_path=session/'SESSION.json';policy_path=session/'SESSION_POLICY.json'
        state=json.loads(state_path.read_text());policy=json.loads(policy_path.read_text())
        if state['stage']!='reference' or type(state.get('model_calls')) is not int:
            raise ValueError('Actual hand-stage request allocation is required')
        rounds+=len(state['rounds']);calls+=state['model_calls']
        bindings.update({str(p):digest(p) for p in (state_path,policy_path)})
        original = policy['max_rounds']
        active = state.get('active_logical_round_limit', original)
        if active != original:
            extensions = sorted(session.glob('ROUND_EXTENSION_*.json'),
                                key=lambda path: int(path.stem.rsplit('_', 1)[1]))
            if not extensions:
                raise ValueError('A changed hand-stage limit needs its recorded host extension')
            latest = extensions[-1]
            extension = json.loads(latest.read_text())
            start = int(latest.stem.rsplit('_', 1)[1])
            extra = extension.get('additional_rounds')
            if (extension.get('start_round') != start or start > len(state['rounds'])
                    or type(extra) is not int or extra < 1 or start + extra != active):
                raise ValueError('The recorded hand-stage extension does not bind the active round limit')
            bindings[str(latest)] = digest(latest)
        carry_path=session.parent/'CONSTRUCTION_CARRY.json'
        added=0
        if carry_path.is_file():
            carry=json.loads(carry_path.read_text())
            for p,sha in carry['input_sha256'].items():
                if digest(p)!=sha:raise ValueError('Original hand construction changed')
            bindings[str(carry_path)]=digest(carry_path)
            added=carry.get('authorized_additional_rounds',0)
            if type(added) is not int or added<0:
                raise ValueError('Invalid retained host round extension')
            policies.append((original,active,len(state['rounds']),added))
            session=Path(carry['prior_session']).resolve()
        else:
            policies.append((original,active,len(state['rounds']),0))
            carry_path=session.parent/'CONTINUATION.json'
            if not carry_path.is_file():break
            carry=json.loads(carry_path.read_text());parent=Path(carry['parent']).resolve()/'session'
            if digest(parent/'SESSION.json')!=carry['parent_session_sha256']:
                raise ValueError('Original outer reference history changed')
            bindings[str(carry_path)]=digest(carry_path);session=parent
    original_limit=policy['max_rounds']
    logical_limit=original_limit
    consumed=0
    for limit, active_limit, done, added in reversed(policies):
        logical_limit+=added
        if limit!=logical_limit-consumed:raise ValueError('A carried reference allocation was reset or changed')
        logical_limit += active_limit - limit
        consumed+=done
    logical_limit+=extra_rounds
    remaining=logical_limit-rounds
    if remaining == 0 and extend_if_needed:
        from .session import REFINEMENT_ROUND_BATCH
        return allocation(prior_session, extra_rounds=extra_rounds+REFINEMENT_ROUND_BATCH) | {
            'automatic_additional_rounds': REFINEMENT_ROUND_BATCH}
    overhead=calls-rounds
    from .session import continuous_refinement
    if overhead < 0 or (overhead > 2 and not continuous_refinement('reference')):
        raise ValueError('The original hand transport allowance is exhausted or inconsistent')
    if remaining<1:
        raise ValueError('Retained hand review has no rounds left. Record an extension for this same reference before retrying.')
    # Historical transport overhead remains charged. In continuous live
    # refinement it must not consume the next owner's scientific turns, nor
    # replenish transport retry slots on transfer.
    transport_remaining = max(0, 2 - overhead)
    return dict(original_logical_limit=original_limit,active_logical_limit=logical_limit,completed_logical_rounds=rounds,
        charged_prior_model_calls=calls,remaining_rounds=remaining,
        remaining_transport_allowance=transport_remaining,maximum_total_model_calls=calls+remaining+transport_remaining,
        input_sha256=bindings)


def request_guard(allocation, output_session):
    def before_call():
        path=Path(output_session)/'SESSION.json'
        state=json.loads(path.read_text()) if path.is_file() else {}
        from .session import continuous_refinement
        original=allocation['remaining_rounds']
        extension=max(0,state.get('active_logical_round_limit',original)-original) if continuous_refinement('reference') else 0
        if allocation['charged_prior_model_calls']+state.get('model_calls',0)>=allocation['maximum_total_model_calls']+extension:
            raise ValueError('Cumulative hand request allocation exhausted; old failures remain charged')
    return before_call
