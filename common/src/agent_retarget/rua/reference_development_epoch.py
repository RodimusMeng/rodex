"""Explicit finite new development epoch; previous exhausted ledgers stay immutable."""
from pathlib import Path
import json
from agent_retarget.common import digest

def allocation(receipt,prior_session):
    p=Path(receipt);v=json.loads(p.read_text())
    if (v.get('schema')!='dex-bounded-reference-development-epoch-v1'
            or not 1<=v['cycle']<=v['maximum_cycles'] or v['maximum_cycles']!=5
            or not 1<=v['maximum_logical_rounds']<=32
            or Path(v['prior_session']).resolve()!=Path(prior_session).resolve()):
        raise ValueError('One explicit finite development epoch and exact retained prior stage required')
    for name,h in v['input_sha256'].items():
        if digest(name)!=h:raise ValueError('Prior development evidence changed')
    state=json.loads((Path(prior_session)/'SESSION.json').read_text())
    wait=json.loads(Path(v['prior_wait']).read_text())
    if state['status']=='running' or wait.get('source')!='subprocess.Popen.wait':raise ValueError('Wait for real prior termination')
    if v['maximum_observation_queries']!=v['inherited_observation_queries']+v['new_observation_queries']:
        raise ValueError('Observation allocation must disclose inherited and additional capacity')
    return dict(original_logical_limit=v['maximum_logical_rounds'],completed_logical_rounds=0,
        charged_prior_model_calls=0,remaining_rounds=v['maximum_logical_rounds'],remaining_transport_allowance=2,
        maximum_total_model_calls=v['maximum_logical_rounds']+2,
        prior_epoch_costs_and_calls_retained=True,explicit_new_development_epoch=v['cycle'],
        input_sha256={**v['input_sha256'],str(p.resolve()):digest(p)})
