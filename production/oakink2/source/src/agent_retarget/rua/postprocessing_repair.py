"""Sealed recovery of graph-only host faults, without rescoring execution."""
import copy
import json
from pathlib import Path
import re
import tempfile

from agent_retarget.rgbd.visual_evidence import digest, write
from .export import case_manifest


def _read(path):return json.loads(Path(path).read_text())


def _same_row(value):return {k:v for k,v in value.items() if k!='input_sha256'}


def record_postprocessing_repair(result_path, graph_path, *, implementation):
    """After real graph reconstruction/publication, seal a narrow repair receipt.

    Does not run a task, change its result, rewrite a process exit or publish it.
    The caller uses the existing batch publisher before this host-only step.
    """
    result_path=Path(result_path).resolve();row=_read(result_path)
    case=Path(row['task_output']).resolve();flow_path=case/'provenance/DATAFLOW.json'
    if not flow_path.exists():flow_path=case/'DATAFLOW.json'
    if result_path!=Path(row['task_result']).resolve() or result_path.parent!=case.parent:
        raise ValueError('Original batch result/case identity differs')
    if row.get('returncode')!=1 or not (row.get('score') or {}).get('complete') or (row.get('metrics') or {}).get('physical_valid') is not True:
        raise ValueError('Graph repair needs a complete physical/scored original computation')
    flow=_read(flow_path)
    if flow['status']=='infrastructure_or_execution_error' or flow.get('error'):
        raise ValueError('Scientific-stage infrastructure faults cannot be hidden by graph recovery')
    log=result_path.parent/'process.log';text=log.read_text();tail=text[text.rfind('Traceback (most recent call last):'):]
    if not all(s in tail for s in ('pipeline.py','write_graph','dataflow.py','program_evidence','FileNotFoundError:')):
        raise ValueError('Only the explicit graph-reader final exception is recoverable')
    match=re.search(r"FileNotFoundError:.*No such file or directory: ['\"]([^'\"]+)['\"]",tail)
    if match is None:raise ValueError('Missing graph exception evidence')
    missing=Path(match.group(1)).resolve()
    if not missing.is_relative_to(case) or missing.name!='RESULT.json' or missing.parent.name!='program':
        raise ValueError('Exception is not a graph read of this case program receipt')
    round_path=missing.parent.parent;session=round_path.parent/'SESSION.json'
    recorded=_read(session)['rounds'];index=int(round_path.name.split('_')[-1])
    if next((r['execution'] for r in recorded if r['round']==index),None)!=_read(missing):
        raise ValueError('Recovered program evidence differs from the original session')
    graph_path=Path(graph_path).resolve();graph=_read(graph_path)
    if not graph_path.is_relative_to(case) or graph.get('evidence_complete') is not True or graph.get('evidence_issues'):
        raise ValueError('Only a complete graph with no evidence issues can recover postprocessing')
    from .dataflow import task_view
    graph_evidence=dict(graph);postprocessing=graph_evidence.pop('postprocessing',None)
    if postprocessing is not None and (
            postprocessing.get('original_dataflow_sha256')!=digest(flow_path)
            or postprocessing.get('original_process_log_sha256')!=digest(log)
            or postprocessing.get('reconstruction_code_sha256')!=digest(implementation)
            or postprocessing.get('scientific_status_unchanged')!=flow['status']
            or postprocessing.get('original_exit_not_rewritten') is not True
            or postprocessing.get('physical_execution_repeated') is not False
            or postprocessing.get('new_model_calls')!=0):
        raise ValueError('Graph reconstruction provenance differs from original task/code')
    if graph_evidence!=task_view(flow,case):raise ValueError('Rebuilt graph differs from actual immutable task evidence')
    sealed=case_manifest(case.parent,case)
    if sealed.get('state')!='sealed' or sealed.get('delivery_complete') is not True:
        raise ValueError('Original publication must independently certify full artifacts')
    exit_path=case/'provenance/PROCESS_EXIT.json';exit_record=_read(exit_path)
    if exit_record.get('returncode')!=row['returncode'] or Path(exit_record['case']).resolve()!=case:
        raise ValueError('Original exit identity differs; it cannot be rewritten')
    evidence={str(p.resolve()):digest(p) for p in (result_path,flow_path,log,missing,session,graph_path,exit_path,Path(implementation))}
    if graph_path.with_suffix('.mmd').is_file():evidence[str(graph_path.with_suffix('.mmd'))]=digest(graph_path.with_suffix('.mmd'))
    for relative in sealed['files']:
        p=case.parent/relative['path'];evidence[str(p.resolve())]=relative['sha256']
    for p,h in row.get('input_sha256',{}).items():
        if digest(p)!=h:raise ValueError('Original archived computation evidence changed')
        evidence[str(Path(p).resolve())]=h
    receipt=dict(schema='dex-rua-postprocessing-repair-v1',kind='complete_graph_read_failure_recovered',
        case=str(case),task_result=str(result_path),source_id=row['source_id'],name=row['name'],
        original_returncode=row['returncode'],algorithm_returncode=0,
        pipeline_status=flow['status'],source_consistent=row['score']['source_consistent'],
        graph=str(graph_path),publication=str(case/'provenance/PUBLICATION.json'),publication_result=str(case/'metrics/RESULT.json'),
        dataflow=str(flow_path),process_exit=str(exit_path),process_log=str(log),recovered_program=str(missing),session=str(session),
        original_exit_preserved=True,scientific_values_modified=False,models_called=False,physics_repeated=False,
        task_success_inferred=False,counts_as_independent_source=False,input_sha256=evidence)
    target=case/'provenance/POSTPROCESSING_REPAIR.json'
    if target.exists():
        if _read(target)!=receipt:raise ValueError('Existing postprocessing recovery identity differs')
    else:write(target,receipt)
    return target


def recover_postprocessing(row):
    """Return this explicit row unchanged unless its sealed repair is valid.

    The raw returncode and task-fidelity failure are retained. Only the host may
    use algorithm_returncode to distinguish a repaired display fault in RSI.
    """
    receipt=Path(row['task_output']).resolve()/'provenance/POSTPROCESSING_REPAIR.json'
    if not receipt.exists():return row,{}
    value=_read(receipt);evidence={str(receipt):digest(receipt),**value.get('input_sha256',{})}
    if any(digest(p)!=h for p,h in evidence.items()):raise ValueError('Postprocessing recovery evidence changed')
    result=Path(row['task_result']).resolve()
    if (value.get('schema')!='dex-rua-postprocessing-repair-v1'
            or value.get('kind')!='complete_graph_read_failure_recovered'
            or value.get('case')!=str(Path(row['task_output']).resolve()) or value.get('task_result')!=str(result)
            or value.get('source_id')!=row['source_id'] or value.get('name')!=row['name']
            or value.get('original_returncode')!=row['returncode'] or value.get('algorithm_returncode')!=0
            or value.get('source_consistent')!=row['score']['source_consistent']
            or value.get('original_exit_preserved') is not True or value.get('scientific_values_modified') is not False
            or value.get('models_called') is not False or value.get('physics_repeated') is not False
            or str(result) not in value['input_sha256'] or _same_row(_read(result))!=_same_row(row)):
        raise ValueError('Postprocessing recovery is not bound to this original row')
    graph=_read(value['graph']);publication_result=_read(value['publication_result'])
    if (graph.get('evidence_complete') is not True or graph.get('evidence_issues')
            or publication_result.get('delivery_complete') is not True
            or publication_result.get('pipeline_status')!=value['pipeline_status']
            or _read(value['dataflow'])['status']!=value['pipeline_status']
            or _read(value['process_exit']).get('returncode')!=row['returncode']
            or str(Path(value['graph']).resolve()) not in value['input_sha256']
            or any(str(Path(value[k]).resolve()) not in value['input_sha256'] for k in
                ('publication','publication_result','dataflow','process_exit','process_log','recovered_program','session'))):
        raise ValueError('Graph recovery lacks complete graph/publication evidence')
    projected=copy.deepcopy(row)
    projected['algorithm_returncode']=0
    projected['postprocessing_repair']=dict(receipt=str(receipt),sha256=digest(receipt),
        original_returncode=row['returncode'],scientific_status_unchanged=True,task_success_inferred=False)
    return projected,evidence


def _cost_context(result_path):
    """Cost repair must describe the original completed, already sealed task."""
    result_path=Path(result_path).resolve();row=_read(result_path)
    case=Path(row['task_output']).resolve();flow=case/'provenance/DATAFLOW.json'
    if (result_path!=Path(row['task_result']).resolve() or result_path.parent!=case.parent
            or (row.get('score') or {}).get('complete') is not True
            or (row.get('metrics') or {}).get('full_source_coverage') is not True):
        raise ValueError('Cost recovery needs this original complete task result')
    original=row.get('cost') or {};value=_read(flow)
    if (original.get('error_type')!='FileNotFoundError' or value.get('cost')!=original
            or value.get('status')!=row.get('status') or value.get('error')
            or original.get('wall_s')!=value.get('end_to_end_wall_s')
            or any(original.get(k) is not None for k in
                   ('speculative_microsteps','executed_microsteps','model_requests'))):
        raise ValueError('Only the original missing-file cost aggregation fault is recoverable')
    ended=case/'provenance/PROCESS_EXIT.json';exit_record=_read(ended)
    if exit_record.get('returncode')!=row['returncode'] or Path(exit_record['case']).resolve()!=case:
        raise ValueError('Cost recovery cannot replace the original process exit')
    sealed=case_manifest(case.parent,case)
    if sealed.get('state')!='sealed' or sealed.get('delivery_complete') is not True:
        raise ValueError('Cost recovery requires actual complete sealed execution artifacts')
    evidence={str(p):digest(p) for p in (result_path,flow,ended)}
    for item in sealed['files']:
        evidence[str((case.parent/item['path']).resolve())]=item['sha256']
    for p,h in row.get('input_sha256',{}).items():
        if digest(p)!=h:raise ValueError('Original task evidence changed before cost recovery')
        evidence[str(Path(p).resolve())]=h
    return row,case,evidence


def record_cost_reconstruction(result_path):
    """Reaggregate existing receipts, never execute a task or rewrite its cost.

    The existing cost collector owns accounting, including offline-repair
    counter scope. Its temporary output is published only when complete.
    """
    from . import cost
    row,case,evidence=_cost_context(result_path)
    target=case/'provenance/COST_RECONSTRUCTION.json'
    if target.exists():
        return stabilize_cost_reconstruction(result_path)
    implementation=_snapshot_cost_implementation(case,Path(cost.__file__).resolve())
    evidence[str(implementation)]=digest(implementation)
    with tempfile.TemporaryDirectory(prefix='rua-cost-reconstruction-') as tmp:
        temporary=Path(tmp)/'COST.json'
        cost.record(case,wall_s=row['cost']['wall_s'],scope='task',output=temporary)
        value=_read(temporary)
    summary=value['summary']
    if (value.get('schema')!='dex-rua-cost-v1' or summary['execution_reports']<1
            or summary.get('request_accounting_complete') is not True
            or summary.get('model_requests')!=summary.get('identified_model_requests')
            or summary['wall_s']!=row['cost']['wall_s']
            or any(type(summary.get(k)) is not int or summary[k]<0 for k in
                   ('speculative_microsteps','executed_microsteps','model_requests'))):
        raise ValueError('Cost receipts remain incomplete; unknown counters cannot be filled with zero')
    for p,h in value['input_sha256'].items():
        if digest(p)!=h:raise ValueError('Cost evidence changed during reconstruction')
        evidence[str(Path(p).resolve())]=h
    if any(digest(p)!=h for p,h in evidence.items()):
        raise ValueError('Original task evidence changed during cost reconstruction')
    reconstructed=case/'provenance/COST_RECONSTRUCTED.json'
    if reconstructed.exists():
        if _read(reconstructed)!=value:raise ValueError('Existing reconstructed cost differs')
    else:write(reconstructed,value)
    evidence[str(reconstructed)]=digest(reconstructed)
    receipt=dict(schema='dex-rua-cost-reconstruction-v1',case=str(case),task_result=row['task_result'],
        name=row['name'],source_id=row['source_id'],original_returncode=row['returncode'],
        original_cost=row['cost'],summary=summary,cost_receipt=str(reconstructed),
        aggregation_implementation=str(implementation),input_sha256=evidence,
        original_result_preserved=True,scientific_values_modified=False,
        physics_repeated=False,models_called=False,counts_as_independent_source=False)
    write(target,receipt)
    return target


def _snapshot_cost_implementation(case, source):
    """Archive the exact collector; history must not depend on mutable code."""
    signature=digest(source)
    target=case/'provenance/infrastructure/cost_aggregation'/signature/'cost.py'
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if digest(target)!=signature:raise ValueError('Cost collector snapshot changed')
    else:
        with target.open('xb') as stream:stream.write(source.read_bytes())
    if digest(target)!=signature:raise ValueError('Cost collector changed while snapshotting')
    return target


def stabilize_cost_reconstruction(result_path):
    """Preserve an older receipt while replacing its mutable code dependency."""
    row=_read(result_path);case=Path(row['task_output']).resolve()
    _,evidence=recover_cost_reconstruction(row)
    original=case/'provenance/COST_RECONSTRUCTION.json'
    stable=case/'provenance/COST_RECONSTRUCTION_STABLE.json'
    if stable.exists():return stable
    value=_read(original);source=Path(value['aggregation_implementation'])
    target=_snapshot_cost_implementation(case,source)
    if target==source:return original
    revised=copy.deepcopy(value)
    revised['aggregation_implementation']=str(target)
    revised['input_sha256'].pop(str(source))
    revised['input_sha256'][str(target)]=digest(target)
    revised['input_sha256'][str(original)]=evidence[str(original)]
    revised['supersedes_implementation_binding']=str(original)
    write(stable,revised)
    recover_cost_reconstruction(row)
    return stable


def recover_cost_reconstruction(row):
    """Apply only a hash-bound host cost supplement, retaining scientific values."""
    case=Path(row['task_output']).resolve();path=case/'provenance/COST_RECONSTRUCTION.json'
    if not path.exists():return row,{}
    stable=path.with_name('COST_RECONSTRUCTION_STABLE.json')
    if stable.exists():path=stable
    receipt=_read(path);evidence={str(path):digest(path),**receipt.get('input_sha256',{})}
    if any(digest(p)!=h for p,h in evidence.items()):
        raise ValueError('Reconstructed cost evidence changed')
    if 'supersedes_implementation_binding' in receipt:
        prior=case/'provenance/COST_RECONSTRUCTION.json';previous=_read(prior)
        expected=copy.deepcopy(previous)
        expected['input_sha256'].pop(previous['aggregation_implementation'])
        expected['aggregation_implementation']=receipt['aggregation_implementation']
        expected['input_sha256'][receipt['aggregation_implementation']]=previous['input_sha256'][previous['aggregation_implementation']]
        expected['input_sha256'][str(prior)]=digest(prior)
        expected['supersedes_implementation_binding']=str(prior)
        if expected!=receipt:raise ValueError('Stable cost receipt changed more than its code binding')
    original,original_case,required=_cost_context(row['task_result'])
    comparable=copy.deepcopy(row)
    for key in ('algorithm_returncode','postprocessing_repair','cost_reconstruction'):
        comparable.pop(key,None)
    # Idempotent host projections may already contain the authenticated summary.
    if comparable.get('cost') not in (original['cost'],receipt.get('summary')):
        raise ValueError('Cost projection differs from original or reconstructed evidence')
    comparable['cost']=original['cost']
    reconstructed=case/'provenance/COST_RECONSTRUCTED.json';value=_read(reconstructed)
    if (receipt.get('schema')!='dex-rua-cost-reconstruction-v1'
            or original_case!=case or _same_row(comparable)!=_same_row(original)
            or receipt.get('case')!=str(case) or receipt.get('task_result')!=original['task_result']
            or receipt.get('name')!=original['name'] or receipt.get('source_id')!=original['source_id']
            or receipt.get('original_returncode')!=original['returncode']
            or receipt.get('original_cost')!=original['cost']
            or receipt.get('summary')!=value.get('summary')
            or receipt.get('cost_receipt')!=str(reconstructed)
            or receipt.get('original_result_preserved') is not True
            or any(receipt.get(k) is not False for k in
                   ('scientific_values_modified','physics_repeated','models_called','counts_as_independent_source'))
            or any(receipt['input_sha256'].get(p)!=h for p,h in
                   {**required,**value['input_sha256'],str(reconstructed):digest(reconstructed)}.items())
            or receipt.get('aggregation_implementation') not in receipt['input_sha256']):
        raise ValueError('Cost reconstruction is not bound to this original complete task')
    projected=copy.deepcopy(row);projected['cost']=value['summary']
    projected['cost_reconstruction']=dict(receipt=str(path),sha256=digest(path),
        original_cost=original['cost'],scientific_values_modified=False)
    return projected,evidence
