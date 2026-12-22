"""Explicit host retries of interface failures; no runner or score selection.

The original full batch stays immutable. A retry is another computation of the
same source, and always replaces its declared row, even when its scores worsen.
"""
import copy
import json
import math
from pathlib import Path
from types import MappingProxyType

from agent_retarget.rgbd.visual_evidence import digest


class BaselineRetries:
    def __init__(self, manifest, plan):
        self.manifest_path=Path(manifest).resolve()
        value=json.loads(self.manifest_path.read_text())
        if value.get('schema')!='dex-rsi-baseline-interface-retries-v1' or value.get('reason')!='public_feedback_delivery_failure':
            raise ValueError('Explicit interface-failure retry manifest required')
        self._hashes={str(self.manifest_path):digest(self.manifest_path)}
        self._declared={str(Path(p).resolve()):h for p,h in value['input_sha256'].items()}
        self._hashes.update(self._declared)
        actual=self._read(value['plan'])
        if actual!=plan or digest(value['plan'])!=value['plan_sha256']:
            raise ValueError('Retry must use the original exact campaign plan')
        self.plan=copy.deepcopy(plan)
        self._read(plan['base_release'])
        all_tasks={(t['name'],t['source_id']):t for t in plan['development']}
        if len(all_tasks)!=len(plan['development']):raise ValueError('Ambiguous development task identities')
        self._rows={}
        for row in value['rows']:
            key=(row['name'],row['source_id'])
            if key not in all_tasks or key in self._rows:raise ValueError('Retry sources must be a unique explicit development subset')
            task=all_tasks[key]
            task_plan=self._read(task['task_plan'])
            reference=self._read(task_plan['reference_plan'])
            self._read(reference['manifest'])
            first=self._result(row['first_result'],key,task_plan)
            session=self._read(row['session'])
            session_path=Path(row['session']).resolve()
            if not session_path.is_relative_to(Path(first['task_output']).resolve()):
                raise ValueError('Failure session belongs to a different case')
            if session.get('status')!='budget_exhausted' or not session.get('rounds'):
                raise ValueError('Only a terminated interface session is eligible')
            # Read real provider outcomes, not model explanations or ready claims.
            optimizations=[];reviews=[]
            for round_ in session['rounds']:
                for call in round_.get('execution',{}).get('tool_calls',[]):
                    feedback=call.get('feedback',{})
                    if feedback.get('ok') is not True:continue
                    if call['name']=='optimize_solution':optimizations.append(feedback['value'])
                    if call['name']=='review_execution':reviews.append(feedback['value'])
            if (len(optimizations)!=1 or len(reviews)!=1 or reviews[0].get('passed') is not True
                    or any(optimizations[0].get(k) is not True for k in ('full_source_coverage','independently_replayed','physical_valid'))
                    or optimizations[0].get('failure') is not None
                    or (first.get('metrics') or {}).get('physical_valid') is not True
                    or first.get('score',{}).get('complete') is not True):
                raise ValueError('Manipulation failure or failing source review is not an interface retry')
            if any(r.get('accepted_by_host') is True for r in session['rounds']):
                raise ValueError('Completed stages cannot be redrawn as interface retries')
            self._rows[key]=dict(row,first=first,task=task,task_plan=task_plan)
        if not self._rows:raise ValueError('At least one explicit interface retry is required')
        self.tasks=[copy.deepcopy(t) for t in plan['development'] if (t['name'],t['source_id']) in self._rows]
        self.retry_output=Path(value['retry_output']).resolve() if value.get('retry_output') else None
        if value.get('retry_input'):
            owner=self._read(value['retry_input'])
            if (owner.get('tasks')!=self.tasks or owner.get('development') is not True
                    or owner.get('experience_sha256')!=digest(plan['base_release'])
                    or Path(owner['experience']).resolve()!=Path(plan['base_release']).resolve()
                    or self.retry_output!=Path(owner['output']).resolve()
                    or owner.get('original_plan_sha256')!=value['plan_sha256']):
                raise ValueError('Retry output or actual owner inputs differ from frozen subset')
        if value.get('isolation'):self._read(value['isolation'])
        self.check()

    @property
    def input_sha256(self):return MappingProxyType(dict(self._hashes))

    def check(self):
        if any(digest(p)!=h for p,h in self._hashes.items()):raise ValueError('Frozen baseline retry evidence changed')

    def _read(self, path):
        path=Path(path).resolve();key=str(path)
        if key not in self._hashes:raise ValueError('Retry reference missing from explicit frozen inputs: '+key)
        if digest(path)!=self._hashes[key]:raise ValueError('Frozen baseline retry evidence changed')
        return json.loads(path.read_text())

    def _result(self, path, identity, original_plan, *, new=False):
        path=Path(path).resolve();key=str(path)
        if new:
            if key in self._hashes and digest(path)!=self._hashes[key]:raise ValueError('Retry result changed after binding')
            self._hashes[key]=digest(path)
        value=self._read(path)
        if (value.get('name'),value.get('source_id'))!=identity:raise ValueError('Result identity differs from retry task')
        for name,signature in value.get('input_sha256',{}).items():
            name=str(Path(name).resolve())
            if (name in self._hashes and self._hashes[name]!=signature) or digest(name)!=signature:
                raise ValueError('Underlying task result evidence changed')
            self._hashes[name]=signature
        if new:
            if not value.get('input_sha256') and not (
                    value.get('status')=='infrastructure_error'
                    and type(value.get('returncode')) is int and value['returncode']!=0
                    and (value.get('score') or {}).get('complete') is False
                    and value.get('metrics') is None and value.get('peer_metrics') is None):
                raise ValueError('Unsealed retry can only record infrastructure failure, never completion')
            self._launch(path.parent,identity,original_plan)
        actual=self._read(path.parent/'PLAN.json')
        expected=dict(original_plan,experience=str(Path(self.plan['base_release']).resolve()))
        if actual!=expected:raise ValueError('Retry changed task, library, reference, seed or budget')
        if Path(value['task_result']).resolve()!=path or Path(value['task_output']).resolve()!=path.parent/'run':
            raise ValueError('Result case or result path differs from its archived identity')
        return value

    def _launch(self, folder, identity, original_plan):
        # Failed batch archival may have no input hash map. It must still have
        # the real host launch and terminal wait receipts, never a made-up row.
        for name in ('PLAN.json','TASK_PROCESS.json','TASK_EXIT.json'):
            path=folder/name
            if not path.is_file():raise ValueError('Invalid retry receipt: real launch and terminal wait are required')
            key=str(path.resolve());observed=digest(path)
            if key in self._hashes and self._hashes[key]!=observed:
                raise ValueError('Frozen retry launch evidence changed')
            self._hashes[key]=observed
        launch=self._read(folder/'TASK_PROCESS.json');ended=self._read(folder/'TASK_EXIT.json')
        if self.retry_output is not None and folder.parent!=self.retry_output:
            raise ValueError('Retry result is outside the explicit original owner batch')
        task=next(t for t in self.tasks if (t['name'],t['source_id'])==identity)
        task_command=launch.get('task_command') or []
        command_tail=['-m','agent_retarget.rua.batch','--task-plan',str(folder/'PLAN.json'),
                      '--output',str(folder/'run'),'--development']
        if (launch.get('source_id')!=identity[1]
                or launch.get('original_plan')!=str(Path(task['task_plan']).resolve())
                or launch.get('original_plan_sha256')!=digest(task['task_plan'])
                or launch.get('library_sha256')!=digest(self.plan['base_release'])
                or launch.get('task_plan_sha256')!=digest(folder/'PLAN.json')
                or type(launch.get('pid')) is not int or launch['pid']<=0
                or task_command[1:]!=command_tail
                or not launch.get('command') or launch['command'][-len(task_command):]!=task_command
                or ended.get('pid')!=launch['pid']
                or ended.get('command')!=launch['command'] or ended.get('task_command')!=task_command
                or ended.get('source') not in ('host_after_process_wait','terminal_lease_after_child_wait') or type(ended.get('returncode')) is not int):
            raise ValueError('Invalid retry receipt: task parameters or launch/wait identity differ')
        if launch.get('host_resources') is not None:
            lease=folder/'GPU_LEASE.json'
            if not lease.is_file():raise ValueError('Invalid retry receipt: missing actual terminal GPU lease')
            self._hashes[str(lease.resolve())]=digest(lease)
        from .batch import _terminal_exit
        _terminal_exit(folder,launch)
        # The archive may fail even after a zero native exit. Keep that failure;
        # its RESULT returncode need not pretend to be the native process code.

    def apply(self, baseline, retryrows):
        self.check()
        expected=[(t['name'],t['source_id']) for t in self.plan['development']]
        if [(r['name'],r['source_id']) for r in baseline]!=expected:
            raise ValueError('Baseline denominator/order differs from frozen development tasks')
        if [(r['name'],r['source_id']) for r in retryrows]!=[(t['name'],t['source_id']) for t in self.tasks]:
            raise ValueError('Retry denominator/order differs from explicit subset')
        retries={(r['name'],r['source_id']):r for r in retryrows}
        output=[]
        for row,key in zip(baseline,expected):
            if key not in retries:
                output.append(copy.deepcopy(row));continue
            bound=self._rows[key]
            first=bound['first']
            if {k:v for k,v in first.items() if k!='input_sha256'}!={k:v for k,v in row.items() if k!='input_sha256'}:
                raise ValueError('Baseline row differs from its content-bound first result')
            retry=retries[key]
            measured=self._result(retry['task_result'],key,bound['task_plan'],new=True)
            if {k:v for k,v in measured.items() if k!='input_sha256'}!={k:v for k,v in retry.items() if k!='input_sha256'}:
                raise ValueError('Retry row differs from its content-bound result')
            value=copy.deepcopy(retry)
            counters=('model_requests','speculative_microsteps','executed_microsteps')
            costs=[first.get('cost') or {},retry.get('cost') or {}]
            totals={k:sum(c[k] for c in costs) if all(type(c.get(k)) in (int,float) for c in costs) else None for k in counters}
            walls=[first.get('wall_s'),retry.get('wall_s')]
            cumulative_wall=sum(walls) if all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in walls) else None
            value['baseline_interface_retry']=dict(reason='public_feedback_delivery_failure',
                first_result=bound['first_result'],first_result_sha256=digest(bound['first_result']),
                retry_result=retry['task_result'],retry_result_sha256=digest(retry['task_result']),
                manifest_sha256=digest(self.manifest_path),selected_by='Explicit interface retry, irrespective of scores',
                counts_as_independent_source=False,first_cost=first.get('cost'),retry_cost=retry.get('cost'),
                first_wall_s=first.get('wall_s'),retry_wall_s=retry.get('wall_s'),
                experiment_total=dict(**totals,cumulative_computation_wall_s=cumulative_wall),
                algorithm_comparison_uses='Retry actual metrics and cost; discarded interface computation is separately retained campaign overhead')
            output.append(value)
        self.check()
        return output
