"""Bounded, lossless-by-reference access to this session's public history.

Full program/tool evidence stays in SESSION.json. This view controls context
size, not scientific trajectories, observations, numerical budgets or scoring.
"""
import hashlib
import json
import re
from copy import deepcopy
from functools import lru_cache

from .program import PUBLIC_JOB_LOG_HINTS, Tool, ToolFeedbackError


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def pointer(parent, key):
    return parent + '/' + str(key).replace('~', '~0').replace('/', '~1')


PAGE_BYTES = 12000
HISTORY_CONTEXT_BYTES = 32000


def allocations(values, budget):
    """Keep small measured branches intact before sharing the remaining space."""
    sizes=[len(encoded(value).encode()) for value in values]
    result=[0]*len(sizes)
    remaining=max(0,budget)
    for position,index in enumerate(sorted(range(len(sizes)),key=sizes.__getitem__)):
        amount=min(sizes[index],remaining//(len(sizes)-position))
        result[index]=amount;remaining-=amount
    return result


def project(value, round_index, path='', budget=12000):
    raw=encoded(value)
    if len(raw.encode()) <= budget or not isinstance(value,(dict,list,str)):
        return value
    ref=dict(round_index=round_index,path=path,sha256=hashlib.sha256(raw.encode()).hexdigest())
    result=dict(history_ref=ref,type=type(value).__name__,length=len(value),
                note='Exact public evidence retained at this history_ref.')
    if isinstance(value,dict):
        keys=list(value)[:24]
        overhead=len(encoded(result).encode())+len(encoded({k:None for k in keys}).encode())+32
        shares=allocations([value[k] for k in keys],budget-overhead)
        fields={}
        for key,share in zip(keys,shares):
            child=project(value[key],round_index,pointer(path,key),share)
            candidate=dict(result,fields={**fields,key:child})
            if len(encoded(candidate).encode())<=budget:fields[key]=child
        if fields:result['fields']=fields
    elif isinstance(value,list):
        # A list reference without any actual elements made numerical tool
        # results look absent. Keep bounded original previews and their exact
        # pointers; do not invent a semantic or statistical summary.
        count=min(3,len(value));items=[]
        overhead=len(encoded(result).encode())+32
        for index,share in enumerate(allocations(value[:count],budget-overhead)):
            child=project(value[index],round_index,pointer(path,index),share)
            candidate=dict(result,preview=[*items,child])
            if len(encoded(candidate).encode())>budget:break
            items.append(child)
        if items:result['preview']=items
    elif isinstance(value,str):
        room=max(0,budget-len(encoded(result).encode())-32)
        candidate=dict(result,preview=value[:min(256,room//4)])
        if len(encoded(candidate).encode())<=budget:result=candidate
    return result


def history_argument_hint(value):
    """Explain how to read a projected argument; never hydrate or replay a call."""
    if not isinstance(value, dict) or value.get('type') not in ('list', 'dict', 'str'):
        return None
    ref = value.get('history_ref')
    if not isinstance(ref, dict) or type(ref.get('round_index')) is not int or not isinstance(ref.get('path'), str):
        return None
    return (f"This is a compact history preview. Fetch the exact value via read_history_evidence("
            f"refs=[{{'round_index':{ref['round_index']},'path':{ref['path']!r}}}]) where available; "
            "in a legacy session use the original windowed reader. Confirm the active candidate before reuse.")


def _compact_duplicate_job_reason(value, calls, round_index):
    """Keep measured output and the owner's prose; replace repeated binding metadata by its job identity."""
    reason=value.get('reason')
    if not isinstance(reason,str):return None
    for call in calls:
        if call.get('name') not in WORKBENCH_JOB_TOOLS:continue
        feedback=call.get('feedback') or {}
        job=feedback.get('value')
        if not feedback.get('ok') or not isinstance(job,dict) or not isinstance(job.get('job'),str):continue
        if not isinstance(job.get('output_tail'),str) or not isinstance(job.get('bindings'),dict) or not job.get('command_output'):continue
        # The program sometimes copies the entire returned Python mapping into
        # reason. Match its exact representation (or an exact truncated suffix)
        # rather than guessing from wording or filtering scientific numbers.
        original=repr(job)
        if len(original)<192:continue
        at=reason.find(original[:192])
        if at<0:continue
        remaining=reason[at:]
        if remaining.startswith(original):
            matched=len(original)
        elif original.startswith(remaining) and len(remaining)>original.find("'bindings':")>=0:
            matched=len(remaining)
        else:continue
        # Omit only known duplicate engineering bindings. The full original
        # reply, stdout, typed control parent, and continuation card remain on
        # the existing job and journal; the compact job feedback also carries
        # its control parent and continue_command. Keep every other field.
        duplicate={'bindings','control_parent','continue_command','editable_source'}
        compact={k:v for k,v in job.items() if k not in duplicate}
        replacement=repr(compact)+' [Original workbench binding metadata retained with this job.]'
        text=reason[:at]+replacement+remaining[matched:]
        ref=dict(round_index=round_index,path='/execution/value/reason',sha256=hashlib.sha256(encoded(reason).encode()).hexdigest())
        candidate=dict(value,reason=text,reason_history_ref=ref)
        if len(encoded(candidate).encode())<=12000 and len(encoded(candidate).encode())<len(encoded(value).encode()):return candidate
    return None


def view(history, *, native_outcome=False):
    """One fixed-size request view, with older details accessible by exact pointer."""
    rows=[]
    remaining=HISTORY_CONTEXT_BYTES-300  # Space for the archive index and list delimiters.
    for i in range(len(history)-1,-1,-1):
        row=history[i]
        execution=row['execution']
        projected=dict(round=row['round'],accepted_by_host=row['accepted_by_host'],
                       host_feedback=project(row['host_feedback'],i,'/host_feedback',550),
                       round_history_ref=dict(round_index=i,path=''))
        if i>=len(history)-2:
            projected['explanation']=project(row['explanation'],i,'/explanation',1200)
            projected['program']=project(row['program'],i,'/program',1800)
            value=execution.get('value')
            value_budget=6500
            # Warm native rounds already retain the prior event and full tool
            # evidence. Keep a moderately sized current decision outcome in
            # that same bounded view, so its actual measurements and next
            # control do not become a 256-character preview plus a read call.
            if native_outcome and i==len(history)-1 and isinstance(value,dict):
                reason=value.get('reason')
                size=len(encoded(value).encode()) if isinstance(reason,str) else 0
                if size>12000:
                    compact=_compact_duplicate_job_reason(value,execution.get('tool_calls',[]),i)
                    if compact is not None:
                        value=compact
                        size=len(encoded(value).encode())
                if size<=12000:value_budget=max(value_budget,size)
            projected['execution']=dict(ok=execution.get('ok'),
                error=project(execution.get('error'),i,'/execution/error',850),
                value=project(value,i,'/execution/value',value_budget),
                tool_call_count=len(execution.get('tool_calls',[])))
        else:
            value=execution.get('value')
            projected['tool_calls']=[call.get('name') for call in execution.get('tool_calls',[]) if call.get('name')]
            if isinstance(value,dict):
                projected['outcome']={key:project(value[key],i,pointer('/execution/value',key),320)
                                      for key in ('state','summary','remaining') if key in value}
        size=len(encoded(projected).encode())+1
        if size>remaining:
            rows.append(dict(archived_rounds=dict(first_index=0,last_index=i),
                             note='Archived rounds retain exact evidence; locate it by reference or tool.'))
            break
        rows.append(projected)
        remaining-=size
    return rows[::-1]


def _measured_probe_feedback(call):
    if call.get('name')!='read_operation_control_probe':
        return None
    fb=call.get('feedback',{})
    v=fb.get('value')
    if not fb.get('ok') or not isinstance(v,dict):
        return None
    if isinstance(v.get('analyses'), list):
        carry = {key:v[key] for key in ('probe_id', 'preflight_id', 'reference_version', 'result_sha256')
                 if key in v}
        rows = []
        peaks_by_object = {}
        for result in v['analyses']:
            row = {key:result[key] for key in ('status', 'kind', 'object_id', 'source_phase',
                                               'window_s', 'observed_samples') if key in result}
            if result.get('kind') == 'support' and 'last' in result:
                for label, key in (('initial', 'first'), ('terminal', 'last')):
                    row[label] = {name:result[key][name] for name in
                                  ('time_s', 'weight_N', 'group_upward_N', 'named_partner_upward_N')}
                row['nonzero_group_extrema'] = {name:bounds for name,bounds in result['group_extrema'].items()
                                               if bounds['min_N'] or bounds['max_N']}
                obj = result.get('object_id')
                if obj and obj not in peaks_by_object and result.get('hand_contact_peaks'):
                    peaks_by_object[obj] = [
                        dict(hand_geom=peak.get('hand_geom'), object_geom=peak.get('object_geom'),
                             time_s=peak.get('strongest', {}).get('source_time_s'),
                             normal_N=peak.get('strongest', {}).get('normal_N'))
                        for peak in result['hand_contact_peaks']]
            elif result.get('kind') == 'palm_relative' and result.get('hands'):
                row['palm_relative'] = {side:dict(last=hand['last']['change_from_first'],
                    greatest_sampled_displacement=hand['peak_displacement']['change_from_first'],
                    greatest_sampled_rotation_deg=hand['maximum_sampled_rotation_deg'])
                    for side,hand in result['hands'].items()}
            if 'note' in result and 'status' in result:
                row['note'] = result['note']
            rows.append(row)
        carry['analyses'] = rows
        if peaks_by_object:
            carry['whole_probe_hand_contact_peaks'] = peaks_by_object
        return dict(ok=True, value=carry)
    if v.get('evidence')!='recorded_real_control_window':
        return None
    carry={k:v[k] for k in ('kind','object_id','source_phase','probe_id','result_sha256','window_s',
                             'observed_samples','simulated_microsteps_this_call') if k in v}
    if mounts:=v.get('workbench_inputs'):
        carry['workbench_inputs']={name:mounts[name] for name in ('result.json','poses.npz','contact_events.npz') if name in mounts}
        # The same parent/configuration handles remain in the original probe
        # receipt. Only the full trace entrance is repeated for each window.
        if 'result.json' in carry['workbench_inputs']:
            carry['workbench_inputs']={'result.json':carry['workbench_inputs']['result.json']}
    if v.get('kind')=='palm_relative' and v.get('hands'):
        carry['palm_relative']={side:dict(
            last=hand['last']['change_from_first'],
            greatest_sampled_displacement=hand['peak_displacement']['change_from_first'],
            greatest_sampled_rotation_deg=hand['maximum_sampled_rotation_deg'])
            for side,hand in v['hands'].items()}
    elif v.get('kind')=='support' and 'last' in v:
        carry['terminal']={k:v['last'][k] for k in ('time_s','weight_N','group_upward_N','named_partner_upward_N')}
    else:
        return None
    return dict(ok=True,value=carry)


WORKBENCH_JOB_TOOLS = {'run_case_command', 'poll_case_command', 'run_case_skill'}


def _workbench_job_feedback(call):
    if call.get('name') not in WORKBENCH_JOB_TOOLS:
        return None
    feedback = call.get('feedback') or {}
    value = feedback.get('value')
    if not feedback.get('ok') or not isinstance(value,dict) or not isinstance(value.get('job'),str):
        return None
    carry = {name:value[name] for name in ('job','status','phase_id','reused_job',
                                          'control_edit_artifact','continue_command','script_error')
             if name in value}
    if parent := value.get('control_parent'):
        carry['control_parent'] = {name:parent[name] for name in ('preflight_id','reference_sha256',
                                          'model_sha256','reset_sha256') if name in parent}
    if isinstance(value.get('measured_anchor_contacts'),dict) and len(encoded(value['measured_anchor_contacts']).encode())<=1400:
        carry['measured_anchor_contacts']=value['measured_anchor_contacts']
    for name in ('control_edit_artifacts','sealed_artifacts'):
        if isinstance(value.get(name), list) and len(value[name]) <= 6:
            carry[name] = value[name]
    if (tail := value.get('output_tail')) and len(encoded(tail).encode()) <= 700:
        carry['output_tail'] = tail
    return dict(ok=True,value=carry)

def draft_workbench_call(v):
    """One public invocation for the in-program result and the next-turn summary."""
    if not v.get('preflight_id'):
        return None
    mounts=v.get('workbench_inputs') or {}
    files=('execution.npz','EXECUTION.json','protocol.json','DRAFT_RESPONSE.npz')
    if v.get('full_source_coverage') and not v.get('failure') and all((mounts.get(k) or {}).get('handle') for k in files):
        first=mounts['execution.npz']['handle']
        if not isinstance(first,str) or not re.fullmatch(r'draft_[0-9a-f]{64}_execution[.]npz',first):
            return None
        if any(mounts[k]['handle'] != first.removesuffix('execution.npz')+k for k in files):
            return None
        code=('import sys, numpy as np; from agent_retarget.rua import probe_trace as pt, joint_control as jc, native_workbench_edits as edits; '
              'p=pt.recorded_draft(sys.argv[1]); m=p["model"]; t=p["time_s"]; u=p["ctrl"].copy(); '
              'print({o: (round(float(e["position_error_m"][-1]*1000),2),round(float(e["rotation_error_deg"][-1]),2)) for o,e in p["gt"]["objects"].items()})')
        start = v.get('hand_loads_from')
        hand = ('Only whole hands recorded here. Use p["forces"][oid]["right"] or ["left"]. '
                if start is None or start >= v.get('control_frames', 0) else
                'p["hand_loads"][oid][body][:,0] normal N, [:,1:7] world force/COM torque at endpoints'
                + (f' from frame {start}, earlier NaN. ' if start else '. '))
        return dict(tool='run_case_command',arguments=dict(control_reference=v['preflight_id'],
            argv=['python','-c',code,'/inputs/'+mounts['execution.npz']['handle']],code_files=[],
            wait_s=20,reason=hand+'For collider placement use pt.native_body_goal(p, oid). GT in p["gt"] is in released-object coordinates. Carry r=jc.guide_grip(p,oid,side=side,window=span,gain=.1,max_move_m=.006,blend_s=.25). For a moving receiver use jc.guide_relative_grip(p,oid,receiver,...,rotation_gain=.2,max_rotation_rad=.08). Export with control_output and edits.write_applied_edits(inputs,output,phase_ids,**r). reuse_job + input_updates keeps the replay.'))
    return None


def _control_receipt(call, feedback):
    """Keep actionable measurements in the existing capped view. Never re-integrate or adopt."""
    name = call.get('name')
    v = feedback.get('value')
    if not feedback.get('ok') or not isinstance(v,dict) or not v.get('preflight_id'):
        return
    if name == 'run_operation_trial':
        name = {'explore_full':'run_operation_draft_diagnostic',
                'explore_window':'probe_operation_control_window'}.get(v.get('replay_purpose'))
    def take(row, *fields):
        return {k:row[k] for k in fields if isinstance(row,dict) and k in row}
    r = take(v,'preflight_id','reference_version','first_physical_limit','status','reused')
    if name == 'run_operation_draft_diagnostic':
        r.update(take(v,'new_solver_microsteps','full_source_coverage','failure_source_window_s'))
        if v.get('failure'):
            r['failure'] = v['failure'] if len(encoded(v['failure'])) < 300 else True
        prefix = v.get('protected_control_prefix') or {}
        limit = v.get('first_physical_limit') or {}
        span = limit.get('source_window_s')
        if prefix:
            r['protected_control_prefix'] = take(prefix, 'through_s','retained_samples')
            if span and span[-1] <= prefix['through_s']:
                r['limit_inside_protected_prefix'] = True
        if v.get('short_control_option'):
            r['short_control_option'] = take(v['short_control_option'],'tool','arguments')
        for key in ('observation','object_summary'):
            if not v.get(key):
                continue
            r[key] = take(v[key],'phase_id','window_s','object_id','relative_to','samples',
                          'status','sample_time_s','mean_gt_mm_deg','first_hand_contact_loss_s','loaded_at_end',
                          'peak_reference_offset_m','peak_reference_offset_time_s')
            if key == 'observation':
                r[key]['last'] = take(v[key].get('last'),'time_s','position_m','loaded_by','object_minus_receiver_world_m')
        if not v.get('terminal_gt') or v.get('parent_terminal'):
            r.update(take(v,'terminal_position_error_m','parent_terminal'))
        if command := draft_workbench_call(v):
            r['recorded_python'] = command
        if v.get('object_position_error_m'):
            r['object_position_error_m'] = take(v['object_position_error_m'],'mean','maximum')
        trace = v.get('terminal_gt')
        if isinstance(trace,dict):
            terminal = take(trace,'status','source_terminal_s','measured_source_window_s')
            def errors(pair):
                result = {}
                for kind in ('position','rotation'):
                    error = pair.get(kind) or {}
                    if 'terminal_error' in error:
                        result[kind] = take(error,'terminal_error')
                        crossing = error.get('terminal_persistent_crossing') or {}
                        if crossing:
                            result[kind]['persistent_from_s'] = crossing.get('source_time_s')
                return result
            objects = {k:errors(z) for k,z in (trace.get('terminal_by_object') or {}).items()}
            pairs = [dict(take(z,'primary_object_id','reference_object_id'),**errors(z))
                     for z in trace.get('terminal_by_relative_pair') or ()]
            numbers = dict(terminal_by_object=objects,terminal_by_relative_pair=pairs)
            if len(encoded(numbers).encode()) <= 2200:
                terminal.update(numbers)
            else:
                terminal.update(take(trace,'detail_call'))
            r['terminal_gt'] = terminal
    elif name == 'probe_operation_control_window' and v.get('probe_id'):
        r.update(take(v,'probe_id','target','window_s','simulated_microsteps_this_call'))
        actions = v.get('probe_actions') or {}
        if 'keep_exact_controls' in actions:
            r['probe_actions'] = take(actions,'keep_exact_controls')
        r['last'] = take(v.get('last'),'time_s','position_m','quaternion_wxyz')
        phase = ((v.get('experiment') or {}).get('identity') or {}).get('source_phase')
        if phase:
            r['phase_id'] = phase
        r.update(take(v,'limit_coverage_s','restored_prefix_controls'))
        if actions.get('recorded_python'):r['recorded_python']=actions['recorded_python']
        nodes = (v.get('source_effects') or {}).get('nodes') or {}
        for pid,node in nodes.items():
            target = (node.get('objects') or {}).get(v.get('target'))
            if node.get('matched_parent'):r.setdefault('same_clock_parent',{})[pid]=node['matched_parent']
            related=node.get('relative_errors') or {}
            if related:r.setdefault('relative_end',{})[pid]={name:{key:val['last'] for key,val in item.items() if 'last' in val} for name,item in related.items() if v.get('target') in name}
            if target:
                r.setdefault('measured_gt',{})[pid] = dict(window_s=node.get('window_s'),
                    **{k:take(target[k],'first','last','peak') for k in ('position_m','rotation_deg') if k in target})
    elif name == 'stage_operation_control_probe':
        r.update(take(v,'candidate_reference_version'))
        r['from_probe'] = take(call.get('kwargs'),'preflight_id','phase_id','probe_id')
    else:
        return
    return dict(ok=True,value=r)


def _contact_image_targets_feedback(call, index, path):
    if call.get('name') != 'request_operation_contact_images':
        return None
    feedback = call.get('feedback') or {}
    value = feedback.get('value')
    if (not feedback.get('ok') or not isinstance(value, dict)
            or value.get('status') != 'choose_targets'
            or value.get('images_attached_next_request') is not False or value.get('candidates') != []):
        return None
    carry = {name: value[name] for name in ('status', 'event_id', 'missing', 'geometry_choices',
                                           'execution_source', 'pose_archive_sha256', 'candidate_state_basis',
                                           'view_mode', 'candidates', 'images_attached_next_request', 'next')
             if name in value}
    if 'geometry_choices' in carry:
        carry['geometry_choices'] = project(carry['geometry_choices'], index, path+'/value/geometry_choices', 3400)
    carry['repair_hint'] = ('No images were generated or queued by this request. Choose the named target_geometries '
                            'for each missing group and times within the named source event before retrying this '
                            'same saved execution. A catalogue read does not generate them.')
    return dict(ok=True, value=carry)


def _command_action(call, feedback, share):
    # Keep a small actionable receipt when the generic projector would lose
    # the exception, accepted reference handle or measurement. Complete records
    # still live behind the original_feedback_ref of this same call.
    if call.get('name') not in ('run_case_command','poll_case_command','run_case_skill'):
        return
    if feedback.get('ok') is False and isinstance(feedback.get('error'),str):
        if len(encoded(feedback).encode())<=990:
            return feedback
        return
    row=feedback.get('value')
    if feedback.get('ok') is not True or not isinstance(row,dict) or not isinstance(row.get('job'),str):
        return
    # A normal small response must never lose useful detail.
    if not any(row.get(field) for field in ('script_error','stage_arguments','measurement','command_output')):
        return
    if len(encoded(feedback).encode())<=share:
        return feedback
    keys=('job','status','exit_code','error','script_error','phase_id','kinematic_candidate',
          'stage_arguments','measurement','citation','continue_arguments')
    result=dict(ok=True,value={k:row[k]for k in keys if k in row})
    if len(encoded(result).encode())>max(share,990):
        return
    for field in ('control_edit_artifact','continue_command','measured_anchor_contacts','sealed_artifacts','output_tail'):
        if field in row and len(encoded(row[field]).encode())<share:
            trial=dict(result['value'])
            trial[field]=row[field]
            if len(encoded(trial).encode())+24<=share:
                result['value']=trial
    return result



def _copy_submitted_source(row, target, job):
    ref=row.get('read_source')
    if not isinstance(ref,dict) or ref.get('job')!=job or not isinstance(target,dict):return
    path,sig=ref.get('path'),ref.get('expected_sha256')
    if (isinstance(sig,str) and re.fullmatch('[a-f0-9]{64}',sig) and isinstance(path,str)
        and re.fullmatch(r'/code/[A-Za-z0-9_][A-Za-z0-9_.-]{0,116}\.py|/job/argv/[1-9][0-9]{0,2}',path)):
        target['read_source']=dict(job=job,path=path,expected_sha256=sig)

def _restore_command_links(call, feedback, item):
    # Restore only fixed public read handles minted by the worker. Do not
    # whitelist paths in arbitrary stdout, tracebacks or argument dictionaries.
    if call.get('name')=='read_case_file' and feedback.get('ok') is False:
        error, saved = feedback.get('error'), item.get('feedback')
        if (isinstance(error,str) and error.removeprefix('ToolFeedbackError: ') in PUBLIC_JOB_LOG_HINTS
                and isinstance(saved,dict) and isinstance(saved.get('error'),str)):
            saved['error'] = error
        return
    if call.get('name')=='read_case_file' and feedback.get('ok') is True:
        # A returned path in stdout can never authorize a read. Only the
        # canonical argv slot of this exact submitted job carries a source link.
        src=feedback.get('value')
        kwargs=call.get('kwargs') or {}
        args=call.get('args') or ()
        if not isinstance(src,dict) or not isinstance(kwargs,dict) or not isinstance(args,(list,tuple)):return
        job=kwargs.get('job')
        path=kwargs.get('path') or (args[0] if args else None)
        if not isinstance(path,str):return
        if (path in ('/job/output.log','stdout','stdout.txt','/stdout','/stdout.txt',
                     '/job/stdout','/job/stdout.txt','/result/stdout','/result/stdout.txt')
                and src.get('path')=='/job/output.log'):
            owner=kwargs.get('job',args[3] if len(args)>3 else None)
            saved=item.get('feedback')
            if (not isinstance(owner,str) or not re.fullmatch('[0-9a-f]{24}',owner)
                    or not isinstance(src.get('sha256'),str) or not re.fullmatch('[0-9a-f]{64}',src['sha256'])
                    or not isinstance(saved,dict) or not isinstance(saved.get('value'),dict)):
                return
            # Only repair typed page coordinates, never user text or arbitrary paths.
            page=saved['value']
            if page.get('path')=='<private-artifact>':
                page['path']='/job/output.log'
            original, projected = src.get('next_page'), page.get('next_page')
            if (isinstance(original,dict) and isinstance(projected,dict)
                    and original.get('job')==projected.get('job')==owner
                    and original.get('path')=='/job/output.log' and projected.get('path')=='<private-artifact>'):
                projected['path']='/job/output.log'
            return
        m=re.fullmatch(r'/job/(?:([a-f0-9]{24})/)?argv/([1-9][0-9]{0,2})',path)
        if not m or (m[1] and job not in (None,m[1])):return
        job=job or m[1]
        if not isinstance(job,str) or not re.fullmatch('[0-9a-f]{24}',job) or src.get('path')!='/job/argv/'+m[2]:return
        if not isinstance(src.get('sha256'),str) or not re.fullmatch('[0-9a-f]{64}',src['sha256']):return
        text=item.get('feedback')
        if isinstance(text,dict):_copy_submitted_source(src,text.get('value'),job)
        return
    if call.get('name') not in ('run_case_command', 'poll_case_command', 'run_case_skill'):
        return
    row = feedback.get('value')
    if feedback.get('ok') is not True or not isinstance(row, dict):
        return
    job = row.get('job')
    if not isinstance(job, str) or not re.fullmatch('[a-f0-9]{24}', job):
        return
    saved = item['feedback']
    carry = saved.get('value') if isinstance(saved, dict) else None
    if not isinstance(carry, dict) or carry.get('job') != job:
        return
    log = row.get('command_output')
    if isinstance(log, dict) and log.get('job') == job and log.get('path') == '/job/output.log':
        carry['command_output'] = dict(job=job, path='/job/output.log',
                                       **{k:log[k] for k in ('bytes','tail_offset_bytes')
                                          if type(log.get(k)) is int and 0 <= log[k] < (1 << 63)})
    _copy_submitted_source(row,carry,job)
    error = row.get('script_error')
    if not isinstance(error,dict) or not isinstance(carry.get('script_error'),dict):
        return
    for key in ('read_source','read_request'):
        ref = error.get(key)
        if not isinstance(ref,dict) or ref.get('job') != job:
            continue
        path, sig = ref.get('path'), ref.get('expected_sha256')
        if (isinstance(sig,str) and re.fullmatch('[a-f0-9]{64}',sig) and isinstance(path,str)
                and re.fullmatch(r'/code/[A-Za-z0-9_][A-Za-z0-9_.-]{0,190}\.(?:py|json)|/job/argv/[1-9][0-9]{0,2}',path)):
            carry['script_error'][key] = dict(job=job,path=path,expected_sha256=sig)


def _source_citation_feedback(call, feedback):
    """Surface the original owner's exact choices, never invent a judgment or selected frame."""
    name=call.get('name')
    if name not in ('read_operation_trial_review','record_operation_source_assessment',
                    'assess_operation_contact_images'):
        return
    if feedback.get('ok') is False and isinstance(feedback.get('error'),str):
        error=feedback['error']
        return dict(ok=False,error=error if len(error)<=760 else error[:760]+'…')
    if name!='read_operation_trial_review' or feedback.get('ok') is not True:return
    v=feedback.get('value')
    if not isinstance(v,dict) or v.get('scope')!='owner_source_citations':return
    if not v.get('preflight_id') or not v.get('phase_id') or not v.get('assessment_arguments'):return
    choices={}
    for check in v.get('checks') or ():
        if not isinstance(check,dict) or not isinstance(check.get('check_id'),str):return
        rows=check.get('eligible_received')
        if not isinstance(rows,list):return
        choices[check['check_id']]=[r['frame'] for r in rows if isinstance(r,dict) and type(r.get('frame')) is int]
    if not choices or not isinstance(v.get('measurements'),dict):return
    value=dict(preflight_id=v['preflight_id'],phase_id=v['phase_id'],measurement_scope=v.get('measurement_scope'),
               citation_choices=choices,available_measurement_names=list(v['measurements']))
    if len(encoded(value).encode())<=1500:return dict(ok=True,value=value)


def recent_tool_feedback(history, budget=24000, maximum=24, *, exclude_history=False, retain_probe_readback=False):
    """Expose bounded original tool results, each still linked to its full trace.

    This is an extract, not a new observation: numerical values and page content
    come directly from prior public tool feedback. No host file capability is
    added. Keep the latest results in source order so page reads are adjacent.
    """
    distinct={}
    for index in range(len(history)-1,-1,-1):
        calls=history[index].get('execution',{}).get('tool_calls',[])
        for number in range(len(calls)-1,-1,-1):
            call=calls[number]
            if exclude_history and (call.get('name') == 'read_history' or
                                   (retain_probe_readback and call.get('name')=='read_history_evidence')):
                continue  # Opened pages have their own exact coordinates below.
            feedback=call.get('feedback')
            if not isinstance(feedback,dict):
                continue
            value=feedback.get('value') or {}
            # Keep latest measurement per probe/object/kind; precise history remains indexed.
            # The durable raw handle is supplied by the probe receipt.
            if retain_probe_readback and call.get('name')=='read_operation_control_probe' and isinstance(value,dict) and value.get('workbench_inputs'):
                query = (call.get('kwargs') or {}).get('analyses')
                identity = ['probe', value.get('probe_id'), value.get('result_sha256'),
                            value.get('object_id'), value.get('kind'), value.get('window_s'), query]
                key = hashlib.sha256(encoded(identity).encode()).digest()
            elif retain_probe_readback and _workbench_job_feedback(call) is not None:
                key = ('workbench_job', value['job'])
            else:
                key=hashlib.sha256(encoded([call.get('name'),call.get('args'),call.get('kwargs'),feedback]).encode()).digest()
            distinct.setdefault(key,(index,number,call,feedback))
            if len(distinct)>=maximum:
                break
        if len(distinct)>=maximum:
            break
    selected=list(reversed(distinct.values()))
    if not selected:return []
    # Reserve space for names and exact original pointers before allocating
    # measured feedback; complete small numerical branches survive intact.
    shares=allocations([x[3] for x in selected],max(0,budget-400*len(selected)))
    def redact(value, in_ref=False):
        if isinstance(value,dict):
            return {('<private-artifact-key>' if isinstance(k,str) and k.startswith('/') and not in_ref else k):redact(v,in_ref or k=='history_ref') for k,v in value.items()}
        if isinstance(value,list):return [redact(v,in_ref) for v in value]
        if isinstance(value,str) and not in_ref:
            value=re.sub(r'(?<![\w])/[A-Za-z0-9_.~-]+[^\s]*', '<private-artifact>', value)
            value=re.sub(r'[A-Za-z]:\\[^\s]+', '<private-artifact>', value)
        return value
    candidates=[]
    # Retain current distinct actual read-only measurements first, not
    # old full receipts. A cropped summary must still expose the usable result.
    latest_measured={id(call):v for _,_,call,_ in selected
                     if retain_probe_readback and (v:=_measured_probe_feedback(call)) is not None}
    # Keep distinct recent measured windows rather than collapsing to one
    # result per probe/object. The complete trace is still a single mount.
    latest_measured=dict(list(latest_measured.items())[-8:])
    latest_jobs = {id(call):v for _,_,call,_ in selected
                   if retain_probe_readback and (v:=_workbench_job_feedback(call)) is not None}
    latest_jobs = dict(list(latest_jobs.items())[-6:])
    newer_evidence_tools = {'prepare_operation_trial','extend_operation_preflight','select_operation_trial_parent',
                            'stage_operation_control_probe','run_operation_draft_diagnostic','run_operation_trial',
                            'probe_operation_control_window','record_operation_source_assessment','read_source_object_gt',
                            'read_operation_trial_review','inspect_registered_source_view','inspect_source_operation_frames',
                            'request_stage_images'}
    latest_contact = next((call for index,_,call,fb in reversed(selected) if index >= len(history)-4 and
                           (call.get('name') == 'request_operation_contact_images' or
                            (fb.get('ok') and call.get('name') in newer_evidence_tools))), None)
    for (index,number,call,feedback),share in zip(selected,shares):
        path=f'/execution/tool_calls/{number}/feedback'
        control = _control_receipt(call, feedback) if index == len(history)-1 else None
        review = _source_citation_feedback(call, feedback) if retain_probe_readback and index==len(history)-1 else None
        image_targets = _contact_image_targets_feedback(call,index,path) if call is latest_contact else None
        item=dict(round_index=index,tool=call.get('name'),
                  original_feedback_ref=dict(round_index=index,path=path),
                  feedback=redact(image_targets or control or review or latest_measured.get(id(call)) or latest_jobs.get(id(call))
                                  or _command_action(call,feedback,share) or project(feedback,index,path,share)))
        # Preserve just the public Workbench mount in a generated invocation.
        # Feedback, logs and arbitrary absolute paths stay redacted as before.
        if control:
            card=control['value'].get('recorded_python') or {}
            argv=(card.get('arguments') or {}).get('argv')
            if (card.get('tool')=='run_case_command' and isinstance(argv,list)
                    and len(argv)==4 and argv[:2]==['python','-c'] and isinstance(argv[3],str)
                    and re.fullmatch(r'/inputs/(?:draft_[a-f0-9]{64}_execution[.]npz|probe_[a-f0-9]{20}_[a-f0-9]{64}_result[.]json)',argv[3])):
                item['feedback']['value']['recorded_python']['arguments']['argv'][3]=argv[3]
        _restore_command_links(call, feedback, item)
        arguments = {
            field: dict(round_index=index, path=f'/execution/tool_calls/{number}/{field}')
            for field in ('args', 'kwargs') if call.get(field)
        }
        if arguments:
            item['original_argument_refs'] = arguments
            # Small actual invocation parameters can be reused immediately.
            # Large code/arrays stay exact in the original job/history.
            invocation={k:call[k] for k in arguments}
            packed=encoded(invocation)
            if ((index>=len(history)-2 or image_targets) and len(packed.encode())<=1100
                    and not re.search(r'(?<![\w])/(?:mnt|Users|home|tmp)/',packed)):
                item['original_arguments']=invocation
        if call.get('name')=='read_history':
            # Calls' pagination coordinates are public, but arbitrary tool
            # arguments and provider-local identifiers are not copied here.
            args=call.get('args',[]);kwargs=call.get('kwargs',{})
            item['history_page']={k:v for k,v in kwargs.items() if k in ('round_index','path','offset','limit')}
            if args:item['history_page']['positional']=args[:4]
        priority = 4 if image_targets else 3 if control or (review and not review.get('ok')) else 2 if id(call) in latest_measured else 1 if id(call) in latest_jobs or review else 0
        candidates.append((index,number,priority,item))
    chosen=[];used=2
    # Reserve the actual recent measured windows rather than allowing long
    # older receipts to consume the budget before the latest values arrive.
    shown_fields={}
    citation_hint = ('In read_operation_trial_review(..., evidence=True) use r["assessment_arguments"]["assessments"][0]. '
                     'Keep measurement_scope and check_id. Choose a received frame, supply your phase/check verdict and basis. '
                     'Use r["measurements"] keys only. For continue a single unresolved visual check can cite measurements=[].')
    for priority in (4,3,2,1,0):
        for index,number,kind,item in reversed(candidates):
            if kind!=priority:continue
            field_key=None
            if item['tool']=='read_operation_trial_review' and index==len(history)-1:
                v=item['feedback'].get('value')
                if isinstance(v,dict) and v.get('citation_choices') and all(k in v for k in ('preflight_id','measurement_scope','available_measurement_names')):
                    args=(item.get('original_arguments') or {}).get('kwargs',{})
                    if not isinstance(args,dict):args={}
                    # Resolved aliases can differ from the original input. Preserve those identities.
                    field_key=encoded([v['preflight_id'],v['measurement_scope'],v['available_measurement_names']])
                    for key in ('preflight_id','phase_id','measurement_scope'):
                        if key in args and args[key]==v[key]:v.pop(key)
                    if field_key in shown_fields:
                        v['same_field_names_as_phase']=shown_fields[field_key]
                        del v['available_measurement_names']
                    if citation_hint:item['use']=citation_hint
            size=len(encoded(item).encode())+1
            if used+size<=budget:
                if field_key is not None:
                    shown_fields.setdefault(field_key,v.get('phase_id') or args.get('phase_id'))
                    citation_hint=None
                chosen.append((index,number,item));used+=size
    return [item for _,_,item in sorted(chosen,key=lambda r:(r[0],r[1]))]


def recently_opened_pages(history, *, budget=6000, maximum=4):
    """Return last useful exact pages next to the current decision, not nested calls."""
    rows, known = [], set()
    remaining = budget - 2
    defaults = dict(path='', offset=0, limit=256)
    for record in reversed(history[-24:]):
        for call in reversed(record.get('execution', {}).get('tool_calls', ())):
            fb = call.get('feedback') or {}
            page = fb.get('value')
            tool=call.get('name')
            if tool not in ('read_history','read_history_evidence') or not fb.get('ok') or not isinstance(page, dict) or page.get('found') is False:
                continue
            if tool=='read_history_evidence':
                args=call.get('args') or ()
                kw=call.get('kwargs') or {}
                request=kw or (args[0] if len(args)==1 and isinstance(args[0],dict) else {'positional':list(args)})
                key=encoded([tool,request])
                if key in known:continue
                known.add(key)
                entry=dict(tool=tool,request=request)
                packed=encoded(dict(entry,value=page))
                if not re.search(r'(?<![\w])/(?:mnt|Users|home|tmp)/',packed) and len(packed.encode())+1<=remaining:
                    entry['value']=page
                else:
                    entry['value_omitted']='Exact archive refs only; reopen if this evidence is needed.'
                size=len(encoded(entry).encode())+1
                if size<=remaining:
                    rows.append(entry); remaining-=size
                if len(rows)>=maximum:return rows[::-1]
                continue
            params = call.get('args') or ()
            pos = (params[0] if len(params)==1 and isinstance(params[0],dict)
                   else dict(zip(('round_index','path','offset','limit'), params)))
            request = defaults | pos | (call.get('kwargs') or {})
            request = {k: request[k] for k in ('round_index','path','offset','limit') if k in request}
            if type(request.get('round_index')) is not int:
                continue
            key = encoded({k: request[k] for k in ('round_index','path','offset','limit')})
            if key in known:
                continue
            known.add(key)
            entry = dict(request=request,next_offset=page.get('next_offset'),total=page.get('total'))
            # Expose original numeric, command or text output only when it
            # fits; larger pages retain their exact original request.
            candidate = dict(entry,value=page.get('value'))
            packed = encoded(candidate)
            safe = not re.search(r'(?<![\w])/(?:mnt|Users|home|tmp)/',packed)
            if safe and len(packed.encode()) + 1 <= remaining:
                entry = candidate
            else:
                entry['value_omitted'] = 'Use the exact original page only if needed.'
            size = len(encoded(entry).encode()) + 1
            if size <= remaining:
                rows.append(entry)
                remaining -= size
            if len(rows) >= maximum:
                return rows[::-1]
    return rows[::-1]


def failure_cause(error):
    """Keep stable categories for known remediable failures."""
    checks = (
        ('within one original frame', 'source_frame_alignment'),
        ('needs a current three-groups-of-five contact assessment', 'contact_views_incomplete'),
        ('requires a full-source kinematic review', 'full_source_preflight_missing'),
        ('The first formal replay also requires', 'full_source_preflight_missing'),
        ('Independent source review interrupted', 'independent_source_review_transport'),
        ('static errors:', 'control_plan_schema'),
        ('Host tool-call budget exhausted', 'tool_call_budget'),
    )
    for fragment, category in checks:
        if fragment in error:
            return category
    return re.sub(r'(?<![0-9a-f])[0-9a-f]{16,64}(?![0-9a-f])|\bF\d+\b', '<id>', error)


def refinement_activity(history, start):
    """Count unique material progress rather than successful wrapper programs."""
    material = {'preflight_ids': set(), 'independent_replay_ids': set(),
                'observed_image_hashes': set(), 'published_control_versions': set()}
    failures = {}
    earlier = {key: set() for key in material}
    for index, round_record in enumerate(history):
        destination = earlier if index < start else material
        for call in round_record.get('execution', {}).get('tool_calls', ()):
            feedback = call.get('feedback') or {}
            value = feedback.get('value')
            if feedback.get('ok') is False:
                cause = failure_cause(str(feedback.get('error', 'unclassified')))
                if index >= start:
                    failures[cause] = failures.get(cause, 0) + 1
            if feedback.get('ok') is not True or not isinstance(value, dict):
                continue
            if call.get('name') == 'prepare_operation_trial' and value.get('preflight_id'):
                destination['preflight_ids'].add(value['preflight_id'])
                if value.get('changes') and value.get('candidate_reference_version'):
                    destination['published_control_versions'].add(value['candidate_reference_version'])
            if value.get('completed_replay') and value.get('preflight_id'):
                destination['independent_replay_ids'].add(value['preflight_id'])
            if call.get('name') in ('request_operation_contact_images', 'inspect_registered_source_view'):
                for record in value.get('views', ()) or value.get('candidates', ()):
                    if record.get('image_sha256'):
                        destination['observed_image_hashes'].add(record['image_sha256'])
    for key, ids in earlier.items():
        material[key].difference_update(ids)
    return dict(new_identifiers={key: sorted(ids) for key, ids in material.items()},
                counts={key: len(ids) for key, ids in material.items()},
                failure_causes=failures)


def repeated_tool_failures(history, available, *, window=24, maximum=4):
    """Surface repeated actionable failures since the method last completed."""
    groups = {}
    completed = set()
    for index in range(len(history)-1, max(-1, len(history)-window-1), -1):
        calls = history[index].get('execution', {}).get('tool_calls', ())
        for number in range(len(calls)-1, -1, -1):
            call = calls[number]
            name = call.get('name')
            feedback = call.get('feedback') or {}
            if name not in available or name in completed or name == 'read_history':
                continue
            if feedback.get('ok') is True:
                completed.add(name)
                continue
            error = feedback.get('error')
            if feedback.get('ok') is False and isinstance(error, str) and error:
                groups.setdefault((name,failure_cause(error)), []).append(
                    dict(round_index=index, path=f'/execution/tool_calls/{number}/feedback'))
    repeated = [(name,cause,refs) for (name,cause),refs in groups.items()
                if len({ref['round_index'] for ref in refs}) >= 2]
    repeated.sort(key=lambda row: (-len(row[2]), -row[2][0]['round_index']))
    return [dict(tool=name, cause=cause, distinct_rounds=len({ref['round_index'] for ref in refs}),
                 occurrences=len(refs), latest_failure=refs[0], first_failure=refs[-1])
            for name,cause,refs in repeated[:maximum]]


def recovery_summary(history, delivery, current_state=None):
    """Index recoverable evidence outside the rolling context window."""
    anchors = {}
    source_nodes = {}
    failures = {}
    for index in range(len(history)-1, -1, -1):
        calls = history[index].get('execution', {}).get('tool_calls', [])
        for number in range(len(calls)-1, -1, -1):
            call = calls[number]
            name, feedback = call.get('name'), call.get('feedback', {})
            ref = dict(round_index=index, path=f'/execution/tool_calls/{number}/feedback')
            if feedback.get('ok') is False:
                if len(failures) < 4:
                    failures.setdefault(name, ref)
                continue
            if name in ('read_source_operation', 'approve_prelude_depth', 'inspect_prelude_estimates',
                        'assemble_prelude_handoff', 'assess_operation_contact_images',
                        'record_operation_recheck', 'prepare_operation_trial', 'run_operation_trial',
                        'inspect_operation_episode', 'stage_operation_control_probe',
                        'run_operation_draft_diagnostic', 'record_operation_source_assessment',
                        'start_prelude_asset_generation', 'poll_prelude_asset_generation'):
                anchors.setdefault(name, ref)
            if name == 'read_source_operation' and isinstance(feedback.get('value'), dict):
                value = feedback['value']
                phase = value.get('phase') or {}
                if isinstance(phase, dict) and phase.get('id'):
                    source_nodes.setdefault(phase['id'], ref)
                for slot, node in enumerate(value.get('nodes', [])):
                    if phase_id := node.get('phase', {}).get('id'):
                        source_nodes.setdefault(phase_id, dict(ref, path=ref['path']+f'/value/nodes/{slot}'))
    return dict(completed_rounds=len(history),
                current_stage=current_state() if current_state else None,
                image_recall_queue=list(delivery.requested),
                image_state=delivery.describe([]),
                retained_evidence=anchors, source_node_evidence=source_nodes,
                recent_tool_failures=failures)


def reader(history, *, fields=False):
    @lru_cache(maxsize=48)
    def page(round_index, path, offset, limit, row_identity):
        if not 0 <= round_index < len(history):
            available = f'0 through {len(history)-1}' if history else 'no completed rounds'
            raise ToolFeedbackError(f'Only completed rounds in this same session are readable. Available: {available}.')
        value=history[round_index]
        if path:
            if not path.startswith('/'):
                raise ToolFeedbackError('Use the JSON pointer from history_ref')
            found = ''
            for depth,part in enumerate(path[1:].split('/')):
                key = part.replace('~1', '/').replace('~0', '~')
                if isinstance(value, dict) and key in value:
                    value = value[key]
                elif isinstance(value, list) and re.fullmatch(r'[0-9]{1,18}', key) and int(key) < len(value):
                    value = value[int(key)]
                else:
                    if isinstance(value, dict):
                        # Error text passes through generic filesystem-path redaction. Literal
                        # public field names stay actionable in both native and program tools.
                        choices = [name for name in value if re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}', name)][:12]
                        hint = f'Valid child names: {encoded(choices)}.'
                        if key == 'stdout' and 'output_tail' in choices:
                            hint += ' Use output_tail for the recorded command output tail.'
                    elif isinstance(value, list):
                        hint = f'Use an array index from 0 through {len(value)-1}.' if value else 'The array is empty.'
                    else:
                        hint = 'This value has no children.'
                    return dict(found=False, value=None, next_offset=None, total=0,
                                resolved_parent=found, missing_field=key, hint=hint)
                found = pointer(found, key)
        if isinstance(value,(list,dict,str)):
            total=len(value)
            if offset>total:raise ToolFeedbackError('Offset exceeds retained history value')
            flat_measurements = (isinstance(value,dict) and total <= 64
                                 and all(item is None or type(item) in (int,float,bool) for item in value.values()))
            page_limit = 2048 if isinstance(value,str) else 64 if flat_measurements else 8
            size=min(limit,page_limit)
            end=min(offset+size,total)
            if isinstance(value,(dict,list)):
                keys=list(value) if isinstance(value,dict) else range(total)
                page={} if isinstance(value,dict) else []
                end=offset
                for key in keys[offset:offset+size]:
                    child=value[key]
                    candidate=({**page,key:child} if isinstance(value,dict) else [*page,child])
                    # Explicit reads return actual original values whenever
                    # possible. A byte budget controls the entire page, not a
                    # 1500-byte cap recursively imposed on every child.
                    if len(encoded(candidate).encode())>PAGE_BYTES-256:
                        if end>offset:break
                        overhead=len(encoded({key:None} if isinstance(value,dict) else [None]).encode())
                        child=project(child,round_index,pointer(path,key),PAGE_BYTES-256-overhead)
                        candidate={key:child} if isinstance(value,dict) else [child]
                    page=candidate;end+=1
            else:
                page=value[offset:end]
                while len(encoded(page).encode())>PAGE_BYTES-256:
                    end=offset+(end-offset)//2
                    page=value[offset:end]
            result = dict(value=page,offset=offset,next_offset=end if end<total else None,total=total)
            if flat_measurements and end < total:
                result['next_fields'] = [pointer(path,name) for name in keys[end:end+8] if len(name) <= 128]
            if isinstance(value, str):
                result.update(unit='characters', recommended_next_limit=min(2048,total-end))
            return result
        if offset:raise ToolFeedbackError('Scalar history has no offset')
        return dict(value=value,next_offset=None,total=1)
    def read_history(round_index, path='', offset=0, limit=256, paths=None):
        identity = id(history[round_index]) if 0 <= round_index < len(history) else None
        if paths is None:
            return deepcopy(page(round_index,path,offset,limit,identity))
        if path or offset:
            raise ToolFeedbackError('Use either one path with pagination or a list of exact paths.')
        pages={}
        for key in paths:
            value=deepcopy(page(round_index,key,0,limit,identity))
            if len(encoded({**pages,key:value}).encode())>2*PAGE_BYTES:
                break
            pages[key]=value
        return dict(round_index=round_index,fields=pages,remaining_paths=[k for k in paths if k not in pages])
    return Tool('read_history',
        'Read a bounded page of original public program/tool evidence from a completed round in this session. '
        'Use history_ref JSON pointers. A missing path returns found=false with the resolved parent and available fields. A prior tool retains its supplied arguments at '
        'original_argument_refs in recent tool feedback, and its error at original_feedback_ref. '
        'Container pages return up to 8 entries. '
        'String pages default to 256 characters, with an explicit limit up to 2048. '
        'Each page is at most 12000 encoded bytes; it may return fewer complete entries, so follow next_offset. '
        'Small matrices, vectors and records are returned intact. Oversized entries retain original-value previews '
        'and exact child history_ref pointers; read those pointers to obtain the original numeric subtree. '
        'No new observation, execution, evaluator access or provider call occurs.'
        + (' Use paths with several exact JSON pointers to read related fields together.' if fields else ''),read_history,
        dict(type='object',properties=dict(round_index=dict(type='integer',minimum=0),
            path=dict(type='string'),offset=dict(type='integer',minimum=0),
            limit=dict(type='integer',minimum=1,maximum=2048),
            **({'paths':dict(type='array',minItems=1,maxItems=8,uniqueItems=True,items=dict(type='string'))} if fields else {})),
            required=['round_index'],additionalProperties=False),
        dict(type='object'))
