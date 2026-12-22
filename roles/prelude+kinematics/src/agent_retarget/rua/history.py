"""Bounded, lossless-by-reference access to this session's public history.

Full program/tool evidence stays in SESSION.json. This view controls context
size, not scientific trajectories, observations, numerical budgets or scoring.
"""
import hashlib
import json
import re
from copy import deepcopy
from functools import lru_cache

from .program import Tool, ToolFeedbackError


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


def view(history):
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
            projected['execution']=dict(ok=execution.get('ok'),
                error=project(execution.get('error'),i,'/execution/error',850),
                value=project(execution.get('value'),i,'/execution/value',6500),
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
    if not fb.get('ok') or not isinstance(v,dict) or v.get('evidence')!='recorded_real_control_window':
        return None
    carry={k:v[k] for k in ('kind','object_id','source_phase','probe_id','result_sha256','window_s',
                             'observed_samples','simulated_microsteps_this_call') if k in v}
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
    for field in ('control_edit_artifact','continue_command','sealed_artifacts','output_tail'):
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
    result=[]
    # Reserve a small slot for at most two actual read-only measurements, not
    # old full receipts. A cropped summary must still expose the usable result.
    latest_measured={id(call):v for _,_,call,_ in selected
                     if retain_probe_readback and (v:=_measured_probe_feedback(call)) is not None}
    latest_measured=dict(list(latest_measured.items())[-2:])
    reserved=min(7000,sum(len(encoded(v).encode())+420 for v in latest_measured.values()))
    for (index,number,call,feedback),share in zip(selected,shares):
        path=f'/execution/tool_calls/{number}/feedback'
        item=dict(round_index=index,tool=call.get('name'),
                  original_feedback_ref=dict(round_index=index,path=path),
                  feedback=redact(latest_measured.get(id(call)) or _command_action(call,feedback,share) or project(feedback,index,path,share)))
        _restore_command_links(call, feedback, item)
        arguments = {
            field: dict(round_index=index, path=f'/execution/tool_calls/{number}/{field}')
            for field in ('args', 'kwargs') if call.get(field)
        }
        if arguments:
            item['original_argument_refs'] = arguments
        if call.get('name')=='read_history':
            # Calls' pagination coordinates are public, but arbitrary tool
            # arguments and provider-local identifiers are not copied here.
            args=call.get('args',[]);kwargs=call.get('kwargs',{})
            item['history_page']={k:v for k,v in kwargs.items() if k in ('round_index','path','offset','limit')}
            if args:item['history_page']['positional']=args[:4]
        candidate=[*result,item]
        if id(call) in latest_measured:
            reserved=max(0,reserved-len(encoded(latest_measured[id(call)]).encode())-420)
        if len(encoded(candidate).encode())<=budget-reserved:result=candidate
    return result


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
