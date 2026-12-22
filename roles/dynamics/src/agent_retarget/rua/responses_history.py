"""Bounded, role-private public events for stateless Responses HTTP sessions."""
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

from agent_retarget.common import digest, dump

# Budget for accumulated public text beyond the fixed stage/tool prefix.
# Crossing it uses the host's existing bounded recovery and history pages.
HISTORY_BYTES = 160 * 1024  # compatibility fallback for unqualified routes
QUALIFIED_INPUT_TOKENS = {('gateway','model-prior'): 120241}
MODEL_CONTEXT_TOKENS = 1_050_000
CONFIGURED_INPUT_TOKENS = {(provider,'model-prior'): 922_000
                           for provider in ('gateway','alternate','openai')}
CONFIGURED_INPUT_TOKENS[('gateway','model-current')] = 240_000
UNCHANGEABLE_CURRENT = ('current_method_shortcuts','round_object_targets','round_contact_observation',
                        'recently_opened_history_pages','recent_saved_case_methods','node_methods')
EVENT = 'RESPONSES_EVENT.json'


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True)


def signature(text):
    return hashlib.sha256(text.encode()).hexdigest()


def cache_key(identity):
    return 'rua-' + signature(encoded(identity))[:56]


def pack_image_index(additions):
    """Losslessly factor shared calibration fields within this turn's own images."""
    images=additions.get('attached_images') or []
    if len(images)<2 or not all(isinstance(r.get('matched_source_view'),dict) for r in images):
        return additions
    first=images[0]['matched_source_view']
    common={k:v for k,v in first.items() if len(encoded(v))>=80 and
            all(k in r['matched_source_view'] and r['matched_source_view'][k]==v for r in images[1:])}
    if not common:
        return additions
    records=[dict(r,matched_source_view={k:v for k,v in r['matched_source_view'].items() if k not in common}) for r in images]
    return dict(additions,attached_images=records,shared_matched_source_view_fields=common,
                image_index_encoding='Merge shared_matched_source_view_fields into each attached_images[].matched_source_view. The program receives the exact expanded records.')


def compact_method_projection(delta, prefix_context):
    """Remove only repeated advisory call cards from the model wire.

    The program still receives the full original context. References point
    to an exactly identical binding/contract in the fixed intake or current
    delta. No replacement of real evidence, selected parent or tool schemas.
    """
    result=dict(delta)
    shortcuts=delta.get('current_method_shortcuts') or {}
    window=shortcuts.get('measured_window') or {}
    witness=window.get('evidence') or {}
    calls=window.get('calls') or {}
    recovery=delta.get('stage_recovery')
    if calls and witness.get('probe_id') and isinstance(recovery,dict):
        current=recovery.get('current_stage')
        if isinstance(current,dict):
            rows=current.get('latest_real_control_probes') or []
            projected=[]
            for row in rows:
                if row.get('probe_id')==witness['probe_id'] and row.get('probe_actions')==calls:
                    copy={k:v for k,v in row.items() if k!='probe_actions'}
                    copy['probe_actions_ref']='current_method_shortcuts.measured_window.calls'
                    projected.append(copy)
                else:projected.append(row)
            if projected!=rows:
                result['stage_recovery']=dict(recovery,current_stage=dict(current,latest_real_control_probes=projected))
    # The initial method shortlist is part of the immutable prefix. Reuse
    # only exactly the same qualified invocation; a different binding or
    # candidate remains explicit.
    node=delta.get('node_methods')
    if isinstance(node,dict):
        intake={m.get('name'):m for m in (prefix_context.get('task_experience') or {}).get('current_methods',[]) if isinstance(m,dict)}
        methods=[]
        for row in node.get('current_methods',[]):
            earlier=intake.get(row.get('name'),{})
            inv=row.get('invocation')
            if inv and earlier.get('invocation')==inv:
                copy={k:v for k,v in row.items() if k!='invocation'}
                copy['invocation_ref']='task_experience.current_methods (same name)'
                methods.append(copy)
            else:methods.append(row)
        if methods!=node.get('current_methods',[]):
            result['node_methods']=dict(node,current_methods=methods)
    return result


def compact_stage_input(public):
    """Lossless factoring of repeated argument sub-schemas; model gets direct tools.
    Only the wire view changes; original schemas remain authoritative to the executor.
    """
    counts=Counter()
    def visit(x):
        if isinstance(x,dict):
            key=encoded(x)
            if len(key)>320:counts[key]+=1
            for v in x.values():visit(v)
        elif isinstance(x,list):
            for v in x:visit(v)
    for tool in public['tools']:visit(tool.get('arguments',{}))
    shared={}
    def replace(x):
        if isinstance(x,dict):
            key=encoded(x)
            if counts[key]>1:
                ident='arg_'+signature(key)[:12]
                shared[ident]=x
                return {'$ref':'#/shared_argument_schemas/'+ident}
            return {k:replace(v) for k,v in x.items()}
        if isinstance(x,list):return [replace(v) for v in x]
        return x
    tools=[dict(tool,arguments=replace(tool.get('arguments',{}))) for tool in public['tools']]
    projected=dict(public,tools=tools)
    if shared:
        projected['shared_argument_schemas']=shared
        projected['argument_schema_note']='Resolve local $ref against the shared argument schemas above; tool names and validation are unchanged.'
        if len(encoded(projected))>=len(encoded(public)):projected=dict(public)
    context=dict(projected['context'])
    catalog=context.get('reusable_capabilities')
    if isinstance(catalog,list) and len(catalog)>16 and all(isinstance(x,dict) and 'name' in x for x in catalog):
        # The task-selected executable cards are already in task_experience.
        # The remaining method names are the on-demand directory, not another
        # collection of long descriptions to re-read for every request.
        context['reusable_capabilities']=[{k:r[k] for k in ('kind','name','when','entry','variants','expand') if k in r} for r in catalog]
        context['capability_details']='Use the named method directly where applicable; read_operation_method(name) or find: for detailed guidance. Task-selected executable cards are in task_experience.'
    return dict(projected,context=context)


# These source-side values describe the demonstration. All other fields,
# including matching_pose_evidence, remain on the actual-response side.
_SOURCE_FIELDS = (
    'authority', 'axes', 'context_entities_without_gt', 'entities',
    'expected_change', 'instruction', 'motion_sha256', 'next_dependency',
    'object_tracks', 'phase_id', 'preserve', 'reference_relations',
    'semantic_attention', 'source_window_s', 'support', 'task_card_sha256',
)
_SOURCE_ID = ('motion_sha256', 'task_card_sha256', 'phase_id', 'source_window_s', 'authority')
_NATIVE_PROJECTION = 1


def _camera_display(card):
    """Expose current camera choices; the unchanged program context owns full kwargs."""
    def shape(template):
        return {
            'groups': [{key: group[key] for key in ('name', 'time_s', 'count', 'registered_source_view')
                        if key in group} for group in template['groups']],
            **({'view_mode': template['view_mode']} if 'view_mode' in template else {}),
        }

    view = {}
    for key, value in card.items():
        if isinstance(value, dict) and isinstance(value.get('groups'), list):
            view[key] = shape(value)
        elif isinstance(value, dict) and value and all(
                isinstance(item, dict) and isinstance(item.get('groups'), list) for item in value.values()):
            view[key] = {name: shape(item) for name, item in value.items()}
        else:
            view[key] = value
    view['program_usage'] = (
        "Full editable dicts are already in context['round_contact_observation']['multiscale_workbench']. "
        "Pass camera['routine_245_request'] as query to request_operation_contact_images, "
        "or copy and edit any shown option in the same program."
    )
    return view if len(encoded(view)) < len(encoded(card)) else card


def _native_projection_state(additions):
    state = {}
    target = additions.get('round_object_targets')
    if isinstance(target, dict) and all(target.get(key) is not None for key in _SOURCE_ID):
        state['source_targets'] = signature(encoded({key: target[key] for key in _SOURCE_FIELDS if key in target}))
    observation = additions.get('round_contact_observation')
    if isinstance(observation, dict):
        state['actual_basis'] = signature(encoded({
            key: observation[key] for key in ('objective_id', 'probe_id', 'execution_source', 'state_basis')
            if key in observation
        }))
    recovery = additions.get('stage_recovery')
    if isinstance(recovery, dict):
        jobs = recovery.get('case_commands', [])
        if isinstance(jobs, list):
            state['completed_jobs'] = {
                row['job']: signature(encoded(row)) for row in jobs
                if isinstance(row, dict) and isinstance(row.get('job'), str) and row.get('status') == 'completed'
            }
    return state


def _project_native_turn(additions, original, state, previous=None):
    """Factor model input only. The stage program keeps its original full context."""
    result = dict(additions)
    previous = previous or {}
    observation = result.get('round_contact_observation')
    if isinstance(observation, dict) and isinstance(observation.get('multiscale_workbench'), dict):
        result['round_contact_observation'] = dict(
            observation, multiscale_workbench=_camera_display(observation['multiscale_workbench']))
    source_id = state.get('source_targets')
    target = original.get('round_object_targets')
    if source_id is not None:
        if source_id != previous.get('source_targets'):
            result['round_object_source_targets'] = {key: target[key] for key in _SOURCE_FIELDS if key in target}
        # Even an identical measurement can belong to a new control. Keep the
        # entire current response whenever the owner would otherwise see it.
        if ('round_object_targets' in result or source_id != previous.get('source_targets') or
                state.get('actual_basis') != previous.get('actual_basis')):
            result['round_object_targets'] = {
                **{key: target[key] for key in _SOURCE_ID},
                **{key: value for key, value in target.items() if key not in _SOURCE_FIELDS},
            }
    previous_jobs = previous.get('completed_jobs', {})
    current_jobs = state.get('completed_jobs', {})
    if previous_jobs and current_jobs:
        container = result.get('stage_recovery')
        update = result.get('stage_recovery_update')
        holder = update.get('updated') if isinstance(update, dict) else container
        if isinstance(holder, dict) and isinstance(holder.get('case_commands'), list):
            display = []
            for row in holder['case_commands']:
                job = row.get('job') if isinstance(row, dict) else None
                compact = row
                if job in current_jobs and current_jobs[job] == previous_jobs.get(job):
                    brief = {key: row[key] for key in ('job', 'phase_id', 'status', 'control_parent',
                                                       'declared_outputs', 'reuse_job') if key in row}
                    brief['params'] = "same job; full record in context['stage_recovery']['case_commands']"
                    if len(encoded(brief)) < len(encoded(row)):
                        compact = brief
                display.append(compact)
            if isinstance(update, dict):
                result['stage_recovery_update'] = dict(update, updated=dict(holder, case_commands=display))
            else:
                result['stage_recovery'] = dict(holder, case_commands=display)
    return result


def _economic_context_policy(target):
    # An explicit provider-profile operating-cost preference. It neither
    # changes the model context ceiling nor the tool/GT/working-state contract.
    directory=os.environ.get('RODEX_PROFILE_DIR')
    if not directory or target.get('provider')=='nvidia':
        return None
    path=Path(directory)/'CONTEXT_ECONOMICS.json'
    if not path.is_file():return None
    data=json.loads(path.read_text())
    if not data.get('enabled') or target.get('provider') not in data.get('providers',[]) or target.get('model') not in data.get('models',[]):
        return None
    w=data['warm_active_input_tokens'];c=data['cold_active_input_tokens']
    rounds=data['minimum_epoch_rounds'];saved=data['minimum_saved_input_tokens'];ratio=data['cold_cache_hit_below']
    if (type(w) is not int or type(c) is not int or not 80000<=c<=w<=922000 or type(rounds) is not int or rounds<6
            or type(saved) is not int or saved<24000 or not isinstance(ratio,(int,float)) or not 0<=ratio<=1):
        raise ValueError('Invalid explicit economic context policy')
    return data


def _economic_rebase(policy, *, used, projected, fresh, cached, epoch_rounds, state_ready, low_cache_streak=None):
    if not policy:return False,{}
    hit=cached/used if isinstance(cached,int) and 0<=cached<=used and used else None
    if policy.get('preserve_warm_context'):
        # A single provider-side miss can rejoin its old cache on the next turn.
        # Warm history uses the model's capacity guard in RoleHistory._budget.
        if low_cache_streak is None or low_cache_streak < 2:
            return False, dict(economic_rebase=False, economic_low_cache_streak=low_cache_streak,
                               model_capacity_unchanged=True)
        cold = True
    else:
        cold = hit is None or hit < policy['cold_cache_hit_below']
    target=policy['cold_active_input_tokens'] if cold else policy['warm_active_input_tokens']
    saved=projected-fresh
    # Current GT, source state, workbench decisions and images are never
    # clipped to an economic number. If the current state itself is large,
    # raise the soft threshold; preserve a meaningful continuous epoch.
    target=max(target,fresh+policy['minimum_saved_input_tokens'])
    apply=(state_ready and epoch_rounds>=policy['minimum_epoch_rounds']
           and projected>target and saved>=policy['minimum_saved_input_tokens'])
    return apply,dict(economic_active_soft_limit=target,previous_cache_hit_ratio=hit,
                      estimated_full_rehydration_input=fresh,estimated_saved_input_if_rebased=saved,
                      economic_epoch_rounds=epoch_rounds,economic_current_state_ready=bool(state_ready),
                      economic_rebase=bool(apply),economic_low_cache_streak=low_cache_streak,model_capacity_unchanged=True)


def _read(path):
    return json.loads(path.read_bytes())


class RoleHistory:
    def __init__(self, root, prefix, schema, target, implementation, stage, *, first_round=0, compact_native=False, append_visual=False):
        self.root = Path(root).resolve()
        self.prefix = prefix
        self.route = signature(encoded(target))
        self.target_key = (target.get('provider'),target.get('model'))
        self.input_budget = CONFIGURED_INPUT_TOKENS.get(self.target_key)
        self.economic_policy = _economic_context_policy(target)
        self.stage = stage
        self.implementation = implementation
        self.key = cache_key([str(self.root), stage, signature(prefix), schema, target, implementation])
        self.tail = None
        self.first_round = first_round
        self.compact_native = compact_native
        from .response_attachments import AttachmentStore
        self.media = AttachmentStore(self.root) if append_visual else None

    def _parent(self, index):
        if index < self.first_round:
            return None
        folder = self.root / f'round_{index:03d}' / 'model'
        event = folder / EVENT
        if not event.exists():
            call = folder / 'call.json'
            if call.exists() and _read(call).get('transport', {}).get('role_history'):
                raise ValueError('Published role event is missing')
            return None
        call = _read(folder / 'call.json')
        stamp = call.get('transport', {}).get('role_history', {})
        if (call.get('round') != index or call.get('stage') != self.stage
                or stamp.get('event_sha256') != digest(event)):
            raise ValueError('Previous role event has no matching request provenance')
        if call.get('status') != 'complete':
            # The host can validate and execute a sealed final SSE item even if
            # the response.completed event never arrived. Start from host history.
            if (folder/'RETAINED_FINAL_SSE_ITEM.json').is_file():
                from .retained_sse import recover_final_sse_item
                recover_final_sse_item(folder, call)
                return None
            raise ValueError('Cannot inherit an unfinished Responses request')
        saved = _read(event)
        if saved['key'] != self.key and saved['round'] == index:
            prior = call.get('request_target') or {}
            if (self.target_key == ('gateway','model-current')
                    and (prior.get('provider'),prior.get('account_id'),prior.get('model'))
                    == ('gateway','gateway_profile','model-prior')):
                return None
        if saved['key'] != self.key or saved['round'] != index:
            raise ValueError('Previous role event belongs to a different role or request configuration')
        answer = (folder / 'raw_response.txt').read_bytes()
        if hashlib.sha256(answer).hexdigest() != stamp['output_text_sha256']:
            raise ValueError('Previous assistant output changed')
        return saved, answer.decode(), stamp['event_sha256']

    def _visual_item(self,row):
        if self.media is None or not row.get('visual_items_v1'):
            return None
        return self.media.retained_item(row, self.root/f"round_{row['round']:03d}"/'model')

    def _budget(self, index, saved, items, text, current_media, removed_visual, *, fresh_context=None):
        historical=sum(len(r.get('content','').encode()) for r in items)
        if self.input_budget is None:
            return historical+len(text.encode())>HISTORY_BYTES, {'basis':'unqualified_route_compatibility'}
        call=_read(self.root/f'round_{index-1:03d}'/'model/call.json')
        usage=call.get('usage') or {}
        prior=usage.get('input_tokens')
        if not isinstance(prior,int) or prior<=0:
            return historical+len(text.encode())>HISTORY_BYTES, {'basis':'missing_provider_usage_compatibility'}
        previous_stamp=call.get('transport',{}).get('role_history',{})
        prev_bytes=(len(self.prefix.encode())+previous_stamp.get('historical_text_bytes',0)
                    +len(saved['text'].encode()))
        # Calibrate the incremental estimate from actual usage on this route.
        ratio=min(.8,max(.24,prior/max(1,prev_bytes)))
        output=usage.get('output_tokens')
        output=output if isinstance(output,int) else 0
        new_images=len(current_media)
        appended=math.ceil(len(text.encode())*ratio)+max(0,output)+new_images*1800+128
        projected=prior+appended
        if removed_visual:
            # Model attribution for removed historical pictures is not exact.
            # Keep a conservative text/remaining image estimate rather than
            # reset the text epoch just because archives rotate out.
            projected=min(projected,math.ceil((len(self.prefix.encode())+historical+len(text.encode()))*ratio)
                          +1800*(new_images+sum(len(i.get('visual',())) for i in items))+2048)
        soft=math.floor(self.input_budget*.90)
        fresh_context=fresh_context or {}
        fresh=math.ceil((len(self.prefix.encode())+len(encoded({'round':index,'context_additions':fresh_context}).encode()))*ratio)+new_images*1800+2048
        # Compaction restores the *existing* complete current-state projection
        # and the original indexed history; it does not invent summaries,
        # truncate numerical inputs, or ask the owner to add a workflow.
        ready=bool(fresh_context.get('stage_recovery')) and isinstance(fresh_context.get('previous_rounds'),list)
        low_streak = None
        if self.economic_policy and self.economic_policy.get('preserve_warm_context'):
            threshold = self.economic_policy['cold_cache_hit_below']

            def low_cache(receipt):
                usage = receipt.get('usage') or {}
                inp = usage.get('input_tokens')
                hit = (usage.get('input_tokens_details') or {}).get('cached_tokens')
                return type(inp) is int and type(hit) is int and inp > 0 and 0 <= hit <= inp and hit / inp < threshold

            low_streak = int(low_cache(call))
            if low_streak and saved['epoch_start'] < index - 1:
                older = self.root / f'round_{index-2:03d}' / 'model' / 'call.json'
                if older.is_file():
                    receipt = _read(older)
                    meta = (receipt.get('transport') or {}).get('role_history') or {}
                    if (receipt.get('status') == 'complete' and
                            meta.get('event_sha256') == saved.get('parent_event_sha256') and
                            meta.get('cache_key') == previous_stamp.get('cache_key') and
                            meta.get('epoch_start') == saved['epoch_start'] and low_cache(receipt)):
                        low_streak += 1
        cost_rebase,cost_info=_economic_rebase(self.economic_policy, used=prior,projected=projected,fresh=fresh,
            cached=(usage.get('input_tokens_details') or {}).get('cached_tokens'),
            epoch_rounds=index-saved['epoch_start'],state_ready=ready,low_cache_streak=low_streak)
        return projected>soft or cost_rebase,dict(basis='configured_model_capacity_and_previous_usage',
                 model_context_tokens=MODEL_CONTEXT_TOKENS,
                 configured_input_limit=self.input_budget,
                 proven_input_lower_bound=QUALIFIED_INPUT_TOKENS.get(self.target_key),soft_input_budget=soft,
                 previous_input_tokens=prior,estimated_next_input_tokens=projected,
                 estimated_new_text_tokens=math.ceil(len(text.encode())*ratio),**cost_info)

    def prepare(self, index, delta, image_hashes, *, resumed=False, prior_image_counts=None, current_media=(), wire_media=None):
        """Append host results after the actual public assistant proposal. Never execute history."""
        dest = self.root / f'round_{index:03d}' / 'model' / EVENT
        prepared = _read(dest) if dest.is_file() else None
        if prepared is not None and resumed and prepared.get('key') != self.key:
            packet=dest.parent
            previous=_read(packet/'call.json')
            prior=previous.get('request_target') or {}
            if (self.target_key == ('gateway','model-current')
                    and (prior.get('provider'),prior.get('account_id'),prior.get('model'))
                    == ('gateway','gateway_profile','model-prior')
                    and previous.get('status') != 'complete'
                    and previous.get('substantive_answer_received') is not True
                    and not (packet.parent/'program').exists()
                    and not any((packet/n).exists() for n in ('decision.json','response.json','raw_response.txt','RETAINED_FINAL_SSE_ITEM.json'))
                    and digest(dest)==prior.get('role_event_sha256')):
                archive=packet/'transport'/('previous_model_event_'+digest(dest)+'.json')
                archive.parent.mkdir(exist_ok=True)
                if archive.exists():
                    raise ValueError('Previous model event already archived')
                dest.rename(archive)
                prepared=None
        parent = self._parent(index-1)
        from .response_attachments import visual_compaction
        inactive_visual = False
        visual_pruned=0
        budget_info={'basis':'first_or_recovery'}
        retained_media = []
        resolved_items = []
        current_media=list(current_media)
        if wire_media is None:
            wire_media=current_media
        else:
            wire_media=list(wire_media)
            if [row['sha256'] for row in wire_media]!=image_hashes:
                raise ValueError('Current wire images and image ledger differ.')
        scope = 'first' if index == 0 else 'recovery_snapshot'
        items = []
        parent_hash = None
        start = index
        additions = pack_image_index(json.loads(delta)['context_additions'])
        dest = self.root / f'round_{index:03d}' / 'model' / EVENT
        prepared = _read(dest) if dest.is_file() else None
        if (self.media is not None and prepared is not None
                and prepared.get('key')==self.key and prepared.get('round')==index
                and prepared.get('attached_images')==image_hashes):
            # A retry must keep the originally published event even if optional
            # storage now succeeds (or cannot be written). The current wire uses
            # the actual attachments in both cases.
            original_media=prepared.get('visual_items_v1',[])
            if original_media and original_media!=wire_media:
                raise ValueError('Prepared wire image metadata changed')
            current_media=original_media
        projection_enabled = (
            prepared.get('native_projection') == _NATIVE_PROJECTION if prepared is not None else
            self.compact_native and self.stage == 'reference.native_operation' and
            (self.economic_policy or {}).get('native_projection') is True
        )
        projection_state = _native_projection_state(additions) if projection_enabled else {}
        recovery = additions.get('stage_recovery')
        recovery_fields = {k: signature(encoded(v)) for k,v in recovery.items()} if isinstance(recovery,dict) else None
        stable_fields={k:signature(encoded(additions[k])) for k in UNCHANGEABLE_CURRENT if k in additions}
        if parent:
            saved, answer, parent_hash = parent
            start = saved['epoch_start']
            # A fresh process reads only this bounded epoch of role-scoped receipts.
            def remember_media(row):
                nonlocal inactive_visual
                try:
                    item=self._visual_item(row)
                except (OSError,ValueError,KeyError):
                    inactive_visual=True
                    return
                if item:
                    membership=saved.get('retained_visual_rounds')
                    if row['round']==saved['round'] or membership is None or row['round'] in membership:
                        items.append(dict(item,source_round=row['round']))
            if self.tail and self.tail[0] == index-1 and self.tail[1] == parent_hash:
                items = list(self.tail[2])
                remember_media(saved)
            else:
                chain = [(saved, answer, parent_hash)]
                for n in range(index-2, start-1, -1):
                    entry = self._parent(n)
                    if entry is None or entry[2] != chain[-1][0]['parent_event_sha256']:
                        raise ValueError('Role history links disagree')
                    chain.append(entry)
                for row, reply, _ in reversed(chain):
                    items.append({'role':'user', 'content':row['text']})
                    remember_media(row)
                    if row['round'] < index-1:
                        items.append({'role':'assistant', 'content':reply})
            items.append({'role':'assistant','content':answer})
            scope = 'resumed' if resumed else 'warm'
            projected = dict(additions)
            for key, field in [('previous_rounds','round'), ('recent_tool_feedback','round_index')]:
                if key in projected:
                    projected[key] = [r for r in projected[key] if r.get(field) == index-1]
            # The previous assistant message already contains its exact program
            # and explanation. Do not re-serialize the same code in warm context.
            if self.compact_native:
                projected['previous_rounds']=[{k:v for k,v in row.items() if k not in ('program','explanation')}
                    for row in projected.get('previous_rounds',())]
                for k,v in stable_fields.items():
                    if saved.get('stable_field_sha256',{}).get(k)==v:projected.pop(k,None)
            if 'supervisor_feedback' in projected:
                feedback=projected['supervisor_feedback']
                ids=[r['receipt_id'] for r in feedback]
                projected['current_supervisor_receipt_ids']=ids
                projected['supervisor_feedback']=[r for r in feedback if r['receipt_id'] not in saved.get('active_supervisor_ids',[])]
            previous_fields = saved.get('recovery_field_sha256')
            if previous_fields is not None and recovery_fields is not None and 'stage_recovery_update' not in projected:
                update = dict(previous_round=index-1, removed=sorted(previous_fields.keys()-recovery_fields.keys()),
                              updated={k:recovery[k] for k,v in recovery_fields.items() if previous_fields.get(k)!=v},
                              instruction='Apply these field replacements and removals to stage_recovery from the preceding round. Other fields retain their previous values.')
                if len(encoded(update)) < len(encoded(recovery)):
                    del projected['stage_recovery']
                    projected['stage_recovery_update'] = update
            if self.compact_native and 'operation_working_set' in projected:
                note_hash=signature(encoded(projected['operation_working_set']))
                if saved.get('working_set_sha256')==note_hash:
                    del projected['operation_working_set']
            if projection_enabled:
                previous_state = (saved.get('native_projection_state') if
                                  saved.get('native_projection') == _NATIVE_PROJECTION else None)
                projected = _project_native_turn(projected, additions, projection_state, previous_state)
            text = encoded({'round':index, 'context_additions':projected})
            prepared_membership = (prepared.get('retained_visual_rounds') if prepared is not None
                and prepared.get('key')==self.key and prepared.get('round')==index
                and prepared.get('parent_event_sha256')==parent_hash else None)
            if prepared_membership is not None:
                # Preserve the exact history of the already prepared request,
                # including an older sender's visual decisions. The equality
                # and pixel checks below reject missing or changed evidence.
                keep=set(prepared_membership)
                visual_pruned+=sum(len(row['visual']) for row in items
                                   if row.get('visual') and row['source_round'] not in keep)
                items=[row for row in items if not row.get('visual') or row['source_round'] in keep]
                _,retained_media=visual_compaction(items,wire_media)
            else:
                compact_visual,retained_media=visual_compaction(items,wire_media)
                # Retire the oldest visual messages only. Current pictures and
                # their textual/evidence associations stay in this request.
                while compact_visual and retained_media:
                    old=next(i for i,row in enumerate(items) if row.get('visual'))
                    visual_pruned+=len(items[old]['visual']);del items[old]
                    compact_visual,retained_media=visual_compaction(items,wire_media)
            exceed,budget_info=self._budget(index,saved,items,text,wire_media,
                                            visual_pruned or inactive_visual,fresh_context=additions)
            if prepared is not None:
                if (prepared.get('key')==self.key and prepared.get('round')==index
                        and prepared.get('parent_event_sha256')==parent_hash):
                    # A retry must reconstruct the exact already-dispatched
                    # event. Economic policy first applies to an unprepared round.
                    exceed=prepared['epoch_start']==index
                    budget_info['economic_rebase_deferred_to_next_unprepared_round']=True
            if exceed:
                scope,start,items='compacted',index,[]
                retained_media=[]
            elif self.media is not None:
                try:
                    resolved_items=self.media.resolve(items)
                except (OSError,ValueError,KeyError):
                    visual_pruned+=sum(len(x.get('visual',())) for x in items)
                    items=[x for x in items if 'visual' not in x]
                    resolved_items=items
                    retained_media=[]
        if not items:
            if self.compact_native and scope in ('compacted','recovery_snapshot'):
                # Preserve the fixed constitutive context and source bindings.
                # The old full event remains addressable in the transcript.
                # Keep the last few original outcomes and exact reusable refs,
                # not another multi-page rendering of the superseded history.
                additions = dict(additions)
                # history.view and recent_tool_feedback already bound their
                # projections by relevance/size. Keep their original curated
                # state instead of mechanically discarding the last-window
                # measurements, parameters and executable job handles.
                additions['history_checkpoint']='Continuation of the same role. stage_recovery and operation_working_set retain the actual selected parent; case_commands are resumable jobs; prior rounds and measurements remain indexed.'
            display = _project_native_turn(additions, additions, projection_state) if projection_enabled else additions
            text = encoded({'round':index,'context_additions':display})
        sizes = prior_image_counts or {}
        record = dict(format=1,key=self.key,stage=self.stage,round=index,epoch_start=start,
                      parent_event_sha256=parent_hash,text=text,attached_images=image_hashes,
                      active_supervisor_ids=[r['receipt_id'] for r in additions.get('supervisor_feedback',[])])
        if self.media is not None:
            record['retained_visual_rounds']=[r['source_round'] for r in items if 'visual' in r]
        if current_media:
            if [row['sha256'] for row in current_media]!=image_hashes:
                raise ValueError('New visual items and image ledger differ.')
            record['visual_items_v1']=current_media
        if stable_fields:record['stable_field_sha256']=stable_fields
        if 'operation_working_set' in additions:
            record['working_set_sha256']=signature(encoded(additions['operation_working_set']))
        if recovery_fields is not None:
            record['recovery_field_sha256'] = recovery_fields
        if projection_enabled:
            record['native_projection'] = _NATIVE_PROJECTION
            record['native_projection_state'] = projection_state
        if prepared is not None:
            if prepared != record:
                raise ValueError('A prepared Responses event cannot change on a retry')
        else:
            dump(dest, record)
        current = [*items, {'role':'user','content':text}]
        current_sha = digest(dest)
        self.tail = index, current_sha, current
        matched = items[:-1] if items else []
        media_retained_sha256=[row['sha256'] for row in retained_media]
        # Wire puts current pixels after the text. Old pixels stay available in
        # the role's image catalogue. Only an explicit re-view reattaches them.
        stamp = dict(mode='role_local_stateless_http', transition=scope, role=self.stage,
                     runtime_sha256=self.implementation,route_sha256=self.route,cache_key=self.key,epoch_start=start,
                     event_sha256=current_sha,parent_event_sha256=parent_hash,
                     developer_sha256=signature(self.prefix),matched_prior_text_items=len(matched),
                     common_complete_text_bytes=(len(self.prefix.encode()) + sum(len(x.get('content','').encode()) for x in matched)) if parent else 0,
                     context_budget=budget_info,visual_pruned_count=visual_pruned,
                     first_different_item=('retired_visual_attachment' if visual_pruned else
                                           'previous_image_attachment' if items and parent[0]['attached_images'] and not parent[0].get('visual_items_v1')
                                           else 'appended_assistant' if items else scope),
                     historical_text_bytes=sum(len(x.get('content','').encode()) for x in items),
                     current_image_count=len(image_hashes),previously_delivered_image_count=sum(bool(sizes.get(h)) for h in image_hashes))
        if self.media is not None:
            stamp['retained_visual_sha256']=media_retained_sha256
            stamp['retained_visual_encoded_bytes']=sum(row['encoded_bytes'] for row in retained_media)
            stamp['current_visual_encoded_bytes']=sum(row['encoded_bytes'] for row in wire_media)
            items=resolved_items
        return items, text, stamp


def audit_event(model, call, target, *, history_root=None):
    """Verify the recorded public event with the same identity at dispatch and receipt."""
    file=model/EVENT
    event=_read(file)
    trace=call['transport']['role_history']
    actual=digest(file)
    if (actual!=target['role_event_sha256'] or actual!=trace['event_sha256']
            or event['key']!=target['prompt_cache_key'] or event['key']!=trace['cache_key']
            or event['stage']!=call['stage'] or event['round']!=call['round']
            or event['attached_images']!=call['dispatched_image_sha256']
            or digest(model/'raw_response.txt')!=trace['output_text_sha256']):
        raise ValueError('The dispatched role event or assistant output changed')
    if event['parent_event_sha256'] is not None:
        parent=(Path(history_root) if history_root is not None else model.parent.parent)/f"round_{event['round']-1:03d}"/'model'
        if digest(parent/EVENT)!=event['parent_event_sha256']:
            raise ValueError('The previous public role event changed')
