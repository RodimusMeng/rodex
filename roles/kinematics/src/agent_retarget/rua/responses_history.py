"""Bounded, role-private public events for stateless Responses HTTP sessions."""
import hashlib
import json
import math
import os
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


def _economic_rebase(policy, *, used, projected, fresh, cached, epoch_rounds, state_ready):
    if not policy:return False,{}
    hit=cached/used if isinstance(cached,int) and 0<=cached<=used and used else None
    cold=hit is None or hit < policy['cold_cache_hit_below']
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
                      economic_rebase=bool(apply),model_capacity_unchanged=True)


def _read(path):
    return json.loads(path.read_bytes())


class RoleHistory:
    def __init__(self, root, prefix, schema, target, implementation, stage, *, first_round=0, compact_native=False, append_visual=False, reuse_current_context=False, history_reader='read_history'):
        self.root = Path(root).resolve()
        self.prefix = prefix
        self.route = signature(encoded(target))
        self.target_key = (target.get("provider"), target.get("model"))
        self.input_budget = CONFIGURED_INPUT_TOKENS.get(self.target_key)
        self.economic_policy = _economic_context_policy(target)
        self.stage = stage
        self.implementation = implementation
        self.key = cache_key([str(self.root), stage, signature(prefix), schema, target, implementation])
        self.tail = None
        self.first_round = first_round
        self.compact_native = compact_native
        self.reuse_current_context = reuse_current_context
        self.history_reader = history_reader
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
        cost_rebase,cost_info=_economic_rebase(self.economic_policy, used=prior,projected=projected,fresh=fresh,
            cached=(usage.get('input_tokens_details') or {}).get('cached_tokens'),
            epoch_rounds=index-saved['epoch_start'],state_ready=ready)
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
        budget_info = {"basis":"first_or_recovery"}
        inactive_visual = False
        retained_media = []
        committed_media = None
        resolved_items = []
        current_media=list(current_media)
        if wire_media is None:
            wire_media=current_media
        else:
            wire_media=list(wire_media)
            if [row['sha256'] for row in wire_media]!=image_hashes:
                raise ValueError('Current wire images and image ledger differ.')
        if (self.media is not None and prepared is not None
                and prepared.get('key')==self.key and prepared.get('round')==index
                and prepared.get('attached_images')==image_hashes):
            # A retry preserves the original event even when optional storage
            # now succeeds or fails. The current pixels remain on the wire.
            original_media=prepared.get('visual_items_v1',[])
            if original_media and original_media!=wire_media:
                raise ValueError('Prepared wire image metadata changed')
            current_media=original_media
        scope = 'first' if index == 0 else 'recovery_snapshot'
        items = []
        parent_hash = None
        start = index
        additions = pack_image_index(json.loads(delta)['context_additions'])
        recovery = additions.get('stage_recovery')
        recovery_fields = {k: signature(encoded(v)) for k,v in recovery.items()} if isinstance(recovery,dict) else None
        # Stable round-scoped workbench context is often byte-identical while
        # only the current observation or control result changes. Reference it
        # within the same verified public epoch rather than append it again.
        reusable_fields = {k: signature(encoded(additions[k])) for k in (
            'current_method_shortcuts','round_contact_observation','round_object_targets','recently_opened_history_pages')
            if self.reuse_current_context and k in additions}
        reused_fields=[]
        visual_floor=index
        visual_rollover=False
        if parent:
            saved, answer, parent_hash = parent
            start = saved['epoch_start']
            visual_floor=saved.get('visual_history_floor',start)
            # A fresh process reads only this bounded epoch of role-scoped receipts.
            def remember_media(row):
                nonlocal inactive_visual
                if self.reuse_current_context and row['round']<visual_floor:return
                try:
                    item=self._visual_item(row)
                except (OSError,ValueError,KeyError):
                    inactive_visual=True
                    return
                if item:items.append(item)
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
            if self.reuse_current_context:
                previous=saved.get('reusable_context_sha256',{})
                reused_fields=[k for k,v in reusable_fields.items() if previous.get(k)==v and k in projected]
                if reused_fields:
                    for k in reused_fields:del projected[k]
                    projected['retained_current_context']=dict(previous_round=index-1, fields=reused_fields,
                        instruction='These named current fields are exactly unchanged from the immediately preceding round in this active epoch. Use their most recent full values; all other current fields are supplied normally.')
            text = encoded({'round':index, 'context_additions':projected})
            prepared_retry=(prepared is not None and prepared.get('key')==self.key
                            and prepared.get('round')==index and prepared.get('parent_event_sha256')==parent_hash)
            compact_visual,retained_media=visual_compaction(items,wire_media)
            if not inactive_visual:
                committed_media={r["sha256"] for r in retained_media+current_media}
            rollover=inactive_visual or (retained_media and compact_visual)
            if prepared_retry and self.reuse_current_context:
                original_floor=prepared.get('visual_history_floor')
                if original_floor not in (visual_floor,index):
                    raise ValueError('Prepared visual history floor changed')
                rollover=original_floor==index
            if prepared_retry and inactive_visual and not (rollover and self.reuse_current_context):
                if prepared['epoch_start']!=index:
                    raise ValueError('Original prepared visual evidence is unavailable')
            if self.reuse_current_context and rollover:
                # Roll the visual window only. Current pictures, exact handles,
                # and the public text epoch remain available.
                items=[item for item in items if 'visual' not in item]
                retained_media=[]
                visual_floor=index
                visual_rollover=True
            exceed,budget_info=self._budget(index,saved,items,text,wire_media,visual_rollover or inactive_visual,fresh_context=additions)
            if prepared_retry:
                # A retry must reconstruct the exact already-dispatched event.
                exceed=prepared['epoch_start']==index
                budget_info['economic_rebase_deferred_to_next_unprepared_round']=True
            if ((not prepared_retry and not self.reuse_current_context and (inactive_visual or (retained_media and compact_visual)))
                    or exceed):
                scope, start, items = 'compacted', index, []
                retained_media=[]
                visual_floor=index
            elif self.media is not None:
                try:
                    resolved_items=self.media.resolve(items)
                except (OSError,ValueError,KeyError):
                    if self.reuse_current_context:
                        items=[item for item in items if 'visual' not in item]
                        visual_floor=index
                        visual_rollover=True
                        resolved_items=self.media.resolve(items)
                    else:
                        scope, start, items = 'compacted', index, []
                    retained_media=[]
        if not items:
            if self.compact_native and scope in ('compacted','recovery_snapshot'):
                # Preserve the fixed constitutive context and source bindings.
                # The old full event remains addressable in the transcript.
                # Keep the last few original outcomes and exact reusable refs,
                # not another multi-page rendering of the superseded history.
                additions = dict(additions)
                entries = additions.get('previous_rounds', [])
                if len(entries) > 6:
                    additions['previous_rounds'] = entries[-6:]
                    additions['older_rounds'] = dict(available_via=self.history_reader,
                        first_round=0, before_round=additions['previous_rounds'][0]['round'])
                feedback = additions.get('recent_tool_feedback', [])
                if len(feedback) > 6:
                    additions['recent_tool_feedback'] = feedback[-6:]
            text = encoded({'round':index,'context_additions':additions})
            reused_fields=[]    # a new epoch includes all current values
        sizes = prior_image_counts or {}
        record = dict(format=1,key=self.key,stage=self.stage,round=index,epoch_start=start,
                      parent_event_sha256=parent_hash,text=text,attached_images=image_hashes,
                      active_supervisor_ids=[r['receipt_id'] for r in additions.get('supervisor_feedback',[])])
        if current_media:
            if [row['sha256'] for row in current_media]!=image_hashes:
                raise ValueError('New visual items and image ledger differ.')
            record['visual_items_v1']=current_media
        if 'operation_working_set' in additions:
            record['working_set_sha256']=signature(encoded(additions['operation_working_set']))
        if recovery_fields is not None:
            record['recovery_field_sha256'] = recovery_fields
        if self.reuse_current_context:
            record['reusable_context_sha256']=reusable_fields
            record['visual_history_floor']=visual_floor
        dest = self.root / f'round_{index:03d}' / 'model' / EVENT
        if dest.exists():
            if _read(dest) != record:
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
                     first_different_item=('previous_image_attachment' if items and parent[0]['attached_images'] and not parent[0].get('visual_items_v1')
                                           else 'appended_assistant' if items else scope),
                     context_budget=budget_info,
                     historical_text_bytes=sum(len(x.get('content','').encode()) for x in items),
                     current_image_count=len(image_hashes),previously_delivered_image_count=sum(bool(sizes.get(h)) for h in image_hashes))
        if self.media is not None:
            stamp['retained_visual_sha256']=media_retained_sha256
            stamp['retained_visual_encoded_bytes']=sum(row['encoded_bytes'] for row in retained_media)
            stamp['current_visual_encoded_bytes']=sum(row['encoded_bytes'] for row in wire_media)
            items=resolved_items
        if self.reuse_current_context:
            stamp['visual_history_floor']=visual_floor
            stamp['visual_history_rollover']=visual_rollover
            if visual_rollover:
                stamp['first_different_item']='historical_visual_window_replaced'
                # Do not report post-eviction text as an identical wire prefix.
                stamp['matched_prior_text_items']=0
                stamp['common_complete_text_bytes']=len(self.prefix.encode())
            stamp['reused_current_fields']=reused_fields
            stamp['reused_current_field_bytes']=sum(len(encoded(additions[k]).encode()) for k in reused_fields)
        if self.media is not None and committed_media is not None:
            # Keep the entire previous committed epoch until its replacement commits.
            # A retry produces the identical request; superseded wire-only bytes can go.
            self.media.release_inactive(committed_media)
        return items, text, stamp


def audit_event(model, call, target):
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
        parent=model.parent.parent/f"round_{event['round']-1:03d}"/'model'
        if digest(parent/EVENT)!=event['parent_event_sha256']:
            raise ValueError('The previous public role event changed')
