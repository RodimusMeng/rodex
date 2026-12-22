"""Continue two separate semantic roles from hash-bound drafts and received evidence."""
import hashlib
import json
from pathlib import Path

import jsonschema

from ..common import atomic_text, digest, dump
from ..astra_client import AstraError
from . import prelude_semantics as s

def binding(path):
    return dict(path=str(path),sha256=digest(path))

def checked(record):
    path=Path(record['path'])
    if digest(path)!=record['sha256']:
        raise ValueError(f'Checkpoint changed: {path}')
    return s.load(path)

def inventory(card):
    return [dict(index=i,id=p['id'],snapshots=[dict(index=j,frame=row['frame'],hands=[
        dict(index=k,side=h['hand'],digits=[f['digit'] for f in h['fingers']]) for k,h in enumerate(row['hands'])])
        for j,row in enumerate(p['key_hand_states'])]) for i,p in enumerate(card['phases'])]

def local_view(card,feedback):
    """Index exact original fields that are material to the requested changes."""
    cited={n for row in feedback if isinstance(row,dict) for n in row.get('frames',[])}
    result={k:card[k] for k in ('operation_narrative','object_objective','entities','parts','effects','asset_briefs','scene_setup')}
    phases={}
    for i,p in enumerate(card['phases']):
        relevant=any(p['start']<=n<=p['end'] for n in cited)
        if not relevant: continue
        v={k:p[k] for k in ('id','start','end','checkpoint','acceptance_checks','grasp_relationships','support_during')}
        states={}
        for j,st in enumerate(p['key_hand_states']):
            if st['frame'] not in cited: continue
            row=dict(st,hands=[])
            for hand in st['hands']:
                h=dict(hand,fingers=[])
                for finger in hand['fingers']:
                    f=dict(finger)
                    for field,identity in [('units','segment'),('joints','joint')]:
                        f[field]=[dict(index=k,**item) if any(
                            isinstance(val,dict) and val.get('authority') in ('observed','inferred')
                            for val in item.values()) or item.get('contacts') or item.get('contact_state')=='contact'
                            else dict(index=k,identity=item.get(identity),summary='consult existing card; unresolved or unselected detail')
                            for k,item in enumerate(finger[field])]
                    h['fingers'].append(f)
                row['hands'].append(h)
            states[str(j)]=row
        v['key_hand_states_by_original_index']=states
        phases[str(i)]=v
    result['phases_by_original_index']=phases
    return result

def select_evidence(role, pages, historical_hashes, feedback, *, full_review=False):
    """A frame-scoped author revisits cited pages. Full independent review sees every page."""
    if role != 'author' or full_review or not feedback:
        return list(pages)
    frames=set()
    for finding in feedback:
        if not isinstance(finding,dict) or not finding.get('frames'):
            return list(pages)
        if any(type(n) is not int for n in finding['frames']):
            return list(pages)
        frames.update(finding['frames'])
    covered={s['frame'] for page in pages for s in page['samples']}
    if not frames <= covered:
        return list(pages)
    return [page for page in pages if page['sha256'] not in historical_hashes
            or any(row['frame'] in frames for row in page['samples'])]


def resume(checkpoint,manifest,output,infer,rotation,reusable,descriptions,skill, *, source_object_descriptor=None):
    cp=s.load(checkpoint)
    if str(manifest)!=cp['manifest'] or digest(manifest)!=cp['manifest_sha256']:
        raise ValueError('Source binding changed')
    frames=s.source_frames(manifest)
    pages=cp['evidence']
    for page in pages:
        if (digest(page['path'])!=page['sha256'] or any(digest(frames[row['frame']]['path'])!=row['source_sha256'] for row in page['samples'])):
            raise ValueError('Continuation source pixels changed')
    roles={role:dict(r) for role,r in cp['roles'].items()}
    parents={name:checked(r) for name,r in roles.items()}
    if roles['author']['response_id']==roles['reviewer']['response_id']:
        raise ValueError('Author and review checkpoint identities collide')
    receipts=[binding(cp['scan']),binding(checkpoint)]
    card=parents['author']['value']
    review=parents['reviewer']['value']
    edits=[]
    def dispatch(role,label,prefix,payload,schema):
        parent=roles[role]
        old=checked(parent)
        ledger=output/'transport'/label
        extra=[p for p in pages if p['sha256'] not in old['image_sha256']]
        old_wire=s.load(parent['wire'])
        if (digest(parent['wire'])!=parent['wire_sha256'] or old_wire['response_id']!=old['response_id']
                or parent['response_id']!=old['response_id'] or not old_wire['transport']['terminal_completed']):
            raise ValueError('Role transport receipt changed')
        payload=dict(payload,new_image_index=[p['samples'] for p in extra])
        historical=[p for p in pages if p['sha256'] in old['image_sha256']]
        required = list(feedback) + list(payload.get('missing_landmarks') or [])
        attachments=select_evidence(role,pages,set(old['image_sha256']),required,
                                     full_review=bool(cp.get('attachment_inventory') and i==0))
        payload['current_wire_image_index']=[p['samples'] for p in attachments]
        if source_object_descriptor is not None:
            from .object_revision import source_object_samples
            indices={item['frame'] for p in attachments for item in p['samples']}
            payload['source_object_motion']=source_object_samples(source_object_descriptor,frames,indices)
        payload['image_policy']='Only current_wire_image_index is attached now. Prior received pages remain in the role archive.' 
        payload.update(host_role_session=cp['roles'][role]['response_id'],
                       historical_image_index=[p['samples'] for p in historical],
                       prior_response_receipt_sha256=parent['sha256'])
        if role=='author' and i==0 and cp.get('attachment_inventory'):
            payload={k:v for k,v in payload.items() if k not in ('feedback','snapshot_index','missing_landmarks')}
            payload.update(attachment_inventory=checked(cp['attachment_inventory']),
                           task='Revise only the original attachment site entries using the listed actual regions and original RGB. Preserve unrelated authored content. Mark unresolved interfaces explicitly.')
        elif role=='author':
            payload['current_editable_fields']=local_view(card,review['findings'])
        else:
            payload['last_independent_review']=old['value']
            payload['current_candidate']=card
            # Individually indexed UTF-8 string table is lossless and keeps original observations.
            strings={}
            def encode(v):
                if isinstance(v,dict):return {k:encode(x) for k,x in v.items()}
                if isinstance(v,list):return [encode(x) for x in v]
                if isinstance(v,str) and len(v)>24:
                    if v not in strings:strings[v]=len(strings)
                    return {'$text':strings[v]}
                return v
            payload['current_candidate']=encode(card)
            payload['verbatim_text_by_index']=list(strings)
            payload['encoding']='Every {$text:n} expands to verbatim_text_by_index[n]. Examine the complete candidate independently.'
        delta=json.dumps(payload,ensure_ascii=False,separators=(',',':'))
        request_hash=hashlib.sha256((prefix+delta+json.dumps(schema,sort_keys=True)).encode()).hexdigest()
        from .responses_history import cache_key
        from .semantic_wire import runtime_release_sha256
        from agent_retarget.astra_client import formal_responses
        ordered=formal_responses(old_wire['request_target'])
        key=cache_key([cp['roles'][role]['sha256'],cp['manifest_sha256'],role,prefix,schema])
        def before(target):
            if any(old_wire['request_target'].get(k)!=target.get(k) for k in ('provider','base_url','endpoint','model','network_route','response_mode','account_id')):
                raise ValueError('Continuation route differs from the parent')
            dump(ledger/'REQUEST.json',dict(role=role,request_target=target,request_sha256=request_hash,
                parent=binding(parent['path']),previous_response_id=parent['response_id'],
                continuity='host_checkpoint',prompt_cache_key=key if ordered else None,image_sha256=[p['sha256'] for p in attachments],new_image_sha256=[p['sha256'] for p in extra],prior_image_sha256=old['image_sha256'],
                delta=payload))
        try:
            result=infer(delta,images=[Path(p['path']) for p in attachments],timeout=900,output_schema=schema,
                         developer_prefix=prefix,before_dispatch=before,
                         **(dict(prompt_cache_key=key,image_position='before_text') if ordered else {}))
        except AstraError as err:
            dump(ledger/'ERROR.json',dict(status=err.status,message=str(err),provenance=err.provenance,
                provider_error=str(err.raw_response or '')[:1500]))
            raise
        raw=result['raw_response']
        text=result['text']
        atomic_text(ledger/'OUTPUT.txt',text)
        wire=ledger/'RESPONSE.json'
        dump(wire,dict(response_id=raw['id'],previous_response_id=raw.get('previous_response_id'),
            request_sha256=request_hash,image_sha256=result['dispatched_image_sha256'],usage=result.get('usage'),
            output_sha256=digest(ledger/'OUTPUT.txt'),latency_s=result['latency_s'],transport=result['transport'],
            request_target=result['request_target'],role=role,runtime_release_sha256=runtime_release_sha256(),
            wire_text_bytes=len(delta.encode()),cache_key=key if ordered else None,prior_received=old['image_sha256'],
            history_image_bytes_sent=sum(Path(p['path']).stat().st_size for p in attachments if p['sha256'] in old['image_sha256']),
            history_image_bytes_omitted=sum(Path(p['path']).stat().st_size for p in historical if p not in attachments)))
        if result['dispatched_image_sha256']!=[p['sha256'] for p in attachments]:
            raise ValueError('Actual role attachments disagree with the selected evidence pages')
        value=json.loads(text)
        jsonschema.validate(value,schema)
        record=dict(value=value,response_id=raw['id'],thread_id=raw['id'],model=raw['model'],usage=result.get('usage'),
                    image_sha256=[p['sha256'] for p in pages],request_sha256=request_hash,
                    parent=parent,role=role,transport_receipt=binding(wire))
        return record,wire
    policy=skill.read_text()+'\n'+(skill.parent/'references/hand-object-nodes.md').read_text()
    source=dict(manifest_sha256=digest(manifest),frame_count=len(frames),rotation=rotation,
        times_s=[r['time_s'] for r in frames],reusable_entities=list(reusable))
    if source_object_descriptor is not None:
        from .strong_semantic_evidence import EVIDENCE_RULE,gt_source
        policy+='\n'+EVIDENCE_RULE
        source['object_motion_gt']=gt_source(source_object_descriptor)
    feedback=review['findings']
    seen={row['frame'] for p in pages for row in p['samples']}
    i=0
    restored=cp.get('restored_author')
    if restored:
        restored_record=checked(restored)
        card=restored_record['value']
        parents['author']=restored_record
        roles['author']=restored
        receipts.append(dict(path=restored['path'],sha256=restored['sha256']))
        card=s.review_candidate(card,receipts,output,i,reusable)
        issues=s.authored_diagnostics(card,len(frames),seen,reusable)
        feedback=issues or review['findings']
        if issues:
            owners={part['id']:part['entity_id'] for part in card['parts']}
            for a,phase in enumerate(card['phases']):
                for b,relation in enumerate(phase['replication']['relations']):
                    owner=owners.get(relation['part_id'])
                    if owner and relation['entity_id']!=owner:
                        feedback.append(dict(path=['phases',a,'replication','relations',b,'entity_id'],current=relation['entity_id'],part=relation['part_id'],declared_part_owner=owner))
            feedback.append(dict(scene_members=card['scene_setup']['members'],inclusion_audit=card['scene_setup']['inclusion_audit'],instruction='Resolve the declared mode and relevance consistently with the actual movable articulated head. Use the retained passive neck relation; the mounting shown in RGB does not establish an independent world-fixed support.'))
    while True:
        if not (restored and not issues and i==0):
            author='02_card_%02d'%i
            rec,wire=dispatch('author',author,policy+'\n'+s.CARD_INSTRUCTIONS+'\n'+s.CHECKPOINT_INSTRUCTIONS+
                '\nContinue your existing object-centric draft. Address every independent finding locally, preserving detailed anatomy, identity and the full source clock. Return targeted edits only. Numeric path indices are zero-based. Explicitly resolve asset dispositions against the admitted identities and preserve uncertainties.',
                dict(feedback=feedback,host_contract='Reuse entity IDs must exactly match admitted meshes, also in dependent arrays. A registered assembly can retain its narrative name but component mesh entities must bind individually. Supply only briefs for generate dispositions. Use environment for a support actor and carry its entity ID in the goal/support statement. Local field edits only.',missing_landmarks=[r for r in review['landmarks'] if r['status']=='missing'],
                     admitted_assets=descriptions,snapshot_index=inventory(card)),s.CARD_EDITS)
            path=output/(author+'.json')
            patch=rec['value']
            rec['revision_delta']=patch
            rec['value']=s.apply_card_edits(card,patch,normalize=s.complete_card_anatomy)
            card=rec['value']
            dump(path,rec)
            roles['author']=dict(**binding(path),response_id=rec['response_id'],wire=str(wire),wire_sha256=digest(wire))
            receipts.append(binding(path))
            edits.extend(patch['edits'])
            candidate=s.review_candidate(card,receipts,output,i,reusable)
            issues=s.authored_diagnostics(candidate,len(frames),seen,reusable)
            if issues:
                card=candidate
                dump(output/f'02_validation_{i:02d}.json',dict(errors=issues))
                feedback=[*review['findings'],*issues]
                i+=1
                continue
            if candidate is not card:
                edits.append(dict(deterministic_normalization=receipts[-1]))
                card=candidate
        lab='03_review_%02d'%i
        rec,wire=dispatch('reviewer',lab,policy+'\n'+s.REVIEW_INSTRUCTIONS+'\n'+s.CHECKPOINT_REVIEW+'\n'+s.SCENE_REVIEW,
            dict(candidate_edits_since_last_review=edits,snapshot_index=inventory(card),
                 instruction='Independently review the complete revised candidate under the original standards, with exactly one hand finding for every declared frame and side.'),s.HAND_REVIEW)
        path=output/(lab+'.json')
        dump(path,rec)
        roles['reviewer']=dict(**binding(path),response_id=rec['response_id'],wire=str(wire),wire_sha256=digest(wire))
        receipts.append(binding(path));review=rec['value'];edits=[]
        feedback=s.review_gaps(review,card['phases'],seen,schema=s.SCHEMA,check_anatomy=True)
        if not feedback:
            source['reviewed_frames']=sorted(seen)
            return s.seal_reviewed_semantic_card(manifest,output,source=source,review=review,card=card,receipts=receipts,evidence=pages,skill=skill)
        known={(r['frame'],tuple(r['box'])) for p in pages for r in p['samples']}
        qs=s.sample_queries(review['questions'],frames,known,4)
        if qs:
            pages.extend(s.render_samples(frames,qs,output/f'04_recheck_{i:02d}',rotation))
            seen.update(r['frame'] for r in qs)
        i+=1
