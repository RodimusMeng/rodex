"""Evidence-bound, revisable semantic records for a single video episode.

This module stores the agent's claims; it never converts task names or object
names into asserted actions. Image, measurement and reference bindings must be
supplied by the host from the current authorized source and checked separately.
"""
from copy import deepcopy
import hashlib
import json


def initialize(source_value, *, source_id, source_session_sha256, camera_id):
    if not source_id or not camera_id or len(source_session_sha256) != 64:
        raise ValueError('Source identity, source session digest and camera required')
    for name in ('objects', 'intervals', 'unresolved', 'next_perception_steps'):
        if not isinstance(source_value.get(name), list):
            raise ValueError('Missing original observation field: '+name)
    original = deepcopy(source_value)
    return dict(schema='dex-episode-semantics-v1', source_id=source_id,
        camera_id=camera_id, source_session_sha256=source_session_sha256,
        source_observation=original, original_observation_unchanged=True,
        task_goal=dict(status='unresolved', description=None, evidence_handles=[]),
        observed_effect=dict(status='unresolved', description=None, evidence_handles=[]),
        participants=deepcopy(original['objects']),
        events=[dict(event_id='source_event_%03d'%i, start_s=e['start_s'], end_s=e['end_s'],
            observed_description=e['description'], source_hands=deepcopy(e.get('hands',[])),
            source_frames=deepcopy(e.get('evidence_frames',[])),
            action_hypotheses=[], contact_hypotheses=[], unknowns=[]) for i,e in enumerate(original['intervals'])],
        part_bindings=[], revisions=[], reference_version=None,
        input_scope='Original permitted stream and derived evidence only; no future GT in generation',
        semantic_card_is_not_reference_acceptance=True)


def revise(card, *, reference_version, claims, verified_evidence):
    """Append claims bound to actual host-verified handles; preserve prior views.

    The host registry must distinguish original frames, estimated RGB-D, native
    generated views and measurements and must exclude future GT from generation.
    An unavailable item is recorded unresolved rather than inferred as fact.
    """
    if not reference_version or not isinstance(claims, list) or not isinstance(verified_evidence, dict):
        raise ValueError('Current reference and host evidence registry are required')
    valid_types={'task_goal','observed_effect','participant','event_action','contact_relation','part_binding','uncertainty'}
    valid_status={'observed','inferred','unknown','contradicted'}
    old=deepcopy(card)
    for claim in claims:
        if claim.get('type') not in valid_types or claim.get('status') not in valid_status:
            raise ValueError('Claim requires a known type and observation status')
        handles=claim.get('evidence_handles',[])
        if not isinstance(handles,list) or any(h not in verified_evidence for h in handles):
            raise ValueError('Claim references unavailable host evidence')
        if claim['status']=='observed' and not handles:
            raise ValueError('Observed claims require actually received evidence')
        for h in handles:
            evidence=verified_evidence[h]
            if evidence.get('contains_future_gt') is not False:
                raise ValueError('GT or unverified source cannot enter generation')
            if evidence.get('kind') in ('original_rgb','estimated_rgbd') and evidence.get('camera_id') != card['camera_id']:
                raise ValueError('Source evidence must use the permitted original camera')
            if evidence.get('kind') in ('generated_native','measurement') and evidence.get('reference_version') != reference_version:
                raise ValueError('Generated evidence belongs to another reference version')
        if claim['type']=='part_binding' and not all(claim.get(k) for k in ('source_part','asset_part','native_part')):
            raise ValueError('Part binding must explicitly name source, asset and native parts')
        if claim['type'] in ('event_action','contact_relation') and claim.get('event_id') not in {e['event_id'] for e in card['events']}:
            raise ValueError('Action hypothesis must identify a real event')
    rev=dict(reference_version=reference_version,claims=deepcopy(claims),
             evidence_handles=sorted({h for c in claims for h in c.get('evidence_handles',[])}))
    rev['sha256']=hashlib.sha256(json.dumps(rev,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    old['revisions'].append(rev);old['reference_version']=reference_version
    for claim in claims:
        entry=deepcopy(claim)
        entry.update(reference_version=reference_version,revision_sha256=rev['sha256'])
        kind=claim['type']
        if kind in ('task_goal','observed_effect'):
            old[kind]=entry
        elif kind=='part_binding':
            old['part_bindings'].append(entry)
        elif kind in ('event_action','contact_relation'):
            event=next(e for e in old['events'] if e['event_id']==claim['event_id'])
            event['action_hypotheses' if kind=='event_action' else 'contact_hypotheses'].append(entry)
        elif kind=='uncertainty' and claim.get('event_id'):
            event=next((e for e in old['events'] if e['event_id']==claim['event_id']),None)
            if event is not None:event['unknowns'].append(entry)
    return old
