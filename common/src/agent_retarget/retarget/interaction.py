"""Immutable official roles and explicit relation candidates, not success labels.

Assembly siblings and descriptions resolve identities. No source nickname,
hand-order heuristic, or Astra answer is used to supply official task truth.
"""
import re


def _contact_groups(ids, objects):
    """A listed assembly is one contact obligation, not a touch of every part.

    Separate objects remain separate obligations. Official instance roots alone
    establish grouping; proximity, names and agent guesses cannot merge objects.
    """
    groups = {}
    for oid in ids:
        root = objects.get(oid, {}).get('instance_root_id') or oid
        groups.setdefault(root, []).append(oid)
    return list(groups.values())


def compile_interactions(context,tracked_ids):
    tracked=set(map(str,tracked_ids));objects=context['objects'];stages=[]
    descriptions={oid:row.get('description',{}).get('obj_name','') for oid,row in objects.items() if oid in tracked}
    for segment in context['segments']:
        annotation=segment['annotation'];primitive=annotation['primitive'];roles={};missing=set()
        for side,suffix in [('left','lh'),('right','rh')]:
            ids=list(annotation.get('obj_list_'+suffix) or []);missing.update(set(ids)-tracked)
            roles[side]=dict(primitive=annotation.get('primitive_'+suffix),object_ids=ids,
                contact_groups=_contact_groups(ids,objects),
                official_interval_half_open=segment['hand_intervals_half_open'][side])
        operated=list(annotation.get('obj_list') or []);missing.update(set(operated)-tracked)
        manipulated=sorted({oid for role in roles.values() if role['primitive']==primitive
                            for oid in role['object_ids']})
        relation=None
        if primitive in {'remove_lid','put_on_lid','uncap','cap'}:
            candidates=[]
            for lid in operated:
                if lid not in tracked or not re.search(r'\b(lid|cap)\b',descriptions.get(lid,''),re.I):continue
                root=objects[lid].get('instance_root_id')
                for body in sorted(tracked-{lid}):
                    if objects.get(body,{}).get('instance_root_id')==root and root not in (None,lid):
                        name=descriptions.get(body,'')
                        if not re.search(r'\b(lid|cap)\b',name,re.I):candidates.append(dict(lid=lid,body=body,assembly_root=root))
            relation=dict(kind='closure',candidates=candidates,
                status='identity_resolved_geometry_review_required' if len(candidates)==1 else 'unresolved',
                physical_model_certified=False,reason='Official assembly identity and part descriptions; joint/friction/topology not inferred from operation name')
        elif primitive in {'place_inside','take_outside','place_asbestos_mesh','place_on','stack'}:
            description=segment.get('description',{}).get('seg_desc','').lower()
            candidates=[]
            for oid,name in descriptions.items():
                if oid in operated or re.search(r'\b(lid|cap)\b',name,re.I):continue
                cleaned=re.sub(r'\s+body\b','',name.lower()).strip()
                # Full name, or its container noun when a description names only
                # "the box"; retain ambiguity instead of choosing nearest.
                nouns=[n for n in ('box','mug','cup','bowl','bottle','container','plate','rack','tripod','shelf') if re.search(r'\b'+n+r'\b',cleaned)]
                if (cleaned and cleaned in description) or any(re.search(r'\b'+n+r'\b',description) for n in nouns):
                    candidates.append(oid)
            kind={'place_inside':'containment','take_outside':'extraction'}.get(primitive,'support_placement')
            relation=dict(kind=kind,manipulated_objects=manipulated,target_candidates=sorted(candidates),
                status='identity_resolved_geometry_review_required' if len(candidates)==1 else 'unresolved',
                physical_model_certified=False,reason='Official operation description matched to tracked object names; interior topology requires independent geometry review')
        stages.append(dict(segment_id=segment['segment_id'],primitive=primitive,official_roles=roles,
            operated_object_ids=operated,manipulated_object_ids=manipulated,
            transient=segment.get('transient',False),description=segment.get('description',{}),
            missing_tracked_identities=sorted(missing),relation=relation,functional_success=None))
    return dict(version='dex-official-interaction-contract-v2',source_sequence=context['source_sequence'],
        task_target=context.get('task_target'),tracked_object_ids=list(map(str,tracked_ids)),object_names=descriptions,
        stages=stages,official_truth_immutable=True,astra_operation_hypotheses_are_separate=True,
        functional_success_established=False,distillation=False)
