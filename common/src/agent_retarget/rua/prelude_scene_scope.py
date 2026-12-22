"""Task-relative scene scope, independent of mesh-generation and trajectory roles."""
from pathlib import Path

ROLE_TO_MODE = {
    'tracked_target': 'moving_body',
    'passive_dynamic': 'passive_body',
    'fixed_physical': 'fixed_geometry',
    'embodiment': 'hand_model',
    'visual_reference': 'reference_only',
}
AUXILIARY_REFINEMENT = 'For auxiliary members such as pads, blocks, fixtures and work surfaces, retain a measured or fitted approximation once the target has the required initial pose, actual support, clearance and interpretable operation. Record unobservable dimensions as simulation assumptions in the existing finding. Reopen only for evidence affecting the target pose, load, trajectory, functional interaction or its evaluation. If this effect is unresolved, inspect the target interaction on the existing model first. A single work surface may represent coplanar visual layers. For a missing support whose only function is initial elevation, measure the top against the target underside and use a single fixed box with a sufficient footprint. Judge a mating or working surface by its function in this phase.'

PHYSICAL = {'tracked_target','passive_dynamic','fixed_physical','embodiment'}


def validate_inclusion(card):
    setup=card['scene_setup']
    entities={r['id']:r for r in card['entities']}
    members={r['entity_id']:r for r in setup['members']}
    audit=setup['inclusion_audit']
    coverage={r['entity_id']:r for r in audit}
    if len(coverage)!=len(audit) or coverage.keys()!=entities.keys():
        raise ValueError('Inclusion audit needs exactly one decision for each named entity, including omissions')
    for ident,row in coverage.items():
        entity=entities[ident]
        role=row['relevance']
        if not row['removal_consequence'].strip():
            raise ValueError(f'{ident}: explain the task consequence of removing this entity')
        if role in PHYSICAL:
            if row['independent_instances']!=1:
                raise ValueError(f'{ident}: split independently placed physical instances into separate entity IDs')
            if entity['disposition']=='omit' or ident not in members:
                raise ValueError(f'{ident}: relevant physical entity cannot be omitted')
            m=members[ident]
            if m['mode']!=ROLE_TO_MODE[role] or m['collision'] not in ('physical','pending'):
                raise ValueError(f'{ident}: {role} requires {ROLE_TO_MODE[role]} with physical collision intent')
            if role=='passive_dynamic' and set(entity['roles']) & {'manipulated','tool'}:
                raise ValueError(f'{ident}: a motion target cannot be classified as untracked passive context')
            if role=='embodiment' and entity['disposition']=='generate':
                raise ValueError(f'{ident}: bind the selected native hand, not a generated human hand asset')
        elif role=='irrelevant':
            if entity['disposition']!='omit':
                raise ValueError(f'{ident}: omit nonconsequential scenery rather than generating it')
        elif role=='visual_reference':
            if entity['disposition'] not in ('omit','reuse','proxy'):
                raise ValueError(f'{ident}: visual-only reference does not require new physical generation')
            if ident in members and (members[ident]['mode']!='reference_only'
                    or members[ident]['collision']=='physical'):
                raise ValueError(f'{ident}: visual-only reference must not contribute collision')
        else:
            raise ValueError(f'{ident}: unknown physical relevance')


def scope_by_id(card):
    """Legacy records remain readable, without pretending their coverage was audited."""
    return {r['entity_id']:r for r in (card.get('scene_setup') or {}).get('inclusion_audit',[])}


def member_route(entity, setup, audit_row):
    role=audit_row['relevance']
    mode=ROLE_TO_MODE.get(role)
    return dict(physics_role=role, source_pose_track_required=role=='tracked_target',
                independent_instances=audit_row['independent_instances'],
                physical_collision_required=role in PHYSICAL,
                geometry_route=entity['disposition'], native_mode=mode,
                removal_consequence=audit_row['removal_consequence'],
                evidence=audit_row['evidence'],
                assembly_route={
                    'tracked_target':'tracked_object_geometry_and_pose',
                    'passive_dynamic':'registered_passive_prop',
                    'fixed_physical':'finite_support_or_registered_fixed_fixture',
                    'embodiment':'selected_native_hand',
                    'visual_reference':'source_evidence_only',
                    'irrelevant':'omit',
                }[role])


def validate_passive_coverage(card, registered, tracked_object_ids=()):
    """Check existing reviewed native assembly: passive members need no poses in motion."""
    needed={ident for ident,row in scope_by_id(card).items()
            if row['relevance']=='passive_dynamic'}
    if not needed:
        return dict(required=[],registered=[],missing=[],unexpected_tracked=[])
    by_id={r['object_id']:r for r in registered}
    correct={i for i in needed if i in by_id
             and by_id[i].get('scene_geometry_role')=='registered_passive_prop'
             and by_id[i].get('environment_stationary') is False}
    return dict(required=sorted(needed),registered=sorted(correct),missing=sorted(needed-correct),
                unexpected_tracked=sorted(needed & set(tracked_object_ids)))


def validate_support_footprints(card):
    setup = card['scene_setup']
    supported = {e['id'] for e in card['entities'] if 'support' in e['roles']}
    needed = {m['entity_id'] for m in setup['members']
              if m['mode']=='fixed_geometry' and m['collision'] in ('physical','pending')
              and m['entity_id'] in supported}
    rows = setup['support_footprints']
    footprints = {row['entity_id']:row for row in rows}
    if len(footprints)!=len(rows) or footprints.keys()!=needed:
        missing = sorted(needed - footprints.keys())
        unexpected = sorted(footprints.keys() - needed)
        duplicate = sorted(ident for ident in footprints
                           if sum(row['entity_id']==ident for row in rows)>1)
        raise ValueError(
            "Set scene_setup.support_footprints by entity ID. "
            f"Add missing {missing}; remove unexpected {unexpected}; deduplicate {duplicate}. "
            "For an unseen outline use unresolved and cite the uncertainty.")
    for ident, row in footprints.items():
        evidence = row['evidence']
        if not evidence['statement'].strip() or (
                row['outline'] in ('rectangle','circle') and evidence['authority']=='unknown'):
            raise ValueError(f'{ident}: cite the visible outline or mark it unresolved')


def simple_support(card, ident):
    setup = card.get('scene_setup') or {}
    item = next((row for row in card['entities'] if row['id']==ident), {})
    if 'support' not in item.get('roles',()) or set(item['roles']) - {'support','background'}:
        return False
    relations = [r for r in setup.get('relations',()) if ident in (r['subject'],r['reference'])]
    if any(ident in (r['subject'],r['reference']) for r in setup.get('attachment_sites',())):
        return False
    return bool(relations) and all(r['kind'] in ('height_difference','initial_placement','support')
                                  for r in relations)


def assembly_coverage(card, scene_rows, support_ids, registered, tracked_object_ids=(), *,
                      support_geometry=()):
    """Compare the work order with verified actual scene components, not prose."""
    passive=validate_passive_coverage(card,registered,tracked_object_ids)
    scene_by_id={r['entity']:r for r in scene_rows}
    fixtures={r['object_id'] for r in registered
              if r.get('scene_geometry_role')=='registered_fixed_fixture'
              and r.get('environment_stationary') is True}
    from agent_retarget.rgbd.support_footprint import matches_outline

    footprints={r['entity_id']:r['outline'] for r in
                (card.get('scene_setup') or {}).get('support_footprints', [])}
    components={r['component_id']:r for r in support_geometry}
    needed={i for i,r in scope_by_id(card).items() if r['relevance']=='fixed_physical'} | footprints.keys()
    bound={}
    claimed_supports=set()
    missing=[]
    footprint_mismatches=[]
    for ident in sorted(needed):
        outline=footprints.get(ident)
        if simple_support(card,ident):
            outline=None
        if ident in fixtures and outline not in ('rectangle','circle'):
            bound[ident]=dict(kind='fixed_fixture',object_id=ident)
            continue
        component_ids=scene_by_id.get(ident,{}).get('support_component_ids',[])
        if (component_ids and len(set(component_ids))==len(component_ids)
                and set(component_ids)<=set(support_ids) and not claimed_supports.intersection(component_ids)):
            bound[ident]=dict(kind='observed_support',component_ids=component_ids)
            claimed_supports.update(component_ids)
            if outline in ('rectangle','circle'):
                if len(component_ids)!=1 or not matches_outline(components.get(component_ids[0],{}),outline):
                    footprint_mismatches.append(dict(entity_id=ident, expected=outline,
                                                     component_ids=component_ids))
                else:
                    bound[ident]['outline']=outline
        else:
            missing.append(ident)
    return dict(passive=passive,fixed=dict(required=sorted(needed),bindings=bound,missing=missing),
        footprint_mismatches=footprint_mismatches,
        complete=not (passive['missing'] or passive['unexpected_tracked'] or missing
                      or footprint_mismatches),
        note='Coverage checks physical membership/roles before compile; geometric fidelity still needs scene projection review.')


FIDELITY_FIELDS = ('outline_and_proportions', 'working_geometry', 'visible_finish', 'placement')


def scene_fidelity_requirements(setup):
    """Check that every physical member has an attributed reconstruction work item."""
    rows = setup.get('fidelity_requirements', [])
    required = {member['entity_id'] for member in setup['members']
                if member['mode'] in ('moving_body','passive_body','fixed_geometry')}
    items = {row['entity_id']:row for row in rows}
    if set(items)!=required or len(items)!=len(rows):
        raise ValueError('Write one reconstruction requirement per physical entity. '
                         f'Missing: {sorted(required-items.keys())}. Extra: {sorted(items.keys()-required)}.')
    return items


def validate_fidelity_findings(requirements, findings, received_frames, *, require_ready):
    """Cover each source work item on the current compiled preview."""
    rows = {row['entity_id']:row for row in findings}
    if rows.keys()!=requirements.keys() or len(rows)!=len(findings):
        raise ValueError('Check each work-order entity once on the compiled scene. '
                         f'Missing: {sorted(requirements.keys()-rows.keys())}.')
    for entity, row in rows.items():
        results = row['results']
        if set(results) != set(FIDELITY_FIELDS):
            raise ValueError(f'{entity}: expected results for {list(FIDELITY_FIELDS)}, got {sorted(results)}.')
        if not row['frames'] or not row['finding'].strip():
            raise ValueError(f'{entity}: supply comparison frames and the observed physical feature.')
        missing_frames = set(row['frames']) - received_frames
        if missing_frames:
            raise ValueError(f'{entity}: frames {sorted(missing_frames)} have no received comparison on this '
                             f'work order. Current paired frames: {sorted(received_frames)}. Use a witnessed '
                             'comparison or request the necessary frames from the current scene.')
        statuses={}
        for key,result in results.items():
            if isinstance(result,dict):
                frames=set(result['frames'])
                if not frames or not result['observation'].strip():
                    raise ValueError(f'{entity}/{key}: cite the actual compared feature or measurement and its frame.')
                if unwitnessed := frames - received_frames:
                    raise ValueError(f'{entity}/{key}: missing current comparison images for {sorted(unwitnessed)}.')
                statuses[key]=result['status']
            else:
                statuses[key]=result  # Retained earlier itemized receipts.
        if any(status not in ('ready','revise','bounded_uncertainty') for status in statuses.values()):
            raise ValueError(f'{entity}: use a valid finding status for each criterion.')
        open_items = [key for key,status in statuses.items() if status!='ready' and key!='visible_finish']
        if open_items and not row['next_action'].strip():
            raise ValueError(f'{entity}: name the revision or the next observation for {", ".join(open_items)}.')
        if require_ready:
            defects = [key for key in open_items if statuses[key]=='revise']
            if defects:
                raise ValueError(f'{entity} needs revision for {", ".join(defects)}. {row["next_action"]}')
