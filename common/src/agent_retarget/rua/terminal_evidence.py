"""Choose source-clock anchors for the final semantic phase."""


def terminal_frames(phases, frame_count):
    """Keep entry, midpoint and cutoff even when the tail is short."""
    end = frame_count - 1
    phase = max((row for row in phases if row['frame_range'][1] == end),
                key=lambda row: row['frame_range'][0], default=None)
    if phase is None:
        return ()
    start = phase['frame_range'][0]
    return tuple(sorted({start, (start + end) // 2, end}))


def observed_end_holds(node):
    """Return the hand and entity only when the source witnesses the maintained grip at cutoff."""
    end = node.get('end')
    return {(g['hand'], g['entity_id']) for g in node.get('grasp_relationships', ())
            if g['behavior'] == 'maintaining' and any(
                g[k]['authority'] == 'observed' and end in g[k]['frames']
                for k in ('posture', 'grip_location'))}


def validate_terminal_load(grasp, node, cutoff, received_frames, *, final_phases=()):
    """A stronger physical demand is declared before a trial and kept distinct from RGB evidence."""
    rule = grasp.get('terminal_load')
    if rule is None:
        return
    if node['end'] != cutoff:
        raise ValueError(f"Phase {node.get('id', '?')} ends at F{node['end']}; terminal_load is for cutoff F{cutoff}. "
                         f"Available cutoff phases: {list(final_phases)}. For an earlier release use an in-phase check.")
    if cutoff not in received_frames:
        raise ValueError(f'Bind the received source RGB for cutoff F{cutoff} to this phase before declaring terminal_load.')
    if (not isinstance(rule, dict)
            or rule.get('expect') not in ('loaded', 'released')
            or rule.get('basis_kind') not in ('physical_objective', 'source_observation')
            or not isinstance(rule.get('basis'), str) or not rule['basis'].strip()):
        raise ValueError('Bind terminal_load to received cutoff RGB, the final phase, expect=loaded/released, '
                         'basis_kind=physical_objective/source_observation and the specific evidence or task goal.')
    key = (grasp['hand'], grasp['entity_id'])
    if rule['expect'] == 'released' and key in observed_end_holds(node):
        raise ValueError('Cutoff RGB describes a maintained grip. Reconcile the source node before declaring release.')
    if rule['basis_kind'] == 'source_observation':
        behavior = 'maintaining' if rule['expect'] == 'loaded' else 'releasing'
        if not any((g['hand'], g['entity_id']) == key and g['behavior'] == behavior and any(
                g[k]['authority'] == 'observed' and cutoff in g[k]['frames']
                for k in ('posture', 'grip_location')) for g in node.get('grasp_relationships', ())):
            raise ValueError('Cutoff RGB has no such observed grasp state. Identify the physical objective separately.')
    parts = rule.get('object_geometries', [])
    if not isinstance(parts, list) or any(not isinstance(part, str) or not part for part in parts):
        raise ValueError('object_geometries must list current compiled material surfaces on the named object.')
    groups = rule.get('material_groups', [])
    if (not isinstance(groups, list) or any(not isinstance(group, list) or not group or
            any(name not in grasp['hand_geometries'] for name in group) for group in groups)):
        raise ValueError('Each terminal material group names alternative compiled hand surfaces from this grasp check.')
    if rule['expect'] == 'released' and (groups or parts):
        raise ValueError('A released hand is measured across all its loaded surfaces on the instance.')
    if rule.get('continuous') not in (None, False, True) or (
            rule.get('continuous') and rule['expect'] != 'loaded'):
        raise ValueError('Use continuous=true only for a stated load objective through the full terminal phase.')


def judge_terminal_load(runs, *, hand, hand_geometries, rule, end_time, instance_id, object_contact=False):
    """Test positive normal contact on the demanded surfaces. Report gaps without attributing support force."""
    field = 'terminal_hand_material_load'
    result = dict(field=field, hand=hand, instance_id=instance_id, expect=rule['expect'],
                  basis_kind=rule['basis_kind'], basis=rule['basis'],
                  continuous=bool(rule.get('continuous')), finding='undetermined')
    if not runs or abs(runs[-1]['last_source_time_s'] - end_time) > 1.e-7:
        return dict(result, reason='Retrieve an independent solver witness covering the source cutoff.')
    groups = [set(group) for group in rule.get('material_groups', [])] or [set(hand_geometries)]
    if not object_contact and rule['expect'] == 'loaded' and any(not group for group in groups):
        return dict(result, reason='Bind the actual hand and object instance to the final phase grasp check.')
    parts = set(rule.get('object_geometries', ()))
    gaps = []
    last = []
    covered = total = 0
    previous_met = True
    for run in runs:
        last = [pair for pair in run['pairs'] if pair[0] == hand]
        eligible = {pair[1] for pair in last if pair[3] not in ('avoid', 'outside_intended_region')
                    and (not parts or pair[2] in parts)}
        if object_contact:
            # A load objective concerns the object. Keep the requested anatomy in the accompanying diagnostic.
            acting = [p for p in run['pairs'] if p[0] in ('left','right') and p[3] != 'avoid']
            satisfied = not last if rule['expect'] == 'released' else bool(acting)
            if rule['expect'] == 'loaded':
                last = acting
        else:
            satisfied = not last if rule['expect'] == 'released' else all(eligible.intersection(group) for group in groups)
        total += run['steps']
        if satisfied:
            covered += run['steps']
        elif not gaps or previous_met:
            gaps.append(dict(start=run['first_source_time_s'], end=run['last_source_time_s'], steps=run['steps']))
        else:
            gaps[-1]['end'] = run['last_source_time_s']
            gaps[-1]['steps'] += run['steps']
        previous_met = satisfied
    violated = bool(gaps) if result['continuous'] else not satisfied
    result.update(finding='contradicted' if violated else 'supported', terminal_pairs=last,
                  met_steps=covered, solver_steps=total, cutoff_source_time_s=runs[-1]['last_source_time_s'],
                  gap_count=len(gaps), first_gap=gaps[0] if gaps else None, last_gap=gaps[-1] if gaps else None)
    if violated:
        gap = gaps[0] if result['continuous'] else gaps[-1]
        result['first_exceedance'] = dict(source='independent_solver_sample', source_time_s=gap['start'],
                                          value=0, object_id=instance_id)
    if object_contact:
        result.update(field='functional_terminal_hand_contact',
                      interpretation='Positive contact is necessary for the declared direct hand-load objective. Verify actual support, motion and handoff in the replay.')
    return result
