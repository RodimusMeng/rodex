"""Project a verified Prelude operation into the current role's task book."""
from .operation_task import DOMAINS, SCHEMA


def project_reviewed_operation(operation, source, received):
    overview = operation.overview()
    packet = operation.packet
    if (source['manifest_sha256'] != packet['source']['manifest_sha256']
            or source['frame_count'] != len(operation.clock)):
        raise ValueError('The reviewed operation must belong to this role’s original video')
    observed_frames = {frame for row in received.values() for frame in row['frame_indices']}
    if not {0, source['frame_count']-1} <= observed_frames:
        raise ValueError('Inspect the original first and last frames in this role, then call bind_reviewed_operation')

    card = operation.card
    phases = list(operation.phases.values())
    event_ids = [phase['id'] for phase in phases]
    participants = [dict(id=row['id'], name=row['name'], roles=row['roles'])
                    for row in card['entities'] if row['disposition']!='omit']
    for side in ('left', 'right'):
        if any(phase['hand'] in (side, 'both') for phase in phases):
            prefix = 'hand:'+side
            while any(row['id']==prefix for row in participants):
                prefix += ':actor'
            participants.append(dict(id=prefix, name=side+' hand', roles=['hand']))

    events = []
    for index, phase in enumerate(phases):
        first, last = phase['start'], phase['end']
        if first==last:
            if last+1<len(operation.clock):
                last += 1
            elif first:
                first -= 1
        events.append(dict(id=phase['id'], name=phase['label'],
                           interval_s=[operation.clock[first],operation.clock[last]],
                           predecessors=event_ids[index-1:index] if index else []))

    obligations = []

    def add(domain, event_scope, claim, check, *, description=None):
        relevant = set(claim['frames'])
        citations = sorted((key for key,row in received.items() if relevant.intersection(row['frame_indices'])),
                           key=lambda key: (-len(relevant.intersection(received[key]['frame_indices'])),key))[:3]
        status = claim['authority'] if citations else 'unknown'
        item = dict(id=f'prelude:{domain}:{len(obligations)+1}', domain=domain, status=status,
                    event_ids=event_scope, description=description or claim['statement'],
                    evidence_ids=citations, source_frames=sorted(relevant),
                    verification=dict(method='Compare the cited source frames and current candidate in this phase.',
                                      expected=check, owner='current reference or native operation agent'))
        if status=='unknown':
            item['reason'] = claim['basis'] if citations else (
                'The reviewed Prelude frames have no matching image receipt in this role. '
                'Inspect the cited frames before resolving the relation.')
        obligations.append(item)

    add('intent', event_ids, card['activity'], overview['object_objective']['statement'])
    for effect in card['effects']:
        related = [phase['id'] for phase in phases if effect['id'] in phase['effect_ids']]
        add('function', related, effect['visible_outcome'], effect['verification'],
            description=effect['required_state'])
    for phase in phases:
        scope = [phase['id']]
        checkpoint = phase.get('checkpoint', {})
        ready = checkpoint.get('pass_condition',phase['final_state']['statement'])
        relation = checkpoint.get('hand_object_check',phase['preserve'])
        object_check = checkpoint.get('object_state_check',phase['orientation_after']['statement'])
        add('grasp', scope, phase['wrist_palm_and_grip'], relation)
        add('approach', scope, phase['approach_path_speed'], phase['preserve'])
        add('orientation', scope, phase['orientation_after'], object_check)
        for field in ('support_before', 'support_during', 'support_after'):
            add('support', scope, phase[field], ready)
        add('sequence', scope, phase['change'], ready)

    coverage = {}
    for domain in DOMAINS:
        statuses = {row['status'] for row in obligations if row['domain']==domain}
        coverage[domain] = next(status for status in ('unknown','inferred','observed') if status in statuses)
    return dict(schema=SCHEMA, source=source, summary=overview['object_objective']['statement'],
                participants=participants, events=events, obligations=obligations,
                uncertainties=card['uncertainties'], coarse_guidance=None, coverage=coverage,
                extensions=dict(reviewed_prelude=dict(task_card_sha256=overview['task_card_sha256'],
                                                     source_endpoints_received=True)))
