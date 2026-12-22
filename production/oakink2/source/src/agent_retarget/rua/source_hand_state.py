"""Translate received source anatomy into native contact-review requirements."""


CONTEXT_ONLY_REFERENCE = "The original RGB hand and entity relationship"


def maintained_grasp_gaps(phase):
    """Compare the first and last witnessed hold of each hand/object with anatomical anchors."""
    hold_phase = phase.get('replication', {}).get('kind') in ('carry', 'hold')
    witnessed = {}
    for grasp in phase.get('grasp_relationships', ()):
        if grasp['behavior'] == 'maintaining':
            pair = (grasp['hand'], grasp['entity_id'])
            frames = witnessed.setdefault(pair, set())
            for fact in (grasp['posture'], grasp['grip_location']):
                if fact['authority'] == 'observed':
                    frames.update(f for f in fact['frames'] if phase['start'] <= f <= phase['end'])
    for row in phase.get('contacts', ()):
        if row['relation']['authority'] != 'observed':
            continue
        sides = ('left', 'right') if row['hand'] == 'both' else (row['hand'],)
        for hand in sides:
            pair = (hand, row['entity_id'])
            if hand in ('left', 'right') and (hold_phase or pair in witnessed):
                witnessed.setdefault(pair, set()).update(
                    f for f in row['relation']['frames'] if phase['start'] <= f <= phase['end'])
    covered = {(snapshot['frame'], hand['hand'], action['entity_id'])
               for snapshot in phase.get('key_hand_states', ())
               for action in snapshot['actions'] for hand in snapshot['hands']
               if hand['hand'] in action['actors']
               and not (hand.get('orientation_reference') == CONTEXT_ONLY_REFERENCE
                        and hand.get('wrist_orientation', {}).get('authority') == 'unknown'
                        and hand.get('palm_orientation', {}).get('authority') == 'unknown')}
    return [dict(frame=f, hand=hand, entity_id=entity)
            for (hand,entity), frames in sorted(witnessed.items()) if frames
            for f in sorted({min(frames), max(frames)}) if (f,hand,entity) not in covered]


def contact_patches(hand):
    """Return source material facets including clearances and uncertainty for visual inspection."""
    regions = [('palm', 'palm', hand.get('palm_contact_state'), hand['palm_contacts'])]
    regions.extend((finger['digit'], unit['segment'], unit.get('contact_state'), unit['contacts'])
                   for finger in hand['fingers'] for unit in finger['units'])
    return [dict(digit=digit, segment=segment, state=state, **contact)
            for digit, segment, state, contacts in regions for contact in contacts]


def key_contact_requirements(phase):
    """Keep a tip distinct in source evidence while resolving its bearing native link."""
    records = set()
    for snapshot in phase.get('key_hand_states', ()):
        for hand in snapshot['hands']:
            for patch in contact_patches(hand):
                if (patch['observation']['authority'] != 'observed' or patch['state'] in ('unknown', 'clear')
                        or patch.get('role') == 'clearance'):
                    continue
                actor = 'pinky' if patch['digit'] == 'little' else patch['digit']
                link = {'middle':'intermediate','tip':'distal'}.get(patch['segment'],patch['segment'])
                records.add((snapshot['frame'],hand['hand'],patch['entity_id'],actor,link))
    return [dict(frame=frame,hand=hand,entity_id=entity,actor=actor,link=link)
            for frame,hand,entity,actor,link in sorted(records)]


def matches_native_surface(source, check, geometry):
    """Resolve an exact native link or an explicitly justified source-frame substitution."""
    for name in check['hand_geometries']:
        role = geometry.get(name, {})
        if role.get('hand') != source['hand'] or not role.get('actor'):
            continue
        if (role['actor'], role.get('link')) == (source['actor'], source['link']):
            return True
        for adaptation in check.get('surface_adaptations', ()):
            if (isinstance(adaptation, dict) and type(adaptation.get('source_frame')) is int
                    and adaptation['source_frame'] == source['frame']
                    and adaptation.get('source_actor') == source['actor']
                    and adaptation.get('source_link') == source['link']
                    and adaptation.get('native_geometry') == name
                    and isinstance(adaptation.get('reason'), str) and adaptation['reason'].strip()):
                return True
    return False


def missing_kinematic_contacts(requirements, events_by_frame, geometry):
    """Compare each observed source patch against same-frame compiled contact checks."""
    missing = []
    for row in requirements:
        pairs = events_by_frame.get(row['frame'], ())
        targets = row.get('instance_ids', [row['entity_id']])
        if not any(pair['hand'] == row['hand'] and pair['object_id'] in targets
                   and matches_native_surface(row, pair, geometry) for pair in pairs):
            missing.append(row)
    return missing


def index_measured_contacts(events_by_frame, plan, packet):
    """Index only the measured hand surfaces in the declared material region at each observed frame."""
    from .reference_acceptance import interaction_geometry

    report = interaction_geometry(plan, packet)
    for measured in report['measured']:
        for instant, names in zip(packet['measurements'], measured['measured_hand_geometries_at_instants'], strict=True):
            frame = instant.get('original_frame_index')
            if type(frame) is int and names:
                pair = dict(measured['pair'], hand_geometries=names)
                events_by_frame.setdefault(frame, []).append(pair)
