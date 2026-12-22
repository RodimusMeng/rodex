"""Send repeated anatomical rows once while preserving original card paths and values."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import re

REFERENCE = '$anatomy_row'
TABLE = 'verbatim_anatomy_rows'


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def compact_card_context(context):
    """Replace only repeated, identical anatomy records in this role's current input."""
    frequencies = Counter()
    encoded_rows = {}
    def collect(value):
        if isinstance(value, list):
            for child in value:
                collect(child)
        elif isinstance(value, dict):
            if REFERENCE in value or TABLE in value:
                raise KeyError('Reserved transport key already present')
            if value.keys() & {'segment', 'joint', 'authority'}:
                record = compact_json(value)
                encoded_rows[id(value)] = record
                frequencies[record] += 1
            for child in value.values():
                collect(child)
    try:
        collect(context)
    except KeyError:
        return context
    # Count the table entry as well. Keep ordinary short or single-use rows inline.
    eligible = {s for s,n in frequencies.items()
                if n > 1 and (n-1)*len(s.encode()) > n*(len(REFERENCE)+10)+2}
    if not eligible:
        return context
    indices = {}
    entries = []
    def pack(value):
        if isinstance(value, list):
            return [pack(child) for child in value]
        if not isinstance(value, dict):
            return value
        signature = encoded_rows.get(id(value))
        if signature in eligible:
            if signature not in indices:
                indices[signature] = len(entries)
                entries.append(value)
            return {REFERENCE:indices[signature]}
        return {k:pack(child) for k,child in value.items()}
    packed = pack(context)
    packed[TABLE] = entries
    packed['anatomy_row_encoding'] = ('Each {"$anatomy_row":n} is the exact object at verbatim_anatomy_rows[n]. '
                                       'All original array positions and field paths apply after expansion. '
                                       'Use original field paths and expanded values in your reply.')
    if 'anatomy_row_encoding' in context or len(compact_json(packed).encode()) >= len(compact_json(context).encode()):
        return context
    return packed


def wire_delta(context, images):
    packed = compact_card_context(context)
    payload = compact_json(packed) + '\n\nAttached image index from left-to-right, top-to-bottom within each page. ' + compact_json([page['samples'] for page in images])
    return payload, dict(wire_text_sha256=hashlib.sha256(payload.encode()).hexdigest(),
                         wire_text_bytes=len(payload.encode()),
                         shared_anatomy_rows=len(packed[TABLE]) if packed is not context else 0)


def snapshot_repair_scope(card, issues, findings):
    """Select validated, snapshot-local author errors. Other findings retain complete context."""
    if not issues or not findings or any(not isinstance(s, str) for s in [*issues, *findings]):
        return {}
    if set(issues) != set(findings):
        return {}
    positions = {}
    for i, phase in enumerate(card.get('phases', [])):
        for j, state in enumerate(phase.get('key_hand_states', [])):
            key = (phase.get('id'), state.get('frame'))
            if key in positions:
                return {}
            positions[key] = (i, j)
    selected = {}
    for issue in issues:
        match = re.match(r'^([^/]+)/F([0-9]+)/[^:]+: (?:in this hand snapshot, add missing digits |add the named concurrent hands )', issue)
        if not match:
            return {}
        pos = positions.get((match[1], int(match[2])))
        if pos is None:
            return {}
        selected.setdefault(pos[0], set()).add(pos[1])
    return selected


def scoped_snapshot_card(card, selected):
    """Keep source goals and nearby object states. Send full anatomy at each editable snapshot."""
    phases = []
    omitted = 0
    for i, phase in enumerate(card['phases']):
        snapshots = []
        for j, state in enumerate(phase['key_hand_states']):
            if j in selected.get(i, ()):
                snapshots.append(state)
                continue
            hands = []
            for hand in state['hands']:
                hands.append({k:v for k,v in hand.items() if k != 'fingers'})
                omitted += len(hand['fingers'])
            snapshots.append(dict(state, hands=hands))
        phases.append(dict(phase, key_hand_states=snapshots))
    return dict(card, phases=phases), omitted


def ordered_author_input(context, images):
    """Place this role's actual current card ahead of images and changing feedback."""
    if not isinstance(context.get('previous_card'),dict) or 'input_layout' in context:
        delta, trace = wire_delta(context,images)
        return [], delta, trace
    static_fields = ('source_frames','first_time_s','last_time_s','display_clockwise_degrees',
                     'user_task_requirement','admitted_reusable_entity_ids','provided_named_assets','scan')
    static = {name:context[name] for name in static_fields if name in context}
    card = context['previous_card']
    selected = snapshot_repair_scope(card, context.get('current_host_card_errors'), context.get('prior_issues'))
    omitted = 0
    if selected:
        card, omitted = scoped_snapshot_card(card, selected)
    phases = card.get('phases')
    split_phases = bool(selected and omitted)
    if split_phases:
        groups = [compact_card_context({'previous_card_fields': {k: v for k, v in card.items() if k != 'phases'},
                                        'previous_card_phase_count': len(phases)})]
        groups.extend(compact_card_context({'previous_card_phase_index': index, 'phase': phase})
                      for index, phase in enumerate(phases))
    else:
        groups = [compact_card_context({'previous_card': card})]
    remaining = {name:value for name,value in context.items() if name not in static and name != 'previous_card'}
    remaining['input_layout'] = ('The preceding text items supply the unchanged source fields and the current '
                                 'previous_card. Combine these fields and this message as one input. Use the '
                                 'original expanded card field paths when proposing edits.')
    if split_phases:
        remaining['input_layout'] += (' Reassemble previous_card from previous_card_fields plus phases in their '
                                      'original zero-based previous_card_phase_index order. Expand anatomical row '
                                      'references using the verbatim table in the same item.')
    if selected:
        remaining['snapshot_repair'] = dict(
            editable=[dict(phase_index=i, snapshot_indices=sorted(js)) for i,js in sorted(selected.items())],
            omitted_finger_records=omitted,
            instruction='Edit the named key_hand_states only. Finger detail outside them is archived in the '
                        'unchanged full card. Omission from this repair view does not mean unknown or absent. '
                        'The host applies edits to that full card and independent review receives the result.')
    events = [{'role':'user','content':compact_json(group)} for group in [static, *groups] if group]
    delta, trace = wire_delta(remaining,images)
    prior = [event['content'].encode() for event in events]
    trace['ordered_context_events'] = [dict(sha256=hashlib.sha256(text).hexdigest(),bytes=len(text)) for text in prior]
    trace['wire_text_bytes'] += sum(len(text) for text in prior)
    trace['shared_anatomy_rows'] += sum(len(group.get(TABLE, [])) for group in groups)
    trace['ordered_card_phase_items'] = len(phases) if split_phases else 0
    trace['omitted_archived_finger_records'] = omitted
    return events, delta, trace


@lru_cache(maxsize=1)
def runtime_release_sha256():
    root = Path(__file__).resolve().parents[3]
    if not root.name.startswith('runtime_release_'):
        return None
    signature = hashlib.sha256((root/'RELEASE_MANIFEST.json').read_bytes()).hexdigest()
    if root.name != 'runtime_release_' + signature[:20]:
        raise ValueError('Loaded semantic runtime differs from its release manifest')
    return signature


def targeted_edit_input(card, issues, feedback, pages):
    """Restrict deterministic host corrections to identified fields and original source pages."""
    if not issues or list(feedback)!=list(issues):
        return None
    phases=card['phases']
    paths=set()
    frame_ids=set()
    for issue in issues:
        if issue.startswith('asset_briefs:'):
            paths.add(('asset_briefs',))
            frame_ids.update(f for row in card['asset_briefs'] for f in row['reference_frames'])
            continue
        snapshot=re.match(r'^([^/]+)/F([0-9]+)/[^:]+: (?:in this hand snapshot, add missing digits |add the named concurrent hands )',issue)
        if snapshot:
            phase_id,frame_text=snapshot.groups();frame=int(frame_text)
            hits=[(i,j) for i,phase in enumerate(phases) if phase['id']==phase_id
                  for j,state in enumerate(phase['key_hand_states']) if state['frame']==frame]
            if len(hits)!=1:return None
            i,j=hits[0]
            paths.add(('phases',i,'key_hand_states',j));frame_ids.add(frame)
            continue
        prefix,_,message=issue.partition(': ')
        if prefix.startswith('F') and prefix[1:].isdigit() and message.startswith('describe the object action'):
            frame=int(prefix[1:])
            matches=[(i,j) for i,phase in enumerate(phases) for j,state in enumerate(phase['key_hand_states']) if state['frame']==frame]
            if len(matches)!=1:return None
            i,j=matches[0]
            paths.add(('phases',i,'key_hand_states',j));frame_ids.add(frame)
            continue
        matches=[(i,ph) for i,ph in enumerate(phases) if ph['id']==prefix]
        if len(matches)!=1:return None
        i,phase=matches[0]
        if message.startswith('acceptance_checks'):
            paths.add(('phases',i,'acceptance_checks'))
            frame_ids.update(row['frame'] for page in pages for row in page['samples'] if phase['start']<=row['frame']<=phase['end'])
        elif message == 'state which fingers coordinate, stay parked or act independently':
            digits = {'thumb','index','middle','ring','little'}
            for j,state in enumerate(phase['key_hand_states']):
                for k,hand in enumerate(state['hands']):
                    grouped = {digit for group in hand['finger_groups'] for digit in group['digits']}
                    if grouped != digits or any(not group['digits'] for group in hand['finger_groups']):
                        paths.add(('phases',i,'key_hand_states',j,'hands',k,'finger_groups'))
                        frame_ids.add(state['frame'])
        elif message == 'select received key frames within the phase and cover every relevant hand':
            paths.add(('phases',i,'key_hand_states'))
            frame_ids.update(row['frame'] for page in pages for row in page['samples']
                             if phase['start'] <= row['frame'] <= phase['end'])
        elif message.startswith('compare the first and last source-witnessed hold'):
            anchors={int(x) for x in re.findall(r"'frame': ([0-9]+)",message)}
            if not anchors:return None
            frame_ids.update(anchors)
            states=phase['key_hand_states']
            for n,frame in enumerate(sorted(anchors-set(row['frame'] for row in states))):
                paths.add(('phases',i,'key_hand_states',len(states)+n))
            for j,state in enumerate(states):
                if state['frame'] in anchors:paths.add(('phases',i,'key_hand_states',j))
        else:return None
    found={row['frame'] for page in pages for row in page['samples']}
    if not paths or not frame_ids or frame_ids-found:return None
    relevant=[page for page in pages if frame_ids.intersection(row['frame'] for row in page['samples'])]
    paths = {path for path in paths if not any(path[:n] in paths for n in range(1,len(path)))}
    local=[]
    for i,phase in enumerate(phases):
        relevant_paths=sorted(path for path in paths if path[:2]==('phases',i))
        if not relevant_paths:continue
        row={key:phase[key] for key in ('id','start','end','entity_ids','part_ids','effect_ids','contacts','checkpoint','support_during')}
        row['phase_index']=i
        for path in relevant_paths:
            field=path[2]
            if len(path)==3:
                row[field]=phase[field]
            elif len(path)==4 and path[3]<len(phase[field]):
                row.setdefault('key_hand_states_by_index',{})[str(path[3])]=phase[field][path[3]]
            elif len(path)==7 and path[-1]=='finger_groups':
                state=phase[field][path[3]]
                hand=state['hands'][path[5]]
                groups=row.setdefault('finger_groups_by_hand',[])
                groups.append(dict(snapshot_index=path[3],hand_index=path[5],frame=state['frame'],
                    hand=hand['hand'],whole_hand=hand['whole_hand'],actions=state['actions'],
                    digit_roles=[dict(digit=f['digit'],role=f['role']) for f in hand['fingers']],
                    finger_groups=hand['finger_groups']))
        row['existing_snapshot_frames']=[state['frame'] for state in phase['key_hand_states']]
        local.append(row)
    scope={'allowed_paths':[list(path) for path in sorted(paths)],'frames':sorted(frame_ids)}
    view=dict(scope,object_objective=card['object_objective'],entities=card['entities'],parts=card['parts'],
              effects=card['effects'],phases_by_original_index=local)
    if ('asset_briefs',) in paths:view['asset_briefs']=card['asset_briefs']
    return scope,view,relevant


def author_page_hashes(record, pages):
    scope=record.get('host_repair_scope')
    if not scope:
        return [p['sha256'] for p in pages]
    anchors=set(scope['frames'])
    return [p['sha256'] for p in pages if any(row['frame'] in anchors for row in p['samples'])]
