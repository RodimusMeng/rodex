"""Read the original RGB before geometric preparation and seal a reviewed task card."""
from agent_retarget.case_phase_timing import timed

import argparse
from collections import Counter
import re
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path

import jsonschema
from PIL import Image, ImageDraw, ImageOps

from agent_retarget.common import atomic_text, digest, dump
from .prelude_scene_scope import FIDELITY_FIELDS

LEGACY_SCHEMA = 'dex-prelude-rgb-task-card-v1'
SCHEMA_V2 = 'dex-prelude-rgb-task-card-v2'
SCHEMA_V3 = 'dex-prelude-rgb-task-card-v3'
SCHEMA = 'dex-prelude-rgb-task-card-v4'
SKILL = 'library/skills/analyze-prelude-semantics/SKILL.md'


def obj(**fields):
    return dict(type='object', properties=fields, required=list(fields), additionalProperties=False)


def array(item):
    return dict(type='array', items=item)


def choice(*values):
    return dict(type='string', enum=list(values))


TEXT = dict(type='string')
INTEGER = dict(type='integer')
IDS = array(TEXT)
FRAMES = array(INTEGER)
WHO = choice('left', 'right', 'both', 'other', 'indeterminate', 'none')
CLAIM = obj(statement=TEXT, authority=choice('observed', 'inferred', 'unknown'), frames=FRAMES, basis=TEXT)
QUERY = obj(frame=INTEGER, box=array(dict(type='number')), question=TEXT)
SCAN = obj(activity=CLAIM, intervals=array(obj(start=INTEGER, end=INTEGER, change=CLAIM)),
           scene_candidates=array(CLAIM), questions=array(QUERY))
SCENE_ORDER_SCAN = obj(**SCAN['properties'],construction_candidates=array(obj(
    id=TEXT,name=TEXT,kind=choice('support','clearance','opening','alignment','containment','attachment'),
    counterpart_id=TEXT,function=TEXT,source_basis=CLAIM,frame=INTEGER,
    target_box=array(dict(type='number')),counterpart_box=array(dict(type='number')))))
ENTITY = obj(id=TEXT, name=TEXT, roles=array(choice('manipulated', 'tool', 'target', 'receiver',
    'support', 'fixture', 'obstacle', 'background', 'other', 'passive_prop', 'hand')),
    disposition=choice('reuse', 'proxy', 'generate', 'omit', 'query'),
    participation=CLAIM, location_and_support=CLAIM, representation_reason=TEXT)
PART = obj(id=TEXT, entity_id=TEXT, name=TEXT, role=CLAIM,
    mobility=choice('fixed', 'hinge', 'slider', 'other_movable', 'removable', 'unknown'),
    observed_motion_or_fixed_relation=CLAIM, required_geometry=TEXT, required_movement_and_clearance=TEXT,
    unresolved_parameters=IDS, check_on_compiled_asset=TEXT)
EFFECT = obj(id=TEXT, entity_ids=IDS, part_ids=IDS, required_state=TEXT, visible_outcome=CLAIM, verification=TEXT)
CONTACT = obj(hand=WHO, hand_region=TEXT, entity_id=TEXT, part_ids=IDS, relation=CLAIM)
PHASE = obj(id=TEXT, label=TEXT, start=INTEGER, end=INTEGER, change=CLAIM, hand=WHO,
    entity_ids=IDS, part_ids=IDS, effect_ids=IDS,
    initial_state=CLAIM, approach_path_speed=CLAIM, wrist_palm_and_grip=CLAIM,
    contacts=array(CONTACT), support_before=CLAIM, support_during=CLAIM, support_after=CLAIM,
    orientation_before=CLAIM, orientation_after=CLAIM, orientation_reference=TEXT,
    final_state=CLAIM, preserve=TEXT, allowed_adjustment=TEXT)
BRIEF = obj(entity_id=TEXT, part_ids=IDS, phase_ids=IDS, reference_frames=FRAMES, visual_requirements=IDS,
    functional_requirements=IDS, unknowns=IDS, compiled_checks=IDS)
SCENE_MEMBER = obj(entity_id=TEXT, mode=choice('moving_body','passive_body','fixed_geometry','reference_only','hand_model'),
    geometry=IDS, initial_pose=CLAIM, collision=choice('physical','visual_only','pending'),
    assembly_check=TEXT)
SCENE_RELATION = obj(id=TEXT, subject=TEXT, reference=TEXT, phase_ids=IDS,
    kind=choice('height_difference','support','initial_placement','clearance','opening','alignment','containment','attachment','other'),
    requirement=CLAIM, check=TEXT, if_unresolved=TEXT)
SCENE_SCOPE_ROW = obj(entity_id=TEXT,
    relevance=choice('tracked_target','passive_dynamic','fixed_physical','embodiment','visual_reference','irrelevant'),
    independent_instances=dict(type='integer',minimum=1),
    removal_consequence=TEXT, evidence=CLAIM)
SCENE_SETUP = obj(datum=CLAIM, members=array(SCENE_MEMBER), relations=array(SCENE_RELATION))
# Retained cards keep their exact historical schema. Only new author outputs require
# an explicit inclusion audit; older cards are never silently certified as complete.
SCENE_SETUP['properties']['inclusion_audit']=array(SCENE_SCOPE_ROW)
SUPPORT_FOOTPRINT = obj(entity_id=TEXT, outline=choice('rectangle','circle','irregular','unresolved'),
                        evidence=CLAIM)
SCENE_SETUP['properties']['support_footprints']=array(SUPPORT_FOOTPRINT)
SCENE_SETUP['properties']['fidelity_requirements']=array(obj(entity_id=TEXT,
    **{field:CLAIM for field in FIDELITY_FIELDS}))
SCENE_SETUP['properties']['attachment_sites']=array(obj(
    id=TEXT, subject=TEXT, reference=TEXT, subject_region=TEXT, reference_region=TEXT,
    location=CLAIM, check=TEXT, collision_required=dict(type='boolean')))
AUTHOR_SCENE_SETUP=dict(SCENE_SETUP,
    required=[*SCENE_SETUP['required'],'inclusion_audit','support_footprints','fidelity_requirements','attachment_sites'])
GUIDANCE = obj(phase_ids=IDS, entity_ids=IDS, part_ids=IDS, frames=FRAMES, question_or_action=TEXT,
    check=TEXT, if_unresolved=TEXT)
UNCERTAINTY = obj(phase_ids=IDS, description=CLAIM, next_evidence=TEXT, downstream_consequence=TEXT)
CARD = obj(activity=CLAIM, scene=CLAIM, entities=array(ENTITY), parts=array(PART), effects=array(EFFECT),
    phases=array(PHASE), natural_motion_principles=array(CLAIM), asset_briefs=array(BRIEF),
    downstream=obj(depth=array(GUIDANCE), tracking=array(GUIDANCE), kinematics=array(GUIDANCE),
                   dynamics=array(GUIDANCE)), uncertainties=array(UNCERTAINTY))
REVIEW = obj(verdict=choice('pass', 'revise'), findings=array(obj(severity=choice('critical', 'note'),
    section=TEXT, correction=TEXT, frames=FRAMES)), questions=array(QUERY))

APPROACH = obj(origin=CLAIM, corridor=CLAIM, precontact_shape=CLAIM, acquisition=CLAIM)
RELATION = obj(relation=choice('pose', 'clearance', 'contact', 'support', 'orientation', 'progress', 'effect'),
    subject=TEXT, entity_id=TEXT, part_id=TEXT, reference=TEXT, interval=choice('entry', 'during', 'exit'),
    constraint=choice('preserve', 'adapt', 'investigate'), evidence=CLAIM, check=TEXT, if_unresolved=TEXT)
REPLAY = obj(kind=choice('setup', 'approach', 'acquire', 'carry', 'hold', 'regrasp', 'actuate', 'place',
    'release', 'withdraw', 'other'), left_hand=CLAIM, right_hand=CLAIM,
    approach=choice('visible', 'already_engaged', 'obscured', 'not_applicable'),
    approach_cues=dict(anyOf=[APPROACH, {'type':'null'}]), relations=array(RELATION))
CARD_V2 = obj(**(CARD['properties'] | {'phases': array(obj(**PHASE['properties'], replication=REPLAY))}))
REVIEW_V2 = obj(**REVIEW['properties'], landmarks=array(obj(event=TEXT, phase_ids=IDS, frames=FRAMES,
    status=choice('captured', 'missing', 'uncertain'))))
HAND_REVIEW = obj(**REVIEW_V2['properties'], hand_findings=array(obj(
    phase_id=TEXT, frame=INTEGER, hand=choice('left','right'),
    posture_and_coordination=TEXT, material_relation_and_object_action=TEXT,
    source_agreement=choice('supported','overclaimed','omitted','uncertainty_preserved'))))
FRAME_FACT = obj(statement=TEXT, authority=choice('observed', 'inferred', 'unknown'))
CHECKPOINT_SAMPLE = obj(frame=INTEGER, reference=TEXT, relative_pose=FRAME_FACT, contact=FRAME_FACT,
                        support=FRAME_FACT, functional_direction=FRAME_FACT, basis=TEXT)
CHECKPOINT = obj(goal=TEXT, pass_condition=TEXT, samples=array(CHECKPOINT_SAMPLE))
OBJECT_POSE_SAMPLE = obj(**CHECKPOINT_SAMPLE['properties'], object_pose=FRAME_FACT)
OBJECT_POSE_CHECKPOINT = obj(goal=TEXT, pass_condition=TEXT, object_state_check=TEXT,
                            hand_object_check=TEXT, samples=array(OBJECT_POSE_SAMPLE))
CARD_V3 = obj(**(CARD_V2['properties'] | dict(
    operation_narrative=CLAIM,
    phases=array(obj(**PHASE['properties'], replication=REPLAY, checkpoint=CHECKPOINT)))))
CARD_V4 = obj(**(CARD_V3['properties'] | dict(
    object_objective=CLAIM,
    phases=array(obj(**PHASE['properties'], replication=REPLAY, checkpoint=OBJECT_POSE_CHECKPOINT)))))
CARD_V4['properties']['scene_setup']=SCENE_SETUP
GRASP_SURFACE = obj(
    actor=choice('thumb','index','middle','ring','little','palm','web','uncertain'),
    segment=choice('tip','distal','middle','proximal','palm','web','uncertain'),
    surface=choice('pad','side','back','edge','uncertain'),
    object_part_id=TEXT, role=choice('opposition','support','direction','guidance','clearance','uncertain'),
    contact=CLAIM)
GRASP_RELATIONSHIP = obj(hand=choice('left','right'), entity_id=TEXT,
    behavior=choice('acquiring','maintaining','adjusting','releasing','bracing','pressing'),
    posture=CLAIM, grip_location=CLAIM, support_and_motion=CLAIM, surfaces=array(GRASP_SURFACE))
PHASE_CHECK = obj(id=TEXT,
    domain=choice('object_goal','hand_object','support','working_direction','clearance'),
    entity_id=TEXT, reference=TEXT, when=choice('entry','during','exit'),
    expected=CLAIM, verification=TEXT, allowed_variation=TEXT)
DIGITS = ('thumb','index','middle','ring','little')
LOCAL_CONTACT = obj(entity_id=TEXT,part_id=TEXT,hand_surface=TEXT,object_side=TEXT,
    role=choice('opposition','support','actuation','guide','stabilize','clearance','unknown'),observation=FRAME_FACT)
FINGER_UNIT = obj(segment=choice('proximal','middle','distal','tip'),direction=FRAME_FACT,
    contact_state=choice('contact','clear','unknown'),contacts=array(LOCAL_CONTACT))
JOINT_STATE = obj(joint=choice('cmc','mcp','pip','dip','ip'),flexion=FRAME_FACT,
    degree_range=dict(anyOf=[dict(type='null'),dict(type='array',minItems=2,maxItems=2,items=dict(type='number'))]),
    estimate_basis=TEXT)
FINGER_STATE = obj(digit=choice(*DIGITS),role=FRAME_FACT,units=array(FINGER_UNIT),joints=array(JOINT_STATE))
HAND_CONFIGURATION = obj(hand=choice('left','right'),orientation_reference=TEXT,
    whole_hand=FRAME_FACT,wrist_orientation=FRAME_FACT,palm_orientation=FRAME_FACT,
    palm_contact_state=choice('contact','clear','unknown'),palm_contacts=array(LOCAL_CONTACT),
    fingers=array(FINGER_STATE),finger_groups=array(obj(digits=array(choice(*DIGITS)),coordination=FRAME_FACT)))
FUNCTION_STATE = obj(part_id=TEXT,working_direction=FRAME_FACT,operation=FRAME_FACT,outcome=FRAME_FACT)
CONCURRENT_ACTION = obj(entity_id=TEXT,actors=array(choice('left','right','environment')),
    goal=TEXT,motion=FRAME_FACT,object_orientation=FRAME_FACT,hand_object_direction=FRAME_FACT,
    supported_region=FRAME_FACT,function=dict(anyOf=[FUNCTION_STATE,dict(type='null')]))
KEY_HAND_STATE = obj(frame=INTEGER,hands=array(HAND_CONFIGURATION),actions=array(CONCURRENT_ACTION))

PHASE_DETAILS = CARD_V4['properties']['phases']['items']
PHASE_DETAILS['properties'].update(grasp_relationships=array(GRASP_RELATIONSHIP),
                                   acceptance_checks=array(PHASE_CHECK),key_hand_states=array(KEY_HAND_STATE))
AUTHOR_PHASE = dict(PHASE_DETAILS,required=[*PHASE_DETAILS['required'],'grasp_relationships',
                                           'acceptance_checks','key_hand_states'])
AUTHOR_CARD=dict(CARD_V4,required=[*CARD_V4['required'],'scene_setup'],
                 properties=dict(CARD_V4['properties'],scene_setup=AUTHOR_SCENE_SETUP,
                                 phases=array(AUTHOR_PHASE)))
PHASE_DETAIL_FIELDS = ('grasp_relationships', 'acceptance_checks', 'key_hand_states')
CARD_EXTENSION = obj(operation_narrative=CLAIM, object_objective=CLAIM,
                     checkpoints=array(obj(phase_id=TEXT, checkpoint=OBJECT_POSE_CHECKPOINT,
                         **{key:PHASE_DETAILS['properties'][key] for key in PHASE_DETAIL_FIELDS})),
                     scene_setup=AUTHOR_SCENE_SETUP)
CARD_SCHEMAS = {LEGACY_SCHEMA:CARD, SCHEMA_V2:CARD_V2, SCHEMA_V3:CARD_V3, SCHEMA:CARD_V4}
CHECKPOINT_SCHEMAS = {SCHEMA_V3, SCHEMA}
EDIT_PATH = array(dict(anyOf=[TEXT, INTEGER]))
CARD_EDITS = obj(edits=array(dict(anyOf=[
    obj(path=EDIT_PATH, replacement_json=TEXT),
    obj(path=EDIT_PATH, grasp_relationship=GRASP_RELATIONSHIP),
])))


def _function_binding_context(card, issues):
    """Return the actual named source interfaces for a functional edit."""
    phase_names = {str(issue).split('/', 1)[0].split(':', 1)[0]
                   for issue in issues if 'key_hand_states[].actions[].function' in str(issue)
                   or 'link each action, actor and functional part' in str(issue)}
    if not phase_names:
        return []
    parts = {row['id']: row for row in card['parts']}
    effects = {row['id']: row for row in card['effects']}
    rows = []
    for index, phase in enumerate(card['phases']):
        if phase['id'] not in phase_names:
            continue
        rows.append(dict(phase_id=phase['id'], phase_index=index,
            part_owners=[dict(part_id=part_id, entity_id=parts[part_id]['entity_id'],
                              name=parts[part_id]['name'], mobility=parts[part_id]['mobility'])
                         for part_id in phase['part_ids'] if part_id in parts],
            effects=[dict(effect_id=eid, part_ids=effects[eid]['part_ids'])
                     for eid in phase['effect_ids'] if eid in effects],
            snapshots=[dict(index=i, frame=state['frame'], actions=[
                dict(index=k, entity_id=a['entity_id'], actors=a['actors'], part_id=(a['function'] or {}).get('part_id'))
                for k,a in enumerate(state['actions'])]) for i,state in enumerate(phase['key_hand_states'])]))
    return rows


def apply_card_edits(card, revision, *, normalize=None, snapshot_scope=None, allowed_paths=()):
    """Replace only the fields named by the author, then validate the full card."""
    from copy import deepcopy

    paths = []
    conflicts = []
    for index,edit in enumerate(revision['edits']):
        path = tuple(edit['path'])
        if path[:1] == ('previous_card',):
            path = path[1:]
        if allowed_paths and not any(path[:len(prefix)]==tuple(prefix) for prefix in allowed_paths):
            raise ValueError(f'Edit {list(path)} is outside the supplied repair fields')
        if snapshot_scope and (len(path) < 4 or path[0] != 'phases' or type(path[1]) is not int
                or path[2] != 'key_hand_states' or type(path[3]) is not int
                or path[3] not in snapshot_scope.get(path[1], ())):
            raise ValueError('This edit needs the complete source card. Restore full-card context before editing another field.')
        if not path:
            conflicts.append(f'edit {index} has an empty field path')
        else:
            for prior_index,prior in enumerate(paths):
                if prior and (path[:len(prior)] == prior or prior[:len(path)] == path):
                    conflicts.append(f'edit {prior_index} {list(prior)} overlaps edit {index} {list(path)}')
        paths.append(path)
    if conflicts:
        raise ValueError('Use distinct, non-overlapping paths. Combine each parent and child change '
                         'in one replacement, or submit disjoint leaf edits. ' + ' | '.join(conflicts))
    if not paths:
        raise ValueError('Return the targeted changes requested by the review')
    result = deepcopy(card)
    for path,edit in zip(paths,revision['edits']):
        parent = result
        for key in path[:-1]:
            if not ((isinstance(parent, dict) and type(key) is str and key in parent)
                    or (isinstance(parent, list) and type(key) is int and 0 <= key < len(parent))):
                raise ValueError(f'Unknown task-card field path {path}')
            parent = parent[key]
        key = path[-1]
        if not ((isinstance(parent, dict) and type(key) is str and
                 (key in parent or path in (('scene_setup',),('scene_setup','fidelity_requirements'),('scene_setup','attachment_sites'))
                  or (len(path)==3 and path[0]=='phases' and key in ('grasp_relationships','acceptance_checks','key_hand_states'))))
                or (isinstance(parent, list) and type(key) is int and 0 <= key <= len(parent))):
            raise ValueError(f'Unknown task-card field path {path}')
        if 'grasp_relationship' in edit:
            if ('replacement_json' in edit or len(path) != 4 or path[0] != 'phases'
                    or type(path[1]) is not int or path[2] != 'grasp_relationships' or type(key) is not int):
                raise ValueError('Use grasp_relationship only for an indexed phase grasp relationship')
            value = deepcopy(edit['grasp_relationship'])
            jsonschema.validate(value, GRASP_RELATIONSHIP)
        else:
            try:
                value = json.loads(edit['replacement_json'])
            except json.JSONDecodeError as error:
                raise ValueError(f'Invalid replacement_json for task-card path {path} at character '
                                 f'{error.pos}: {error.msg}. Return one complete JSON value.') from error
        if isinstance(parent, list) and key == len(parent):
            parent.append(value)
        else:
            parent[key] = value
    if normalize is not None:
        try:
            result = normalize(result)
        except (KeyError, TypeError, AttributeError) as error:
            errors = list(jsonschema.Draft7Validator(CARD_V4).iter_errors(result))
            issue = next((item for item in errors if item.validator == 'required'), None)
            if issue is None:
                raise
            raise ValueError(f"Invalid author edit at {list(issue.absolute_path)}: {issue.message}") from error
    errors=list(jsonschema.Draft7Validator(CARD_V4).iter_errors(result))
    if errors:
        raise ValueError('Invalid edit: '+ ' | '.join(
            f'{list(err.absolute_path)}: {err.message[:360]}' for err in errors[:20]))
    return result


def verification_fields(card, request, parent_sha, count):
    """Bind the authorized verification clauses to the exact reviewed card."""
    if request['parent_sha256'] != parent_sha or not request['reason'].strip():
        raise ValueError('Select the reviewed parent and describe why its verification needs review')
    frames = request['frames']
    if not frames or any(type(i) is not int or not 0 <= i < count for i in frames) or len(set(frames)) != len(frames):
        raise ValueError('Select unique source frames for the verification revision')
    allowed = {('effects', int, 'verification'), ('phases', int, 'checkpoint', 'pass_condition'),
               ('phases', int, 'acceptance_checks', int, 'verification'),
               ('phases', int, 'acceptance_checks', int, 'allowed_variation'),
               ('scene_setup', 'attachment_sites', int, 'check')}
    original = {}
    for path in request['fields']:
        if not isinstance(path,list) or any(type(k) not in (str,int) for k in path):
            raise ValueError('Choose existing verification field paths')
        shape = tuple(int if type(k) is int else k for k in path)
        if shape not in allowed or any(type(k) is int and k < 0 for k in path):
            raise ValueError(f'Outside the verification scope: {path}')
        key = '/' + '/'.join(map(str,path))
        node = card
        for part in path:
            node = node[part]
        if type(node) is not str or key in original:
            raise ValueError(f'A unique existing verification clause is required: {path}')
        original[key] = node
    if not original:
        raise ValueError('Name at least one verification clause')
    return original


def apply_verification_text(card, request, replacements):
    paths = {'/' + '/'.join(map(str,p)): p for p in request['fields']}
    if replacements.keys() != paths.keys() or any(type(t) is not str or not t.strip() for t in replacements.values()):
        raise ValueError('Return one nonempty verification clause for each named field')
    return apply_card_edits(card, {'edits': [dict(path=path, replacement_json=json.dumps(replacements[key]))
                                             for key,path in paths.items()]})


def normalize_author_response(card, scene_bindings=None):
    """Bind explicit entity pairs and keep uncertain source relations investigable."""
    from copy import deepcopy

    card = deepcopy(card)
    for phase in card['phases']:
        for row in phase['replication']['relations']:
            if row['evidence']['authority'] == 'unknown':
                row['constraint'] = 'investigate'
    if scene_bindings:
        relations = []
        for row in card['scene_setup']['relations']:
            pairs = scene_bindings.get(row['id'])
            if not pairs:
                relations.append(row)
                continue
            for index, (subject, reference) in enumerate(pairs):
                key = row['id'] if not index else f'{row["id"]}.{index}'
                relations.append(dict(row, id=key, subject=subject, reference=reference))
        card['scene_setup']['relations'] = relations
    return card


SCENE_INSTRUCTIONS = '''Build the smallest objects-only scene that supports the demonstrated rigid-body action.
Keep manipulated rigid parts, functional counterpart surfaces, clearances and necessary support heights.
Use one working surface for a flat setup. Model separate levels, mat thickness, compliant details or stationary props only when their geometry changes a named support, clearance, load-bearing contact or mechanism.
For granular, liquid, foam, powder, toothpaste and other untracked bulk media, record observed action, donor and receiver as semantics. Keep the container opening, cavity, countertop and rigid tool. Omit separate grains, fluid/deformation simulation, guessed fill/mass and material-effect tests.
For sheet paper, cloth, hair, thin coverings, deforming sponge, tether, plant and loose decorative details, use only the smallest necessary contact surface or simple proxy if the source action depends on it.
Keep rigid tool/target geometry for cutting, writing, wiping, stapling and sealing. Leave fracture, marks, abrasion, adhesion and the deformation itself as observed semantics.
Model real rigid toggles, doors, buttons, connectors and transmission surfaces. Heat, flame, electricity and electronics remain source observations.
A discrete tracked cube, tablet, tool or other separately manipulated rigid piece keeps its own pose and collision geometry.

For each phase write grasp_relationships for every visible or functionally relevant hand/object relation.
Include a hand that enters already holding an object and a supporting hand that keeps its grasp while
another hand acts. Describe the source posture and palm/wrist orientation, where along the actual part
the hand sits, and how the object rotates or stays supported in the grasp. Name each relevant finger
and its actual tip, pad, side, segment, palm or web region. Describe opposition and passive support by
function. Cite received RGB. For occluded surfaces identify what can be seen or is inferred and what
needs another view; do not invent five contacting digits or a newly acquired grasp.
At distinctive contact, support change, regrasp or function frames populate key_hand_states. For each
relevant hand state the gross pose, wrist and palm directional frame, roles and coordinated groups.
For each of all five digits distinguish its fingertip and anatomical segments, their directions and
contact sides, and each flexion joint including the thumb's distinct anatomy. Describe the exact hand
facet and material region of the contacted object, the digit or palm role, and whether this is seen
or inferred. Report rough degree ranges only with a visible basis and the angle convention, or use
null. Keep the coarse action and posture for partly hidden relations and scope unknown to the unresolved hand facet, angle or exact instant. Describe simultaneous actions separately in the same frame.
For each, state object motion, orientation, hand-relative direction, supported part and actual
working part orientation, actuation and effect. Put force claims in replay checks instead of RGB.
Pick the smallest set of anchors that show meaningful contact or finger-role changes. A phase with
no new critical pose may cite the prior pose. Re-witness each maintaining actor at the first and last
visible hold and at functional changes, including during the other hand's action. Describe the extent
along the pad and segment, opposing object side, palm support and digit coordination. For a directional
grip name both endpoints of each visible hand and object axis. Distinguish image angle from 3D pose.
For acceptance_checks, explain the object-centered effect of this phase in operational terms. At each
salient entry, transition or exit, distinguish the demonstrated pose and desired outcome, the acting
hand and supporting actors, the frame or object part used to compare, and what can legitimately vary.
Record visible grip as qualitative context. Anchor acceptance to the object effect, working direction and actual support or release. Allow reasonable alternative fingers, contact locations and wrist orientations.
For use of a tool or receiver, test the working direction and needed clearance against the actual
target. Record evidence that could fail each check; appearance alone cannot prove physical support.
Write scene_setup so a different worker can assemble the scene and show evidence of correct placement.
Start from the effective working support for the whole operation. For a single working level use
the simplest valid support. A table/base underneath an effective tray or plate can be omitted when
nothing contacts or lands on it. Do not count support-of-support as a reason to rebuild a room.
Require separately placed geometry for distinct working levels or when a lip, edge, gap, fixture
or actual path conflict changes the task. Record which phase uses each working surface.
Inventory the complete task workspace over entry, manipulation and exit. For each visible candidate
ask whether removing it would change contacts, support, clearance, collisions, functional outcome,
or only observation/visual registration. Include direct targets, interacting passive bodies,
receivers, fixtures, meaningful supports and obstacles; exclude remote clutter which cannot affect the
operation. Do not reconstruct every object merely because it is visible.
In support_footprints classify each fixed physical support from its original RGB boundary.
After any scene edit, enumerate entity IDs with role support and a fixed_geometry member whose collision
is physical or pending. Supply exactly one footprint for each such ID. Remove old footprints for
reclassified or deleted members. A reconstructed fixed working support with unseen outline still needs
a row with outline unresolved, its reason and source evidence. Do not invent a known outline.
For a rectangle mark the physical straight edges, including opposite edges and their shared right-angle
frame. For a circle use rim observations across separated views, recovering the full circumference
from the supported arc. A support with both straight and rounded sides needs its complete, regular
outline, checked in several source views. Use the simplest shape that preserves that outline and the
usable working area. Treat gaps across connected decorative slats and covered edges separately from
true task-relevant openings. Preserve independently measured height, aspect ratio and horizontal gaps.
Write fidelity_requirements for every physically participating entity, including fixed supports,
receivers and untracked objects. Each row needs source-cited outline_and_proportions, working_geometry,
visible_finish and placement. Describe the regular complete shape behind occlusion, dimensions or ratios
with witnesses, recognizable colors/material and major visual boundaries, useful thickness, openings and
part joins, and initialization relative to actual support. For example, describe a rounded rectangular
wood surface with connected supports as that assembly; an irregular crop boundary is not its shape.
Use separate source views for appreciably different surfaces when available. Keep inferred or
unknown details labeled and name a way to resolve them. Fine grain and irrelevant hardware are optional.
Use unresolved if the outline is ambiguous. Use attachment relations for task-relevant parts
designed to meet, such as a support board and its frame. Describe where they join. Check the
actual connection after assembly. Fasteners and decorative seam details may be simplified.
Inventory every distinct intended permanent seam, socket or mount of every reconstructed physical
assembly in attachment_sites. Walk each part's perimeter and count all attachment locations before authoring.
Use one unique site ID and name the material region on each side. A single part may join the same entity at
several sites. List them separately, including inferred hidden joins with their evidence basis and next view.
Use the same entity ID for an internal join. Mark whether collision must also be continuous at that site.
Identify an intentional articulation or clearance separately, and do not close an observed opening.
In inclusion_audit list every named entity once, including omitted/visual reference entities.
The physical task domain is rigid bodies and rigid mechanisms. A single sheet of paper, incidental
soft material, fine debris and visually tiny decoration normally need no physical authoring.
Retain a visible element only if the source operation, clearance, support or evaluated motion
actually depends on it; represent necessary rigid contact surfaces with the simplest supported
proxy. Keep true source observations and original tracked GT. If task-essential deformation
cannot be represented, mark that physical limitation rather than invent a successful rigid
analogue or omit a task-critical body.
Record untracked bulk media as observed semantics. Install just the necessary rigid geometry.
A stationary surface with one working height can use a single fitted support surface or block.
Preserve additional edges, gaps and levels when they affect the demonstrated object path.
State the relevance, independent instance count, source evidence and concrete consequence of removal.
Use tracked_target for bodies whose motion is evaluated; passive_dynamic for bodies whose physical
response matters but whose trajectory is not a target. Each independently movable relevant entity
needs its own ID, initial pose, geometry and active collision, even if a low-cost primitive is enough.
Do not merge loose neighboring objects into one mesh, fix them in place, or request their complete
tracks just because their contacts matter. A source-stationary loose cup or prop is not necessarily
mechanically fixed: use a passive free body unless the fixture or support role justifies fixing it.
A fixed receiver, multiple support levels, steps,
openings, gaps and partial enclosures require the right physical geometry and spatial relation, not
unnecessary full room reconstruction. Name hands as embodiment/hand_model; use the selected native
robot later, not USDCraft-generated hands. Select the least complex representation that preserves
shape, collision envelope, free space, initial pose and function. For high-impact uncertainty ask
for discriminating evidence; keep nonconsequential unobservables explicit without needless retries.
Use one member for each non-omitted entity. Give its local geometry and extent, initial pose or seating
relation, role as a tracked moving body, untracked passive body, fixed geometry, native hand model or reference only, collision need, and a specific check
in the compiled scene. Treat a task-relevant stationary target, receiver or fixture as a scene member
even when it needs no pose tracking. Indicate which geometry belongs to separate rigid assemblies, which
features need an open interior or gap, and which may be simple finite proxies. Keep room clutter omitted
when its removal has no effect. Use datum to identify the observable vertical and placement reference.
For each consequential relationship name subject, reference, original phases, evidence and the practical
test. Use one exact non-omitted entity ID in each subject and reference field. Put part
names and compound descriptions into requirement or check. Include relative platform height/order, usable boundaries, gaps, entry/lift/release clearance,
support transfer, and relative poses to targets where relevant. Describe an offset along an explicit
axis and name how to measure and check it. Use qualitative direction or uncertainty until metric
calibration is available. Plan how to resolve critical gaps. Each support, fixture, obstacle or receiver
should have at least one concrete relationship. The final functional check names its target or receiver.
Use the per-asset brief for local shape and affordance. Work out placement, support distances, overlap and
multi-object relationships in scene_setup. Inspect scene composition separately from isolated asset compilation.
'''

CARD_INSTRUCTIONS = '''Return the complete structured task card. Read all attached images and the scan as
a hypothesis. Use persistent, unique entity/part/effect/phase IDs. Make phases chronological and cover
frames 0 through the final frame with no gaps. A transition may share its boundary frame. Allocate separate
phases to materially different support transfers, grasp changes, orientation changes and functional work.
A frame index is a zero-based source index. Cite frames actually attached and match each claim to the
appropriate observation. For every claim state the observable evidence or the basis for inference/uncertainty.
Use frame indices for references; session-local input file links do not travel into the handoff.
Do not claim force, metric geometry or concealed contacts from RGB. Track the body part and object part
together. Coarse apparent direction can be in the image plane. Name its frame of reference, and record
rotation angle as uncertain if needed. Include simulated capabilities and compiled checks for required parts,
a brief for each generate entity, and specific evidence-seeking or verification guidance for each tool family.
If there is no relevant instance of a field, use an explicit explanation of why and give evidence. You may
use an empty list for parts if no special parts matter, and for contacts where no contact is visible.
Do not make up a physical or functional effect to fill a field. One or two evidence-supported uncertainties
are better than invented details. Give sufficient detail for depth, object/scene preparation and hand-object
estimation to infer what data and validation they need without reading your conversation.'''

REPLAY_INSTRUCTIONS = '''
For each phase state what each hand is doing, including passive stabilization, rest, absence or unknown.
For approach/acquire/regrasp classify visibility explicitly. An already-held start does not imply a prior reach.
For visible or obscured acquisition give four separate cues: relative starting pose/reference, spatial corridor
and cadence, hand shape and palm/wrist direction before contact, and how fingers/palm enter or close on the
part and how the hand transitions into the next state. Mark invisible details unknown with why and cite the
bracketing frames. Distinguish interrupted/aborted reaches and stabilization from an actual first contact.
For every node provide one to three checkable role-and-part relationships with a named reference, interval,
evidence, acceptance check and next action if unresolved. Prefer object/support/receiver coordinates; an
image-frame cue is only a qualitative image observation. Use an empty entity_id or part_id only when the
relation genuinely needs no such target. Preserve topology, intended orientation, support, meaningful event
order, approach side, and preparation/closure shape when grounded. Permit embodiment-dependent path,
timing, joint and clearance variation that preserves those relationships. Do not impose frame-by-frame angles,
joint copying, unsupported target metrics, or known goals as observed outcomes. A partially hidden touch can
be investigated without inventing its role. Break out any turn, support change or functional outcome whose
omission would change initial placement, asset design or a later action. In asset briefs put task-critical
geometry/functions first; state moving versus fixed parts and required start or rest state when evidenced.
An omitted backdrop may be linked in a phase as an image-registration landmark only; never use it as a
contact, support, clearance, or other task-relation target. Task uncertainties concern the filmed operation;
file creation, review/sign-off and execution status are handled by the host and stay out of the card.
When previous_card is supplied, retain its grounded findings, correct the recorded issues with the attached
evidence, and update cross-references. Return the complete revised card.'''

CHECKPOINT_INSTRUCTIONS = '''
Describe the object's function, receiver, obstacles and sequence of load transfers in operation_narrative. Relate the visible grip region to the compiled centre of mass when that authority exists; otherwise identify what the model must resolve. In each node locate the functional part or axis, reference frame, source-time interval, entry, sustained relation, transition and state for the next node. Cite RGB for grip topology and GT for available motion, units and direction. Preserve digit surfaces, coordination, wrist orientation and uncertainty. Obtain inertial quantities from the compiled model; exact forces cannot be read from RGB.
Write operation_narrative as coherent prose from initial setup through the visible endpoint. Explain
what the person is trying to accomplish, why important intermediate states enable the next action,
how the hands and manipulated parts change roles, and where the filmed evidence ends. Keep the user's
goal distinct from the visible outcome. Do not simply concatenate phase labels.
State in operation_narrative which object(s) carry the primary task effect across the whole episode, which are secondary functional counterparts, tools or receivers, and which mainly need to stay stable. Use their names and entity IDs. In each key node, explicitly state the corresponding primary and secondary grouping for that interval in change, preserve, effects and acceptance prose. Roles may switch or overlap; never prescribe a fixed number or numeric weights. Make active-window pose/orientation, relative relations, functional motion and required terminal/post-release state clear; static lead-in/out is not evidence that an interaction succeeded.
Lead with the manipulated object and its intended effect. Name the target instance, functional part,
reference object or support, and the object state that must change or be preserved. Use the hand motion
to explain how the object state is achieved. For an intermediate node, explain how its object exit
state enables the next node. Specify which parts are visible enough to verify without giving review
thresholds when the video and available geometry cannot establish them.
Each phase has a checkpoint goal and an observable pass condition that distinguishes correct execution
from a plausible wrong alternative. In object_state_check, specify the required position, orientation,
support and functional part direction for the current operation or the next demonstrated step. Name the
task reference, such as the intended work direction, target, receiver, support plane or another part.
In hand_object_check, specify the grasp region and relevant palm, wrist and finger relationships that
make that object state usable. At acquisition, regrasp or a turn, check readiness after grip closure
through the transition. A grasp on the right region can still leave the working face reversed or aimed
away from the work. Say how to detect this in matched source and candidate views or measurements.
Qualify expected readiness when the subsequent action or a pose component is unresolved.
Supply chronological samples on received original frames inside that phase. For each sample describe
object_pose relative to the reference separately from the hand/object relative pose (palm/wrist and
relevant object part). Record contact or opening, support/load owner, functional part direction relative
to the task target, and the shared evidence basis. Use early, intermediate and late evidence where
informative, especially through turns and support transfers. Provide at least two distinct samples if
two received frames lie in the phase, and one where only one is available. Ask for targeted evidence
when it could resolve an important ambiguity. Keep unknown or inapplicable dimensions explicit, and
use the existing preserve, allowed_adjustment and replication fields to state which relationships are
required and which can adapt to the hand and the scene. A visible left-right change is not a measured
three-dimensional angle; projection overlap alone does not establish finger insertion or load transfer.

Write object_objective as a separate short natural-language paragraph with the manipulated object
and its functional parts as the subjects. State the intended outcome and required intermediate
object states: initial support and pose, transitions in support or relative pose, functional direction
or articulation, and the target or receiver state at the end where relevant. Explain why a state
matters to the next task goal. Put checkable object states in effects and link them to the relevant
phases. Distinguish desired outcomes, what the RGB establishes and what is still unknown. Describe
hand pose or motion here only when it is needed to produce or maintain an object state.
'''

REVIEW_INSTRUCTIONS = '''Independently inspect the supplied frames. First list the consequential landmarks
you can see, in order, with before/during/after evidence as available. Then match to candidate phases. In particular
check initial hand and scene, approach corridor, pre-contact shape and closure, any stabilization by the other hand,
support change, regrasp, direction/turn, function and final state. Look for overlooked parts and independent supports.
Address the first and last phases and every proposed approach, acquisition, regrasp, actuation, placement or release.
Mark a visible omitted or materially misdescribed landmark missing and require revision. If it is genuinely obscured,
mark uncertain and only accept it when the work order preserves that uncertainty with a way to check it. Check the
proposed reproduction preserves observable topology while allowing equivalent embodiment paths. Prefer a focused
frame or crop request over a guess. Do not demand exact angles or hidden contact from RGB. Critical findings require
revision. Cite only attached original RGB frames. Request up to four targeted new observations if useful.
Use normalized xyxy in the upright display for a crop, or [] for the full frame.
The host publishes the module work orders after review. File publication and runtime status are outside this RGB audit.'''

CHECKPOINT_REVIEW = '''Also review every phase checkpoint against the original RGB. Look for missing
intermediate states, poorly named pose references, unsupported hidden contacts and conditions that would
accept a wrong motion. Cover every phase in the evidence-linked landmarks. Check whether the whole
operation narrative connects the goals, transitions and visible endpoint without inventing outcomes.
Check that the separate object objective states the required intermediate and final object states,
with support, functional orientation or articulation where they matter. Check that the outcome and
its observed evidence are distinguishable, and that the criteria would reject a similar-looking
motion with the wrong object state. For each important hold, regrasp or turn, check the object's pose,
where the hand sits relative to that pose, and whether the working part can perform the next
demonstrated action. Flag a checkpoint that would accept a grip with the working part facing the
wrong direction or using an unexplained reference. Keep invisible details unresolved.'''

SCENE_REVIEW = '''Build the smallest objects-only scene that supports the demonstrated rigid-body action.
Keep manipulated rigid parts, functional counterpart surfaces, clearances and necessary support heights.
Use one working surface for a flat setup. Model separate levels, mat thickness, compliant details or stationary props only when their geometry changes a named support, clearance, load-bearing contact or mechanism.
For granular, liquid, foam, powder, toothpaste and other untracked bulk media, record observed action, donor and receiver as semantics. Keep the container opening, cavity, countertop and rigid tool. Omit separate grains, fluid/deformation simulation, guessed fill/mass and material-effect tests.
For sheet paper, cloth, hair, thin coverings, deforming sponge, tether, plant and loose decorative details, use only the smallest necessary contact surface or simple proxy if the source action depends on it.
Keep rigid tool/target geometry for cutting, writing, wiping, stapling and sealing. Leave fracture, marks, abrasion, adhesion and the deformation itself as observed semantics.
Model real rigid toggles, doors, buttons, connectors and transmission surfaces. Heat, flame, electricity and electronics remain source observations.
A discrete tracked cube, tablet, tool or other separately manipulated rigid piece keeps its own pose and collision geometry.
Compare grasp_relationships to the original RGB at the beginning, transitions and end.
Check already-held tools and the maintaining hand independently of the other hand's work. Flag vague
"keep grip" statements where visible finger segment, opposition, palm direction, along-part contact or
load-bearing behavior should constrain the retarget. Use key_hand_states to preserve visible contact and support relations at meaningful changes.
Check whether a hand detail affects the object goal, grip region, support transfer or accessible
motion. If the demonstrated action, relative direction and contact role are clear, unresolved
individual finger placements are uncertainty_preserved, with a short note and source anchor for
kinematics. A missing or wrong functional grasp, support, working orientation or hand transition
is critical. An optional grip refinement or a request for an extra image alone is a note.
Keep the visible qualitative hand evidence and allow plausible equivalent wrist and finger choices.
Review acceptance_checks for the actual object
outcome, relative direction, changing support or release, and whether their tests can reject a
plausible-looking wrong action. Check scene_setup independently. Use full frames for scene relations and close-up
frames for local geometry. Verify the working supports against the actual manipulation. Catch
redundant bases as well as missing levels or transfers. Look for separate support levels, placement on the correct level, fixtures,
end targets/receivers, effective approach corridors and occluding clutter. Independently enumerate
visible candidate instances and compare with inclusion_audit. Flag missing objects only when concrete scene or source evidence shows they affect support,
a working interface, or the operating corridor. For transfer of untracked contents, verify the relevant rigid opening and receiving surfaces. The observed material behavior is semantic evidence.
Accept a single measured support surface when that surface supplies the demonstrated support
height and contact footprint. Track separate movable objects when their individual motion matters. Check the consequence of omission against the complete source sequence, not merely the
target crop. Require a scene work item and an explicit validation for each consequential entity,
including stationary and untracked movable ones. A plausible
isolated asset may be misplaced or omit function after assembly. Review the extent, connections and placement where they affect function. Record paint,
decoration or finish-only discrepancies as notes. Check whether a
cropped silhouette was mistaken for an irregular support and whether a relevant stationary prop was
specified only as a generic primitive. Flag unsupported metric dimensions,
reference frames, hidden geometry and claims of observed contact. Independently walk each physical
assembly and reconcile its actual count and distinct locations of permanent joins with attachment_sites.
Flag omitted sockets, seams and mounts, including separate sites connecting the same two components.
Require local close-ups where a whole-scene projection cannot resolve continuity. Preserve intentional
motion clearances and functional openings when specifying a repair.'''


def load(path):
    return json.loads(Path(path).read_text())


def source_frames(manifest):
    data = load(manifest)
    from agent_retarget.rgbd.rgbd_contract import relative_files
    result = []
    paths=relative_files(manifest.parent, (row['rgb'] for row in data['frames']))
    for index, (row,rgb) in enumerate(zip(data['frames'],paths,strict=True)):
        timestamp = float(row['source_time_s'])
        if not math.isfinite(timestamp) or (result and timestamp <= result[-1]['time_s']):
            raise ValueError(f'Invalid source time at frame {index}')
        result.append(dict(i=index, time_s=timestamp, path=rgb))
    if not result:
        raise ValueError('At least one RGB frame is required')
    return result


def render_samples(frames, queries, folder, rotation, width=420):
    """Preserve the full-frame coordinate grid for citations and explicit crop labels."""
    records, tiles = [], []
    folder.mkdir(parents=True)
    for number, query in enumerate(queries):
        index = query['frame']
        row = frames[index]
        with Image.open(row['path']) as original:
            image = ImageOps.exif_transpose(original).convert('RGB').rotate(-rotation, expand=True)
        box = query['box']
        if box:
            x0,y0,x1,y1 = box
            w,h = image.size
            image = image.crop((int(x0*w), int(y0*h), math.ceil(x1*w), math.ceil(y1*h)))
        image.thumbnail((width, 344))
        tile=Image.new('RGB',(width,372),'#182533')
        tile.paste(image,((width-image.width)//2,26))
        ImageDraw.Draw(tile).text((8,6),f'Frame {index}  |  {row["time_s"]:.3f} s'+('  |  crop' if box else ''),fill='white')
        records.append(dict(frame=index,time_s=row['time_s'],box=box,question=query['question'],
                            source_sha256=digest(row['path'])))
        tiles.append(tile)
    images=[]
    for start in range(0,len(tiles),6):
        group=tiles[start:start+6]
        canvas=Image.new('RGB',(3*width,372*math.ceil(len(group)/3)),'#182533')
        for j,tile in enumerate(group):
            canvas.paste(tile,((j%3)*width,(j//3)*372))
        path=folder/f'RGB_{start//6:02d}.jpg'
        canvas.save(path,quality=95)
        images.append(dict(path=str(path),sha256=digest(path),samples=records[start:start+6]))
    return images


def sample_queries(queries, frames, seen, limit):
    accepted=[]
    for query in queries:
        box=query['box']
        key=(query['frame'],tuple(box))
        if key in seen or not 0<=query['frame']<len(frames):
            continue
        if box and (len(box)!=4 or not (0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1)):
            continue
        seen.add(key)
        accepted.append(query)
        if len(accepted)==limit:
            break
    return accepted


def validate_card(card, count, received, observed_reuse=(), *, schema=LEGACY_SCHEMA, diagnostics=None, collect_hand_diagnostics=True):
    """Check timeline, citations, references and actual downstream coverage."""
    jsonschema.validate(card,CARD_SCHEMAS[schema])
    if not card['entities'] or not card['phases'] or not card['effects'] or not card['natural_motion_principles']:
        raise ValueError('Write a task, outcome, entities, full timeline and natural-motion principles')
    ids={}
    for key in ('entities','parts','effects','phases'):
        ids[key]={row['id'] for row in card[key]}
        if '' in ids[key] or len(ids[key])!=len(card[key]):
            raise ValueError(f'Duplicate or empty IDs in {key}')
    required={row['id'] for row in card['entities'] if row['disposition']!='omit'}
    generated={row['id'] for row in card['entities'] if row['disposition']=='generate'}
    def check(function, *args, **kwargs):
        try:
            function(*args, **kwargs)
        except ValueError as error:
            if diagnostics is None:
                raise
            diagnostics.append(str(error))

    unbound = [row['id'] for row in card['entities'] if row['disposition']=='reuse' and row['id'] not in observed_reuse]
    if unbound:
        message = f'Reuse requires an identified admitted asset in this input. Unbound: {unbound}. Admitted: {list(observed_reuse)}.'
        if diagnostics is None:
            raise ValueError(message)
        diagnostics.append(message)
    if any(row['disposition']=='omit' and set(row['roles'])-{'background','other'} for row in card['entities']):
        raise ValueError('An entity needed for task, clearance or support cannot be omitted directly')
    if not any('manipulated' in row['roles'] and row['id'] in required for row in card['entities']):
        raise ValueError('Identify the manipulated object and whether its geometry is needed')
    owners={part['id']:part['entity_id'] for part in card['parts']}
    if set(owners.values())-required:
        raise ValueError('A task-critical part belongs to a missing or omitted entity')

    def refs(row, entity_set=required):
        for name, allowed in (('entity_ids',entity_set),('part_ids',ids['parts']),
                              ('phase_ids',ids['phases']),('effect_ids',ids['effects'])):
            if set(row.get(name,()))-allowed:
                raise ValueError(f'Dangling or omitted {name} in {row.get("id","a cross-reference")}')
        if 'entity_ids' in row and any(owners[i] not in row['entity_ids'] for i in row.get('part_ids',())):
            raise ValueError('Linked part owner is missing from the row entities')

    def evidence(node, path='$'):
        if isinstance(node,list):
            for index, child in enumerate(node):
                evidence(child,f'{path}[{index}]')
        elif isinstance(node,dict):
            if 'frames' in node and 'authority' in node and (
                    not node['statement'].strip() or not node['basis'].strip()):
                raise ValueError(f'{path} needs a statement and visual/evidentiary basis')
            for key,value in node.items():
                field=f'{path}.{key}'
                if key in ('frames','reference_frames') and (not value or set(value)-received):
                    raise ValueError(f'{field} must cite actual received RGB frames; got {value}')
                evidence(value,field)
    evidence(card)
    end=-1
    for phase in card['phases']:
        if not (max(0,end)<=phase['start']<=end+1 and phase['start']<=phase['end']<count
                and phase['end']>end):
            raise ValueError('Phases must be chronological, contiguous and advance on the source clock')
        end=phase['end']
        # An omitted backdrop is a visual landmark, never a simulated participant.
        refs(phase,ids['entities'] if schema!=LEGACY_SCHEMA else required)
        if not any(phase['start']-1<=i<=phase['end']+1 for i in phase['change']['frames']):
            raise ValueError(f'Phase {phase["id"]} needs nearby evidence for its change')
        for contact in phase['contacts']:
            if (contact['entity_id'] not in phase['entity_ids'] or contact['entity_id'] not in required
                    or set(contact['part_ids'])-ids['parts']):
                raise ValueError('Contact requires an entity participating in the phase and known parts')
            if any(owners[i]!=contact['entity_id'] for i in contact['part_ids']):
                raise ValueError('Contact part belongs to a different entity')
        if schema!=LEGACY_SCHEMA:
            check(validate_replication,phase,owners,required)
        if schema in CHECKPOINT_SCHEMAS:
            check(validate_checkpoint,phase, received, require_object_pose=schema==SCHEMA)
        if 'grasp_relationships' in phase:
            check(validate_grasp_relationships,phase,owners)
        if 'acceptance_checks' in phase:
            check(validate_phase_checks,phase)
        if 'key_hand_states' in phase:
            check(validate_key_hand_states,phase,received,owners,diagnostics=diagnostics if collect_hand_diagnostics else None)
    if end!=count-1:
        raise ValueError('The last phase must reach the last source frame')
    for effect in card['effects']:
        refs(effect)
    if {e['id'] for e in card['effects']} - {x for p in card['phases'] for x in p['effect_ids']}:
        raise ValueError('Each task effect must be linked to a phase')
    briefs=card['asset_briefs']
    if generated!={row['entity_id'] for row in briefs} or len(briefs)!=len(generated):
        actual=[row['entity_id'] for row in briefs]
        message=(f'asset_briefs: one entry per disposition=generate; expected {sorted(generated)}, '
                 f'missing {sorted(generated-set(actual))}, extra {sorted(set(actual)-generated)}, '
                 f'duplicates {sorted({uid for uid in actual if actual.count(uid)>1})}. '
                 'Reuse and proxy entities retain their scene fidelity requirements.')
        if diagnostics is None:raise ValueError(message)
        diagnostics.append(message)
    for brief in briefs:
        refs(brief)
        if (not brief['compiled_checks'] or not brief['phase_ids'] or
                any(owners[i]!=brief['entity_id'] for i in brief['part_ids'])):
            raise ValueError('Asset brief needs phase, compiled checks and parts of the correct entity')
    if 'scene_setup' in card:
        validate_scene_setup(card)
    for family, guidance in card['downstream'].items():
        if not guidance or not any(row['phase_ids'] for row in guidance):
            raise ValueError(f'Link {family} guidance to source phases')
        for row in guidance:
            # Guidance may cite omitted distractors to say how to exclude them.
            refs(row, ids['entities'])
    for row in card['uncertainties']:
        refs(row)
    return card


def restored_feedback(history, current_issues):
    merged = list(history)
    merged.extend(issue for issue in current_issues if issue not in merged)
    return merged


def authored_diagnostics(card, count, received, reusable, *, scoped=False, collect_hand_diagnostics=True):
    """Return independent source-card errors together so one repair can address them."""
    issues = []
    try:
        validate_card(card,count,received,reusable,schema=SCHEMA,diagnostics=issues,collect_hand_diagnostics=collect_hand_diagnostics)
        if not scoped:
            jsonschema.validate(card,AUTHOR_CARD)
    except (ValueError,jsonschema.ValidationError) as error:
        issues.append(error.message if isinstance(error,jsonschema.ValidationError) else str(error))
        # Anatomy validators depend on a structurally valid card and known effect IDs.
        if not jsonschema.Draft7Validator(AUTHOR_CARD).is_valid(card):
            return list(dict.fromkeys(issues))
        if any(set(phase['effect_ids'])-{e['id'] for e in card['effects']} for phase in card['phases']):
            return list(dict.fromkeys(issues))
    if not scoped:
        for phase in card['phases']:
            try:
                validate_authored_hand_actions(dict(card,phases=[phase]),diagnostics=issues if collect_hand_diagnostics else None)
            except ValueError as error:
                issues.append(str(error))
    return list(dict.fromkeys(issues))


def validate_key_hand_states(phase, received, owners, *, diagnostics=None):
    """Validate anatomical detail and attribution without guessing an occluded joint."""
    def report(message):
        if diagnostics is None:raise ValueError(message)
        diagnostics.append(message)
    snapshots=phase['key_hand_states']
    important=phase['start']==0 or phase.get('replication',{}).get('kind') in (
        'acquire','regrasp','actuate','release')
    required={row['hand'] for row in phase.get('grasp_relationships',())} if important or snapshots else set()
    covered={hand['hand'] for row in snapshots for hand in row['hands']}
    frames={row['frame'] for row in snapshots}
    phase_id=phase['id']
    if (not required<=covered or len(frames)!=len(snapshots) or not frames<=received
            or any(not phase['start']<=i<=phase['end'] for i in frames)):
        report(f'{phase_id}: select received key frames within the phase and cover every relevant hand')
    entities=set(phase['entity_ids'])

    def require_observations(node):
        if isinstance(node,list):
            for child in node:
                require_observations(child)
        elif isinstance(node,dict):
            if 'authority' in node and not node['statement'].strip():
                report(f'{phase_id}: use a visible description or a specific reason the state is unknown')
            for child in node.values():
                require_observations(child)

    for row in snapshots:
        require_observations(row)
        hands={hand['hand'] for hand in row['hands']}
        if not hands or len(hands)!=len(row['hands']) or not row['actions']:
            report(f'{phase_id}: use one row per hand and identify concurrent object actions')
        for action in row['actions']:
            other_actors=set(action['actors'])-hands-{'environment'}
            function=action['function']
            if other_actors:
                report(f"{phase_id}/F{row['frame']}/{action['entity_id']}: add the named concurrent hands "
                                 f"{sorted(other_actors)} to this snapshot and mark unseen facets unknown")
            if (action['entity_id'] not in entities or not action['actors']
                    or not action['goal'].strip() or (function and
                    owners.get(function['part_id'])!=action['entity_id'])):
                if function and owners.get(function['part_id']) != action['entity_id']:
                    report(f"{phase_id}/F{row['frame']}: functional part {function['part_id']} belongs to "
                           f"{owners.get(function['part_id'])}, not {action['entity_id']}. Preserve the witnessed "
                           "action. Describe a counterpart function on its owning entity's separate action "
                           "at a supported frame, retaining the observed actor.")
                else:
                    report(f"{phase_id}/F{row['frame']}: link each action, actor and functional part to its original entity")
        for hand in row['hands']:
            digits={finger['digit']:finger for finger in hand['fingers']}
            if (set(digits)!=set(DIGITS) or len(hand['fingers'])!=len(DIGITS)
                    or not hand['orientation_reference'].strip()):
                missing=sorted(set(DIGITS)-digits.keys())
                repeated=sorted(digit for digit in digits
                                if sum(finger['digit']==digit for finger in hand['fingers'])>1)
                reference='present' if hand['orientation_reference'].strip() else 'missing'
                report(f"{phase_id}/F{row['frame']}/{hand['hand']}: in this hand snapshot, "
                                 f"add missing digits {missing}, remove duplicate digits {repeated}, "
                                 f"and state the wrist and palm orientation reference ({reference}). "
                                 "For a hidden digit, record its role as unknown and give the visual reason.")
            grouped={digit for group in hand['finger_groups'] for digit in group['digits']}
            if grouped!=set(DIGITS) or any(not group['digits'] for group in hand['finger_groups']):
                report(f'{phase_id}: state which fingers coordinate, stay parked or act independently')
            material=[(hand['palm_contact_state'],hand['palm_contacts'])]
            for digit,finger in digits.items():
                anatomy={'proximal','distal','tip'} if digit=='thumb' else {'proximal','middle','distal','tip'}
                joints={'cmc','mcp','ip'} if digit=='thumb' else {'mcp','pip','dip'}
                if (set(unit['segment'] for unit in finger['units'])!=anatomy
                        or len(finger['units'])!=len(anatomy)
                        or set(joint['joint'] for joint in finger['joints'])!=joints
                        or len(finger['joints'])!=len(joints)):
                    report(f'{phase_id}/{digit}: name each actual segment, fingertip and flexion joint')
                for joint in finger['joints']:
                    if (angles:=joint['degree_range']) is not None and (
                            not math.isfinite(sum(angles)) or angles[0]>angles[1]
                            or joint['flexion']['authority']=='unknown' or not joint['estimate_basis'].strip()):
                        report(f'{phase_id}/{digit}: numeric angles need a valid range and visual basis')
                material.extend((unit['contact_state'],unit['contacts']) for unit in finger['units'])
            for state, contacts in material:
                touching=[contact for contact in contacts if contact['role']!='clearance']
                if (state=='contact' and not touching) or (state=='clear' and touching):
                    report(f'{phase_id}: explicitly link each contact or mark it clear or unknown')
                for contact in contacts:
                    if (contact['entity_id'] not in entities
                            or (contact['part_id'] and owners.get(contact['part_id'])!=contact['entity_id'])
                            or not contact['hand_surface'].strip() or not contact['object_side'].strip()):
                        report(f'{phase_id}: specify the matching hand facet and object side or mark it unknown')


def observed_hand_actions(phase):
    """Find hand and entity pairs already witnessed in original RGB."""
    by_frame = {}
    for row in phase['contacts']:
        if row['relation']['authority'] != 'observed':
            continue
        sides = ('left', 'right') if row['hand'] == 'both' else (row['hand'],)
        pairs = {(side, row['entity_id']) for side in sides if side in ('left', 'right')}
        for frame in row['relation']['frames']:
            by_frame.setdefault(frame, set()).update(pairs)
    return by_frame


def validate_authored_hand_actions(card, *, check_maintained=True, diagnostics=None):
    """Cross-check the newly authored anatomy against its own source relations and object effects."""
    def report(message):
        if diagnostics is None:raise ValueError(message)
        diagnostics.append(message)
    effects = {row['id']: row for row in card['effects']}
    for phase in card['phases']:
        from .source_hand_state import maintained_grasp_gaps
        if check_maintained and (gaps := maintained_grasp_gaps(phase)):
            report(f"{phase['id']}: compare the first and last source-witnessed hold for {gaps}. "
                             "Record each hand's wrist relative to the object, coordinated digits, palm and "
                             "contact facets. Mark obscured details uncertain at the actual source anchor.")
        states = phase['key_hand_states']
        kind = phase['replication']['kind']
        hands = {hand['hand'] for state in states for hand in state['hands']}
        by_frame = observed_hand_actions(phase)
        observed_pairs = set().union(*by_frame.values())
        critical = phase['start'] == 0 or kind in ('acquire', 'regrasp', 'actuate', 'place', 'release')
        if critical and (missing := {side for side, _ in observed_pairs} - hands):
            report(f"{phase['id']}: describe the witnessed {sorted(missing)} hand at a meaningful received frame")
        function_parts = set()
        for state in states:
            actions = {(actor, action['entity_id']) for action in state['actions'] for actor in action['actors']}
            expected = set(by_frame.get(state['frame'], ()))
            for hand in state['hands']:
                regions = [(hand['palm_contact_state'], hand['palm_contacts'])]
                regions.extend((unit['contact_state'], unit['contacts'])
                               for finger in hand['fingers'] for unit in finger['units'])
                for status, contacts in regions:
                    for contact in contacts:
                        if contact['observation']['authority'] == 'observed' and contact['role'] != 'clearance':
                            if status != 'contact':
                                report(f"F{state['frame']}: a source-observed material contact needs a matching contact state")
                            expected.add((hand['hand'], contact['entity_id']))
            if missing := expected - actions:
                report(f"F{state['frame']}: describe the object action, orientation and support for {sorted(missing)}, including a maintained grasp")
            for action in state['actions']:
                if function := action['function']:
                    if function['part_id'] not in phase['part_ids']:
                        report(f"F{state['frame']}: include functional part {function['part_id']} in the phase parts")
                    function_parts.add(function['part_id'])
        if kind == 'actuate':
            for eid in phase['effect_ids']:
                named = set(effects[eid]['part_ids']).intersection(phase['part_ids'])
                if named and not named.intersection(function_parts):
                    report(
                        f"{phase['id']}/{eid}: on an existing evidence-grounded snapshot, set "
                        "key_hand_states[].actions[].function for this action. Use one of the declared "
                        f"functional part IDs {sorted(named)} with their own entities "
                        f"{[(x['id'],x['entity_id']) for x in card['parts'] if x['id'] in named]}. "
                        "Use a distinct counterpart action where supported, keeping the other object's own function. "
                        "Describe working direction, "
                        "operation and visible or uncertain outcome. Keep authored observations unchanged.")


def validate_phase_checks(phase):
    """Require a concrete goal and the critical, phase-specific relationships."""
    checks=phase['acceptance_checks']
    required={'object_goal'}
    if phase.get('grasp_relationships'):
        required.update(('hand_object','support'))
    identifiers=set()
    issues=[]
    for i,row in enumerate(checks):
        path=f'acceptance_checks[{i}]'
        if not row['id'].strip() or row['id'] in identifiers:
            issues.append(f'{path}.id empty or duplicate: {row["id"]!r}')
        identifiers.add(row['id'])
        if row['entity_id'] not in phase['entity_ids']:
            issues.append(f'{path}.entity_id {row["entity_id"]!r} outside {phase["entity_ids"]}')
        for key in ('reference','verification','allowed_variation'):
            if not row[key].strip():issues.append(f'{path}.{key} empty')
    missing=required-{row['domain'] for row in checks}
    if missing:issues.append(f'acceptance_checks missing domains {sorted(missing)}')
    if issues:raise ValueError(f'{phase["id"]}: ' + '; '.join(issues))


def validate_grasp_relationships(phase,owners):
    """Keep acting and supporting hand evidence on the original phase."""
    relationships=phase['grasp_relationships']
    pairs={(row['hand'],row['entity_id']) for row in relationships}
    if len(pairs)!=len(relationships) or any(
            entity not in phase['entity_ids'] for _,entity in pairs):
        raise ValueError(f'{phase["id"]}: use distinct source hand/entity relationships in this phase')
    witnessed={(row['hand'],row['entity_id']) for row in phase['contacts']
               if row['hand'] in ('left','right') and row['relation']['authority']=='observed'}
    if missing:=sorted(witnessed-pairs):
        raise ValueError(f'{phase["id"]}: add anatomical hand evidence for observed contacts {missing}')
    for row in relationships:
        if any(surface['object_part_id'] and owners.get(surface['object_part_id'])!=row['entity_id']
               for surface in row['surfaces']):
            raise ValueError(f'{phase["id"]}: grasp surfaces must refer to parts of the same object')
        if not row['surfaces'] and row['posture']['authority']=='observed':
            raise ValueError(f'{phase["id"]}: describe a visible anatomical surface or mark hidden contact as uncertain')


def validate_scene_setup(card):
    setup = card['scene_setup']
    entities = {row['id']:row for row in card['entities'] if row['disposition']!='omit'}
    members = {row['entity_id']:row for row in setup['members']}
    if members.keys()!=entities.keys() or len(members)!=len(setup['members']):
        raise ValueError('Scene setup needs exactly one member for every non-omitted entity')
    for ident, member in members.items():
        required_roles = set(entities[ident]['roles']) & {'support','receiver','fixture','obstacle'}
        if not member['geometry'] or not all(item.strip() for item in member['geometry']) or not member['assembly_check'].strip():
            raise ValueError(f'Scene member {ident} needs geometry and an assembly check')
        if member['mode']=='reference_only' and (member['collision']=='physical' or 'support' in required_roles):
            raise ValueError(f'Scene member {ident} needs a geometry mode compatible with its support or collision role')
    if 'inclusion_audit' in setup:
        validate_scene_inclusion(card)
    if 'support_footprints' in setup:
        from .prelude_scene_scope import validate_support_footprints
        validate_support_footprints(card)
    if 'fidelity_requirements' in setup:
        from .prelude_scene_scope import scene_fidelity_requirements
        scene_fidelity_requirements(setup)
    ids = set()
    linked = set()
    phases = {phase['id'] for phase in card['phases']}
    for row in setup['relations']:
        pair = {row['subject'],row['reference']}
        if len(pair)!=2 or not pair<=entities.keys():
            raise ValueError(f"Scene relation {row['id']!r} has invalid subject/reference "
                             f"{row['subject']!r}/{row['reference']!r}. Select two distinct member IDs "
                             "from the actual source assembly. Keep an internal same-body seam in attachment_sites.")
        if (not row['id'].strip() or row['id'] in ids
                or not row['phase_ids'] or not set(row['phase_ids'])<=phases
                or not row['check'].strip() or not row['if_unresolved'].strip()):
            raise ValueError('Scene relations need distinct known entities, source phases, a check and a recovery action')
        ids.add(row['id'])
        linked.update(pair)
    site_ids = set()
    for row in setup.get('attachment_sites', ()):
        site = row['id']
        if not site.strip() or site in site_ids:
            raise ValueError(f'Attachment site ID {site!r} must be nonempty and unique')
        for side in ('subject', 'reference'):
            entity = row[side]
            if entity not in members:
                raise ValueError(f'Attachment site {site!r} names unknown {side} {entity!r}')
            mode = members[entity]['mode']
            if mode in ('reference_only', 'hand_model'):
                raise ValueError(f'Attachment site {site!r} uses {side} {entity!r} with scene member mode {mode!r}. '
                                 'Reconcile the member mode and attachment inventory using the source evidence.')
        for field in ('subject_region', 'reference_region', 'check'):
            if not row[field].strip():
                raise ValueError(f'Attachment site {site!r} needs a nonempty {field}')
        site_ids.add(row['id'])
    if 'attachment_sites' in setup:
        declared = {frozenset((row['subject'],row['reference'])) for row in setup['attachment_sites']}
        missing_sites = [row['id'] for row in setup['relations'] if row['kind']=='attachment'
                         and frozenset((row['subject'],row['reference'])) not in declared]
        if missing_sites:
            raise ValueError(f'Inventory local connections for these explicitly attached components: {missing_sites}')
    missing = sorted(ident for ident,row in entities.items()
                     if set(row['roles']) & {'support','receiver','fixture','obstacle','passive_prop'} and ident not in linked)
    if missing:
        raise ValueError('Name a scene relation for consequential environment members: '+', '.join(missing))


def validate_scene_inclusion(card):
    from .prelude_scene_scope import validate_inclusion
    validate_inclusion(card)


def validate_replication(phase, owners, required):
    replay=phase['replication']
    approach=replay['approach']
    if replay['kind'] in {'approach','acquire','regrasp'} and approach=='not_applicable':
        raise ValueError(f'{phase["id"]} needs an acquisition account, including when evidence is occluded')
    if (approach in {'visible','obscured'}) != (replay['approach_cues'] is not None):
        if approach in {'visible','obscured'}:
            raise ValueError(f'{phase["id"]} must provide four cues for a shown or obscured approach. '
                             'Set replication.approach_cues.origin, corridor, precontact_shape and acquisition '
                             'to grounded claims. Cite the available frames and mark occluded details unknown.')
        raise ValueError(f'{phase["id"]} uses {approach}; set replication.approach_cues to null '
                         'or revise the approach classification and supply the four grounded claims together.')
    if not replay['relations']:
        raise ValueError(f'{phase["id"]} needs a testable replication relationship')
    for row in replay['relations']:
        entity,part=row['entity_id'],row['part_id']
        if ((entity and (entity not in phase['entity_ids'] or entity not in required)) or
                (part and (part not in phase['part_ids'] or owners.get(part)!=entity))):
            raise ValueError(f'{phase["id"]} replication relation must use part and entity from that phase')
        if not all(row[key].strip() for key in ('subject','reference','check','if_unresolved')):
            raise ValueError(f'{phase["id"]} replication relation needs a subject, reference and check')
        if row['evidence']['authority']=='unknown' and row['constraint']!='investigate':
            raise ValueError(f'{phase["id"]} cannot impose an unknown relationship as an action constraint')


def order_checkpoint_samples(card):
    """Order whole source observations for review. Preserve malformed rows for validation."""
    phases = card.get('phases') if isinstance(card, dict) else None
    if not isinstance(phases, list):
        return card
    ordered = list(phases)
    changed = False
    for i, phase in enumerate(phases):
        checkpoint = phase.get('checkpoint') if isinstance(phase, dict) else None
        rows = checkpoint.get('samples') if isinstance(checkpoint, dict) else None
        if not isinstance(rows, list) or not all(isinstance(row, dict) and type(row.get('frame')) is int for row in rows):
            continue
        frames = [row['frame'] for row in rows]
        if frames != sorted(frames) and len(set(frames)) == len(frames):
            ordered[i] = dict(phase, checkpoint=dict(checkpoint, samples=sorted(rows, key=lambda row: row['frame'])))
            changed = True
    return dict(card, phases=ordered) if changed else card


def normalize_reusable_entity_ids(card, reusable):
    """Resolve explicit admitted IDs without touching names or source observations."""
    if not reusable or not jsonschema.Draft7Validator(CARD_V4).is_valid(card):
        return card
    admitted = set(reusable)
    entities = card['entities']
    declared = Counter(row['id'] for row in entities)
    matches = {}
    claims = []
    for row in entities:
        alias, name = row['id'], row['name'].strip()
        if row['disposition'] != 'reuse' or alias in admitted:
            continue
        match = re.search(r'(?:[/|]\s*([^\s/|()]+)|\(([^\s/|()]+)\))$', name)
        target = (match.group(1) or match.group(2)) if match else name
        exact_mentions = admitted.intersection(re.split(r'[\s/|(),;:]+', name))
        if target in admitted and exact_mentions == {target}:
            claims.append(target)
            if alias and declared[alias] == 1 and target not in declared:
                matches[alias] = target
    counts = Counter(claims)
    mapping = {alias: target for alias, target in matches.items() if counts[target] == 1}
    return rebind_typed_entity_ids(card, mapping) if mapping else card


def rebind_typed_entity_ids(card, mapping):
    """Rewrite exact structured entity identifiers while retaining authored text."""
    from copy import deepcopy

    def rebind_references(value):
        if isinstance(value, list):
            for item in value:
                rebind_references(item)
        elif isinstance(value, dict):
            for field, item in value.items():
                if field == 'entity_id':
                    value[field] = mapping.get(item, item)
                elif field == 'entity_ids':
                    value[field] = [mapping.get(entity, entity) for entity in item]
                else:
                    rebind_references(item)

    result = deepcopy(card)
    rebind_references(result)
    for row in result['entities']:
        row['id'] = mapping.get(row['id'], row['id'])
    setup = result.get('scene_setup', {})
    for field in ('relations', 'attachment_sites'):
        for row in setup.get(field, ()):
            for side in ('subject', 'reference'):
                row[side] = mapping.get(row[side], row[side])
    return result


def bind_candidate_entity_ids(card, receipts, output, label, reusable):
    canonical = normalize_reusable_entity_ids(card, reusable)
    if canonical is card:
        return card
    parent = receipts[-1]
    raw = load(parent['path'])
    if raw['value'] != card or digest(parent['path']) != parent['sha256']:
        raise ValueError('Reusable entity IDs do not belong to the supplied author receipt')
    path = output / f'ENTITY_ID_CANDIDATE_{label}.json'
    derived = dict(raw, value=canonical, entity_id_source=parent)
    derived.pop('checkpoint_order_source', None)
    dump(path, derived)
    receipts.append(dict(path=str(path), sha256=digest(path)))
    return canonical


def review_candidate(card, receipts, output, round_no, reusable=()):
    ordered = order_checkpoint_samples(card)
    if ordered is not card:
        parent = receipts[-1]
        raw = load(parent['path'])
        if raw['value'] != card or digest(parent['path']) != parent['sha256']:
            raise ValueError('Checkpoint rows do not belong to the supplied author receipt')
        path = output / f'REVIEW_CANDIDATE_{round_no:02d}.json'
        derived = dict(raw, value=ordered, checkpoint_order_source=parent)
        derived.pop('entity_id_source', None)
        dump(path, derived)
        receipts.append(dict(path=str(path), sha256=digest(path)))
    return bind_candidate_entity_ids(ordered, receipts, output, f'{round_no:02d}', reusable)


def validate_checkpoint(phase, received, *, require_object_pose=False):
    checkpoint = phase['checkpoint']
    if not all(checkpoint[key].strip() for key in ('goal', 'pass_condition')) or not all(
            phase[key].strip() for key in ('preserve', 'allowed_adjustment')):
        raise ValueError(f'{phase["id"]} needs a checkpoint goal, observable pass condition and adjustment boundaries')
    if require_object_pose and not all(checkpoint[key].strip() for key in ('object_state_check', 'hand_object_check')):
        raise ValueError(f'{phase["id"]} needs separate object state and hand–object relationship checks')
    available = {i for i in received if phase['start'] <= i <= phase['end']}
    samples = checkpoint['samples']
    indices = [row['frame'] for row in samples]
    if (not indices or len(indices)<min(2,len(available)) or indices!=sorted(set(indices))
            or set(indices)-available):
        raise ValueError(f'{phase["id"]} needs distinct, ordered checkpoint samples from received frames inside the phase')
    facts = ('relative_pose', 'contact', 'support', 'functional_direction')
    if require_object_pose:
        facts = ('object_pose', *facts)
    for row in samples:
        if not (row['reference'].strip() and row['basis'].strip()
                and all(row[key]['statement'].strip() for key in facts)):
            raise ValueError(f'{phase["id"]} frame {row["frame"]} needs pose, contact, support, direction, reference and basis')


def review_gaps(review, phases, received, *, schema, check_anatomy=False):
    if any(not row['frames'] or set(row['frames'])-received for row in review['findings']):
        return ['Reviewer findings must cite actually received source frames']
    if schema!=LEGACY_SCHEMA:
        by_id={row['id']:row for row in phases}
        landmarks=review['landmarks']
        if not landmarks:
            return ['Reviewer must independently list the observed task landmarks']
        for row in landmarks:
            if (not row['event'].strip() or not row['frames'] or set(row['frames'])-received
                    or set(row['phase_ids'])-by_id.keys()):
                return ['Every reviewer landmark needs actual source frames and valid phase references']
            if row['status']!='missing' and not any(
                    by_id[key]['start']-1<=i<=by_id[key]['end']+1
                    for key in row['phase_ids'] for i in row['frames']):
                return ['A captured or uncertain landmark must match a phase near its evidence']
        missed=[row for row in landmarks if row['status']=='missing']
        if missed:
            return [*missed,*review['findings']]
        critical_kinds={'approach','acquire','regrasp','actuate','place','release'}
        required={row['id'] for row in phases if row['replication']['kind'] in critical_kinds}
        required.update((phases[0]['id'],phases[-1]['id']))
        if schema in CHECKPOINT_SCHEMAS:
            required.update(by_id)
        checked={ident for row in landmarks for ident in row['phase_ids']}
        if required-checked:
            return ['Independent review missed operation checkpoints: '+', '.join(sorted(required-checked))]
        if check_anatomy:
            required_hands={(phase['id'],state['frame'],hand['hand']) for phase in phases
                            for state in phase.get('key_hand_states',()) for hand in state['hands']}
            rows=review.get('hand_findings',[])
            sampled={(row['phase_id'],row['frame'],row['hand']) for row in rows}
            if (sampled!=required_hands or len(rows)!=len(sampled)
                    or any(row['frame'] not in received for row in rows)):
                return [f'Compare each declared (phase, source frame, hand) once. Required: {sorted(required_hands)}']
            for row in rows:
                if (not row['posture_and_coordination'].strip() or not row['material_relation_and_object_action'].strip()
                        or row['source_agreement'] in ('omitted','overclaimed')):
                    return [f"Revise {row['phase_id']} F{row['frame']} {row['hand']}: "
                            f"{row['posture_and_coordination']} / {row['material_relation_and_object_action']}"]
    if review['verdict']!='pass' or any(row['severity']=='critical' for row in review['findings']):
        return review['findings'] or ['Independent reviewer requested further investigation']
    return []


def _hand_finding_key(row):
    return row['phase_id'], row['frame'], row['hand']


def _unchanged_scoped_phases(card, prior_card):
    if ({key: value for key, value in prior_card.items() if key != 'phases'} !=
            {key: value for key, value in card.items() if key != 'phases'}):
        return set()
    prior_phases = {phase['id']: phase for phase in prior_card['phases']}
    return {phase['id'] for phase in card['phases'] if phase == prior_phases.get(phase['id'])}


def scoped_review_with_inherited_hands(review, card, parent):
    """Retain previously reviewed hand findings only where the source phase is identical."""
    if review.get('verdict') != 'pass' or 'hand_findings' not in review:
        return review
    unchanged = _unchanged_scoped_phases(card, parent['card'])
    current = {_hand_finding_key(row) for row in review['hand_findings']}
    inherited = [row for row in parent['review'].get('hand_findings', ())
                 if row['phase_id'] in unchanged and _hand_finding_key(row) not in current]
    if not inherited:
        return review
    return dict(review, hand_findings=[*review['hand_findings'], *inherited])


def write_scoped_review_composition(path, original_card, original_packet, current_receipt, card):
    """Bind a verified parent and a new independent review without another provider request."""
    original_card, current_receipt = Path(original_card).resolve(), Path(current_receipt).resolve()
    current = load(current_receipt)
    review = scoped_review_with_inherited_hands(current['value'], card, original_packet)
    if review == current['value']:
        return current['value'], current_receipt
    dump(path, dict(
        value=review, model=current['model'], thread_id=current['thread_id'],
        image_sha256=current['image_sha256'], request_sha256=current['request_sha256'],
        scoped_review_composition=dict(
            parent=dict(path=str(original_card), sha256=digest(original_card)),
            independent=dict(path=str(current_receipt), sha256=digest(current_receipt)),
        ),
    ))
    return review, Path(path)


def projection(card, module):
    """Produce a module-facing projection from the reviewed card and its phase bindings."""
    if module=='usdcraft':
        from .prelude_semantic_handoff import asset_requirements, scene_requirements

        order = scene_requirements(card)
        if 'operation_narrative' in card:
            from .prelude_construction import owned_missing_member
            ids = dict.fromkeys(row['entity_id'] for row in card['asset_briefs'])
            ids.update((row['entity']['id'],None) for row in order['members'] if owned_missing_member(row))
            return dict(scene_work_order=order,asset_work_orders=[asset_requirements(card,uid) for uid in ids])
        return dict(scene_work_order=order, briefs=card['asset_briefs'], parts=card['parts'], effects=card['effects'],
                    phases=card['phases'], entities=card['entities'])
    from .prelude_semantic_handoff import narrative_context

    return dict(activity=card['activity'], entities=card['entities'], parts=card['parts'],
                phases=card['phases'], effects=card['effects'], instructions=card['downstream'][module],
                uncertainties=card['uncertainties'], **narrative_context(card))


def checkpoint_draft(card):
    """Keep the reviewed event evidence in context without repeating full work orders."""
    fields = ('id', 'label', 'start', 'end', 'change', 'hand', 'contacts', 'support_before',
              'support_during', 'support_after', 'orientation_before', 'orientation_after',
              'orientation_reference', 'preserve', 'allowed_adjustment', 'checkpoint','replication',
              'entity_ids','part_ids','effect_ids',*PHASE_DETAIL_FIELDS)
    return dict(activity=card['activity'], scene=card['scene'], entities=card['entities'], parts=card['parts'], effects=card['effects'],
                phases=[{key:phase[key] for key in fields if key in phase} for phase in card['phases']],
                **{key:card[key] for key in ('operation_narrative','object_objective','scene_setup') if key in card})


def extend_checkpoints(card, extension):
    ids = [phase['id'] for phase in card['phases']]
    items = extension['checkpoints']
    if [row['phase_id'] for row in items] != ids:
        raise ValueError('Return exactly one checkpoint per existing phase, in source order')
    return dict(card, operation_narrative=extension['operation_narrative'],
                object_objective=extension['object_objective'],
                scene_setup=extension['scene_setup'],
                phases=[dict(phase, checkpoint=row['checkpoint'], **{key:row[key] for key in PHASE_DETAIL_FIELDS if key in row})
                        for phase,row in zip(card['phases'],items)])


def complete_unreported_anatomy(hand):
    """Mark individual facets the author did not resolve, without assigning pose or contact."""
    unknown = dict(authority='unknown', statement='The source account does not resolve this facet at this frame.')
    fingers = []
    for finger in hand['fingers']:
        thumb = finger['digit'] == 'thumb'
        segments = ('proximal','distal','tip') if thumb else ('proximal','middle','distal','tip')
        joints = ('cmc','mcp','ip') if thumb else ('mcp','pip','dip')
        units = []
        for original in finger['units']:
            unit = dict(original)
            if unit['contact_state'] == 'separated':
                unit['contact_state'] = 'clear'
            unit['contacts'] = [dict(contact,role='guide') if contact['role']=='guidance' else contact
                                for contact in unit['contacts']]
            units.append(unit)
        flexion = list(finger['joints'])
        described_units = {row['segment'] for row in units}
        described_joints = {row['joint'] for row in flexion}
        units.extend(dict(segment=segment,direction=unknown,contact_state='unknown',contacts=[])
                     for segment in segments if segment not in described_units)
        flexion.extend(dict(joint=joint,flexion=unknown,degree_range=None,estimate_basis='')
                       for joint in joints if joint not in described_joints)
        fingers.append(dict(finger, units=units, joints=flexion))
    return dict(hand, fingers=fingers)


def complete_card_anatomy(card):
    """Expand omitted unresolved joint and segment entries in a new authored card."""
    return dict(card, phases=[dict(phase, key_hand_states=[
        dict(state, hands=[complete_unreported_anatomy(hand) for hand in state['hands']])
        for state in phase['key_hand_states']]) for phase in card['phases']])


def complete_contextual_snapshot(state):
    """Retain a concurrent actor's authored relation while specifying unknown anatomy."""
    from .source_hand_state import CONTEXT_ONLY_REFERENCE

    observed = {hand['hand'] for hand in state['hands']}
    actions = {side: action for action in state['actions'] for side in action['actors']
               if side in ('left','right') and side not in observed}
    hands = list(state['hands'])
    unknown = dict(authority='unknown', statement='The source account does not resolve this anatomy at this frame.')
    for side,action in actions.items():
        hands.append(dict(hand=side, orientation_reference=CONTEXT_ONLY_REFERENCE,
                          whole_hand=action['hand_object_direction'],
                          wrist_orientation=unknown, palm_orientation=unknown,
                          palm_contact_state='unknown', palm_contacts=[],
                          fingers=[dict(digit=digit, role=unknown, units=[], joints=[]) for digit in DIGITS],
                          finger_groups=[dict(digits=list(DIGITS), coordination=unknown)]))
    return dict(state, hands=[complete_unreported_anatomy(hand) for hand in hands])


def apply_targeted_hand_supplement(card, supplement, hand_frames, scene_ids=(), *, archived=False):
    """Extend the named original phases without rewriting unrelated reviewed evidence."""
    supplied = supplement['phases']
    if supplied.keys() != hand_frames.keys():
        raise ValueError('Supplement exactly the requested source phases.')
    phases = []
    updated = []
    for original in card['phases']:
        phase_id = original['id']
        if phase_id not in hand_frames:
            phases.append(original)
            continue
        replacement = supplied[phase_id]
        if set(replacement) != set(PHASE_DETAIL_FIELDS):
            raise ValueError('Supplement only grasp_relationships, acceptance_checks, and key_hand_states.')
        present = {(state['frame'], hand['hand'])
                   for state in replacement['key_hand_states'] for hand in state['hands']}
        needed = {(frame, side) for side,frames in hand_frames[phase_id].items() for frame in frames}
        if needed - present:
            raise ValueError(f'{phase_id}: include the actual targeted hand evidence {sorted(needed - present)}')
        replacement = dict(replacement, key_hand_states=[
            complete_contextual_snapshot(state) for state in replacement['key_hand_states']
        ])
        phase = dict(original, **replacement)
        jsonschema.validate(phase, AUTHOR_PHASE)
        phases.append(phase)
        updated.append(phase)
    validate_authored_hand_actions(dict(card, phases=updated), check_maintained=not archived)
    result = dict(card, phases=phases)
    if scene_ids:
        edits = supplement['scene_members']
        if edits.keys() != set(scene_ids):
            raise ValueError('Edit only the named existing scene members.')
        members = card['scene_setup']['members']
        existing = {member['entity_id'] for member in members}
        if set(edits) - existing or any(set(edit) != {'geometry','assembly_check'} for edit in edits.values()):
            raise ValueError('Scene members retain identity, source placement and collision role.')
        result['scene_setup'] = dict(card['scene_setup'], members=[
            dict(member, **edits.get(member['entity_id'],{})) for member in members
        ])
        result['entities'] = [
            dict(entity, representation_reason=edits[entity['id']]['assembly_check'])
            if entity['id'] in edits else entity for entity in card['entities']
        ]
    return result


def scoped_anatomy_targets(phase, hand_frames):
    """Plan joint observation once, before asking an author to satisfy the phase contract."""
    targets = {side: set(frames) for side,frames in hand_frames.items()}
    from .source_hand_state import maintained_grasp_gaps

    for row in maintained_grasp_gaps(dict(phase, key_hand_states=[])):
        targets.setdefault(row['hand'], set()).add(row['frame'])
    witnesses = observed_hand_actions(phase)
    critical = phase['start'] == 0 or phase['replication']['kind'] in (
        'acquire','regrasp','actuate','place','release')
    selected_frames = set().union(*targets.values())
    for side in ('left','right'):
        witnessed = {frame for frame,pairs in witnesses.items()
                     if phase['start'] <= frame <= phase['end']
                     and any(actor == side for actor,_ in pairs)}
        concurrent = witnessed & selected_frames
        if critical and witnessed and side not in targets and not concurrent:
            concurrent = {min(witnessed, key=lambda f: (min(abs(f-s) for s in selected_frames), f))}
        if concurrent:
            targets.setdefault(side, set()).update(concurrent)
    return {side: sorted(frames) for side,frames in targets.items()}


def recover_targeted_author(receipt, prior, hand_frames, attachments, scene_ids=(), *, archived=False):
    """Recover a real source-only draft after updating host validation."""
    raw = load(receipt)
    if (raw['image_sha256'] != attachments or not raw.get('request_sha256')
            or not raw.get('thread_id') or 'hand_supplement' not in raw):
        raise ValueError('The recovered scoped response must have the exact original RGB attachments and author receipt')
    restored = apply_targeted_hand_supplement(prior, raw['hand_supplement'], hand_frames, scene_ids, archived=archived)
    for observed,candidate in zip(raw['value']['phases'],restored['phases'],strict=True):
        for field in set(candidate) - (set(PHASE_DETAIL_FIELDS) if candidate['id'] in hand_frames else set()):
            if observed.get(field) != candidate[field]:
                raise ValueError('The scoped response was authored against a different source task')
    revised_sections = {'phases','scene_setup','entities'} if scene_ids else {'phases'}
    if any(raw['value'].get(field) != value for field,value in prior.items() if field not in revised_sections):
        raise ValueError('The scoped response was authored against a different source task')
    if scene_ids:
        old = {item['entity_id']:item for item in raw['value']['scene_setup']['members']}
        new = {item['entity_id']:item for item in restored['scene_setup']['members']}
        if old != new:
            raise ValueError('The recovered author and scoped scene geometry refer to different assemblies')
    return dict(raw, value=restored)


@timed("prelude.semantics")
def run(manifest, output, *, infer, rotation=0, task_request='', skill=None, reusable_entities=(),
        prior_drafts=None, reviewed_source=None, revise_reviewed=False, same_source_prior_card=None, durable_transport=False, transport_timeout_s=None,
        review_rounds=4, targeted_hand_frames=None, targeted_source_queries=(), scoped_author_receipt=None,
        targeted_scene_members=(), responses_transport=False, reusable_descriptions=None, continuation=None, verification_revision=None, source_object_descriptor=None, adaptive_revisions=False, on_scene_scan=None):
    manifest,output=Path(manifest).resolve(),Path(output).resolve()
    if type(review_rounds) is not int or review_rounds < 1:
        raise ValueError('Set a positive number of semantic author and review rounds')
    frames=source_frames(manifest)
    input_sha=digest(manifest)
    skill=Path(skill) if skill else Path(__file__).resolve().parents[3]/SKILL
    policy=skill.read_text()
    hand_procedure = skill.parent/'references/hand-object-nodes.md'
    anatomy_policy = hand_procedure.read_text() if hand_procedure.is_file() else ''
    output.mkdir(parents=True,exist_ok=False)
    receipts=[]
    evidence=[]

    if continuation:
        if verification_revision is not None:
            raise ValueError('Resume the original verification request from its retained attempt or begin a new scoped revision')
        from .semantic_continuation import resume
        if not responses_transport:
            raise ValueError('Semantic continuation requires the live Responses route')
        return resume(continuation,manifest,output,infer,rotation,reusable_entities,reusable_descriptions,skill,source_object_descriptor=source_object_descriptor)

    from .agent_governance import load_prelude_role
    prelude_role = load_prelude_role()

    def dispatch(label,instructions,schema,images,context,reuse=None,extend=None,transform_key='checkpoint_extension',verification_scope=None):
        if source_object_descriptor is not None and label.startswith(('02_card_', '03_review_')):
            from .object_revision import source_object_samples
            indices=[item['frame'] for page in images for item in page['samples']]
            motion = source_object_samples(source_object_descriptor, frames, indices)
            context = dict(context, source_object_motion=motion)
            if label.startswith('02_card_'):
                from .semantic_hand_landmarks import samples as hand_samples
                if anatomy := hand_samples(source_object_descriptor, motion):
                    context['source_hand_landmarks'] = anatomy
        methods = [prelude_role['text'], policy, instructions]
        if source_object_descriptor is not None and label.startswith(('02_card_', '03_review_')):
            from .strong_semantic_evidence import EVIDENCE_RULE
            methods.append(EVIDENCE_RULE)
        if label.startswith('02_card_'):
            method = skill.parent/'references/authoring-procedure.md'
            if method.is_file():
                methods.append(method.read_text())
        if label.startswith(('02_card_', '03_review_')) and anatomy_policy:
            methods.append(anatomy_policy)
        if responses_transport:
            methods.append('Return exactly one JSON object matching the supplied response schema. '
                           'Do not add Markdown, comments, narrative outside the JSON, or code fences.')
        prefix='\n\n'.join(methods)
        delta='\n\n'.join([json.dumps(context,ensure_ascii=False),
            'Attached image index from left-to-right, top-to-bottom within each page. '+
            json.dumps([row['samples'] for row in images],ensure_ascii=False)])
        prompt=prefix+'\n\n'+delta
        paths=[Path(item['path']) for item in images]
        expected=[item['sha256'] for item in images]
        request_hash=hashlib.sha256((prompt+'\n'+json.dumps(schema,sort_keys=True)).encode()).hexdigest()
        if expected!=[digest(path) for path in paths]:
            raise ValueError('An evidence image changed before dispatch')
        retained=load(reuse) if reuse else None
        sealed_root = os.environ.get('OAK_AUTHOR_RESPONSE_PARENT')
        if sealed_root and responses_transport and label.startswith('02_card_'):
            folder = Path(sealed_root) / 'transport' / label
            if (folder/'RESPONSE.json').is_file():
                reply = load(folder/'RESPONSE.json')
                request = load(folder/'REQUEST.json')
                payload = folder/'OUTPUT.txt'
                if (request['request_sha256'] == reply['request_sha256'] == request_hash
                        and request['image_sha256'] == reply['image_sha256'] == expected
                        and reply['output_sha256'] == digest(payload)
                        and reply.get('status') == 'received'):
                    target = reply['request_target']
                    from agent_retarget.astra_client import formal_responses,load_config
                    if not formal_responses(target) or any(target.get(k)!=load_config().target().get(k) for k in ('provider','model','base_url','account_id')):
                        raise ValueError('Invalid archived author route')
                    reuse = folder/'RESPONSE.json'
                    message = payload.read_text().strip()
                    if message.startswith('```json\n') and message.endswith('\n```'):
                        message = message.split('\n',1)[1][:-4].strip()
                    retained = dict(reply,value=json.loads(message),model=target['model'],
                                    thread_id=reply['response_id'],identity_kind='provider_response_id')
                    dump(output/'reuse'/label/'RECEIPT.json',dict(path=str(reuse),sha256=digest(reuse),
                         request_sha256=request_hash,output_sha256=digest(payload)))
        if retained and label=='01_scan' and responses_transport and source_object_descriptor is not None:
            from .semantic_reconnect import verify_scan
            from .semantic_wire import runtime_release_sha256
            from agent_retarget.astra_client import load_config
            scan_target = load_config().target()
            if 'developer_prefix_sha256' in retained['request_target']:
                scan_target['developer_prefix_sha256'] = hashlib.sha256(prefix.encode()).hexdigest()
            verify_scan(Path(reuse), retained, scan_target, runtime_release_sha256())
        if retained and retained['image_sha256']==expected and retained.get('request_sha256')==request_hash:
            record=retained
            record.update(reused_from_sha256=digest(reuse))
            if label=='01_scan':
                record['original_scan']=retained.get('original_scan',str(reuse))
        else:
            transport={}
            if responses_transport:
                from agent_retarget.astra_client import AstraError

                ledger = output/'transport'/label
                wire_info = {}
                def before_dispatch(target):
                    dump(ledger/'REQUEST.json', dict(request_sha256=request_hash,
                        image_sha256=expected, request_target=target, **wire_info))

                timeout = transport_timeout_s or (900 if label.startswith('02_card_') else 300)
                from .responses_history import cache_key
                # Role and schema separate the independent reviewer from the author.
                role=label.rsplit('_',1)[0] if label.rsplit('_',1)[-1].isdigit() else label
                transport=dict(timeout=timeout,developer_prefix=prefix,before_dispatch=before_dispatch)
                if os.environ.get('DEX_RUA_MODEL_TRANSPORT')=='responses':
                    from agent_retarget.astra_client import load_config
                    from agent_retarget.astra_client import formal_responses
                    if formal_responses(load_config().target()):
                        from .semantic_wire import ordered_author_input, runtime_release_sha256
                        items,delta,wire_info = ordered_author_input(context,images)
                        if items:
                            transport['history_items']=items
                        # Bind to the source and logical role across relocated checkpoints.
                        # This hint supplies no history or evidence to another role.
                        hint = cache_key([input_sha,role,prefix,schema])
                        wire_info.update(canonical_text_bytes=len(prompt[len(prefix)+2:].encode()),
                                         cache_key=hint,role=role,image_position='before_text',
                                         runtime_release_sha256=runtime_release_sha256())
                        transport.update(prompt_cache_key=hint,image_position='before_text')
            elif durable_transport:
                transport=dict(timeout=transport_timeout_s, trace_dir=output/'transport'/label)
            def invoke(remaining=None):
                if remaining is not None:transport['timeout']=remaining
                return infer(delta if responses_transport else prompt,images=paths,output_schema=schema,**transport)
            if responses_transport:
                from .semantic_reconnect import receive
                response=receive(invoke,ledger,request_hash,timeout=timeout)
            else:
                response=invoke()
            raw=response['raw_response']
            delivered=response.get('dispatched_image_sha256') if responses_transport else raw['image_sha256']
            if delivered!=expected:
                raise ValueError('Image transport did not confirm the exact evidence attachments')
            # The older receipt field identifies an independent visual inference.
            # Responses uses the server's response ID, without claiming a provider thread.
            inference=raw['id'] if responses_transport else raw['thread_id']
            if not isinstance(inference,str) or not inference:
                raise ValueError('Missing provider inference identity')
            if responses_transport:
                payload = ledger/'OUTPUT.txt'
                atomic_text(payload,response['text'])
                dump(output/'transport'/label/'RESPONSE.json',dict(response_id=inference,
                    request_sha256=request_hash,image_sha256=delivered,usage=response.get('usage'),
                    output_sha256=digest(payload),
                    developer_prefix_sha256=hashlib.sha256(prefix.encode()).hexdigest(),
                    latency_s=response['latency_s'], transport=response.get('transport'),
                    concurrency=response.get('concurrency'),
                    request_target=response['request_target'], status='received', **wire_info))
            message = response['text'].strip()
            if responses_transport and message.startswith('```json\n') and message.endswith('\n```'):
                message = message.split('\n',1)[1][:-4].strip()
            record=dict(value=json.loads(message),model=raw['model'],thread_id=inference,
                        usage=raw.get('usage'),image_sha256=expected)
            if responses_transport:
                record.update(identity_kind='provider_response_id',response_id=inference,
                              request_target=response['request_target'])
            if durable_transport:
                record['transport'] = response.get('transport',{})
                record['latency_s'] = response['latency_s']
        record['request_sha256']=request_hash
        value=record.get(transform_key,record['value']) if extend is not None else record['value']
        jsonschema.validate(value,schema)
        if extend is not None:
            record[transform_key] = value
            value = record['value'] = extend(value)
        if verification_scope is not None:
            record['verification_scope'] = verification_scope
        path=output/f'{label}.json'
        dump(path,record)
        receipts.append(dict(path=str(path),sha256=digest(path)))
        return value

    def seen_frames():
        return {row['frame'] for page in evidence for row in page['samples']}

    total=len(frames)
    reviewed = verify_task_card(reviewed_source,manifest) if reviewed_source else None
    if revise_reviewed and (not reviewed or not task_request.strip()):
        raise ValueError('A semantic revision requires a verified source card and the requested change')
    if reviewed and (reviewed['source']['rotation']!=rotation or
                     set(reviewed['source']['reusable_entities'])!=set(reusable_entities)):
        raise ValueError('Reviewed source evidence must match the display rotation and admitted assets')
    verification_request = None
    if verification_revision is not None:
        if (not revise_reviewed or targeted_hand_frames is not None or scoped_author_receipt
                or targeted_scene_members or prior_drafts or targeted_source_queries):
            raise ValueError('A verification revision needs one sealed parent and a dedicated field and frame scope')
        if digest(verification_revision['path']) != verification_revision['sha256']:
            raise ValueError('Verification revision request changed')
        verification_request = load(verification_revision['path'])
        original_clauses = verification_fields(reviewed['card'], verification_request, digest(reviewed_source), total)
    scoped = targeted_hand_frames is not None
    if scoped_author_receipt and not scoped:
        raise ValueError('An archived scoped author receipt needs the original scope and evidence queries')
    if targeted_scene_members and not scoped:
        raise ValueError('Named scene geometry changes need an explicit scoped author request')
    if scoped:
        if not revise_reviewed or not targeted_hand_frames:
            raise ValueError('A scoped anatomy revision needs explicit targets on a verified source card')
        phases = {phase['id']: phase for phase in reviewed['card']['phases']}
        for phase_id, targets in targeted_hand_frames.items():
            phase = phases.get(phase_id)
            if (phase is None or not targets or set(targets) - {'left','right'}
                    or any(not frames or any(type(frame) is not int or
                              not phase['start'] <= frame <= phase['end'] for frame in frames)
                           for frames in targets.values())):
                raise ValueError('Choose original phase IDs, hand sides and valid original source frames.')
        if not scoped_author_receipt:
            targeted_hand_frames = {phase_id: scoped_anatomy_targets(phases[phase_id], targets)
                                    for phase_id,targets in targeted_hand_frames.items()}
        phase_types = {key: PHASE_DETAILS['properties'][key] for key in PHASE_DETAIL_FIELDS}
        scoped_fields = dict(phases=obj(**{phase_id:obj(**phase_types) for phase_id in targeted_hand_frames}))
        if targeted_scene_members:
            members = {row['entity_id'] for row in reviewed['card']['scene_setup']['members']}
            if set(targeted_scene_members) - members:
                raise ValueError('Choose existing reviewed scene members for refinement')
            scoped_fields['scene_members'] = obj(**{
                entity:obj(geometry=IDS, assembly_check=TEXT) for entity in targeted_scene_members
            })
        supplement_schema = obj(**scoped_fields)
    count=min(total,12)
    indices=[round(i*(total-1)/max(1,count-1)) for i in range(count)]
    overview=[dict(frame=i,box=[],question='Whole-clip context') for i in indices]
    seen={(i,()) for i in indices}
    context=dict(source_frames=total,first_time_s=frames[0]['time_s'],last_time_s=frames[-1]['time_s'],
                 display_clockwise_degrees=rotation, user_task_requirement=task_request,
                 admitted_reusable_entity_ids=list(reusable_entities))
    old=Path(prior_drafts) if prior_drafts else None
    scan_context = dict(context,admitted_reusable_entity_ids=[])
    if reusable_descriptions:
        context['provided_named_assets'] = {oid: reusable_descriptions[oid]
                                           for oid in reusable_entities if oid in reusable_descriptions}
    prior_scan=old/'01_scan.json' if old else None
    if reviewed:
        evidence.extend(reviewed['evidence'])
        seen={(row['frame'],tuple(row['box'])) for page in evidence for row in page['samples']}
        scan=load(reviewed['receipts'][0]['path'])['value'] if len(reviewed['receipts'])>2 else None
        if scan is not None:
            jsonschema.validate(scan,SCENE_ORDER_SCAN if 'construction_candidates' in scan else SCAN)
            receipts.append(reviewed['receipts'][0])
        if verification_request is not None:
            requested_frames = set(verification_request['frames'])
            extra = [dict(frame=i,box=[],question=verification_request['reason']) for i in sorted(requested_frames) if (i,()) not in seen]
            if extra:
                evidence.extend(render_samples(frames,extra,output/'02_verification_evidence',rotation))
                seen.update((row['frame'],()) for row in extra)
        if scoped:
            asked = {frame for sides in targeted_hand_frames.values() for clk in sides.values() for frame in clk}
            frames_to_add = [dict(frame=frame,box=[],question='Inspect exact source hand anatomy') for frame in sorted(asked)]
            queries = [*targeted_source_queries, *frames_to_add]
            if not targeted_scene_members and any(query['frame'] not in asked for query in targeted_source_queries):
                raise ValueError('Supplemental crops must be on the explicitly named source frames')
            supplement = sample_queries(queries,frames,seen,len(queries))
            if supplement:
                evidence.extend(render_samples(frames,supplement,output/'02_targeted_hand_evidence',rotation))
    else:
        evidence.extend(render_samples(frames,overview,output/'01_overview',rotation))
        scan_schema = SCENE_ORDER_SCAN if on_scene_scan else SCAN
        scene_scan_guidance = ''
        if on_scene_scan:
            scan_context.update(admitted_reusable_entity_ids=context['admitted_reusable_entity_ids'],
                                provided_named_assets=context.get('provided_named_assets',{}))
            scene_scan_guidance = (
                'Give a compact overview for the parallel asset order. Describe each visible change once, '
                'preserving source uncertainty and frame references. Leave detailed key nodes to the task card. '
                'Describe what the objects must be able to do. Mark a construction candidate '
                'only for a clearly missing rigid task member with an observed direct function involving a listed provided object. '
                'Cite a delivered full frame in source_basis, name the exact provided counterpart ID, and give both '
                'visible object boxes as normalized raw xyxy. Use a new stable id for the missing object. Leave the list empty '
                'if a member is uncertain, already supplied, or only a flat support, texture, background, or visual detail. '
                'Work orders describe the required asset interface, without robot control, grasp prescriptions, or detailed nodes. ')

        scan=dispatch('01_scan',scene_scan_guidance+'Read the full overview. Describe the observed activity, bracket changes and identify '
            'candidate scene entities. Request up to eight full frames or precise upright-image crops to resolve '
            'initial hand position, the route just before contact, grip acquisition/regrasp, support, important moving '
            'parts, and the final effect. Spend requests on actual ambiguities. Box coordinates are normalized xyxy, '
            'or [] for a full frame.',
            scan_schema,evidence,scan_context,
            reuse=prior_scan if prior_scan and prior_scan.is_file() else None)
        if on_scene_scan:
            on_scene_scan(scan,receipts[-1],tuple(evidence))
        supplement=sample_queries(scan['questions'],frames,seen,8)
        if supplement:
            evidence.extend(render_samples(frames,supplement,output/'02_targeted',rotation))
    feedback=[]
    previous_card=reviewed['card'] if reviewed else same_source_prior_card
    extend = bool(reviewed and reviewed['schema']!=LEGACY_SCHEMA and not revise_reviewed)
    scan_reused = bool(prior_scan and prior_scan.is_file() and not reviewed
                       and load(output/'01_scan.json').get('reused_from_sha256') == digest(prior_scan))
    restored_checkpoint=False
    if scan_reused and old:
        from .semantic_evidence_resume import restore
        from .semantic_evidence_resume import restore_review_pages
        restore_review_pages(old,frames,evidence,seen)
        checkpoint=restore(old,output,frames,rotation,evidence,seen)
        if checkpoint is not None:
            previous_card,feedback,prior_receipts,parent_author=checkpoint
            receipts.extend(prior_receipts)
            original_card = previous_card
            if normalize_reusable_entity_ids(original_card,reusable_entities) is not original_card:
                if receipts[-1] != parent_author:
                    receipts.append(parent_author)
                previous_card = bind_candidate_entity_ids(original_card,receipts,output,'restored',reusable_entities)
            current_issues = authored_diagnostics(previous_card,total,seen_frames(),reusable_entities)
            if previous_card is not original_card:
                original_issues = authored_diagnostics(original_card,total,seen_frames(),reusable_entities)
                resolved = set(original_issues) - set(current_issues)
                feedback = [issue for issue in feedback if not isinstance(issue,str) or issue not in resolved]
            feedback = restored_feedback(feedback, current_issues)
            restored_checkpoint=True
    from .strong_semantic_evidence import revision_numbers
    author_validation = source_object_descriptor is not None and not scoped and verification_request is None
    for round_no in revision_numbers(output,review_rounds,adaptive_revisions):
        reusable=None
        retained_author = None
        if old and not reviewed and round_no==0 and not restored_checkpoint:
            last_draft = None
            for draft in sorted(old.glob('02_card_*.json'),reverse=True):
                record=load(draft)
                from .semantic_wire import author_page_hashes
                if record['image_sha256']!=author_page_hashes(record,evidence):
                    continue
                try:
                    jsonschema.validate(record['value'],AUTHOR_CARD)
                except jsonschema.ValidationError:
                    continue
                candidate = complete_card_anatomy(record['value']) if responses_transport else record['value']
                issues = authored_diagnostics(candidate,total,seen_frames(),reusable_entities)
                if issues:
                    if last_draft is None:
                        last_draft = candidate, issues, draft
                    continue
                review_path=old/draft.name.replace('02_card_','03_review_')
                if review_path.is_file():
                    prior_review=load(review_path)
                    if prior_review['image_sha256']==[page['sha256'] for page in evidence]:
                        has_hand_details=any(p.get('key_hand_states') for p in record['value']['phases'])
                        try:
                            jsonschema.validate(prior_review['value'],HAND_REVIEW if has_hand_details else REVIEW_V2)
                        except jsonschema.ValidationError:
                            break
                        feedback.extend(review_gaps(prior_review['value'],record['value']['phases'],
                                                    seen_frames(),schema=SCHEMA,check_anatomy=has_hand_details))
                if feedback:
                    previous_card=record['value']
                    receipts.extend(dict(path=str(path),sha256=digest(path)) for path in (draft,review_path))
                    followup=sample_queries(prior_review['value']['questions'],frames,seen,4)
                    if followup:
                        evidence.extend(render_samples(frames,followup,output/'04_recovered_review',rotation))
                else:
                    reusable=draft
                    if responses_transport and scan_reused:
                        retained_author = dict(record,value=candidate,reused_from_sha256=digest(draft))
                break
            if reusable is None and previous_card is None and last_draft and responses_transport:
                previous_card, feedback, draft = last_draft
                receipts.append(dict(path=str(draft),sha256=digest(draft)))
        reuse_validated = False
        if restored_checkpoint and round_no == 0 and prior_receipts:
            original = load(receipts[-1]['path'])
            ordered = order_checkpoint_samples(previous_card)
            from .semantic_wire import author_page_hashes
            if ((Path(receipts[-1]['path']).name.startswith('02_card_') or 'entity_id_source' in original)
                    and (ordered is not previous_card or 'entity_id_source' in original)
                    and original.get('value') == previous_card
                    and all(isinstance(issue,str) for issue in feedback) and set(feedback) == set(current_issues)):
                reuse_validated = (original['image_sha256'] == author_page_hashes(original,evidence)
                                   and not authored_diagnostics(ordered,total,seen_frames(),reusable_entities))
        if reuse_validated:
            card = previous_card
        elif retained_author is not None:
            author_path=output/f'02_card_{round_no:02d}.json'
            dump(author_path,retained_author)
            receipts.append(dict(path=str(author_path),sha256=digest(author_path)))
            if scope := retained_author.get('host_repair_scope'):
                parent=scope['parent']
                if digest(parent['path'])!=parent['sha256']:raise ValueError('Changed scoped author parent')
                receipts.insert(-1,parent)
            card=retained_author['value']
        elif verification_request is not None:
            scope_pages = [page for page in evidence if any(r['frame'] in requested_frames for r in page['samples'])]
            verification_scope = dict(request=verification_revision,
                parent=dict(path=str(Path(reviewed_source).resolve()),sha256=digest(reviewed_source)))
            clause_context = dict(context, scope=verification_scope, original_clauses=original_clauses,
                object_objective=reviewed['card'].get('object_objective'), prior_review_feedback=feedback)
            card=dispatch(f'02_card_{round_no:02d}',
                'Review the named acceptance clauses using the original images. State the observable object-relative '
                'result, preserve the operation goal and record any unobservable effect as unknown. '
                'Return each named clause. Keep its current wording if the original supports it.',
                obj(**{key:TEXT for key in original_clauses}),scope_pages,clause_context,
                extend=lambda values:apply_verification_text(reviewed['card'],verification_request,values),
                transform_key='verification_text', verification_scope=verification_scope)
        elif scoped and scoped_author_receipt and round_no == 0:
            receipt = Path(scoped_author_receipt).resolve()
            author = recover_targeted_author(receipt, reviewed['card'], targeted_hand_frames,
                                             [row['sha256'] for row in evidence], targeted_scene_members)
            author['scoped_recovery'] = dict(path=str(receipt), sha256=digest(receipt),
                                             base=str(Path(reviewed_source).resolve()), base_sha256=digest(reviewed_source),
                                             hand_frames=targeted_hand_frames, scene_members=list(targeted_scene_members))
            author_path=output/f'02_card_{round_no:02d}.json'
            dump(author_path,author)
            receipts.append(dict(path=str(author_path),sha256=digest(author_path)))
            card=author['value']
        elif scoped:
            required_actions = {
                phase_id: {frame: sorted(pairs)
                           for frame,pairs in observed_hand_actions(phases[phase_id]).items()
                           if any(frame in clock for clock in targets.values()) and pairs}
                for phase_id,targets in targeted_hand_frames.items()
            }
            scoped_instruction = (
                '\nReturn only the typed anatomical supplement for each named phase. '
                'Write every requested original frame and hand side with the actual source evidence. '
                'At each required object action frame, name the action of the cited hand and entity, even during '
                'a maintained grasp. Every hand named in an action must also have an anatomical row at that '
                'same snapshot. Mark an obscured hand or part unknown. Include all finger roles and coordination. '
                'For finger segments and joints, '
                'describe the informative facets and specify meaningful uncertainties. Individually unreported '
                'facets are marked unknown by the host. Preserve '
                'uncertain facets, exact depths and degrees as unknown where the source does not reveal them. '
                'Keep all existing non-anatomical fields and non-target phases unchanged.')
            if targeted_scene_members:
                scoped_instruction += (
                    ' For these named existing scene IDs only, revise the geometry and assembly_check fields '
                    'from the actual source. State which visible components require separate physical bodies and '
                    'how to verify them. The assembly check also becomes the entity representation instruction, '
                    'so state exactly what must be assembled there. Keep its identity, source pose authority and collision role.')
            try:
                card = dispatch(f'02_card_{round_no:02d}', CHECKPOINT_INSTRUCTIONS+scoped_instruction,
                    supplement_schema,evidence,dict(context, targeted_hand_frames=targeted_hand_frames,
                        targeted_scene_members=targeted_scene_members,
                        required_object_actions=required_actions,
                        prior_issues=feedback,previous_card=checkpoint_draft(previous_card)),
                    extend=partial(apply_targeted_hand_supplement, reviewed['card'],
                                   hand_frames=targeted_hand_frames, scene_ids=targeted_scene_members),
                    transform_key='hand_supplement')
            except (ValueError,jsonschema.ValidationError) as error:
                message = (f'{list(error.absolute_path)}: {error.message}'
                           if isinstance(error,jsonschema.ValidationError) else str(error))
                feedback.append(message)
                dump(output/f'02_validation_{round_no:02d}.json',dict(error=message))
                continue
        elif extend:
            if old and round_no==0:
                prior=old/'02_card_00.json'
                if prior.is_file():
                    saved=load(prior)
                    extension = saved.get('checkpoint_extension', {})
                    try:
                        jsonschema.validate(extension,CARD_EXTENSION)
                        restored = extend_checkpoints(reviewed['card'],extension)
                    except (jsonschema.ValidationError, ValueError):
                        pass
                    else:
                        if saved['value']==restored:
                            reusable=prior
            try:
                card=dispatch(f'02_card_{round_no:02d}',CHECKPOINT_INSTRUCTIONS+SCENE_INSTRUCTIONS+
                    '\nReturn operation_narrative, object_objective, scene_setup and one checkpoint for each existing '
                    'phase ID in order, including grasp_relationships, acceptance_checks and key_hand_states. '
                    'Retain corroborated source identities and evidence. Assemble the scene work order from the existing entity IDs, and ground '
                    'its requirements in the attached images. Use concise individual facts.',
                    CARD_EXTENSION,evidence,
                    dict(context, prior_issues=feedback, previous_card=checkpoint_draft(previous_card)),
                    reuse=reusable,extend=partial(extend_checkpoints, reviewed['card']))
            except ValueError as error:
                feedback.append(str(error))
                dump(output/f'02_validation_{round_no:02d}.json',dict(error=str(error)))
                continue
        elif previous_card is not None and feedback and not revise_reviewed:
            from .semantic_wire import snapshot_repair_scope
            diagnostics = authored_diagnostics(previous_card,total,seen_frames(),reusable_entities)
            edit_scope = None
            if responses_transport and os.environ.get('DEX_RUA_MODEL_TRANSPORT') == 'responses':
                from agent_retarget.astra_client import load_config
                from agent_retarget.astra_client import formal_responses
                if formal_responses(load_config().target()):
                    edit_scope = snapshot_repair_scope(previous_card, diagnostics, feedback)
            from .semantic_wire import targeted_edit_input
            subset=targeted_edit_input(previous_card,diagnostics,feedback,evidence) if responses_transport and receipts else None
            parent=receipts[-1] if subset else None
            if subset and load(parent['path']).get('value')!=previous_card:subset=None
            scope,view,images=subset if subset else ({},None,evidence)
            edit_context=dict(context,prior_issues=feedback,current_host_card_errors=diagnostics)
            if subset:
                edit_scope=None
                edit_context.update(targeted_fields=view,parent_card_sha256=parent['sha256'])
            else:
                edit_context.update(scan=scan,previous_card=previous_card)
            edit_context['field_contracts']={'acceptance_check':PHASE_CHECK,
                'action_function':FUNCTION_STATE, 'concurrent_action':CONCURRENT_ACTION}
            if function_inputs := _function_binding_context(previous_card, [*diagnostics,*feedback]):
                edit_context['function_edit_targets'] = function_inputs
                edit_context['function_edit_rule'] = (
                    'A function part is owned by the named entity_id in part_owners. Keep the observed '
                    'moving-object action and actual actors. If the required effect also names a passive '
                    'receiving entity, describe its actual separate action on the same witnessed snapshot, '
                    'using environment for a passive role only when supported by source evidence. Do not '
                    'attach a receiver-owned part to the moving-object action. Use the exact function fields '
                    'part_id, working_direction, operation, outcome; these latter facts each have statement '
                    'and authority. Do not invent additional frames or effects.')
            if subset and any(len(path)>2 and path[2]=='key_hand_states' for path in scope['allowed_paths']):
                edit_context['hand_state_constraints'] = (
                    'Use left, right or environment in actions[].actors. Put a named rack, tray or '
                    'other participant in entity_id or its referenced functional part. For each hand at a '
                    'source frame, finger_groups covers all five digits. Mark unresolved group behavior '
                    'unknown and preserve visible contacts and orientation.')
            try:
                card=dispatch(f'02_card_{round_no:02d}',CARD_INSTRUCTIONS+REPLAY_INSTRUCTIONS+CHECKPOINT_INSTRUCTIONS+SCENE_INSTRUCTIONS+
                    '\nReturn only targeted edits to the existing task card. An edit path is a list of field names '
                    'and zero-based array indices relative to the task card itself. replacement_json is a string containing one JSON value. '
                    'For a complete indexed grasp relationship, use the structured grasp_relationship field. '
                    'To append one observed sample, use the array length as the final index. '
                    'A visible or obscured replication.approach requires a matching approach_cues object '
                    'with origin, corridor, precontact_shape and acquisition. Each is a claim with statement, '
                    'authority, frames and basis. Set approach_cues to null for already_engaged or not_applicable. '
                    'A relation interval is exactly entry, during or exit. '
                    'If a phase boundary, entity, part or effect changes, update its dependent references in the same batch. '
                    'For a reused asset replace entities[i].id with the exact admitted ID and update its references. '
                    'There is no entities[i].asset_id field. '
                    'Use the shortest complete set of edits and preserve the rest of the reviewed draft.',
                    CARD_EDITS,images,edit_context,
                    extend=partial(apply_card_edits,previous_card,snapshot_scope=edit_scope,allowed_paths=scope.get('allowed_paths',()),
                                   normalize=complete_card_anatomy if responses_transport else None),
                    transform_key='revision_delta')
                if subset:
                    receipt=Path(receipts[-1]['path']);record=load(receipt)
                    record['host_repair_scope']=dict(scope,parent=parent)
                    dump(receipt,record);receipts[-1]=dict(path=str(receipt),sha256=digest(receipt))
            except (ValueError,jsonschema.ValidationError) as error:
                feedback.append(str(error))
                dump(output/f'02_validation_{round_no:02d}.json',dict(error=str(error)))
                continue
        else:
            instructions = CARD_INSTRUCTIONS+REPLAY_INSTRUCTIONS+CHECKPOINT_INSTRUCTIONS+SCENE_INSTRUCTIONS
            if reusable_entities:
                instructions += ('\nFor disposition reuse, copy the exact admitted reusable entity ID in entities[].id. '
                                 'Put the short readable name in entities[].name. All references reuse the same ID.')
            if scan and scan.get('construction_candidates'):
                instructions += ('\nWhen the overview construction candidate remains supported, keep its id, name and counterpart. '
                                 'Select disposition generate and describe its interface as a scene relation. Source evidence can override the overview.')

            if revise_reviewed:
                instructions += ('\nUse the reviewed previous card as your baseline. Apply the user-requested '
                                 'change coherently to the activity, structured effects, phase relations, '
                                 'and checkpoints. Carry over unaffected identities and observations. '
                                 'Put user-required simulated outcomes in effects.required_state and the '
                                 'checkpoint pass criteria. An unknown original RGB relationship must use '
                                 'constraint="investigate" in replication.relations. State what the replay '
                                 'must measure there while retaining the independent required effect.')
            compact = responses_transport and not revise_reviewed
            if compact:
                instructions += ('\nUse exactly one asset_brief per disposition=generate, and none for reuse/proxy/omit. '
                    'Every phase needs an acceptance_checks row with domain object_goal; phases with a grasp '
                    'also need hand_object and support rows. Each must name one of the phase entity IDs. '
                    'Give one reconstruction fidelity requirement per physical scene member, excluding hands. '
                    'Write each finding once in its semantic field. Use short concrete statements with source frames. '
                    'Distinguish an untracked moving payload from passive context. Cover the first and last witnessed '
                    'holds, naming finger groups that coordinate, stay parked or act independently. '
                    'Keep all five digit roles, visible contacts, directed features, functional '
                    'effects, and the source evidence for them. Write known segment and joint entries. '
                    'For a segment or joint whose state and orientation are entirely unresolvable, omit '
                    'its entry from units or joints. The host fills exactly those entries as unknown. '
                    'Do not omit an observed contact, joint state, direction, or necessary hand snapshot. '
                    'Give a concrete action, with the five finger roles and their coordination at decisive nodes. Explain each useful material relationship and the object effect. State uncertainty once for its precise scope.')
            try:
                card=dispatch(f'02_card_{round_no:02d}',instructions,AUTHOR_CARD,evidence,
                    dict(context,scan=scan, prior_issues=feedback, previous_card=previous_card),reuse=reusable,
                    extend=complete_card_anatomy if compact else None,transform_key='sparse_anatomy_card')
            except (ValueError,jsonschema.ValidationError) as error:
                message = (f'{list(error.absolute_path)}: {error.message}'
                           if isinstance(error,jsonschema.ValidationError) else str(error))
                feedback.append(message)
                dump(output/f'02_validation_{round_no:02d}.json',dict(error=message))
                continue
        card=review_candidate(card,receipts,output,round_no,
                              () if scoped or verification_request is not None else reusable_entities)
        previous_card=card
        if issues := authored_diagnostics(card,total,seen_frames(),reusable_entities,scoped=scoped or verification_request is not None):
            feedback = issues
            dump(output/f'02_validation_{round_no:02d}.json',dict(errors=issues))
            continue
        if author_validation:
            review = AUTHOR_VALIDATION_RESULT
            break
        candidate=checkpoint_draft(card) if extend else card
        check_anatomy=any(phase.get('key_hand_states') for phase in card['phases'])
        review_instructions=REVIEW_INSTRUCTIONS+'\n'+CHECKPOINT_REVIEW+'\n'+SCENE_REVIEW
        review_context=dict(context,candidate=candidate)
        if check_anatomy:
            review_context['required_hand_findings']=[
                (phase['id'],state['frame'],hand['hand'])
                for phase in card['phases'] for state in phase.get('key_hand_states',[])
                for hand in state['hands']]
            review_instructions+=' Return one independent hand finding for every listed phase, frame and hand.'
        dump(output/f'REVIEW_PAGES_{round_no:02d}.json',dict(
            author=receipts[-1],evidence=evidence,manifest_sha256=input_sha))

        if verification_request is not None:
            review_context['verification_revision'] = dict(original_clauses=original_clauses,
                frames=verification_request['frames'], reason=verification_request['reason'])
            review_instructions += ' Independently check each revised clause against the original evidence and object goal. Distinguish visible operation from any hidden effect.'
        if scoped:
            review_context['scoped_revision'] = dict(hand_frames=targeted_hand_frames,
                                                   scene_members=list(targeted_scene_members),
                                                   unchanged_phases=sorted(_unchanged_scoped_phases(card, reviewed['card'])))
            review_instructions += (
                '\nIndependently validate the scoped changes with their actual images. Also list the complete '
                'operation landmarks as the schema requires. Existing unchanged phases retain their sealed '
                'source descriptions. Do not require a new anatomical record there just because a scoped '
                'phase now has one. Report genuinely contradictory evidence anywhere as a finding. '
                'Judge every declared hand record outside unchanged_phases, including intentionally unknown facets. '
                'Previously sealed hand findings in unchanged_phases are reusable unless you observe a contradiction.')
        review=dispatch(f'03_review_{round_no:02d}',review_instructions,
                        HAND_REVIEW if check_anatomy else REVIEW_V2,evidence,review_context)
        if scoped and check_anatomy:
            review, receipt_path = write_scoped_review_composition(
                output/f'SCOPED_REVIEW_COMPOSITION_{round_no:02d}.json',
                reviewed_source, reviewed, receipts[-1]['path'], card)
            receipts[-1] = dict(path=str(receipt_path), sha256=digest(receipt_path))
        gaps=review_gaps(review,card['phases'],seen_frames(),schema=SCHEMA,check_anatomy=check_anatomy)
        if not gaps:
            break
        feedback=list(gaps)
        dump(output/f'03_gaps_{round_no:02d}.json',dict(gaps=gaps))
        followup=sample_queries(review['questions'],frames,seen,4)
        if followup:
            evidence.extend(render_samples(frames,followup,output/f'04_recheck_{round_no:02d}',rotation))
    else:
        dump(output/'NEEDS_EVIDENCE.json',dict(reason=feedback,receipts=receipts,evidence=evidence))
        raise ValueError(f'Semantic review did not pass; see {output/"NEEDS_EVIDENCE.json"}')
    source = dict(manifest_sha256=input_sha,frame_count=total,rotation=rotation,
                reviewed_frames=sorted(seen_frames()),times_s=[row['time_s'] for row in frames],
                reusable_entities=list(reusable_entities))
    if source_object_descriptor is not None:
        from .strong_semantic_evidence import gt_source
        source['object_motion_gt']=gt_source(source_object_descriptor)
    return seal_reviewed_semantic_card(manifest, output, source=source, review=review,
        card=card, receipts=receipts, evidence=evidence, skill=skill, author_validation=author_validation)


AUTHOR_VALIDATION = 'source_author_and_deterministic_validation_v1'
AUTHOR_VALIDATION_RESULT = dict(verdict='pass',findings=[],questions=[],method=AUTHOR_VALIDATION)

def seal_reviewed_semantic_card(manifest, output, *, source, review, card, receipts, evidence, skill,
                                author_validation=False):
    """Publish only after the receipt and original-evidence verifier accepts the assembled card."""
    if digest(manifest) != source['manifest_sha256']:
        raise ValueError('Source manifest changed during review')
    packet = dict(schema=SCHEMA, source=source, access=('original_rgb_and_supplied_object_gt' if 'object_motion_gt' in source else 'original_rgb_only'), review=review,
                  card=card, receipts=receipts, evidence=evidence, adopted=True,
                  skill_sha256=digest(skill))
    if author_validation:
        if review != AUTHOR_VALIDATION_RESULT or not receipts or 'object_motion_gt' not in source:
            raise ValueError('Source-bound author admission requires its original object and image evidence')
        packet['semantic_admission'] = dict(method=AUTHOR_VALIDATION, author=receipts[-1],
                                            new_independent_model_calls=0)
    from .prelude_semantic_handoff import export_handoff

    sealed=output/'.TASK_CARD.pending.json'
    dump(sealed,packet)
    verify_task_card(sealed,manifest)
    card_sha=digest(sealed)
    for module in ('usdcraft','depth','tracking','kinematics','dynamics'):
        dump(output/f'{module.upper()}_INPUT.json',dict(projection(card,module),
                       source=packet['source'],source_task_card_sha256=card_sha))
    export_handoff(packet,sealed,output/'handoff')
    sealed.replace(output/'TASK_CARD.json')
    return packet


def match_original_host_repair_scope(card, count, received, reusable, evidence, parent, recorded_scope):
    """Validate the exact recorded repair range from known immutable producer algorithms.

    Older frozen authors reported the first anatomical finding per phase; the
    current Prelude/kinematic producer reports all independent findings. Both
    are deterministic and were used on retained cards. Exact scope equality,
    original parent/evidence hashes, the original allowed paths and strict
    final source-card review still apply. No inferred or widened scope.
    """
    from .semantic_wire import targeted_edit_input
    for collect in (True,False):
        issues=authored_diagnostics(card,count,received,reusable,collect_hand_diagnostics=collect)
        subset=targeted_edit_input(card,issues,issues,evidence)
        if subset and dict(subset[0],parent=parent)==recorded_scope:
            return subset
    return None


def verify_task_card(path, manifest):
    packet=load(path)
    if 'verified_source_entity_binding' in packet:
        from .prelude_source_entity_binding import verify_published
        return verify_published(packet, manifest)
    schema=packet['schema']
    if (schema not in CARD_SCHEMAS or packet['source']['manifest_sha256']!=digest(manifest)
            or packet['review']['verdict']!='pass' or packet['adopted'] is not True):
        raise ValueError('Select a reviewed semantic task card for the current RGB source')
    if gt := packet['source'].get('object_motion_gt'):
        if packet['access']!='original_rgb_and_supplied_object_gt' or digest(gt['path'])!=gt['sha256']:
            raise ValueError('Reviewed source card lost its object GT binding')
    evidence=packet['evidence']
    frames=source_frames(Path(manifest).resolve())
    received={row['frame'] for page in evidence for row in page['samples']}
    if (packet['source']['times_s']!=[row['time_s'] for row in frames]
            or packet['source']['frame_count']!=len(frames)
            or packet['source']['reviewed_frames']!=sorted(received)):
        raise ValueError('The semantic evidence no longer matches the source clock')
    for page in evidence:
        if digest(page['path'])!=page['sha256'] or any(
                row['source_sha256']!=digest(frames[row['frame']]['path']) for row in page['samples']):
            raise ValueError('Reviewed source evidence changed')
    for receipt in packet['receipts']:
        if digest(receipt['path'])!=receipt['sha256']:
            raise ValueError('A semantic review record changed')
    admission=packet.get('semantic_admission')
    if admission is not None:
        if (schema!=SCHEMA or 'object_motion_gt' not in packet['source']
                or packet['review']!=AUTHOR_VALIDATION_RESULT
                or admission!=dict(method=AUTHOR_VALIDATION,author=packet['receipts'][-1],
                                   new_independent_model_calls=0)):
            raise ValueError('Invalid source author admission')
        author=load(admission['author']['path'])
        prior_receipts=packet['receipts'][:-1]
        review=None
    else:
        review=load(packet['receipts'][-1]['path'])
        author=load(packet['receipts'][-2]['path'])
        prior_receipts=packet['receipts'][:-2]
    attachments=[page['sha256'] for page in evidence]
    anatomical_review=review is not None and 'hand_findings' in review['value']
    if review is not None:
        jsonschema.validate(review['value'],HAND_REVIEW if anatomical_review else (REVIEW if schema==LEGACY_SCHEMA else REVIEW_V2))
    if composition := (review or {}).get('scoped_review_composition'):
        parent, independent = composition['parent'], composition['independent']
        if any(digest(record['path']) != record['sha256'] for record in (parent, independent)):
            raise ValueError('A source card or independent scoped review changed after composition')
        parent_packet = verify_task_card(parent['path'], manifest)
        raw_review = load(independent['path'])
        jsonschema.validate(raw_review['value'], HAND_REVIEW)
        parent_review = load(parent_packet['receipts'][-1]['path'])
        if (parent_packet['source']['rotation'] != packet['source']['rotation']
                or parent_packet['source']['reusable_entities'] != packet['source']['reusable_entities']
                or {page['sha256'] for page in parent_packet['evidence']} - set(attachments)
                or raw_review['thread_id'] == parent_review['thread_id']
                or any(raw_review[key] != review[key] for key in
                       ('model', 'thread_id', 'image_sha256', 'request_sha256'))
                or scoped_review_with_inherited_hands(raw_review['value'], packet['card'], parent_packet) != review['value']):
            raise ValueError('Scoped review may inherit only matching observations from the reviewed parent')
    reviewed_value = author['value']
    while transform := (set(author) & {'entity_id_source', 'checkpoint_order_source'}):
        if len(transform) != 1:
            raise ValueError('A semantic receipt must name a single deterministic transform')
        key, = transform
        parent = author[key]
        if parent not in prior_receipts or digest(parent['path']) != parent['sha256']:
            raise ValueError('Changed original deterministic semantic receipt')
        raw = load(parent['path'])
        if key == 'entity_id_source':
            value = normalize_reusable_entity_ids(raw['value'], packet['source']['reusable_entities'])
        else:
            value = order_checkpoint_samples(raw['value'])
        expected = dict(raw, value=value, **{key:parent})
        for field in ({'entity_id_source', 'checkpoint_order_source'} - transform):
            expected.pop(field, None)
        if value is raw['value'] or author != expected:
            raise ValueError('Deterministic semantic transform changed the source author evidence')
        author = raw
    if receipt := author.get('normalized_author_receipt'):
        if digest(receipt['path']) != receipt['sha256']:
            raise ValueError('The original semantic response changed after normalization')
        raw = load(receipt['path'])
        if (raw['image_sha256'] != author['image_sha256'] or raw['thread_id'] != author['thread_id']
                or normalize_author_response(raw['value'], receipt.get('scene_bindings')) != author['value']):
            raise ValueError('Semantic normalization must preserve the original response and image receipt')
    if receipt := author.get('scoped_recovery'):
        if digest(receipt['path']) != receipt['sha256'] or digest(receipt['base']) != receipt['base_sha256']:
            raise ValueError('The archived scoped source response or its parent changed')
        prior = verify_task_card(receipt['base'], manifest)
        restored = recover_targeted_author(receipt['path'],prior['card'],receipt['hand_frames'],attachments,
                                           receipt.get('scene_members',()), archived=True)
        if any(author[key] != restored[key] for key in ('value','image_sha256','thread_id','request_sha256')):
            raise ValueError('Semantic recovery changed authored observations or evidence')
    author_pages = attachments
    if scope := author.get('host_repair_scope'):
        parent=scope['parent']
        if parent not in prior_receipts or digest(parent['path'])!=parent['sha256']:
            raise ValueError('Changed repair parent')
        base=load(parent['path'])['value']
        subset=match_original_host_repair_scope(base,len(frames),received,packet['source']['reusable_entities'],
            evidence,parent,scope)
        if not subset:
            raise ValueError('Repair range differs from original host findings')
        author_pages=[page['sha256'] for page in subset[2]]
        if apply_card_edits(base,author['revision_delta'],normalize=complete_card_anatomy,
                            allowed_paths=scope['allowed_paths'])!=author['value']:
            raise ValueError('Repair changed fields outside the source-bound patch')
    if ('verification_scope' in author) != ('verification_text' in author):
        raise ValueError('Incomplete scoped verification author receipt')
    if scope := author.get('verification_scope'):
        parent = scope['parent']
        requested = scope['request']
        if digest(parent['path']) != parent['sha256'] or digest(requested['path']) != requested['sha256']:
            raise ValueError('The verification revision parent or requested scope changed')
        baseline = verify_task_card(parent['path'],manifest)
        request = load(requested['path'])
        verification_fields(baseline['card'], request, parent['sha256'], len(frames))
        if apply_verification_text(baseline['card'], request, author['verification_text']) != author['value']:
            raise ValueError('The semantic revision changed content outside its authored verification clauses')
        if (baseline['source']['rotation'] != packet['source']['rotation'] or
                set(baseline['source']['reusable_entities']) != set(packet['source']['reusable_entities'])):
            raise ValueError('The source display or reusable assets changed during verification revision')
        if {page['sha256'] for page in baseline['evidence']} - set(attachments):
            raise ValueError('The independent review lost original parent evidence')
        requested_frames = set(request['frames'])
        if not requested_frames <= received:
            raise ValueError('The requested verification frames were not supplied')
        author_pages = [page['sha256'] for page in evidence if any(r['frame'] in requested_frames for r in page['samples'])]
    if reviewed_value!=packet['card'] or author['image_sha256']!=author_pages or not author['thread_id']:
        raise ValueError('Task card does not match the source author and evidence')
    if review is not None and (review['value']!=packet['review'] or review['image_sha256']!=attachments
            or not review['thread_id'] or review['thread_id']==author['thread_id']
            or review_gaps(review['value'],packet['card']['phases'],received,schema=schema,check_anatomy=anatomical_review)):
        raise ValueError('Independent legacy evidence does not match the task card')
    validate_card(packet['card'],len(frames),received,packet['source'].get('reusable_entities',()),schema=schema)
    return packet


def main():
    parser=argparse.ArgumentParser(description='Run only the first, RGB-only Prelude semantic stage.')
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--profile',type=Path,required=True)
    parser.add_argument('--rotate-clockwise',type=int,choices=[0,90,180,270],default=0)
    parser.add_argument('--task',default='')
    parser.add_argument('--skill',type=Path)
    parser.add_argument('--reviewed-source',type=Path,help='Reuse original evidence from a sealed card and review a new card')
    parser.add_argument('--revise-reviewed',action='store_true',
                        help='Re-author the current sealed card for the requested change and independently review it')
    parser.add_argument('--prior-drafts',type=Path,help='Recover matching author responses from an interrupted attempt')
    parser.add_argument('--transport-timeout-s',type=float,help='Optional CLI deadline per request')
    args=parser.parse_args()
    from agent_retarget.codex_prelude_transport import infer
    run(args.manifest,args.output,infer=partial(infer,args.profile),rotation=args.rotate_clockwise,
        task_request=args.task,skill=args.skill,reviewed_source=args.reviewed_source,
        prior_drafts=args.prior_drafts,revise_reviewed=args.revise_reviewed,
        durable_transport=True,transport_timeout_s=args.transport_timeout_s)


if __name__=='__main__':
    main()
