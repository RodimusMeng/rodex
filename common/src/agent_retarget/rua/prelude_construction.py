"""Host construction findings from the reviewed source card and the installed scene."""
import json
import re
from pathlib import Path

from agent_retarget.common import verified_digest
from .prelude_semantic_handoff import asset_requirements, scene_requirements


def owned_missing_member(member):
    entity = member['entity']
    route = member.get('representation') or {}
    participation = entity.get('participation') or {}
    if (set(entity['roles']) <= {'obstacle', 'passive_prop', 'background'}
            and participation.get('authority') == 'unknown'):
        return False
    # Old accepted cards can explicitly mark a material population only in
    # their prose. Keep those source cards and avoid issuing per-piece work.
    description = ' '.join((entity.get('representation_reason') or '',
                            route.get('removal_consequence') or ''))
    bulk = re.search(r'\b(?:bulk payload|payload population|particle prox(?:y|ies)|granular|liquid|seasoning)\b',
                     description, re.IGNORECASE)
    if bulk and not re.search(r'\b(?:individually grasped|individual target)\b', description, re.IGNORECASE):
        return False
    return (entity['disposition'] in ('generate', 'proxy')
            and route.get('physical_collision_required') is True
            and route.get('physics_role') in ('passive_dynamic','tracked_target','fixed_physical')
            and not (route['physics_role']=='fixed_physical' and set(entity['roles']) <= {'support','background'}))


def scoped_order(requirements):
    member = requirements.get('scene_member',{})
    return dict(entity_id=requirements['entity']['id'],representation_reason=requirements['entity'].get('representation_reason'),
                participation=requirements['entity'].get('participation'),geometry=member.get('geometry',[]),
                initial_pose=member.get('initial_pose'),assembly_check=member.get('assembly_check'),
                reconstruction_fidelity=requirements.get('reconstruction_fidelity'),
                phases=[dict(id=p['id'],frames=p['frames']) for p in requirements['phases']],
                interacting_entities=sorted({v[k] for v in requirements['scene_context']['relations']
                                               for k in ('subject','reference')} - {requirements['entity']['id']}))


def matches_scoped_order(retained, requirements):
    if not isinstance(retained,dict) or requirements is None:
        return False
    current=scoped_order(requirements)
    if retained==current:
        return True
    # Previous signed orders lacked the two newly propagated semantic fields.
    return retained=={k:v for k,v in current.items() if k not in ('representation_reason','participation')}


def compiled_members(operation, prepared, model):
    from agent_retarget.retarget.source_bundle import inspection_scene_context

    bindings, _ = inspection_scene_context(prepared)
    registered = Path(prepared)/'RECONSTRUCTED_BACKGROUND.json'
    rows = json.loads(registered.read_bytes())['objects'] if registered.is_file() else []
    by_id = {row['object_id']:row for row in rows}
    owners = {}
    members = {}
    for binding in bindings:
        uid=binding['object_id']
        row=by_id.get(uid,{})
        ref=row.get('native_placement_source') or row.get('evidence',{}).get('construction_member') or {}
        ident=ref['entity_id'] if ref.get('card')==operation.binding else uid
        body=model.body(binding['body_name']).id
        if body in owners or body!=binding.get('body_id',body):
            raise ValueError('Physical member binding differs from current compiled body: '+uid)
        value=dict(object_id=uid,body_name=binding['body_name'],body_id=body,kind=binding['kind'],
                   pose_scope='registered_environment' if uid in by_id else 'source',collision_geom_id_ranges=[])
        owners[body]=value
        members.setdefault(ident,[]).append(value)
    # Distinct bound children own their own colliders. Fixed auxiliary links inherit their nearest owner.
    inherited={}
    for bid in range(1,model.nbody):
        inherited[bid]=owners.get(bid,inherited.get(int(model.body_parentid[bid])))
    for geom in range(model.ngeom):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        owner=inherited.get(int(model.geom_bodyid[geom]))
        if owner is not None:
            ranges=owner['collision_geom_id_ranges']
            if ranges and ranges[-1][1]==geom-1:
                ranges[-1][1]=geom
            else:
                ranges.append([geom,geom])
    return members


def missing_member_orders(operation, prepared, tracked, *, compiled=None):
    if compiled is None:
        import mujoco
        model=mujoco.MjModel.from_binary_path(str(Path(prepared)/'model.mjb'))
        compiled=compiled_members(operation,prepared,model)
    installed = {key for key,rows in compiled.items() if all(row['collision_geom_id_ranges'] for row in rows)}
    orders = []
    for member in scene_requirements(operation.card)['members']:
        uid = member['entity']['id']
        if uid in installed or uid in tracked or not owned_missing_member(member):
            continue
        role = member['representation']
        witness = role['evidence']
        if not witness.get('frames') or witness.get('authority') not in ('observed','inferred'):
            continue
        order = asset_requirements(operation.card,uid)
        from .prelude_material_scope import stock_origin

        stock = stock_origin(order)
        instructions = ('Use the observed donor and receiver geometry. Record untracked material motion in semantics.'
                        if stock else 'Build and place the scoped member using its source frames, scale references '
                        'and functional interfaces. Record unmeasured quantities as estimates. Keep original GT channels.')
        orders.append(dict(entity=member['entity']['name'],card_entity=uid,role=role['physics_role'],
            assessment_domain='scene_geometry', task_relevant=True, status='missing',
            model_bodies=[], evidence_frames=witness['frames'],
            geometry_function='Provide the source-evidenced working geometry and interfaces of '+member['entity']['name']+'.',
            removal_consequence=role['removal_consequence'],
            explanation='Reviewed physical participant has no complete compiled collision binding in this scene.',
            required_change=instructions,
            source_task_card=operation.binding, construction_order=scoped_order(order)))
    return orders


def negative_receipt(frozen, findings):
    if not findings:
        raise ValueError('A construction return needs a concrete finding')
    return dict(status='construction_required',passed=False,geometry_coverage_passed=False,
                independent_review_executed=False,model_calls=0,images=[],review={},
                inventory_complete=False,scene_revision_required=True,
                reconstruction_requests=findings,input_sha256=dict(frozen))


def retained_construction(record, path, signature):
    if (verified_digest(path)!=signature or record.get('status')!='construction_required'
            or record.get('passed') is not False or record.get('model_calls')!=0
            or record.get('independent_review_executed') is not False
            or not record.get('reconstruction_requests') or not record.get('input_sha256')):
        raise ValueError('Invalid retained negative construction work order')
    if json.loads(Path(path).read_bytes())!=record:
        raise ValueError('Construction work order differs from its signed bytes')
    for name, expected in record['input_sha256'].items():
        if verified_digest(name)!=expected:
            raise ValueError('Construction inputs changed: '+name)
    return dict(path=str(path),sha256=signature)


def verify_distinct_placements(previous, selected, entities):
    """A second piece needs distinct simultaneous source evidence before compiling both."""
    from itertools import combinations
    import numpy as np
    from PIL import Image
    from .program import ToolFeedbackError

    groups={}
    def append(member,instance,registration,signature):
        if member and member.get('card'):
            key=(member['card']['sha256'],member['entity_id'])
            groups.setdefault(key,[]).append((instance,registration,signature))
    for prop in previous:
        evidence=prop.get('evidence',{})
        append(evidence.get('construction_member'),evidence.get('construction_instance'),
               evidence.get('registration'),evidence.get('registration_sha256'))
    for selection in selected:
        finding=entities[selection['entity_handle']]
        if finding.get('construction_order'):
            append(dict(card=finding['source_task_card'],entity_id=finding['card_entity']),
                   selection.get('construction_instance'),selection['path'],selection['sha256'])
    for group in groups.values():
        if len(group)<2 or not any(item[0] for item in group):
            continue
        keys={item[0]['instance_key'] for item in group if item[0]}
        if len(keys)!=len(group):
            raise ToolFeedbackError('Each selected instance of this member needs a distinct witnessed placement key')
        views=[]
        for instance,reg,signature in group:
            if not reg or verified_digest(reg)!=signature:
                raise ValueError('Instance registration changed')
            packet=json.loads(Path(reg).read_bytes())
            fit=packet['objects'][packet['selected']]
            ev=fit['evidence']
            path=Path(ev['mask_manifest'])
            if verified_digest(path)!=ev['mask_manifest_sha256']:
                raise ValueError('Instance mask manifest changed')
            masks=json.loads(path.read_bytes())
            if masks.get('construction_instance')!=instance or masks['object_id']!=fit['object_id']:
                raise ValueError('Compiled placement and instance mask identities differ')
            current={}
            for v in masks['views']:
                if verified_digest(v['mask'])!=v['mask_sha256']:
                    raise ValueError('Instance mask bytes changed')
                with Image.open(v['mask']) as im:
                    current[(v['view_id'],v['rgb_sha256'])]=np.asarray(im.convert('L'))>0
            views.append(current)
        for a,b in combinations(views,2):
            if not any(a[k].shape==b[k].shape and a[k].any() and b[k].any() and not np.any(a[k]&b[k])
                       for k in a.keys()&b.keys()):
                raise ToolFeedbackError('The two placements need a shared source view showing two separate foreground masks')
