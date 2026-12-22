"""Task-scoped, evidence-attributed scene abstraction; never geometry approval."""
from .observe import obj
from .prelude_scene_scope import AUXILIARY_REFINEMENT
from .program import ToolFeedbackError

RELATIONS=('manipulated','initial_or_final_container','support','material_obstacle')
VALUES=('yes','no','unknown')


def arguments():
    text=dict(type='string',minLength=1,maxLength=2000)
    return obj(dict(entity=text,role=text,relations=obj({k:dict(enum=list(VALUES)) for k in RELATIONS}),
        evidence_handles=dict(type='array',minItems=1,uniqueItems=True,items=text),reason=text,
        model_bodies=dict(type='array',uniqueItems=True,items=text),review_entity_handle=dict(type=['string','null']),
        requested_action=dict(enum=['retain','retain_with_assumption','omit','undetermined']),work_plane_candidate=dict(type='boolean'),
        support_geometry=dict(enum=['not_a_support','reuse_installed_face','level_or_extent','edge_or_opening','independent_motion','unresolved'],
            description='For support-only context cite original views for existing plane coverage or the specific geometric difference used by the action.')))


def prior_findings(entities):
    """Retain witnessed old findings without interpreting free-text roles."""
    return {handle:row for handle,row in entities.items() if row.get('task_relevant') is True
        and row.get('evidence_frames') and row.get('assessment_domain','scene_geometry') in ('scene_geometry','mixed_or_unresolved')}


def protected_findings(entities):
    """Only explicit, source-witnessed structured relations force retention."""
    required={}
    for handle,row in prior_findings(entities).items():
        relations=row.get('functional_relations')
        if isinstance(relations,dict) and set(relations)==set(RELATIONS) and any(relations[k]=='yes' for k in RELATIONS):
            required[handle]=dict(entity=row['entity'],role=row['role'],evidence_frames=row['evidence_frames'],
                functional_relations=relations,model_bodies=row.get('model_bodies',[]),source_review_status=row.get('status'))
    return required


def assess(entity,role,relations,evidence_handles,reason,requested_action,work_plane_candidate,*,support_geometry=None,observed,tracked_object_ids=(),compiled_geometry=(),protected_entity=None,review_entity_handle=None):
    """Classify attributed hypotheses, without certifying what images imply.

    Evidence handles must be observations actually supplied to this request.
    A work-plane decision is a request for source-bound measurement, never an
    instruction to change a model or an assertion that a plane is valid.
    """
    if not evidence_handles or not set(evidence_handles)<=set(observed):
        raise ToolFeedbackError('Cite original source observations actually attached to this request')
    if set(relations)!=set(RELATIONS) or any(v not in VALUES for v in relations.values()):
        raise ToolFeedbackError('Report each functional relation as yes, no or unknown')
    auxiliary = (relations['manipulated'] == 'no' and relations['initial_or_final_container'] == 'no'
                 and ('yes' in (relations['support'], relations['material_obstacle'])))
    reuse_fit = requested_action == 'retain_with_assumption'
    if reuse_fit and (not auxiliary or not compiled_geometry or not reason.strip()):
        raise ToolFeedbackError('Retaining an auxiliary fit needs its compiled member, an observed support or obstacle role, and a reason describing the target interaction and the assumed detail. For a target or receiver, retain and inspect its functional surface.')
    source_tracked=entity in set(tracked_object_ids)
    if source_tracked or protected_entity is not None or 'yes' in relations.values(): decision='retain'
    elif requested_action=='retain':decision='retain'
    elif requested_action=='omit':decision='omit_candidate'
    else:decision='unknown'
    return dict(entity=entity,role=role,relations=relations,decision=decision,reason=reason,
        evidence=[dict(image_handle=h,image_sha256=observed[h]['image_sha256']) for h in evidence_handles],
        source_tracked=source_tracked,
        review_entity_handle=review_entity_handle,protected_source_finding=protected_entity,
        authority='Relations are attributed source-observation hypotheses; source-tracked identity is host-bound. Omission is a conditional candidate, not a clearance or safety certificate.',
        unresolved_relations=[k for k,v in relations.items() if v=='unknown'],
        compiled_geometry=list(compiled_geometry),
        geometry_scope='Actual supplied compiled geometry descriptors only; not source agreement or certified interaction clearance.',
        support_geometry=support_geometry,work_plane_candidate=work_plane_candidate,
        work_plane_requirements=('Register the observed horizontal plane, actual object contact, and coverage across the operation. An unneeded thickness or outer edge can remain an assumption. Measure separate levels, recesses, movable supports and openings when the operation depends on them.' if work_plane_candidate else None),
        **({'auxiliary_assumption': reason} if reuse_fit else {}),
        next_action=(AUXILIARY_REFINEMENT if auxiliary and decision == 'retain' else
            'Use existing calibrated observations, assets and scene tools to retain/build and verify this role.' if decision=='retain' else
            'Request independent review of this conditional omission and retain unresolved risks; never claim proven clearance.' if decision=='omit_candidate' else
            'Inspect source/geometry or retain uncertainty; do not silently omit or require speculative geometry.'))
