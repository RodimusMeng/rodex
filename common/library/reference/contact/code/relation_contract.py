"""Source-grounded whole-grasp intent and explicit candidate promotion.

No task names, poses, GT targets or joint presets. The host owns the verified
source receipt manifest; the agent reasons from those received source images.
Intent checks prevent silent topology replacement; they do not prove contact.
"""
from copy import deepcopy
import hashlib, json, math, re

COARSE_KEYS=('grasp_region','palm_relationship','actor_roles','support_sequence')

class RelationViolation(ValueError):
    def __init__(self, owner, reason, details=None):
        super().__init__(reason)
        self.feedback=dict(ok=False,owner=owner,reason=reason,details=details or {},accepted=False)

def digest(plan):
    body={k:v for k,v in plan.items() if k!='contract_sha256'}
    return hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def validate_plan(plan):
    for name in ('source_plan_id','source_id','task_purpose'):
        if not isinstance(plan.get(name),str) or not plan[name].strip():
            raise RelationViolation('source_semantics','Missing source plan identity or purpose',{'field':name})
    grounding=plan.get('grounding',{})
    for name in ('source_manifest_sha256','validated_receipt_manifest_sha256'):
        if not re.fullmatch('[a-f0-9]{64}',str(grounding.get(name,''))):
            raise RelationViolation('source_semantics','Original source and verified delivery manifest must be bound',{'field':name})
    if grounding.get('kind') not in ('raw_rgb','estimated_rgbd') or not grounding.get('frame_ids'):
        raise RelationViolation('source_semantics','Ground the plan in actually inspected original frames')
    coarse=plan.get('coarse_relations',{})
    if set(coarse)!=set(COARSE_KEYS) or any(not coarse[k] for k in COARSE_KEYS):
        raise RelationViolation('source_semantics','Record region, palm relationship, actor roles and support sequence')
    if not isinstance(coarse['actor_roles'],dict) or not isinstance(coarse['support_sequence'],list):
        raise RelationViolation('source_semantics','Actor roles and support sequence must remain structured')
    expected=plan.get('contract_sha256')
    if expected is not None and expected!=digest(plan):
        raise RelationViolation('host_binding','Source plan content changed without a new version')
    return dict(ok=True,source_plan_id=plan['source_plan_id'],source_plan_sha256=digest(plan))

def validate(spec,plan):
    """Called by the mutation host BEFORE numerical solving, not by convention only."""
    bound=validate_plan(plan)
    if spec.get('source_plan_id')!=bound['source_plan_id'] or spec.get('source_plan_sha256')!=bound['source_plan_sha256']:
        raise RelationViolation('host_binding','Mutation must name the exact source plan version')
    after=spec.get('coarse_relations')
    if after!=plan['coarse_relations']:
        changed=[k for k in COARSE_KEYS if not isinstance(after,dict) or after.get(k)!=plan['coarse_relations'][k]]
        raise RelationViolation('source_semantics','Local repair cannot silently replace source grasp/support relationships',{'changed':changed,'next_action':'Return to original-video observation; preserve confirmed relationships and resolve unknowns explicitly.'})
    reason=spec.get('repair_rationale',{})
    for name in ('observed_failure','source_relation_basis','local_change','expected_effect','recheck'):
        if not isinstance(reason.get(name),str) or not reason[name].strip():
            raise RelationViolation('repair_reasoning','A repair needs a source-grounded public rationale',{'missing':name})
    return bound|dict(accepted=False,scope='intent binding only; inspect the resulting whole hand and actual replay')

def check_features(features,bounds):
    """Optional source-derived coarse envelopes over freshly recomputed native features.

    Axes and scalar envelopes are supplied for THIS source by the host/agent;
    they are not GT-relative thresholds and no universal joint pose is imposed.
    """
    problems=[]
    for name,b in bounds.items():
        value=features.get(name)
        if value is None:
            problems.append(dict(feature=name,reason='missing'));continue
        if b['kind']=='direction_cone':
            a=list(map(float,value));ref=list(map(float,b['axis']))
            if len(a)!=3 or len(ref)!=3 or not all(math.isfinite(x)for x in a+ref):
                raise ValueError('Direction features must contain three finite coordinates')
            na=math.sqrt(sum(x*x for x in a));nb=math.sqrt(sum(x*x for x in ref))
            if min(na,nb)<1e-9:raise ValueError('Zero direction is not evidence')
            angle=math.acos(max(-1.,min(1.,sum(x*y for x,y in zip(a,ref))/na/nb)))
            limit=float(b['max_deviation_rad'])
            if not 0<=limit<=math.pi:raise ValueError('Invalid source-derived cone')
            if angle>limit:problems.append(dict(feature=name,reason='outside_source_relationship',angle_rad=angle,limit_rad=limit))
        elif b['kind']=='scalar_range':
            x=float(value);lo,hi=map(float,b['range'])
            if not all(math.isfinite(a)for a in (x,lo,hi)) or lo>hi:raise ValueError('Invalid finite range')
            if not lo<=x<=hi:problems.append(dict(feature=name,reason='outside_source_relationship',value=x,range=[lo,hi]))
        else:raise ValueError('Unknown feature bound type')
    return dict(supported=not problems,problems=problems,accepted=False,scope='coarse relationship diagnostic; full-hand pixel and dynamics review still required')

def update_heads(state,candidate,review=None,promote=False):
    """Working proposals can fail; they never automatically overwrite better baselines."""
    result=deepcopy(state)
    result['working_candidate']=deepcopy(candidate)
    if not promote:return result
    if not review or review.get('reference_version')!=candidate.get('reference_version'):
        raise RelationViolation('host_binding','Promotion review must bind the exact candidate')
    if review.get('source_plan_sha256')!=candidate.get('source_plan_sha256'):
        raise RelationViolation('host_binding','Promotion review must use the same source plan')
    if not review.get('received_current_image_receipt_sha256'):
        raise RelationViolation('host_binding','Promotion needs actual received current-version observations')
    if review.get('source_relationships')=='supported':
        result['best_semantic_checkpoint']=deepcopy(candidate)
        if review.get('actual_load_transfer')=='supported' and review.get('whole_episode_recheck')=='supported':
            result['best_physical_checkpoint']=deepcopy(candidate)
    return result
