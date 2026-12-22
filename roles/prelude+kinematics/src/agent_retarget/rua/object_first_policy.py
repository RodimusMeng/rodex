"""Operation success is independent from optional surface metric optimization."""

def surface_field(field):
    return isinstance(field,str) and field.startswith(('object_surface_mean_','object_surface_terminal_','object_surface_peak_'))


OBJECT_MOTION = frozenset((
    'peak_object_position_error_m','terminal_object_position_error_m',
    'peak_object_orientation_error_rad','terminal_object_orientation_error_rad',
    'object_origin_height_change_m','functional_joint_signed_travel','functional_joint_excursion',
    'peak_actual_in_hand_displacement_m','peak_in_hand_position_error_m',
    'peak_in_hand_orientation_error_rad'))
SUPPORT = frozenset(('mean_acting_hand_upward_N','mean_planned_hands_upward_N',
    'mean_environment_upward_N','samples_without_acting_contact','longest_acting_load_gap_s',
    'min_acting_hand_upward_N','longest_planned_hand_solver_gap_s','planned_hand_loaded_solver_fraction','object_reference_contact_normal_impulse_Ns',
    'object_reference_contact_peak_force_N'))
CONTACT = frozenset(('object_reference_contact_normal_impulse_Ns','object_reference_contact_peak_force_N',
    'peak_intended_contact_tangent_speed_m_s'))
ACTION_FIELDS = OBJECT_MOTION | SUPPORT | CONTACT


def direct_checks(rows):
    return [row for row in rows if not surface_field(row.get('field'))]


def plan_issues(spec, node, mode):
    """Return missing object-action measurement roles; no invented numeric threshold."""
    fields={row['field'] for row in spec['checks'] if not surface_field(row.get('field'))}
    phase=node['phase']
    known=[row for row in phase.get('acceptance_checks',[])
           if row.get('domain')!='hand_object' and row.get('expected',{}).get('authority')!='unknown']
    if not known:
        return []
    missing=[]
    if not fields & ACTION_FIELDS:
        missing.append('direct object effect or movement; geometry clearance alone cannot establish the action')
    if any(x['domain']=='support' for x in known) and not fields & SUPPORT:
        missing.append('support transfer or sustained actual support (e.g. actual hand/support load or loss-of-contact window)')
    if any(x['domain']=='object_goal' for x in known) and not fields & (OBJECT_MOTION|CONTACT):
        missing.append('object goal/arrival or actual functional contact (e.g. terminal object position, orientation, joint progress or named target/receiver contact)')
    if not missing:
        return []
    goals=[dict(id=x['id'],domain=x['domain'],when=x['when'],expected=x['expected'],reference=x.get('reference'))
           for x in known]
    return [dict(phase_id=phase['id'],missing=missing,source_goals=goals,source_window_s=node['time_s'],
                 next='Read read_source_operation and use inspect_object_operation_response, inspect_operation_execution, '
                      'read_operation_node_window and probe_operation_control_window on the actual failure; '
                      'derive bounds from source/model evidence, not a universal grasp threshold.')]


def action_success(row):
    """A positive independent physical and semantic receipt is necessary for optimization."""
    if not row or not (row.get('completed_replay') and row.get('physical_valid') and row.get('review_outcome')=='preserved'):
        return False
    if 'action_completed' in row:
        return bool(row['action_completed'])
    # Legacy accepted or independently action-passed pending optimization only.
    return bool(row.get('ready') or row.get('objective_review_pending') or row.get('objective_decision'))


def failure_is_score(failure):
    return bool(failure and surface_field(failure.get('measurement',{}).get('field')))


def action_phase_status(row, phases):
    """Measured progress is provisional until independent final semantic acceptance."""
    if not row:
        return {}
    if row.get('action_phase_status'):
        return row['action_phase_status']
    status={}
    visual=row.get('visual_rechecks',{})
    for phase in sorted(phases,key=lambda p:phases[p][0]):
        rr=direct_checks(row.get('phase_results',{}).get(phase,[]))
        if visual.get(phase)=='violated':
            value='failed'
        elif any(x.get('finding')=='contradicted' for x in rr):
            value='failed'
        elif (rr and any(x.get('field') in ACTION_FIELDS for x in rr)
                and all(x.get('finding')=='supported' for x in rr)):
            value='measured_supported'
        else:
            value='unresolved'
        status[phase]=value
    return status


def action_progress(previous,candidate,phases):
    old=action_phase_status(previous,phases)
    new=action_phase_status(candidate,phases)
    keys=sorted(phases,key=lambda p:phases[p][0])
    def prefix(status):
        n=0
        for phase in keys:
            if status.get(phase)!='measured_supported':break
            n+=1
        return n
    before,after=prefix(old),prefix(new)
    regressions=[p for p in keys[:before] if new.get(p)!='measured_supported']
    advances=[p for p in keys if new.get(p)=='measured_supported' and old.get(p)!='measured_supported']
    return dict(previous_prefix=before,candidate_prefix=after,previous=old,candidate=new,
                proven_prefix_regressions=regressions,advanced_nodes=advances,
                advanced=bool(after>before and not regressions))


def parent_action_decision(previous,candidate,phases,mode,surface_review,physical_regression=None,goal_comparison=None,successful_baseline=None):
    progress=action_progress(previous,candidate,phases)
    candidate_success=action_success(candidate)
    retain=None
    if candidate_success:
        # Benchmark surface scores are independent offline evaluation, never a
        # candidate ranking, promotion gate or runtime control objective.
        pass
    elif mode=='optimize_success' and action_success(successful_baseline):
        retain='Refinement lost independently verified object action; preserve the successful baseline'
    elif previous and previous.get('completed_replay') and previous.get('physical_valid') and (not candidate.get('completed_replay') or not candidate.get('physical_valid')):
        retain='Actual independent physical replay regressed or incomplete'
    elif progress['proven_prefix_regressions'] or physical_regression:
        retain='Previously measured object-action prefix regressed'
    elif (goal_comparison and any(x['change']=='worse' and x['previous_violation']==0
            and x['phase_id'] in goal_comparison['phases'][1:]
            for x in goal_comparison.get('comparisons',()))):
        retain='The failed-node repair breaks a previously satisfied object condition at the next dependency'
    elif goal_comparison and goal_comparison.get('retain_previous') and not progress['advanced']:
        retain='Comparable object goal regressed without progress at the failed action or its dependency'
    return dict(mode=mode,action_progress=progress,candidate_action_completed=candidate_success,
                surface_is_promotion_gate=False,
                retain_reason=retain)


PAPER_FIELDS=frozenset(('object_surface_scores','next_dependency_surface_scores','object_metrics',
    'next_dependency_metrics','object_surface_metrics','target_surface_metrics','surface_scores_by_object',
    'surface_tracking','surface_comparison','f_5','f_10','cd_mm','cd_x100',
    'mean_f_5','mean_f_10','terminal_f_5','terminal_f_10','mean_cd_mm','terminal_cd_mm','peak_cd_mm','peak_cd_time_s',
    'surface_is_promotion_gate'))
def paper_field(key):
    return isinstance(key,str) and (surface_field(key) or key in PAPER_FIELDS)
def strip_metric_feedback(value):
    """Remove official evaluation values, retaining physical geometry and GT."""
    if isinstance(value,dict):
        if paper_field(value.get('field')):return {'scope':'offline_evaluation_only'}
        # Surface-regression receipts are legacy offline comparison records;
        # preserve the actual action and failed-object-goal entries.
        if 'parent_promotion_review' in value and isinstance(value['parent_promotion_review'],dict):
            value=dict(value,parent_promotion_review={k:v for k,v in value['parent_promotion_review'].items()
                if k in ('object_action','failed_object_goals')})
        return {k:strip_metric_feedback(v) for k,v in value.items() if not paper_field(k)}
    if isinstance(value,list):
        return [strip_metric_feedback(v) for v in value if not (isinstance(v,dict) and paper_field(v.get('field')))]
    return value

class PublicHistory:
    """On-demand view; raw retained decisions, evidence and provenance stay sealed."""
    def __init__(self,raw):self.raw=raw
    def __len__(self):return len(self.raw)
    def __iter__(self):return (strip_metric_feedback(x) for x in self.raw)
    def __getitem__(self,key):return strip_metric_feedback(self.raw[key])

def public_tools(tools):
    from functools import wraps
    from .program import Tool
    def protect(fn):
        @wraps(fn)
        def call(*args,**kwargs):
            return strip_metric_feedback(fn(*args,**kwargs))
        return call
    return [Tool(t.name,t.description,protect(t.function),t.arguments,t.returns) for t in tools]

def public_receipt(path, directory):
    """Content-addressed model-facing view only; the original receipt is untouched."""
    import json
    from pathlib import Path
    from agent_retarget.common import verified_digest,dump
    p=Path(path);sig=verified_digest(p);raw=json.loads(p.read_bytes())
    data=strip_metric_feedback(raw)
    if data==raw:return p
    dst=Path(directory)/('offline_metric_view_'+sig+'.json')
    if not dst.is_file():
        dst.parent.mkdir(parents=True,exist_ok=True)
        dump(dst,data)
    elif json.loads(dst.read_bytes())!=data:raise ValueError('Public physical evidence view differs')
    return dst
