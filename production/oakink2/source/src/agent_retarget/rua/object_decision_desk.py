"""Small owner desk assembled from receipts and the owner's existing working set."""
from .operation_control_probe_view import probe_actions
from .operation_workspace import owner_set

def actions(w):
    ids={k:w[k] for k in ('preflight_id','phase_id','object_id')}
    times=w.get('window_s',[])
    if len(times)!=2:return {}
    t=(w.get('last') or {}).get('time_s',times[-1])
    selected=next((r for r in (w.get('named_contact_peaks') or {}).get(w['object_id'],[])
                   if times[0]<=r.get('strongest',{}).get('source_time_s',-1)<=times[-1]),None)
    photo={}
    if selected and w.get('has_poses'):
        at=selected['strongest']['source_time_s']
        photo['inspect_contact_view']=dict(tool='request_operation_contact_images',arguments=dict(query=dict(
            event_id=ids['phase_id'],objective_id='Compare the actual material surfaces to the source.',
            probe_id=w['probe_id'],groups=[dict(name='manipulation',time_s=at,count=1,registered_source_view=True,
            target_geometries=[selected['object_geom'],selected['hand_geom']])])))
    tracked=(w.get('tracked_goals') or {}).get('objects',{})
    exact=probe_actions(w,bool(w.get('changed_channels') or w.get('has_control_edits')))
    return dict(**photo,**exact,
        transition=dict(tool='read_operation_transition_feedback',arguments=dict(ids,probe_id=w['probe_id'])),
        all_object_gt=dict(tool='read_operation_control_probe',arguments=dict(ids,probe_id=w['probe_id'],analysis=dict(kind='all_object_gt'))),
        source=dict(tool='read_source_object_gt',arguments=dict(phase_id=ids['phase_id'],object_ids=list(tracked) or [ids['object_id']],times_s=[min(times[-1],max(t,times[0]))],hand_sides=['left','right'])),
        next_control=dict(tool='probe_operation_control_window',arguments=dict(ids,window_s=times),
            complete='Use the intended parent. Supply your own edits or case_edit_artifact, and preserve_through_s for a successful prefix. If the measured edited probe is the desired parent, keep_exact_controls first and use its returned preflight.'),
        workbench=dict(tool='inspect_case_workspace',arguments={}))

def desk(session,w=None,gt=None):
    owner=owner_set(session)
    out=dict(owner_notes=(owner or {}).get('notes',{}),notes_revision=(owner or {}).get('revision'),
             owner_can_update=dict(tool='operation_working_set'))
    if not w:return out
    out.update({k:w[k] for k in ('preflight_id','reference_version','phase_id','object_id','window_s','probe_id','artifact_sha256') if k in w})
    out['measured_end']={k:v for k,v in (w.get('last') or {}).items() if k in ('time_s','position_m','quaternion_wxyz','wrenches_world_com','partner_wrenches_world_com','functional_joints')}
    out['local_checks']=w.get('local_checks',[])[:4]
    out['material_pairs']=[{k:v for k,v in row.items() if k in ('object_geom','hand_geom','first_s','last_s','strongest')}
              for row in (w.get('named_contact_peaks') or {}).get(w['object_id'],[])[:3]]
    calls=actions(w)
    from .operation_skill_library import find_operation_methods, METHOD_PROBLEMS, case_skill_shortcuts, relevant_project_methods
    from pathlib import Path
    effect=w.get('source_effects') or {}
    authored=effect.get('authored',{})
    roles=(authored.get('roles') or {}).get('authored_roles',{})
    names_from_source=' '.join(str(v.get('name','')) for v in roles.values() if isinstance(v,dict))
    query=str(authored.get('label',''))+' '+str(authored.get('change',''))+' '+str(authored.get('support',''))+' '+str(out.get('owner_notes',{}).get('focus',''))+' '+names_from_source
    names=[dict(name=k,when=v) for k,v in METHOD_PROBLEMS.items()]
    matches=find_operation_methods(query,names)
    out['reuse_first']=dict(
        principle='First reuse an applicable numerical tool, saved calculation or skill; adapt it to this exact candidate and source goal. Write new code only for a gap. No quota or mandatory extra read.',
        direct='decision_desk.calls (exact retained controls, material witness, same-clock GT/support, next control and workspace)',
        method_cards=[dict(tool='read_operation_method',arguments={'name':r['name']},when=r.get('when')) for r in matches],
        same_family_verified_methods=relevant_project_methods(query),
        saved_case_skills=case_skill_shortcuts(Path(session)/'CASE_SKILLS.json',runnable=True))
    out['calls']=calls
    out['optional_methods']=['propose_operation_contact_controls','propose_operation_contact_sequence','compare_operation_control_windows','compute_contact_repair','rehearse_operation_control_window']
    if effect:out['source_effects']=effect
    if w.get('tracked_goals'):out['tracked_objects']=w['tracked_goals']
    if gt:out['same_window_source']=gt
    if w.get('source_view'):out['source_view']=w['source_view']
    return out
