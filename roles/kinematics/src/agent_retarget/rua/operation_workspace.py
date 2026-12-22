"""The operation Agent's method shelf, explicit working notes and trial readback."""
from pathlib import Path
import json
import re

from agent_retarget.common import dump


# Metadata, not a second skill library. Cases, hand models and source clocks
# are deliberately never baked into a topic.
TOPICS = {
    'terminal-gt-backtrace': ('Terminal and active-window GT errors', 'Use before final selection and when a whole draft reveals object pose drift; trace it back to a specific source phase.',
        ('末态','末帧','终态','前摇','后摇','回溯','位置误差','旋转误差','偏差','terminal','final','drift','backtrace'),
        ('inspect_operation_episode','read_source_object_gt','read_operation_control_probe')),
    'source-support-execution': ('Object and hand targets', 'Use when the source phase or passive target is unclear.',
        ('原片','示范','保持不动','物体目标','手物关系','同钟','gt','source','relative pose'),
        ('read_source_operation','read_source_object_gt','read_source_hand_state')),
    'load-and-support': ('Load and handoff', 'Resolve who bears weight, the necessary wrench and when the receiver takes it.',
        ('往下压','下压','压住','向下','往下按','承托','失托','松手','掉落','掉到','搬起','端不住','载荷','摩擦','重心','力矩','力不够','受力','支撑','force','wrench','load','weight','support','friction','transfer'),
        ('inspect_operation_load','inspect_operation_episode','compute_contact_repair')),
    'grasp-and-clearance': ('Grip, material patch and entry', 'Check opposed fingers and palm, approach interference and withdrawal.',
        ('手指','指间','接触面','撞到','穿模','穿入','够不到','进不去','抓握','抓不住','指腹','对夹','净空','knuckle','grasp','pinch','clearance','collide'),
        ('inspect_operation_path','inspect_operation_material','inspect_operation_trial_model')),
    'installed:review-native-transition': ('Grip loss and palm-relative slip', 'Measure actual palm-relative motion and first unload in the current or retained draft.',
        ('滑脱','滑走','滑落','滑移','失去接触','脱手','掌内','握不稳','掉出','slip','grip','drift','unload'),
        ('run_case_skill','inspect_case_workspace')),
    'control-rehearsal': ('Wrist and digit control', 'Construct or screen a coordinated edit without integration, then test only the necessary window.',
        ('改腕','抬腕','腕部','改指','调整手','改控制','预演','驱动','屈曲','前缀','rehearse','wrist','actuator','control'),
        ('rehearse_operation_control_window','probe_operation_control_window','inspect_operation_trial_model','inspect_case_workspace','run_case_command')),
    'function-and-direction': ('Functional geometry and direction', 'Resolve hinge or sliding axes, insertion, working-face effect and release.',
        ('插头','插孔','插座','拔出','插入','开抽屉','抽屉','铰链','转轴','开盖','扣上','卡住','缝隙','切进去','分切','hinge','insert','drawer','knife','axis'),
        ('inspect_operation_load','inspect_operation_execution','inspect_operation_node_window')),
    'surface-and-tool-interactions': ('Tool, container and receiver', 'Use for seating, another body or container taking the object, or a working surface touching the wrong place.',
        ('错误容器','错误位置','落错','落在','盛接','放错','错槽','坐歪','接住','放入','容器','槽里','刀刃','舀取','receiver','container','seat','surface','placement'),
        ('inspect_operation_environment','inspect_operation_episode','inspect_operation_path')),
    'contact-observation': ('Same-clock visual comparison', 'Choose source camera, 2/4/5 multiscale, any single group, a hidden contact side, or one targeted retake.',
        ('拍照','图像','原视频','遮挡','看不清','本侧','对侧','机位','缩放','配准','补拍','5-3','camera','view','occlud'),
        ('request_operation_contact_images','assess_operation_contact_images','inspect_source_operation_frames','read_source_object_gt','read_source_hand_state','inspect_registered_source_view')),
    'current-version-review': ('Compare experiments and whole effects', 'Read the saved parent or probe before rerunning; check named transfer and end-to-end result for delivery.',
        ('更好','父版','回退','落地','放置失稳','终点','末帧','验收','整段','回放','复用','replay','regression','checkpoint'),
        ('current_operation_trial','read_operation_control_probe','inspect_operation_episode')),
}

_ARGUMENTS = {
    'inspect_operation_load': {'query': {'event_id':'<phase_id>', 'object_id':'<object_id>', 'time_s':'<source_time_s>'}},
    'read_source_object_gt': {'phase_id':'<phase_id>', 'times_s':['<source_time_s>'], 'object_ids':['<object_id>']},
    'read_source_hand_state': {'phase_id':'<phase_id>'},
    'read_source_operation': {'phase_id':'<phase_id>'},
    'inspect_operation_trial_model': {'part':'palm'},
    'rehearse_operation_control_window': {'phase_id':'<phase_id>', 'object_id':'<object_id>', 'window_s':'<window_s>'},
    'probe_operation_control_window': {'phase_id':'<phase_id>', 'object_id':'<object_id>', 'window_s':'<window_s>'},
    'inspect_registered_source_view': {'preflight_id':'<preflight_id>','phase_id':'<phase_id>'},
    'inspect_case_workspace': {},
    'current_operation_trial': {},
    'read_operation_control_probe': {'preflight_id':'<preflight_id>', 'phase_id':'<phase_id>', 'object_id':'<object_id>'},
    'inspect_operation_episode': {'preflight_id':'<preflight_id>'},
}


def topic_match(query, key):
    meta=TOPICS.get(key)
    if not meta:
        return 0
    text=query.casefold()
    english=set(re.findall(r"[a-z0-9]+",text))
    def found(term):
        if term.isascii() and term.isalpha():
            return any(word==term or word.startswith(term) for word in english if len(term)>3) or term in english
        return term in text
    return sum(5 if len(term)>2 else 3 for term in meta[2] if found(term))


def _call(tool, focus):
    def resolve(value):
        if isinstance(value,dict):return {k:resolve(v) for k,v in value.items()}
        if isinstance(value,list):return [resolve(v) for v in value]
        return focus.get(value[1:-1],value) if isinstance(value,str) and value.startswith('<') else value
    def missing(value):
        if isinstance(value,dict):return any(map(missing,value.values()))
        if isinstance(value,list):return any(map(missing,value))
        return isinstance(value,str) and value.startswith('<')
    if tool not in _ARGUMENTS:return {'tool':tool}
    args=resolve(_ARGUMENTS[tool])
    return dict(tool=tool, **({'template':args} if missing(args) else {'arguments':args}))


def topic_card(key,names,focus=None):
    if key not in TOPICS:return {}
    title,when,_,tools=TOPICS[key]
    return dict(title=title,applicability=when,review_method=dict(name=key),
                calls=[_call(tool,focus or {}) for tool in tools if tool in names])


def shelf(names):
    return {key:dict(title=value[0],when=value[1],tools=[x for x in value[3] if x in names])
            for key,value in TOPICS.items() if any(x in names for x in value[3])}


def focus_shortcuts(context, names, current_probes=(), *, notes=None):
    phase=context.get('phase_id')
    times=context.get('source_times_s',{})
    targets=context.get('object_targets',{}).get('entities',[])
    time_s=times.get('manipulation') if isinstance(times,dict) else None
    focus={}
    if isinstance(phase,str):focus['phase_id']=phase
    if type(time_s) in (int,float):focus['source_time_s']=time_s
    actors=[row.get('entity_id') for row in targets if isinstance(row,dict) and row.get('entity_id')]
    if len(set(actors))==1:focus['object_id']=actors[0]
    cards = {k:card for k in ('source-support-execution','load-and-support','control-rehearsal')
             if (card:=topic_card(k,names,focus)).get('calls')}
    if current_probes and 'read_operation_control_probe' in names:
        witness=current_probes[0]
        cards['measured_window']={
            'when':'Inspect the current same-version short-window result; choose support or palm motion by the question.',
            'evidence':{k:witness[k] for k in ('probe_id','phase_id','object_id','window_s') if k in witness},
            'calls':witness.get('probe_actions',{}),
            'details':{'tool':'read_operation_method','arguments':{'name':'details:installed:review-native-transition'}}}
    elif {'read_operation_method','run_case_skill'}<=names:
        cards['bound_transition_method'] = {
            'when':'Current question is loss of load, palm-relative drift or a suspect support handoff',
            'open':{'tool':'read_operation_method',
                    'arguments':{'name':'installed:review-native-transition'}},
            'use':'Take the matching candidate call from the returned short card. Custom code remains available.'}
    if 'read_operation_method' in names:
        from .operation_skill_library import relevant_project_methods
        notes=(notes or {}).get('notes',{})
        goal=context.get('object_targets') or {}
        label=goal.get('expected_change') or goal.get('expected_relative_change') or ''
        if isinstance(label,dict):label=label.get('statement','')
        query=' '.join(str(x) for x in (notes.get('focus'),notes.get('next_question')) if isinstance(x,str))
        if related:=relevant_project_methods(query or str(label or phase or ''),limit=2):
            cards['similar_verified_operations']=related
    return cards


def recent_reusable_commands(history, phase_id=None, *, limit=2):
    """Immediately accessible recent successful *computation*, not command replay.
    Keep the complete code in the already sealed public round/job.
    """
    cards=[];seen=set()
    for item in reversed(history[-12:]):
        if not isinstance(item,dict) or not isinstance(item.get('round'),int):continue
        calls=(item.get('execution') or {}).get('tool_calls') or ()
        for i in range(len(calls)-1,-1,-1):
            c=calls[i]
            if c.get('name')!='run_case_command' or c.get('feedback',{}).get('ok') is not True:continue
            v=c['feedback'].get('value') or {};args=c.get('kwargs') or {}
            if not isinstance(v,dict) or v.get('status')!='completed' or not v.get('job'):continue
            if phase_id is not None and args.get('phase_id')!=phase_id:continue
            if v['job'] in seen:continue
            seen.add(v['job'])
            if not args.get('argv'):continue
            card=dict(job=v['job'],phase_id=args.get('phase_id'),purpose=str(args.get('reason',''))[:240],
                input_handles=args.get('input_handles',[])[:16],
                outputs=[{'path':a.get('path'),'sha256':a.get('sha256')} for a in v.get('sealed_artifacts',[])[:4]],
                read_exact_command=dict(tool='read_history_evidence',arguments=dict(refs=[
                    dict(round_index=item['round'],path='/execution/tool_calls/'+str(i)+'/kwargs')])),
                usage='Reuse the command or edit its code/inputs for the current state. Rebind candidate-specific inputs; old measurements do not become current evidence. If its calculation already answers the question, use its saved output instead of running it.')
            cards.append(card)
            if len(cards)>=limit:return cards
    return cards


def reusable_inputs(history, current):
    """Bind public arguments and sealed outputs, never substitute another parent."""
    result = {}
    finished={}
    for item in reversed(history[-8:]):
        if not isinstance(item,dict) or not isinstance(item.get('round'),int):continue
        calls=(item.get('execution') or {}).get('tool_calls') or ()
        for i in reversed(range(len(calls))):
            c=calls[i]; f=c.get('feedback') or {}; v=f.get('value'); kw=c.get('kwargs') or {}
            if f.get('ok') is not True or not isinstance(v,dict) or not isinstance(kw,dict):continue
            tool=c.get('name')
            if tool=='poll_case_command' and v.get('job') and v.get('status')=='completed':
                finished[v['job']]=v
            if tool=='run_operation_draft_diagnostic' and v.get('preflight_id')==current and current and 'draft' not in result:
                if v.get('workbench_inputs') and v.get('observation_source'):
                    result['draft']=dict(round=item['round'],call=i,same_parent=True,preflight_id=current,
                        execution_source=v['observation_source'],inputs=v['workbench_inputs'])
            key={'probe_operation_control_window':'probe','run_case_command':'command',
                 'run_case_skill':'skill','request_operation_contact_images':'photo'}.get(tool)
            if not key or (key in result and not (key=='skill' and v.get('edits'))):continue
            card=dict(round=item['round'],call=i,phase=kw.get('phase_id'))
            if key=='probe':
                actions=v.get('probe_actions') or {}
                read=(actions.get('read_tested_edits') or {}).get('arguments')
                if not read or not v.get('probe_id') or read.get('probe_id')!=v['probe_id']:continue
                parent=read.get('preflight_id')
                if not parent or parent!=v.get('preflight_id'):continue
                card.update(read=read,object_id=read.get('object_id'),same_parent=parent==current)
                if parent==current:
                    keep=(actions.get('keep_exact_controls') or {}).get('arguments')
                    if keep and all(keep.get(k)==read.get(k) for k in ('probe_id','phase_id','preflight_id')):
                        card['keep']=keep
                    if kw.get('window_s') and v.get('control_edits'):
                        base=dict({k:kw[k] for k in ('window_s','preserve_through_s','through_phase_id') if k in kw},
                                  preflight_id=parent,phase_id=read['phase_id'],object_id=read['object_id'])
                        # Preserve the exact input form. A new file replaces the old file, never adds a second source.
                        artifact=kw.get('case_edit_artifact')
                        if isinstance(artifact,dict) and artifact.get('job') and artifact.get('path'):
                            card['test']=dict(base,case_edit_artifact=artifact)
                            if len(json.dumps(v['control_edits']).encode())<=16384:
                                card['edits']=v['control_edits']
                        else:card['test']=dict(base,edits=v['control_edits'])
            elif key=='photo':
                if not kw or c.get('args'):continue
                card['kwargs']=kw
            else:
                if v.get('job') and v.get('status')!='completed':
                    v=finished.get(v['job'])
                    if not v:continue
                if key=='skill' and v.get('edits') and v.get('preflight_id'):
                    if 'proposal' in result:
                        if 'previous_proposal' in result or result['proposal']['round']!=item['round']:continue
                        key='previous_proposal'
                    else:key='proposal'
                    card.update(name=kw.get('name'),object_id=v.get('object_id'),same_parent=v['preflight_id']==current)
                    window=(kw.get('request') or {}).get('blend_window_s')
                    if card['same_parent'] and window and v.get('phase_id') and v.get('object_id'):
                        card['test']=dict(preflight_id=current,phase_id=v['phase_id'],object_id=v['object_id'],
                                          window_s=window,edits=v['edits'])
                elif not v.get('job') and not kw.get('name'):continue
                if kw.get('name'):card['name']=kw['name']
                if kw and not c.get('args'):card['kwargs']=kw
                if v.get('job'):
                    card['job']=v['job']
                    artifacts=[a for a in v.get('sealed_artifacts',[]) if a.get('job')==v['job']
                               and a.get('path')=='control_edits.json' and a.get('sha256')]
                    if len(artifacts)==1:card['artifact']=artifacts[0]
                    if sealed:=v.get('sealed_artifacts'):
                        card['sealed_artifacts']=sealed[:6]
            for field in ('kwargs','test'):
                if field in card and len(json.dumps(card[field],ensure_ascii=False).encode())>16384:
                    del card[field]
                    path={'kwargs':'kwargs','test':'feedback/value/'+('control_edits' if key=='probe' else 'edits')}[field]
                    card[field+'_ref']=dict(round_index=item['round'],path=f'/execution/tool_calls/{i}/'+path)
            result[key]=card
    return result


def reuse_summary(cards):
    # Large code and edits are program variables only. Preserve the public receipt unchanged.
    return {k:dict(**({'test_input':'case_edit_artifact' if 'case_edit_artifact' in c['test'] else 'edits'} if 'test' in c else {}),
                   **{n:c[n] for n in ('round','call','phase','object_id','name','same_parent') if n in c},
                   fields=[n for n in c if n not in ('round','call','phase','object_id','name','same_parent')])
            for k,c in cards.items()}


FIELDS=('best_candidate','focus','object_goal','confirmed','failed_hypotheses','methods','evidence','next_question')
NOTE_BYTES=4608


def owner_set(root):
    path=Path(root)/'OPERATION_WORKING_SET.json'
    if not path.is_file():return None
    return json.loads(path.read_bytes())


def working_set_tool(root):
    from .program import Tool,ToolFeedbackError
    root=Path(root)
    def access(patch=None):
        prior=owner_set(root) or {'revision':0,'written_by':'operation_agent','notes':{}}
        if patch is None:return prior
        if not patch or not set(patch)<=set(FIELDS):raise ToolFeedbackError('Write one or more named working set fields.')
        notes=dict(prior['notes'])
        for name,value in patch.items():
            if value is None:notes.pop(name,None)
            else:notes[name]=value
        if notes==prior['notes']:return prior
        if len(json.dumps(notes,ensure_ascii=False,allow_nan=False).encode())>NOTE_BYTES:
            raise ToolFeedbackError('Keep a short decision work set and link exact tool or experiment IDs for detail.')
        next_state=dict(revision=prior['revision']+1,written_by=prior['written_by'],notes=notes)
        dump(root/'OPERATION_WORKING_SET.json',next_state)
        return next_state
    patch=dict(type='object',properties={key:dict(type=['string','null'],maxLength=740) for key in FIELDS},
               additionalProperties=False)
    return Tool('operation_working_set','Optional owner notes across long sessions: preserve the best candidate, '
        'current source/object goal, confirmed load, failed hypotheses, named methods and exact evidence IDs. '
        'Patch only changed fields; null clears one field. Omitting patch reads. Notes never select or certify a trial.',
        access,dict(type='object',properties={'patch':patch},additionalProperties=False),dict(type='object'))


def short_experiment(pending, phase, next_phase, probe_id, value, artifact_sha):
    """Reuse the existing immutable probe artifacts; don't produce an extra replay or journal."""
    object_id=value['target']
    sel=('time_s','position_m','quaternion_wxyz','wrenches_world_com','partner_wrenches_world_com','functional_joints')
    rows=value['observations']
    sample=lambda row:{k:row[k] for k in sel if k in row}
    return dict(kind='real_control_window',experiment_id=probe_id,measured_result_sha256=artifact_sha,
          identity=dict(parent_preflight=pending['id'],parent_reference_version=pending['candidate']['reference_version'],
                        model_sha256=pending['trial_inputs']['model.mjb']['sha256'],
                        reset_sha256=pending['trial_inputs']['INITIALIZATION.npz']['sha256'],
                        source_phase=phase,object_id=object_id,window_s=value['window_s'],
                        covered_source_phases=[k for k,v in value['phase_observations'].items() if v['samples']]),
          execution=dict(command_window=value.get('command_window'),warmup_steps=value['warmup_microsteps'],
                         measured_steps=value['sampled_microsteps']),
          effect=dict(first=sample(rows[0]),last=sample(rows[-1]),local_measured_checks=value.get('local_response_checks',[])[:6]),
          next_source_phase=next_phase,
          readback=dict(tool='read_operation_control_probe',arguments=dict(preflight_id=pending['id'],
                           probe_id=probe_id,phase_id=phase,object_id=object_id)))
