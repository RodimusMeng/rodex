"""Discover and execute reusable operation checks from active stage tools."""
from functools import cache, lru_cache
from inspect import signature
from json import loads
from pathlib import Path
import re

from .program import Tool, ToolFeedbackError


LIBRARY = Path(__file__).resolve().parents[3] / 'library'

@cache
def upstream_workbench_catalog():
    path = LIBRARY/'upstream_workbench/CATALOG.json'
    return loads(path.read_bytes()) if path.is_file() else {}


@lru_cache(maxsize=8)
def _saved_case_skill_records(path, stamp):
    return loads(path.read_bytes())


def case_skill_shortcuts(path, *, runnable, limit=4):
    """Tiny metadata from the owner's existing journal, never a new task or log."""
    from agent_retarget.common import _file_identity
    try:
        stamp = _file_identity(path)
        records = _saved_case_skill_records(path, stamp)
        if _file_identity(path) != stamp or not isinstance(records, dict):
            return []
    except (OSError, ValueError):
        return []
    candidates = []
    for name, versions in reversed(list(records.items())):
        if not isinstance(versions,list) or not versions or not isinstance(versions[-1],dict):
            continue
        selected = versions[-1]
        args = dict(name=name, version=selected.get('version'))
        row = dict(interpretation='owner-authored, applicability still decided by you',
                   read=dict(tool='read_case_skill', arguments=args),
                   tools=selected.get('tool_names', [])[:8])
        if applicability := selected.get('applicability'):
            row['when'] = applicability[:200]
        if runnable and isinstance(selected.get('command'),dict):
            invocation=dict(args,input_handles=[],reason='Reuse the saved applicable calculation')
            row['run_with_current_mounts'] = dict(tool='run_case_skill',
                arguments=invocation,arguments_to_complete=invocation, needs=[],
                use='Empty inputs rebind the verified saved command; provide explicit current inputs to adapt.')
        candidates.append(row)
        if len(candidates)==limit:
            break
    return candidates


@lru_cache(maxsize=32)
def skill_document(path):
    # Runtime files are frozen by release. No body or executable is loaded
    # during metadata enumeration.
    return path.read_text()


METHOD_PROBLEMS = {
    'learn-transferable-physics': 'retrospective reusable knowledge skill transfer generalize solve physical mechanism construction compose negative counterexample 复盘 迁移 泛化 构造 反例 沉淀',
    'terminal-gt-backtrace': 'terminal end final drift pose error source active window phase primary secondary 末帧 末态 终态 偏差 回溯 前摇 后摇 主次 物体轨迹',
    'hinged-part-operation': 'laptop lid hinge close open rotate articulated panel cover 铰链 开盖 合盖 电脑 门 底座 转动',
    'guided-insert-withdraw': 'insert withdraw plug unplug USB socket port aperture vase flower insertion 拔 插 插入 拔出 插头 插花 孔口',
    'carry-and-place': 'carry place transfer support stack release seat grasp lift 搬运 放置 叠放 释放 承托 握持 接载',

    'approach': 'approach approach-side entry timing precontact 入场 接近 时序 源帧',
    'grasp-and-clearance': 'grasp pinch opposition finger reach clearance collision 夹持 对夹 净空 碰撞 可达',
    'load-and-support': 'load support force moment wrench weight carry friction transfer 承托 受力 力矩 摩擦 失托 掉落',
    'function-and-direction': 'function direction insert hinge axis open close 分切 插拔 插入 机构 铰链 开盖 卡住 方向',
    'surface-and-tool-interactions': 'tool spoon knife material surface 邻件 工具 表面 刀 勺',
    'contact-observation': 'image photo camera occlusion rgb view multiscale rax 三组五张 仿真图 遮挡 拍照 重拍 视频 对照',
    'current-version-review': 'replay version regression compare evidence 验收 回放 复验',
    'installed:review-native-transition': 'slip palm drift loss unload grip touchdown 掌内 滑移 滑脱 失托 漂移',
    'control-rehearsal': 'preflight rehearsal screen prospective command feasibility 预演 预检 净空 推演',
    'source-support-execution': 'gt source checkpoints windows rax 原片 节点 同源 短窗 检查点',
}

def problem_words(text):
    words=set(re.findall(r'[a-z0-9]+|[\u3400-\u9fff]+',text.casefold()))
    return words

def find_operation_methods(query, entries, *, library=False):
    from .operation_workspace import topic_match
    words=problem_words(query)
    hits=[]
    for order,row in enumerate(entries):
        tags=problem_words(METHOD_PROBLEMS.get(row['name'],''))
        surface=problem_words(row['name']+' '+str(row.get('when') or ''))
        transferable=problem_words(' '.join(row.get('search_terms',[]))+' '+str(row.get('mechanism') or ''))
        def score(terms):
            return sum(any(word==term or (word and term and
                       '\u3400'<=word[0]<='\u9fff' and (word in term or term in word))
                       for term in terms) for word in words)
        rank=4*score(tags)+score(surface)+3*score(transferable)+topic_match(query,row["name"])
        if rank:
            candidate=dict(row, read=dict(name=row['name']))
            hits.append((-rank,order,candidate))
    if library:
        from .library_index import rank_matches
        return rank_matches([row for _,__,row in sorted(hits)],5)
    return [row for _,__,row in sorted(hits)[:5]]

def relevant_project_methods(query, *, limit=3):
    """Progressive disclosure of already verified families for this node.
    No bodies or source-specific control values are inserted in the context.
    """
    from .workbench_learning import promotion_methods
    entries=[]
    from .library_index import browsing as compact
    for name,(_,v) in compact(promotion_methods()).items():
        t=v.get('transfer') or {}
        if not t:continue
        entries.append(dict(name=name,when=v['applicability'],mechanism=t.get('mechanism'),
            search_terms=t.get('search_terms',[]),kind=t.get('kind'),dependencies=t.get('dependencies',[])))
    # Prefer a specific applicable construction to generic diagnostic overlap.
    from collections import Counter
    import math
    common=set('from with which what after before have will should there this that when into below above current source parent actual measured phase stage through where right left while then they their same about still first using next'.split())
    def terms(x):
        return {w for w in problem_words(x) if len(w)>2 and w not in common and not w.isdigit() or w and '\u3400'<=w[0]<='\u9fff'}
    documents=[(r,terms(r['name']+' '+str(r['when'])+' '+str(r['mechanism'])),terms(' '.join(r['search_terms']))) for r in entries]
    freq=Counter(w for _,d,s in documents for w in d|s)
    words=terms(query)
    def rank(d,s):
        return sum((1 if w in d else .3)*(1+math.log((len(entries)+1)/(freq[w]+1))) for w in words&(d|s))/math.sqrt(max(1,len(d))+.25*len(s-d))
    scored=[(rank(d,s),r) for r,d,s in documents if words&(d|s)]
    matches=[];seen=set()
    for _,r in sorted(scored,key=lambda x:-x[0]):
        key=re.sub(r'-[a-f0-9]{16}$','',r['name'])
        if key not in seen:matches.append(r);seen.add(key)
    if not matches:matches=find_operation_methods(query,entries)
    cards=[]
    for r in matches[:limit]:
        cards.append(dict(name=r['name'],when=str(r.get('when',''))[:160],kind=r.get('kind'),
            open=dict(tool='read_operation_method',arguments=dict(name=r['name']))))
    return cards

@lru_cache(maxsize=192)
def _project_literal_handles(root, skill_id, code_identity, argv):
    from .case_workbench import CaseWorkbench
    folder=Path(root)/skill_id/'scripts'
    scripts={name:folder/name for name,_sha in code_identity}
    contract=CaseWorkbench.script_contract(list(argv),scripts)
    return tuple(contract['inputs']),tuple(contract['source_literals']),contract['dynamic_inputs']


def project_invocation_card(method, inputs):
    """Expose only the example-specific mounts and unresolved semantic arguments.
    The caller chooses the exact candidate and adapts the example; no speculative aliasing.
    """
    if (method.get('reuse_scope') or {}).get('quality')=='reference':return None
    if method.get('reuse_entry'):
        from .library_jobs import card_for
        card=card_for(method,inputs)
        if method['reuse_entry'].get('same_object_ids'):
            card['same_object_ids']=method['reuse_entry']['same_object_ids']
        return card
    argv=method.get('example_argv')
    if not method.get('code') or not isinstance(argv,list):return None
    handles=list(dict.fromkeys(x.removeprefix('/inputs/') for x in argv
                if isinstance(x,str) and x.startswith('/inputs/')))
    # Legacy published examples often have literal /inputs paths in their
    # script instead of argv. Do not call an empty invocation mount-ready
    # merely because its command line has no input parameters.
    specific=();dynamic=False;checked=False
    try:
        from .workbench_learning import project_skill_root
        root=project_skill_root()
        if root is not None:
            identity=tuple(sorted((name,row['sha256']) for name,row in method['code'].items()))
            literal,specific,dynamic=_project_literal_handles(str(root),method['name'].removeprefix('workbench:'),identity,tuple(argv))
            handles=list(dict.fromkeys([*handles,*literal]))
            checked=True
    except (OSError,ValueError,KeyError,TypeError):pass
    missing=[x for x in handles if x not in inputs]
    fill=list(dict.fromkeys(x for x in argv if isinstance(x,str) and x.startswith('<') and x.endswith('>')))
    args=dict(name=method['name'],input_handles=[],reason='Apply the method to the current measured state',request={})
    from .workbench_learning import invocation_roles
    if fill:
        args['request']['role_values']={key:values[0] if len(values)==1 else list(values)
                             for key,values in invocation_roles(argv).items()}
    if missing:
        aliases={x.removeprefix('/inputs/') for x in argv if x.startswith('/inputs/')}
        if missing_aliases:=[x for x in missing if x in aliases]:
            args['request']['input_overrides']={x:'<exact current input handle>' for x in missing_aliases}
    # A completed owner job verifies the archived case, not portability.
    # Parameterized methods are separately qualified with their source job's
    # actual calculation evidence. Avoid claiming cross-case execution from
    # a static string scan (integer geom IDs and fixed times can be hidden).
    origin=method.get('source_job') or {}
    qualification_sha=origin.get('qualification_sha256') or (origin.get('qualification') or {}).get('sha256')
    qualified=False
    if checked and qualification_sha and method.get('transfer'):
        from .case_workbench import file_hash
        receipt=Path(root)/method['name'].removeprefix('workbench:')/'QUALIFIED.json'
        try:qualified=file_hash(receipt)==qualification_sha
        except OSError:pass
    transfer_scope=origin.get('qualification_scope') or origin.get('scope')
    status='case_example' if not(checked and qualified) or specific or dynamic else 'needs_binding' if missing or fill else 'runnable'
    code_mounts=method.get('code_mounts',{'code_files':[method['name']]})
    if status=='case_example':
        return dict(status=status,name=method['name'],ready=False,ready_to_run=False,
            kind='historical_code',source_specific_literals=list(specific)[:8],dynamic_input_discovery=dynamic,
            required_input_handles=handles,missing_current_handles=missing,
            open=dict(tool='read_operation_method',arguments=dict(name=method['name'])),
            code_mounts=code_mounts,
            usage='Original historical code, not a qualified cross-case invocation. Read and adapt its current-case geometry/time/input dependencies or import useful functions directly in an ordinary workbench command.')
    return dict(status=status,tool='run_case_skill',arguments_to_complete=args,example_argv=argv,
        required_input_handles=handles,missing_current_handles=missing,
        ready=status=='runnable',ready_to_run=status=='runnable',
        kind='construct_control' if method.get('construct_control') or 'control_edits.json' in method.get('declared_outputs',[]) else 'measure',
        role_values_to_fill=fill,qualified_calculation_scope=transfer_scope,code_mounts=code_mounts,
        usage='Supply only current semantic roles in the shown flag-keyed role_values (or the original placeholder keys). Ordered values preserve explicit contact choices. Saved argv, exact scripts and declared mounts are retained. Use input_overrides or probe={preflight_id,probe_id,input_roles} for the measured parent. You can also read published source or mount it with code_files in ordinary workbench code; real verification is unchanged.')


def read_upstream_method(name, start_line, names):
    repository, _, key = name.removeprefix('upstream:').partition('/')
    catalog = upstream_workbench_catalog()
    if repository not in catalog:
        raise ToolFeedbackError(f'Choose an upstream reference: {list(catalog)}.')
    entry = catalog[repository]
    tools = [tool for tool in entry['tools'] if tool in names]
    result = dict(name=name, source_repository=entry['repo'], revision=entry['revision'],
                  license=entry['license'], project_tools=tools, project_example=entry['example'],
                  scope='Original upstream reference. Follow the current role and tool contracts. '
                        'Hardware or project-specific dependencies need an adapter before execution.')
    if not key:
        result['methods'] = [dict(name=f'upstream:{repository}/{method}', summary=info['summary'])
                             for method,info in entry['methods'].items()]
        result['source_files'] = ['/project/library/upstream_workbench/'+repository+'/'+path
                                  for path in entry['source']]
        return result
    if key not in entry['methods']:
        raise ToolFeedbackError(f'Use read_operation_method(name="upstream:{repository}") for its exact method names.')
    file = entry['methods'][key]['file']
    relative = Path('library/upstream_workbench')/repository/file
    lines = (LIBRARY.parent/relative).read_text().splitlines()
    end = min(start_line - 1 + 60, len(lines))
    return dict(result, path=str(Path('/project')/relative),
                guidance='\n'.join(lines[start_line-1:end]), start_line=start_line,
                next_line=end+1 if end<len(lines) else None)


METHODS = {
    'audit_source_guided_approach': ('source_guided_revision', 'audit_approach'),
    'audit_prefix_transition': ('event_evidence', 'audit_prefix_transition'),
    'validate_source_grasp_intent': ('relation_contract', 'validate'),
    'check_source_grasp_features': ('relation_contract', 'check_features'),
    'staged_grasp_mapping': ('contact_cycle', 'staged_grasp_mapping'),
    'required_wrench': ('contact_cycle', 'required_wrench'),
    'friction_wrench_feasibility': ('contact_cycle', 'friction_wrench_feasibility'),
    'measure_directed_function': ('source_guided_revision', 'measure_directed_function'),
    'measure_held_axis_turn': ('.operation_geometry', 'measure_held_axis_turn'),
    'review_cycle': ('contact_cycle', 'review_cycle'),
}
FAMILIES = {
    'terminal-gt-backtrace': ('trace-terminal-object-gt',
        'Trace each primary and affected object terminal position/rotation error to the earliest persistent source-clock deviation; separate source phases and active motion windows, even with old or incomplete role cards.',
        (), ('inspect_operation_episode','read_operation_control_probe','read_source_object_gt','inspect_registered_source_view','read_binding_source_gt')),
    'hinged-part-operation': ('transfer-hinged-part',
        'Reusable solution for hinge or lid: actual loaded material patch, target hinge stroke, base support and release.', (),
        ('read_operation_control_probe','run_case_skill','read_source_object_gt','read_source_hand_state','inspect_operation_load','request_operation_contact_images')),
    'guided-insert-withdraw': ('transfer-guided-insertion',
        'Reusable solution for guided insertion, extraction and hands-clear receiver retention.', (),
        ('read_operation_control_probe','run_case_skill','read_source_object_gt','read_source_hand_state','inspect_operation_load','request_operation_contact_images')),
    'carry-and-place': ('transfer-supported-carry',
        'Reusable solution for grip approach, carrying, receiver takeover and withdrawal.', (),
        ('read_operation_control_probe','run_case_skill','read_source_object_gt','read_source_hand_state','inspect_operation_load','request_operation_contact_images')),

    'approach': (
        'observe-episode-semantics',
        'Use when the initial pose, approach side, speed or transition into grasp needs checking against RGB.',
        ('audit_source_guided_approach', 'audit_prefix_transition'),
        ('inspect_original_motion_guidance', 'inspect_operation_path'),
    ),
    'grasp-and-clearance': (
        'reason-contact-grasp-families',
        'Use when RGB shows entry through an opening, a wrap, opposition or grasp of a specific part. '
        'Check which surfaces participate and whether the path can reach them.',
        ('check_source_grasp_features', 'validate_source_grasp_intent', 'staged_grasp_mapping'),
        ('read_source_hand_state','inspect_native_hand_model', 'inspect_operation_trial_model', 'inspect_operation_path', 'request_operation_contact_images',
         'assess_operation_contact_images', 'inspect_operation_execution'),
    ),
    'load-and-support': (
        'reason-support-transfer-and-carry',
        'Use for a support transition, carry or unexpected slip. Check force, moment and which contacts can bear them.',
        ('required_wrench', 'friction_wrench_feasibility'),
        ('inspect_operation_environment', 'inspect_operation_load', 'inspect_operation_material',
         'request_operation_contact_images', 'assess_operation_contact_images',
         'inspect_operation_execution', 'inspect_object_operation_response', 'compare_object_operation_response', 'compare_operation_execution'),
    ),
    'function-and-direction': (
        'reason-turning-and-articulations',
        'Use when the object or a part must move relative to another part or hold a working direction.',
        ('measure_directed_function', 'measure_held_axis_turn'),
        ('inspect_operation_load', 'inspect_operation_execution', 'inspect_object_operation_response'),
    ),
    'surface-and-tool-interactions': (
        'reason-surface-and-tool-interactions',
        'Use to distinguish tool support and release from a part moving near another independently held object.',
        (),
        ('inspect_operation_environment', 'inspect_operation_material', 'inspect_operation_path', 'read_operation_trial_contacts',
         'inspect_operation_execution', 'inspect_object_operation_response'),
    ),
    'contact-observation': (
        'plan-contact-observation',
        'Use when the same mismatch could come from hand topology, support or approach: inspect the default 2/4/5 simulation batch or freely chosen views alongside source RGB, GT and load. For one hidden side, use opposing sides.',
        (),
        ('request_operation_contact_images','assess_operation_contact_images',
         'inspect_registered_source_view','inspect_source_operation_frames','read_source_hand_state',
         'read_operation_control_probe','read_operation_node_window','read_case_file',
         'inspect_operation_material','inspect_operation_path','inspect_operation_load'),
    ),
    'functional-face-contact': (
        'review-functional-face-contact',
        "Use when a named object's functional face is touched, pressed, pushed or withdrawn from.",
        (),
        ('inspect_operation_environment', 'inspect_operation_load', 'inspect_operation_execution',
         'read_operation_trial_contacts', 'inspect_registered_source_view'),
    ),
    'current-version-review': (
        'inspect-and-repair-held-contact',
        'Use when views are missing or after a revision. Compare predicted effects with current-version evidence and replay.',
        ('review_cycle',),
        ('inspect_comparison', 'inspect_execution_contacts', 'inspect_operation_execution',
         'inspect_baseline_operation_execution', 'compare_operation_execution',
         'prepare_operation_trial', 'run_operation_trial', 'read_operation_trial_contacts',
         'read_operation_trial_review', 'record_operation_source_assessment', 'inspect_operation_episode', 'inspect_registered_source_view',
         'record_objective_decision'),
    ),
}
@cache
def historical_catalog():
    return loads((LIBRARY/'retarget_methods/CATALOG.json').read_bytes())


def historical_code(family):
    paths = historical_catalog()['families'].get(family, {}).get('code', ())
    return [dict(path=str(Path('/project/library')/path),
                 inspect_argv=['sed','-n','1,120p',str(Path('/project/library')/path)])
            for path in paths]


def historical_procedures(tool_names):
    """Alias historical names to existing calls and preserve distinct evidence contracts."""
    result = []
    for name, entry in historical_catalog()['procedures'].items():
        row = dict(name=name, when=entry['when'], family=entry['family'],
                   lineage_variants=entry['lineage_variants'])
        if archive := entry['archive_path']:
            row['source'] = str(Path('/project/library')/archive)
        if (operation := entry.get('calculation')) and 'compute_contact_repair' in tool_names:
            row['call'] = dict(name='compute_contact_repair', operation=operation,
                               argument_signature=str(signature(_function(operation))))
        elif 'tools' in entry:
            row['current_tools'] = [tool for tool in entry['tools'] if tool in tool_names]
        result.append(row)
    return result


BOUND_GUIDANCE = {
    'grasp-and-clearance': ('inspect_operation_path', 'coordinate-native-contact'),
    'load-and-support': ('inspect_operation_load', 'analyze-object-load'),
    'current-version-review': ('inspect_operation_execution', 'recheck-operation-effects'),
}
OBJECT_ACTION_METHOD = 'object-action'
OBJECT_ACTION_SKILL = 'solve-object-action'
OBJECT_ACTION_TOOLS = (
    'current_operation_trial', 'read_source_operation', 'read_source_hand_state',
    'read_source_object_gt', 'inspect_source_operation_frames', 'read_operation_node_window',
    'inspect_operation_environment',
    'inspect_operation_load', 'compute_contact_repair', 'inspect_registered_source_view',
    'request_operation_contact_images', 'assess_operation_contact_images',
    'inspect_object_operation_response', 'inspect_operation_trial_model', 'inspect_operation_material',
    'inspect_operation_path', 'read_operation_control_probe', 'probe_operation_control_window',
    'prepare_operation_trial', 'extend_operation_preflight', 'run_operation_draft_diagnostic', 'run_operation_trial',
    'select_operation_trial_parent',
    'read_operation_trial_contacts', 'read_operation_trial_review', 'inspect_operation_episode',
    'record_operation_source_assessment',
)


def object_action_guidance():
    """Load the entry skill for the native role's fixed instructions."""
    text = (LIBRARY/'skills'/OBJECT_ACTION_SKILL/'SKILL.md').read_text()
    _, _, rest = text.partition('---\n')
    _, end, body = rest.partition('\n---\n')
    if not end or not body.strip():
        raise ToolFeedbackError('Missing the released native object-action skill instructions')
    return body.strip()


PRELUDE_METHODS = {
    'source-semantics': ('analyze-prelude-semantics', 'Use at source intake or when an action phase, initial motion, support or intended effect is unclear.',
                         ('inspect_source_operation_frames', 'read_source_operation', 'read_source_hand_state', 'inspect_frames')),
    'depth': ('build-calibrated-rgbd', 'Use to inspect or repair registered depth at a source event, such as a depth jump while the RGB contour stays continuous.',
              ('screen_prelude_depth', 'inspect_source_operation_depth', 'inspect_prelude_depth_regions',
               'inspect_prelude_depth_relation', 'approve_prelude_depth')),
    'scene-and-assets': ('prepare-rua1-source', 'Use to read the scene layout, fit and select supports after seeing their projections, or generate a needed entity.',
                         ('read_source_scene_work_order', 'record_prelude_scene', 'fit_prelude_support', 'prepare_prelude_asset_brief',
                          'inspect_rectified_rgb', 'fit_rgb_support', 'select_prelude_support',
                          'generate_prelude_asset', 'use_prelude_generated_asset',
                          'start_prelude_asset_generation', 'poll_prelude_asset_generation')),
    'tracking': ('prepare-rua1-source', 'Use for initial tracking, loss after occlusion, incorrect object orientation, unreliable depth or missing hand estimates. Check same-frame projections and recovery seams.',
                 ('segment_object', 'estimate_hands', 'track_object', 'inspect_prelude_estimates',
                  'inspect_prelude_track_coverage', 'prepare_rgb_object_window', 'inspect_object_pose_frames', 'inspect_rgb_pose_asset',
                  'fit_rgb_object_trajectory', 'repair_object_window', 'measure_prelude_event_motion')),
    'asset-fidelity': ('review-prelude-asset-fidelity', 'Use to confirm a compiled asset matches meaningful source silhouettes, size, color and function.',
                       ('sample_prelude_materials','inspect_prelude_checkpoint','inspect_prelude_asset_view')),
    'scene-assembly': ('review-prelude-scene-assembly', 'Use to check regular silhouettes, joined parts, supports and initial layouts in the selected compiled scene.',
                       ('inspect_prelude_checkpoint','sample_prelude_materials','fit_rectangular_working_support','fit_round_working_support')),
    'coarse-fidelity': ('review-prelude-coarse-trajectory', 'Use to verify coarse action and initial, relative, and terminal poses on the original source clock.',
                        ('inspect_prelude_checkpoint','inspect_prelude_estimates','measure_prelude_event_motion')),
    'prelude-checkpoint': ('complete-prelude-checkpoint', 'Use to record all four current-version checks and prepare the ordinary handoff.',
                           ('record_prelude_checkpoint',)),
    'handoff': ('prepare-rua1-source', 'Use when scene and whole-source hand/object estimates have current projection reviews. Publish original-clock inputs and outstanding issues.',
                ('assemble_prelude_handoff',)),
}


def workbench_tool_groups(tool_names):
    names = set(tool_names)
    groups = {
        'source': ('read_source_operation', 'read_source_hand_state', 'inspect_source_operation_frames',
                   'inspect_original_motion_guidance', 'read_source_scene_work_order'),
        'observation': ('request_operation_contact_images','assess_operation_contact_images',
                        'inspect_registered_source_view','observe_case_artifact'),
        'object_physics': ('inspect_operation_environment','inspect_operation_load','inspect_operation_material',
                           'inspect_operation_path','inspect_object_operation_response',
                           'read_operation_trial_contacts','compute_contact_repair'),
        'control_and_replay': ('inspect_operation_episode','current_operation_trial','prepare_operation_trial',
                               'probe_operation_control_window','stage_operation_control_probe',
                               'run_operation_draft_diagnostic','run_operation_trial','record_operation_source_assessment'),
        'case_programs': ('write_case_file','run_case_command','poll_case_command','read_case_file',
                          'write_case_skill','run_case_skill'),
    }
    return {group:[name for name in choices if name in names]
            for group,choices in groups.items() if names.intersection(choices)}


def _object(**properties):
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)


def _function(operation):
    from .contact_iteration import _method

    module, name = METHODS[operation]
    if module.startswith('.'):
        from importlib import import_module
        return getattr(import_module(module, __package__), name)
    return getattr(_method(module), name)


def _compute(operation, arguments):
    from .contact_iteration import _plain

    try:
        result = _function(operation)(**arguments)
        return dict(value=_plain(result), accepted=False)
    except (KeyError, ValueError, TypeError, ArithmeticError, ImportError) as exc:
        raise ToolFeedbackError(f'{operation}: {exc}') from exc


def calculation_tool():
    return Tool('compute_contact_repair',
        'Run a reusable numerical operation on the current evidence. Read read_operation_method for its '
        'argument list and applicability. Results are measurements or proposals.',
        _compute, _object(operation=dict(enum=list(METHODS)), arguments=dict(type='object')), dict(type='object'))


def catalog_tool(tool_names, *, stage_skills=None, case_workbench=False, project_methods=False, workbench=None, task_experiences=False):
    """List only methods with a calculation or evidence route in this session."""
    names = set(tool_names)
    native_trial = {'prepare_operation_trial', 'run_operation_trial', 'read_operation_trial_contacts'} <= names
    families = {}
    for key, (skill, condition, operations, evidence_tools) in FAMILIES.items():
        calculations = operations if 'compute_contact_repair' in names else ()
        available = [name for name in evidence_tools if name in names]
        if available or calculations:
            tool_name, detailed = BOUND_GUIDANCE.get(key, (None, skill))
            if tool_name in names and (LIBRARY/'skills'/detailed/'SKILL.md').is_file():
                skill = detailed
            families[key] = (skill, condition, calculations, available)
    for skill, condition in (stage_skills or {}).items():
        source_tools = ('inspect_original_detail', 'inspect_source_operation_frames', 'inspect_frames',
                        'reference_checkpoint_inventory', 'inspect_reference_event', 'record_reference_observation')
        if skill == 'review-functional-face-contact':
            source_tools = ('inspect_operation_environment', 'inspect_operation_load', 'inspect_operation_execution',
                            'read_operation_trial_contacts', 'inspect_registered_source_view')
        available = [tool for tool in source_tools if tool in names] if skill in (
            'ground-reference-events', 'review-functional-face-contact') else []
        families[skill] = (skill, condition, (), available)
    if project_methods:
        families['learn-transferable-physics'] = ('learn-transferable-physics',
            'Turn verified constructive methods, failure discriminators and physical role relationships into searchable, adaptable skills and code.',
            (), [tool for tool in ('read_operation_method','record_case_retrospective','run_case_skill') if tool in names])
    if 'inspect_kinematic_hand_object' in names and 'read_binding_source_gt' in names:
        families['kinematic-hand-object'] = ('coordinate-native-contact',
            'Check or repair source-clock hand-only motion, grip material points and clearance as reusable kinematic procedures.',
            (), [name for name in ('read_binding_source_gt','inspect_kinematic_hand_object',
                'inspect_kinematic_candidate','inspect_kinematic_clearance','stage_kinematic_candidate',
                'stage_kinematic_hand_reset','read_case_workbench_method','inspect_case_workspace') if name in names])
    if native_trial:
        available = [name for name in OBJECT_ACTION_TOOLS if name in names]
        if case_workbench:
            available.extend(('read_case_workbench_method', 'inspect_case_workspace'))
        families[OBJECT_ACTION_METHOD] = (
            OBJECT_ACTION_SKILL, 'Start here for a native dynamics repair using object goals and MuJoCo evidence.',
            (), available,
        )
    if case_workbench:
        families['case-workbench'] = (
            'operate-case-workbench',
            'Use when a current task needs a local numerical experiment or check the stage tools do not expose.',
            (),
            ['read_case_workbench_method', 'inspect_case_workspace'],
        )
    documents = {skill:LIBRARY/'skills'/skill/'SKILL.md'
                 for skill,_,_,_ in families.values()}
    if native_trial:
        documents['recheck-operation-effects']=LIBRARY/'skills/recheck-operation-effects/SKILL.md'
        documents['source-support-execution'] = LIBRARY/'skills'/OBJECT_ACTION_SKILL/'references/execution.md'
        families['source-support-execution'] = (
            'source-support-execution',
            'Use to compare source contact topology, actual object support and a coordinated control test.',
            (), families[OBJECT_ACTION_METHOD][3],
        )

    if 'rehearse_operation_control_window' in names:
        families['control-rehearsal'] = (
            OBJECT_ACTION_SKILL, 'Screen a proposed edit on compiled FK and exact native controls before real short-window physics.',
            (), [name for name in ('rehearse_operation_control_window','read_source_object_gt','read_source_hand_state',
                'inspect_operation_load','inspect_operation_trial_model','probe_operation_control_window') if name in names])
    def read_operation_method(name=None, start_line=1):
        from .library_language import lookup_name
        if task_experiences:name=lookup_name(name)
        if isinstance(name,str) and name.startswith('workbench/') and '/' not in name[10:]:
            name='workbench:'+name[10:]
        if name=='kinematic-library-protocol':
            import os
            if os.environ.get('DEX_RUA_KINEMATIC_LIBRARY') not in ('strong','weak'):
                raise ToolFeedbackError('Use the protocol for this role.')
            return dict(name=name,guidance=(LIBRARY/'kinematic-library-protocol.md').read_text())
        if task_experiences and isinstance(name,str) and name.startswith(('task-find:','task-tag:','task-tags','task-case:','task-guide:','task-code:')):
            from .task_experience import read,_method_card,initial_shelf
            bench=workbench() if workbench else None
            try:
                if name.startswith('task-find:'):
                    query=name.removeprefix('task-find:')
                    result=read(name,start=start_line)
                    if result.get('matched_method_title'):
                        from .library_index import named_inputs
                        result['ready_reuse']=named_inputs(result,bench)
                    else:
                        result['ready_reuse']=initial_shelf({'task':query},workbench=bench,_results=dict(result))
                    return result
                result=read(name,start=start_line)
                if name.startswith('task-code:'):
                    from .library_jobs import method_view
                    result=method_view(result)
                record=result.get('record',{})
                if record.get('kind') in ('case','guide'):
                    from .library_index import record_allowed
                    if (result.get('status') in ('historical_exact_case','historical_exact_guide')
                            or not record_allowed(record.get('origin',{}))):
                        return result
                selected=record.get('guide',{}).get('preferred_methods',[]) if record.get('kind')=='guide' else [
                    v['name'] if isinstance(v,dict) else v for v in record.get('skills',[])]
                from .library_index import unique_names, projection
                if 'scope' in result:selected=result['scope'].get('preferred_methods',())
                selected=unique_names([v for v in selected if isinstance(v,str) and v.startswith('workbench:')],projection())
                from .library_index import scoped_inputs
                slots=scoped_inputs(result,bench)
                if selected:result['current_preferred_method']=_method_card(selected[0],bench,inputs=slots)
                return result
            except ValueError as error:raise ToolFeedbackError(str(error)) from error
        from .workbench_learning import promotion_methods, read_project_skill
        details = isinstance(name,str) and name.startswith('details:')
        if details:name=name.removeprefix('details:')

        from .library_index import browsing as compact
        from .library_jobs import exact
        learned={}
        if project_methods:
            if name is None or name.startswith('find:'):
                learned=promotion_methods()
                if name is None or not task_experiences:learned=compact(learned)
            elif (pair:=exact(name)):learned={name:pair}
        bench = workbench() if workbench else None
        installed = {'installed:'+row['name']:row for row in bench.installed_methods()} if bench else {}
        solvers=getattr(bench,'native_methods',{})
        if name in solvers:
            method=solvers[name]
            card=dict(name=name,when=method.description,request_schema=method.arguments,
                call=dict(tool='run_case_skill',arguments_to_complete=dict(name=name,reason='Construct or inspect the current control',input_handles=[],request={})))
            if details:
                guide=LIBRARY/'skills'/name.split(':',1)[1]/'SKILL.md'
                card['guide']=guide.read_text()
                import inspect
                card['code']=inspect.getsource(method.function)
            return card
        saved = bench.root.parent/'CASE_SKILLS.json' if bench else None
        from json import loads
        case = loads(saved.read_text()) if saved is not None and saved.is_file() else {}
        if name is None or name.startswith('find:'):
            duplicate_names = {skill for family, (skill, _, _, _) in FAMILIES.items()
                               if family in families and skill != family}
            entries = ([dict(name=key,when=method.description,read=dict(name=key)) for key,method in solvers.items()]
                       + [dict(name=key, when=entry[1], evidence_tools=entry[3])
                                 for key, entry in families.items() if key not in duplicate_names]
                        + [dict(name=key, when=(
                               'Read real-control draft object motion, first hand unload, supporting groups '
                               'or palm slip for the current or retained version.'
                               if key=='installed:review-native-transition' else row['when']),
                               next_tool='read_operation_method', arguments=dict(name=key))
                           for key,row in installed.items()]
                        + [dict(name='case:'+key, when=versions[-1].get('applicability'),
                                has_executable='command' in versions[-1]) for key,versions in case.items() if versions]
                        + [dict(name=key, when=row['applicability'],
                                next_tool='read_operation_method',arguments=dict(name=key),
                                **(dict(mechanism=row['transfer']['mechanism'],
                                         search_terms=row['transfer'].get('search_terms',[]),
                                         kind=row['transfer'].get('kind')) if row.get('transfer') else {}))
                           for key, (_,row) in learned.items()]
                        + [dict(name='upstream:'+key, when=row['example'])
                           for key,row in upstream_workbench_catalog().items() if bench]
                        + ([dict(name='calculation-catalog', when='Find reusable calculations, source tasks and repair methods.')]
                           if bench else []))
            if name is None:
                if task_experiences and learned:
                    from .library_index import expose_alternatives
                    entries=expose_alternatives(entries)
                result=dict(methods=entries, find='Pass name="find:<your physical or source evidence question>".')
                if task_experiences:
                    result['task_experience']={'search':'task-find:<semantic task or physical analogy>','tags':'task-tags',
                        'exact':'task-tag:<facet>:<value>; task-case:<id>; task-guide:<id>; task-code:<id>'}
                return result
            if bench:
                entries.extend(historical_procedures(names))
            question=name.removeprefix('find:').strip()
            from .operation_workspace import topic_card
            family_preference=None
            if task_experiences:
                from .task_experience import family_preferences
                family_preference=family_preferences(question)
                entries=[row for row in entries if row['name'] not in family_preference['retired_for_this_family']]
            inputs=None
            matches=find_operation_methods(question,entries,library=bool(learned and task_experiences))
            for match in matches:
                if card := topic_card(match['name'], names | ({'run_case_skill'} if bench else set())):
                    match['workbench'] = card
                if match['name']=='installed:review-native-transition' and bench:
                    inputs=getattr(bench,'named_inputs',bench.inputs)()
                    ready = {scope: inv for scope in ('current','retained')
                             if (inv := bench.draft_grip(scope, inputs=inputs))}
                    if ready:
                        selected=ready.get('current') or ready['retained']
                        match['evidence_scope']=selected['evidence_scope']
                        match['next_call']={'tool':'read_operation_method','arguments':{'name':match['name']}}
                        match['use']='Open the short executable card before writing or mounting a script.'
            result=dict(query=question, matches=matches,
                        next='Read an exact match for its callable inputs, or omit name for the available catalog.')
            if task_experiences:
                result['task_experience_lookup']={'tool':'read_operation_method','arguments':{'name':'task-find:'+question}}
                from .task_experience import initial_shelf
                result['related_task_experience']=initial_shelf({'task':question},workbench=bench,_inputs=inputs)
                if family_preference and family_preference['guides']:result['task_family_preference']=family_preference
            return result
        if name.startswith('upstream:') and bench:
            return read_upstream_method(name, start_line, names)
        if name == 'calculation-catalog' and bench:
            archive = historical_catalog()
            return dict(name=name, catalog='/project/library/retarget_methods/CATALOG.json',
                        repositories=archive['repositories'], collections=archive['collections'],
                        applicable_families=list(archive['families']),
                        retained_procedures=historical_procedures(names),
                        next='Choose the existing callable method using the current object, source phase, candidate and clock.')
        if bench and name in historical_catalog()['procedures']:
            return next(row for row in historical_procedures(names) if row['name']==name)
        if name in installed:
            row = installed[name]
            if name == 'installed:review-native-transition' and not details and start_line==1:
                inputs=getattr(bench,'named_inputs',bench.inputs)()
                response={'name':name,'when':row['when'],
                    'details':{'tool':'read_operation_method','arguments':{'name':'details:'+name}},
                    'readback':'Poll the exact returned job, then read report.json. Existing archive only; no new physics.',
                    'fallback':'Use details or the workbench to adapt the released code only if this invocation cannot answer your current question.'}
                for mode, func, missing in (
                    ('palm_relative_slip',lambda scope:bench.draft_grip(scope,inputs=inputs),
                     ['request.object_id','request.window_s']),
                    ('object_motion_and_load',lambda scope:bench.draft_response(scope,inputs),
                     ['request.queries OR (tool phase_id + request.object_id and request.window_s)'])):
                    primary=func('current') or func('retained')
                    if primary:
                        response[mode]=dict(call=primary['call'], fill_only=missing, valid_objects=primary['object_ids'],
                            source_clock_seconds=True, requirement='Use this scope only if it is the candidate you intend to examine.')
                if 'read_operation_control_probe' in names:
                    from .operation_control_probe_view import probe_actions
                    windows=[]
                    for handle,(path, seal) in inputs.items():
                        if not handle.startswith('control_witness_'):
                            continue
                        import json
                        witness=json.loads(path.read_bytes())
                        windows.append(dict(evidence={k:witness[k] for k in (
                            'preflight_id','probe_id','phase_id','object_id','window_s')},
                            calls=probe_actions(witness,bool(witness.get('changed_channels')))))
                        if len(windows)==2:break
                    if windows:response['measured_windows']=windows
                if not any(key in response for key in ('measured_windows','palm_relative_slip','object_motion_and_load')):
                    response['unavailable']='No matching saved window or draft on the current candidate. For another retained probe use its exact receipt; for full replay use inspect_operation_episode.'
                return response
            path = LIBRARY.parent / Path(row['invocation']).relative_to('/project')
            lines = path.read_text().splitlines()
            end = min(start_line-1+60,len(lines))
            draft_invocations = {}
            if name == 'installed:kinematic-workbench' and hasattr(bench,'kinematic_construct'):
                draft_invocations['construct']=bench.kinematic_construct()
                draft_invocations['clearance']=dict(tool='run_case_skill',arguments=dict(
                    name=name,request=dict(operation='clearance'),
                    reason='Measure FK clearance for the selected reference',input_handles=[],wait_s=10))
            if name == 'installed:review-native-transition':
                inputs = getattr(bench,'named_inputs',bench.inputs)()
                for scope in ('current', 'retained'):
                    if invocation := bench.draft_grip(scope, inputs=inputs):
                        draft_invocations[scope+'_draft_grip'] = invocation
                    if invocation := bench.draft_response(scope, inputs):
                        draft_invocations[scope+'_draft_response'] = invocation
            return dict(row,name=name, guidance='\n'.join(lines[start_line-1:end]), start_line=start_line,
                        **draft_invocations,
                        next_line=end+1 if end<len(lines) else None,
                        invocation_tool=dict(name='run_case_skill',
                            arguments=dict(name=name,request='Invocation JSON from this method',
                                           input_handles='Current case handles',reason='Current diagnostic question')))
        if name.startswith('case:') and (versions := case.get(name.removeprefix('case:'))):
            row = versions[-1]
            result=dict(name=name, case_skill=name.removeprefix('case:'), **row,
                        next_tool='run_case_skill' if 'command' in row else 'read_case_skill')
            if 'command' in row and bench:
                try:
                    result['reuse_call']=bench.method_reuse_call(name,row['command'],row['version'])
                except (OSError,ValueError,KeyError,TypeError) as error:
                    result['reuse_call_error']=str(error)
            return result
        if name in learned:
            result=read_project_skill(name, start_line)
            from .library_jobs import method_view
            result=method_view(result)
            if bench:
                from .library_index import project_page
                result,card=project_page(result,getattr(bench,'named_inputs',bench.inputs)())
                if card:result['current_invocation']=card
            return result
        if name not in families:
            aliases = [key for key, entry in families.items()
                       if (entry[0] == name or FAMILIES.get(key, (None,))[0] == name
                           or BOUND_GUIDANCE.get(key, (None, None))[1] == name)]
            if len(aliases) != 1:
                available = aliases or list(families)
                raise ToolFeedbackError(f'Choose a callable method for {name!r}: ' + ', '.join(available) +
                                        '. Omit name to see when each method applies.')
            name = aliases[0]
        skill, condition, calculations, available = families[name]
        native_review = name == 'current-version-review' and native_trial
        if native_review:
            skill = 'recheck-operation-effects'
        text = skill_document(documents[skill])
        if native_review:
            _, heading, body = text.partition('\n## 原生调试工具\n')
            if not heading:
                raise ToolFeedbackError('The native trial guidance section is missing from this runtime')
            text = body.strip()
        lines = text.splitlines()
        end = min(start_line-1+60,len(lines))
        guidance = '\n'.join(lines[start_line-1:end])
        result = dict(name=name, skill=skill, when=condition, guidance=guidance, evidence_tools=available,
                      start_line=start_line, next_line=end+1 if end<len(lines) else None,
                      calculations=[dict(operation=key, arguments=str(signature(_function(key))),
                                         description=_function(key).__doc__) for key in calculations])
        if bench and (family := historical_catalog()['families'].get(name)):
            result['original_code'] = historical_code(name)
            result['historical_methods'] = [row for row in historical_procedures(names)
                                            if row['family'] == name and
                                            (row.get('call') or row.get('current_tools'))]
            result['installed_methods'] = [key for method in family['installed']
                                           if (key := 'installed:'+method) in installed]
        if name == 'grasp-and-clearance':
            result['opening_guidance'] = (
                'When original frames support passage through an opening, use the current object frame and actual '
                'anatomical segment to check crossing and clearance on the approach. Verify surrounding links and palm '
                'along the path, then check opposition, support transfer and orientation in replay. '
                'For a grasp on the exterior or around the body, inspect that relationship and its clearance instead.')
        if name == 'load-and-support' and 'inspect_operation_load' in available:
            result['compiled_input_route'] = dict(
                name='inspect_operation_load',
                query=dict(event_id='Source phase ID',object_id='Current compiled object ID',
                           time_s='Source time in seconds'),
                implements=('Existing required-wrench and friction/contact-capacity methods on the active compiled '
                            'model and reference clock. Check the executed short window separately.'))
        if name == 'contact-observation' and 'request_operation_contact_images' in available:
            result['direct_workbench_call'] = dict(
                program='request_operation_contact_images(query=context["round_contact_observation"]["default_camera_request"])',
                when='Complex interaction or repeated failure on the exact current candidate; the workbench gives all three groups and source calls.')
            result['invocation'] = dict(name='request_operation_contact_images',
                query=dict(event_id='Source phase ID', objective_id='A meaningful hand, material and support question',
                           view_mode='multiscale',
                           three_scale=dict(time_s='Decisive source time',target_geometries=['Current named hand geometry','Current named object geometry'])))
            if native_trial:
                result['execution_binding']='Use probe_id from the current real-control window, or execution_source={kind,preflight_id} only when a stored draft/replay exists.'
            result['next'] = ('Use the ready current node call for the initial three-scale investigation, not a manually retyped one-view default. '
                              'Read comparison_source, original source frames, and all tracked hand/object GT on the same clock. '
                              'Assess the actual received images under the same candidate and objective. '
                              'Use the returned missing/pending groups to retake only deficient views, freely change angles or time, then analyze actual load and choose a coordinated control. '
                              'A targeted single or opposing pair remains appropriate for a specific local supplement.')
        if name == OBJECT_ACTION_METHOD:
            related = ('load-and-support', 'grasp-and-clearance', 'function-and-direction', 'contact-observation',
                       'surface-and-tool-interactions', 'current-version-review', 'case-workbench',
                       'source-support-execution')
            result['related_methods'] = [key for key in related if key in families]
            result['start_by_problem'] = [
                dict(problem=problem,tool=tool,method=method)
                for problem,tool,method in (
                  ('will proposed wrist/finger controls reach the intended surface','rehearse_operation_control_window','control-rehearsal'),
                  ('where force or torque is missing','inspect_operation_load','load-and-support'),
                  ('contact surface or access is uncertain','inspect_operation_path','grasp-and-clearance'),
                  ('same-window object and hand target','read_source_object_gt','source-support-execution'),
                  ('slip in a retained draft','run_case_skill','installed:review-native-transition'),
                  ('same-clock RGB or another camera angle','request_operation_contact_images','contact-observation'))
                if tool in names or (tool == 'run_case_skill' and case_workbench and workbench is not None)]
        if name == 'source-support-execution':
            result.update(skill=OBJECT_ACTION_SKILL, resource='references/execution.md')
        if name == 'case-workbench':
            result['next_tool'] = 'read_case_workbench_method'
        return result

    arguments = _object(name=dict(type=['string','null'], minLength=1), start_line=dict(type='integer',minimum=1))
    arguments['required'] = []
    from .library_policy import lookup_note
    return Tool('read_operation_method',
        (lookup_note()+' ' if task_experiences else '') +        'Find reusable methods by the current source interaction and observed problem. Omit the name for the '
        'available catalog. A matching installed method opens at its executable card; use details:<name> '
        'for the full guide or raw script only when needed.'
        + (' Use task-find:<task or analogy> for concrete prior cases and active family guides, task-tags or task-tag:<facet>:<value> for Agent-authored labels, and open task-case/task-guide by exact ID.' if task_experiences else ''),
        read_operation_method, arguments, dict(type='object'))


def prelude_catalog(tool_names, policy, preparation):
    """Discover the real tools for the current preparation task."""
    available = set(tool_names)
    methods = {
        name: (skill, condition, [tool for tool in tools if tool in available])
        for name, (skill, condition, tools) in PRELUDE_METHODS.items()
        if available.intersection(tools)
        and (name not in {'asset-fidelity','scene-assembly','coarse-fidelity','prelude-checkpoint'}
             or 'record_prelude_checkpoint' in available)
    }
    # Keep the full operating principles in the fixed context. Detailed method
    # pages are frozen here and stay outside it until requested.
    documents = {'prepare-rua1-source': preparation}
    for skill, _, _ in methods.values():
        if skill not in documents:
            documents[skill] = (LIBRARY/'skills'/skill/'SKILL.md').read_text()
    outputs = {
        'source-semantics': 'Original-clock evidence and remaining semantic uncertainty',
        'depth': 'Versioned RGB-D checks, changed pixels and adopted depth',
        'scene-and-assets': 'Scene entity bindings and checked geometry',
        'tracking': 'Observed masks and estimates with coverage and projection evidence',
        'asset-fidelity': 'Selected compiled shape and working-part evidence, with source appearance',
        'scene-assembly': 'Compiled footprint, levels, initial placement and declared join measurements',
        'coarse-fidelity': 'Source-clock comparisons of coarse hand and object motion',
        'prelude-checkpoint': 'Four scene, asset, motion and preparation findings bound to current handoff inputs',
        'handoff': 'Sealed original-clock inputs and outstanding reconstruction issues',
    }

    def read(name=None, start_line=1):
        if name is None:
            return dict(methods=[dict(name=key, when=row[1], evidence_tools=row[2], output=outputs[key])
                                 for key, row in methods.items()])
        if name not in methods:
            raise ToolFeedbackError('Choose a method available to this stage')
        skill, condition, tools = methods[name]
        document = documents[skill]
        if name == 'depth':
            _, _, approval = preparation.partition('## Approve depth before using it downstream')
            _, found, relations = document.partition('## Review hand–object relative depth')
            if found:
                document = '## Approve the current Prelude depth\n' + approval.strip() + '\n\n' + found + relations
        elif name in ('scene-and-assets', 'tracking', 'handoff'):
            heading = {'scene-and-assets': '## 场景和资产', 'tracking': '## 怎样帮助 SAM3.1、WiLoR、FoundationPose',
                       'handoff': '## 交付和返工'}[name]
            _, found, section = policy.partition(heading)
            if found:
                document = heading + section.split('\n## ', 1)[0]
        lines = document.splitlines()
        end = min(len(lines), start_line+59)
        return dict(name=name, when=condition, skill=skill, evidence_tools=tools, output=outputs[name],
                    guidance='\n'.join(lines[start_line-1:end]), start_line=start_line,
                    next_line=end+1 if end < len(lines) else None)

    arguments = _object(name=dict(type=['string', 'null']), start_line=dict(type='integer', minimum=1))
    arguments['required'] = []
    return Tool('read_operation_method', 'Find the method relevant to the current source node and evidence gap. '
                'Omit name to see available methods, or pass one name for guidance and callable tools.',
                read, arguments, dict(type='object'))
