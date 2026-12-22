"""Stage-local access to upstream skills and verified Prelude adaptations."""
import json
from pathlib import Path
import re

from agent_retarget.common import digest
from .program import Tool, ToolFeedbackError

LIBRARY = Path(__file__).resolve().parents[3] / "library"
DEX = LIBRARY / "dexagent" / "tool_library"
LOCAL = LIBRARY / "prelude_methods"
STAGES = frozenset(("reference.prelude", "reference.scene_completion", "reference.scene_review"))
SEED = {
    "id":"prelude:asset-capability", "name":"asset-capability", "scope":"project",
    "summary":"Object-only seating, insertion, withdrawal, upright or inverted tube, port, button access, joint travel and motion on the compiled MuJoCo scene.",
    "path":"prelude/asset-capability/SKILL.md",
    "code":"prelude/asset-capability/measure.py",
    "based_on":["dexagent:tube_seat_test","dexagent:slot_insertion_test","dexagent:articulated_joint_travel_test"],
}


WORKFLOW = (
    ("work_order", "usdcraft-authoring", "construct_mesh_asset"),
    ("author_support", "support-usdcraft-author", "construct_articulated"),
    ("compiled_inspection", "inspect-compiled-scene", "scene_qc"),
    ("functional_acceptance", "accept-compiled-scene", "support_check"),
)


def workflow_guidance():
    """Register starter references for every scene decision in a fresh Prelude session."""
    upstream = {
        row["name"]: "dexagent/" + row["file"]
        for row in json.loads((DEX/"index.json").read_bytes())["tools"]
    }
    return {
        "stage2": "dexagent_stage2/prompts/stage2.md",
        "spatial_foundations": {"project": "prelude/spatial-foundations/SKILL.md",
                                "when": "Side, signs, frames, scale or reuse of asymmetric parts matter."},
        "decisions": {
            phase: {"project": f"prelude/{project}/SKILL.md", "upstream_example": upstream[method]}
            for phase, project, method in WORKFLOW
        },
    }


def methods_index(session, source):
    if not source or not session.parent.is_dir():
        return []
    found=[]
    for receipt in sorted((session.parent/"prelude_methods").glob("*.json")):
        item=json.loads(receipt.read_bytes())
        if item["source"]==source:
            found.append(item)
    return found


# Basic calculations stay ordinary library code. No new stage tool or gate.
BASIC_CHECKS = {
    "prelude:source-window-geometry": ("source_node_pair.py",
        {"window_s":["<source start seconds>","<source end seconds>"],"primary":["<source object id>"],"secondary":["<functional counterpart id>"]}),
    "prelude:task-scene-physics": ("task_scene_probe.py",
        {"objects":["<working object>","<passive counterpart>"],"snapshot":"episode_initial_state",
         "release_s":"<actual source passive window duration seconds>","passive_window_s":["<source start>","<source end>"],
         "goal_source_time_s":"<source goal seconds or omit>"}),
    "prelude:carrier-payload-response": ("task_scene_probe.py",
        {"objects":["<tracked carrier>","<tracked counterpart>"],"source_drive_objects":["<tracked carrier>"],
         "source_drive_window_s":["<first actual source time>","<end of relevant carry or pour>"],
         "watch_bodies":["<actual named passive body>"],"watch_relative_to":"<tracked carrier>","sample_s":0.01}),
    "prelude:source-hand-clearance": ("task_scene_probe.py",
        {"source_hand_geometry":"/inputs/geometry.npz","window_s":["<source start>","<source end>"],
         "geom_names":["<actual enabled collider name>"],"hands":["left","right"]}),
    "prelude:material-interface": ("task_scene_probe.py",
        {"objects":["<moving object>","<counterpart>"],"moving_object":"<moving object>",
         "source_time_s":"<source sample seconds>","material_site":{"point_local_m":["<x>","<y>","<z>"],"max_surface_gap_m":"<source registration uncertainty>"},
         "wrenches":[{"duration_s":"<seconds>","force_N_world":[0,0,0],"torque_Nm_world":[0,0,0]}],
         "release_s":"<source release interval seconds>"}),
    "prelude:source-support-access": ("task_scene_probe.py",
        {"bearing":{"objects":["<supported source object>"],"source_frames":["<hands-off RGB start>","<hands-off RGB end>"]},
         "access":{"source_frames":["<approach/release RGB start>","<approach/release RGB end>"],
                   "geom_names":["<installed support/obstacle collider name>"],"hands":["<source left or right>"]}}),
    "prelude:source-reset-fidelity": ("task_scene_probe.py",
        {"objects":["<source object>","<counterpart>"],"reset_only":True}),
}


def run_scene_check(workbench, name, scene_handle, request, reason, wait_s, input_handles=()):
    """Run an installed calculation against one explicitly selected scene."""
    if not scene_handle or not isinstance(request, dict):
        raise ToolFeedbackError('Select a scene_handle and supply the measurement request object.')
    script, _ = BASIC_CHECKS[name]
    if name == 'prelude:source-window-geometry' and 'pairs' in request:
        raw_pairs = request['pairs']
        if not isinstance(raw_pairs, list) or not raw_pairs:
            raise ToolFeedbackError('Supply pairs as [[subject_id, reference_id], ...] from the source card.')
        pairs = []
        for pair in raw_pairs:
            if isinstance(pair, dict) and set(pair) == {'subject', 'reference'}:
                pair = [pair['subject'], pair['reference']]
            if not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(role, str) or not role for role in pair):
                raise ToolFeedbackError('Each pair needs an actual subject ID and reference ID.')
            pairs.append(pair)
        request = dict(request, pairs=pairs)
    paths = ('model.mjb', 'INITIALIZATION.npz', 'BINDINGS.json', 'ASSETS.json', 'prelude_source_motion.npz')
    outputs = ['measurement.json']
    if name in ('prelude:source-support-access','prelude:source-hand-clearance'):
        bound = workbench.scene_inputs(scene_handle)
        hand = 'prelude_source_hand_geometry.npz'
        clock = 'prelude_source_hand_clock.npz'
        if hand not in bound or clock not in bound:
            raise ToolFeedbackError('This scene has no sealed source hand measurements. Use the registered material/path queries with original RGB.')
        input_handles = list(dict.fromkeys([*input_handles,hand,clock]))
        source = dict(source_hand_geometry='/inputs/'+hand, source_hand_clock='/inputs/'+clock)
        if name == 'prelude:source-support-access':
            if not isinstance(request.get('bearing'),dict) or not isinstance(request.get('access'),dict):
                raise ToolFeedbackError('Provide a bearing interval and an access interval for the same scene.')
            request = dict(request,access=dict(request['access'],**source),task_card='/inputs/task_card.json')
            outputs.append('measurement.access.npz')
        else:
            request = dict(request,**source)
    if script == 'task_scene_probe.py':
        outputs.append('measurement.npz')
    argv = ['python', '/project/library/prelude_methods/asset-capability/'+script,
            *['/inputs/'+name for name in paths], json.dumps(request, ensure_ascii=False, allow_nan=False),
            '/result/measurement.json']
    return workbench.run(argv=argv, input_handles=list(input_handles), code_files=[], scene_handle=scene_handle,
                         declared_outputs=outputs, reason=reason, wait_s=wait_s)


def basic_check_cards(workbench=None, *, typed_scene_checks=False):
    available = workbench.inputs() if workbench is not None else {}
    names = ('model.mjb','INITIALIZATION.npz','BINDINGS.json','ASSETS.json')
    scene_bound = workbench is not None and getattr(workbench, 'scene_inputs', None) is not None
    baseline = ('compiled_model.mjb','compiled_INITIALIZATION.npz','BINDINGS.json','ASSETS.json')
    groups=[]
    if all(k in available for k in baseline) and len({available[k][0].parent for k in baseline})==1:
        track='CANONICAL_SOURCE.npz' if 'CANONICAL_SOURCE.npz' in available else 'motion.npz'
        if track in available:groups.append(('current compiled',(*baseline,track)))
    for key in available:
        if key.startswith('candidate_') and key.endswith('_model.mjb'):
            prefix=key[:-len('model.mjb')]
            handles=tuple(prefix+n for n in names)
            track=prefix+'CANONICAL_SOURCE.npz' if prefix+'CANONICAL_SOURCE.npz' in available else 'motion.npz'
            if all(k in available for k in (*handles,track)):groups.append((prefix.rstrip('_'),(*handles,track)))
    out={}
    for ident,(script,example) in BASIC_CHECKS.items():
        card=dict(method=ident,read_path='prelude/asset-capability/SKILL.md',script='/project/library/prelude_methods/asset-capability/'+script,request_example=example,
                  note='Fill current source roles and numeric times/wrenches. Output is measurement, not automatic signoff. Use current candidate only.')
        if scene_bound:
            card['python_import'] = (
                'from source_node_pair import measure_window' if script == 'source_node_pair.py'
                else 'from task_scene_probe import ' +
                ('source_hand_scene_clearance' if ident == 'prelude:source-hand-clearance'
                 else 'support_and_access' if ident == 'prelude:source-support-access' else 'experiment')
            )
            inputs = []
            arguments = dict(scene_handle='<your selected installed scene_handle>',
                             input_handles=inputs, reason='Measure current task capability', wait_s=30)
            if typed_scene_checks:
                card['invocation'] = dict(tool='run_case_skill', arguments=dict(arguments, name=ident, request=example))
            else:
                paths = [*names, 'prelude_source_motion.npz']
                card['invocation'] = dict(tool='run_case_command', arguments=dict(arguments,
                    argv=['python', card['script'], *['/inputs/' + name for name in paths],
                          json.dumps(example, ensure_ascii=False), '/result/measurement.json'],
                    code_files=[], declared_outputs=['measurement.json'] +
                    (['measurement.npz'] if script == 'task_scene_probe.py' else [])))
        elif groups and ident!='prelude:source-support-access' and (ident!='prelude:source-hand-clearance' or 'geometry.npz' in available):
            label,handles=groups[-1]
            card['invocation']=dict(tool='run_case_command',arguments=dict(argv=['python',card['script'],*['/inputs/'+x for x in handles],json.dumps(example,ensure_ascii=False),'/result/measurement.json'],input_handles=list(handles)+(['task_card.json'] if 'task_card.json' in available else [])+(['geometry.npz'] if ident=='prelude:source-hand-clearance' else []),code_files=[],reason='Measure current task capability',wait_s=30,declared_outputs=['measurement.json']+(['measurement.npz'] if script=='task_scene_probe.py' else [])),candidate=label)
            card['other_mounted_candidates']=[name for name,_ in groups[:-1]]
        else:card['prepare']=dict(tool='mount_scene_candidate',arguments={},note='Choose the actual compiled scene, then search this method again; no guessed mount names.')
        out[ident]=card
    return out


def tools(session, source, workbench=None, *, project_methods=False, task_experiences=False, typed_scene_checks=False):
    def primitives():
        index=json.loads((DEX/"index.json").read_bytes())
        stage2 = [{
            "id":"dexagent:stage2_scene_reconstruction", "name":"stage2_scene_reconstruction",
            "scope":"upstream", "category":"Object Reconstruction",
            "summary":"DexAgent Stage 2 construction, work order inputs, assembly, scale, initial pose, appearance and functional verification planning.",
            "path":"dexagent_stage2/prompts/stage2.md",
        }]
        return stage2 + [{
            "id":"dexagent:"+entry["name"], "name":entry["name"], "scope":"upstream",
            "summary":entry["summary"],"path":"dexagent/"+entry["file"],
            "entrypoint":entry.get("entrypoint"),"requirements":entry.get("requirements",[]),
            "category":entry.get("category",""),"tags":entry.get("tags",[]),
        } for entry in index["tools"]]

    def search(query="", limit=12, scope="all"):
        query = query.lower()
        keys = set(re.findall(r"[a-z0-9_]+", query))
        phrases = set(re.findall(r"[\u3400-\u9fff]+", query))
        rows=[]
        catalogue=LOCAL/'index.json'
        project=json.loads(catalogue.read_bytes()) if catalogue.is_file() else []
        projects=[*methods_index(session,source),*project,SEED]
        known={r['id'] for r in projects}
        labels={
            'prelude:source-window-geometry':'Registered source GT clearance geometry contact path supported counterpart window.',
            'prelude:task-scene-physics':'No-hand passive stability duration source initial support rack seat load, containment and release.',
            'prelude:carrier-payload-response':'Prescribed source carrier motion with passive cargo: bowl/beaker bottom, granular containment, named physical bodies and contact witnesses, loaded carry, pour leakage. No hand force claim.',
            'prelude:source-hand-clearance':'Source human joints against actual named collision geometry including untracked inferred supports, diagnostic sweep and signed clearance on source clock.',
            'prelude:material-interface':'Actual source material point collision handle attachment grip force transmission, mechanism direct joint isolation versus interface.',
            'prelude:source-reset-fidelity':'Compare original source initial, settled, delivered pose GT drift rotation penetration support.'}
        for ident,summary in labels.items():
            if ident not in known:projects.append(dict(id=ident,name=ident.split(':')[1],scope='project',summary=summary,path='prelude/asset-capability/SKILL.md',code='prelude/asset-capability/'+BASIC_CHECKS[ident][0]))
        for row in projects:
            if row['id'] in BASIC_CHECKS:row['path']='prelude/asset-capability/SKILL.md'
        if project_methods:
            from .workbench_learning import promotion_methods
            for name,(_,record) in promotion_methods().items():
                if record.get('source_job',{}).get('stage')!='reference.scene_completion':continue
                projects.append(dict(id=name,name=record['name'],scope='project',
                    summary=record['applicability'],path='workbench/'+record['id']+'/SKILL.md',
                    next_tool='read_operation_method',arguments=dict(name=name),has_executable=bool(record.get('code'))))
        for row in [*projects,*primitives()]:
            if scope != "all" and row["scope"] != scope:
                continue
            words=set(re.findall(r"[a-z0-9_]+"," ".join((row.get("name",""),row.get("summary","")," ".join(map(str,row.get("tags",[]))))).lower()))
            aliases = row.get("aliases", ())
            alias_words=set(re.findall(r"[a-z0-9_]+"," ".join(aliases).lower()))
            words |= alias_words
            matches = sum(any(alias in phrase or phrase in alias for alias in aliases)
                          for phrase in phrases)
            score = len(keys & words) + matches
            if score or not (keys or phrases):
                rows.append((score,row))
        # Same-source provenance is useful, but not a substitute for relevance.
        rows.sort(key=lambda x:(-x[0],{"same_source":0,"project":1,"upstream":2}[x[1]["scope"]],x[1]["id"]))
        if task_experiences and scope in ('all','project'):
            from .task_experience import search as task_search
            task_hits=task_search(query,limit=min(3,limit),route='prelude')
            matched_guides=task_hits['active_guides']
            preferred={m for g in matched_guides for m in g.get('preferred_methods',[])}
            retired={r['method'] for g in matched_guides for r in g.get('retired_for_this_family',[])}-preferred
            rows=[(score,row) for score,row in rows if row['id'] not in retired]
            known={r['id'] for _,r in rows}
            # Explicit scoped guide methods may be relevant even if their short title
            # does not repeat the query. Keep exact old IDs readable.
            rows.extend((0,r) for r in projects if r['id'] in preferred-known and r['id'] not in retired)
            rows.sort(key=lambda v:(v[1]['id'] not in preferred,-v[0],{"same_source":0,"project":1,"upstream":2}[v[1]['scope']],v[1]['id']))
        else:task_hits=None
        cards=basic_check_cards(workbench, typed_scene_checks=typed_scene_checks)
        def disclose(row):
            value=dict(row)
            if row['id'] in cards:value['direct_check']=cards[row['id']]
            if workbench is not None and row['scope'] == 'same_source' and row.get('input_handles'):
                arguments = dict(method=row['id'], input_handles=row['input_handles'],
                                 reason='Recheck the retained method on the chosen inputs')
                if getattr(workbench, 'scene_inputs', None) is not None:
                    arguments['scene_handle'] = '<your selected installed scene_handle>'
                value['invocation'] = dict(tool='run_verified_prelude_skill', arguments=arguments)
            if workbench is not None and row['id'].startswith('workbench:'):
                try:
                    from .workbench_learning import read_project_skill
                    from .operation_skill_library import project_invocation_card
                    method=read_project_skill(row['id'],1)
                    value['invocation']=project_invocation_card(method,workbench.inputs())
                except (OSError,ValueError,KeyError,TypeError,RuntimeError):pass
            return value
        result={"upstream_commit":(DEX.parent/"UPSTREAM_COMMIT").read_text().strip(),
                "matches":[disclose(row) for _,row in rows[:limit]],
                "note":"Check model bindings and task before adapting an upstream fixture or a project method."}
        if task_hits is not None:
            result['task_experience']=task_hits
            result['family_methods']=[disclose(row) for _,row in rows if row['id'] in preferred][:3]
        return result

    def read(path,start=1,lines=100):
        if task_experiences and (path=='task-tags' or path.startswith(('task-case/','task-guide/','task-code/','task-tag/','task-find/'))):
            from .task_experience import read as read_task
            try:
                value=read_task(path.replace('/',':',1),route='prelude')
                if path.startswith('task-guide/'):
                    methods=value['record']['guide'].get('preferred_methods',[])
                    cards=basic_check_cards(workbench, typed_scene_checks=typed_scene_checks)
                    entries=[]
                    for name in methods:
                        if name in cards:entries.append(cards[name]);continue
                        if name.startswith('workbench:') and workbench is not None:
                            try:
                                from .workbench_learning import read_project_skill
                                from .operation_skill_library import project_invocation_card
                                item=read_project_skill(name,1)
                                entries.append(dict(name=name,open=dict(tool='read_prelude_skill',arguments=dict(path='workbench/'+name.removeprefix('workbench:')+'/SKILL.md')),invocation=project_invocation_card(item,workbench.inputs())))
                            except (OSError,ValueError,KeyError,TypeError,RuntimeError):continue
                    value['available_methods']=entries
                return value
            except ValueError as error:raise ToolFeedbackError(str(error)) from error
        relative=Path(path)
        if relative.is_absolute() or len(relative.parts)<2 or '..' in relative.parts:
            raise ToolFeedbackError("Use a path returned by search_prelude_skills.")
        prefix,*components=relative.parts
        roots={"dexagent":DEX,"dexagent_stage2":DEX.parent/"stage2_scene_reconstruction","prelude":LOCAL}
        if prefix=="case":
            case_methods={row["id"].removeprefix("case:"):row for row in methods_index(session,source)}
            name,*rest=components
            info=case_methods.get(name)
            lookup="/".join(rest)
            if not info or lookup not in info["code"]:
                raise ToolFeedbackError("Use a code path listed for this signed case method.")
            entry=info["code"][lookup]
            candidate=Path(entry["path"])
            if digest(candidate)!=entry["sha256"]:
                raise ToolFeedbackError("The archived code changed.")
            mount=None
        elif prefix=='workbench' and project_methods:
            from .workbench_learning import promotion_methods, _promotion_files
            name,*rest=components
            methods=promotion_methods()
            if 'workbench:'+name not in methods:
                raise ToolFeedbackError('Choose a published project method.')
            folder,record=methods['workbench:'+name]
            skill,scripts=_promotion_files(folder,record)
            lookup='/'.join(rest)
            candidate=skill if lookup=='SKILL.md' else scripts.get(lookup.removeprefix('scripts/'))
            if candidate is None:raise ToolFeedbackError('Choose the verified method or a named script.')
            mount=None
        elif prefix in roots:
            folder=roots[prefix].resolve()
            candidate=folder.joinpath(*components).resolve()
            if not candidate.is_relative_to(folder) or not candidate.is_file():
                raise ToolFeedbackError("Unknown skill or source dependency.")
            mount="/project/library/"+candidate.relative_to(LIBRARY).as_posix()
        else:
            raise ToolFeedbackError("Use a known skill path.")
        if candidate.suffix not in (".py",".md",".json",".txt"):
            raise ToolFeedbackError("Read the skill text, code or manifest.")
        content=candidate.read_text().splitlines()
        return {"path":path,"workbench_path":mount,"sha256":digest(candidate),"line_count":len(content),
                "content":"\n".join(content[start-1:start-1+lines])}

    text={"type":"string"}
    integer=lambda hi:{"type":"integer","minimum":1,"maximum":hi}
    result={"type":"object"}
    result_tools=[
        Tool("search_prelude_skills","Search the complete DexAgent reference and verified project/case methods. Use object and operation terms or known local-language labels." + (" Also returns authored task experiences and family guides; search physical analogies and open exact records." if task_experiences else ""),
             search,{"type":"object","properties":{"query":text,"limit":integer(32),
                     "scope":{"type":"string","enum":["all","upstream","project","same_source"]}},
                     "additionalProperties":False},result),
        Tool("read_prelude_skill","Read original or adapted skill code in bounded pages. Returned workbench paths can be executed or imported inside the case sandbox." + (" Read task-case/task-guide/task-code paths returned by search. Use task-tags or task-tag/<facet>:<value> for the shared flexible labels; task-find/<question> searches task families." if task_experiences else ""),
             read,{"type":"object","properties":{"path":text,"start":integer(200000),"lines":integer(180)},"required":["path"],"additionalProperties":False},result),
    ]
    if workbench is None:
        return result_tools

    def run_approved(method, input_handles, reason, scene_handle=None):
        known={row["id"]:row for row in methods_index(session,source)}
        if method not in known:
            raise ToolFeedbackError("Choose an approved case method for this exact source.")
        entry=known[method]
        required=entry.get("input_handles")
        if required is None:
            raise ToolFeedbackError("This earlier method supports source inspection. Re-register its verified job to enable direct reuse.")
        if set(input_handles)!=set(required):
            raise ToolFeedbackError("Supply the exact handles of the archived method: "+", ".join(required))
        scripts={}
        for name,ref in entry["code"].items():
            path=Path(ref["path"])
            if digest(path)!=ref["sha256"]:
                raise ToolFeedbackError("Archived method code changed.")
            scripts[name]=path
        retained = {}
        if scene_handle is not None:
            if workbench.scene_inputs is None:
                raise ToolFeedbackError('This workbench cannot bind a selected scene.')
            input_handles, retained, _ = workbench.bind_scene_inputs(
                scene_handle, entry['argv'], scripts, input_handles, {}, {}, {})
        current = dict(workbench.inputs(), **retained)
        try:
            signatures={name:digest(current[name][0]) for name in input_handles}
        except KeyError as e:
            raise ToolFeedbackError("Requested handle is absent in the current scene workbench.") from e
        if any(signatures[name] != receipt['sha256'] for name, (_, receipt) in retained.items()):
            raise ToolFeedbackError('The selected scene input changed.')
        if signatures==entry["input_sha256"]:
            return {"status":"already_verified","verification":entry["workbench_job"],
                    "method":method,"applicability":entry["applicability"]}
        return workbench.launch(entry["argv"],input_handles,scripts,reason,entry["timeout_s"],0,None,
                                 expected_input_digests=signatures,declared_outputs=entry["declared_outputs"],
                                 retained_inputs=retained, scene_handle=scene_handle)

    result_tools.append(
        Tool("run_verified_prelude_skill","Re-use an approved same-source method. Identical inputs return its original receipt. Changed current inputs run the saved code for rechecking.",
             run_approved,{"type":"object","properties":{"method":text,"input_handles":{"type":"array","items":text,"uniqueItems":True,"maxItems":48},
             "reason":text,"scene_handle":text},"required":["method","input_handles","reason"],
             "additionalProperties":False},result))
    return result_tools


def promote(session, source, prepared, *, source_card=None):
    """Keep an authored replacement only when its job used the accepted scene, for this source."""
    from .case_workbench import CaseWorkbench, relative_path
    from .prelude_delivery import dump,bind

    inventory=session/"CASE_SKILLS.json"
    if not source or not inventory.is_file():
        return []
    scene_digests = {name: digest(prepared/name) for name in ('model.mjb', 'INITIALIZATION.npz')}
    bindings = prepared/'BINDINGS.json'
    if bindings.is_file():
        scene_digests['BINDINGS.json'] = digest(bindings)
    if source_card is not None:
        if bind(source_card['path']) != source_card:
            raise ToolFeedbackError('The accepted Prelude source card changed.')
        scene_digests['task_card.json'] = source_card['sha256']
    approved=[]
    project_index=json.loads((LOCAL/'index.json').read_bytes())
    project_ids={SEED['id'], *(row['id'] for row in project_index)}
    bench=CaseWorkbench(session,lambda:{},lambda:{},lambda:{})
    for name,versions in json.loads(inventory.read_bytes()).items():
        item=versions[-1]
        refs=[r for r in item["source_refs"] if r.startswith("dexagent:") or r in project_ids]
        command=item.get("command")
        if not command:
            continue
        try:
            request, scripts, witness = bench.reviewed_command(command['job'])
            if witness != command or request.get('installed_prelude_check'):
                continue
            modern = bool(request.get('scene_handle')) or 'model.mjb' in request['inputs']
            if modern and not {'BINDINGS.json', 'task_card.json'} <= scene_digests.keys():
                continue
            if not modern and not refs:
                continue
            required = scene_digests if modern else {key: scene_digests[key] for key in ('model.mjb', 'INITIALIZATION.npz')}
            inputs = {}
            for name, signature in required.items():
                for handle, snapshot in request['inputs'].items():
                    alias = handle in (name, 'compiled_' + name)
                    alias = alias or (handle.startswith('candidate_') and handle.endswith('_' + name))
                    if alias and snapshot.get('sha256') == signature:
                        path = relative_path(bench.job(command['job'])/'inputs', handle)
                        if digest(path) == signature:
                            inputs[handle] = signature
                            break
            if len(inputs) != len(required):
                continue
        except (ToolFeedbackError, OSError, ValueError, KeyError, TypeError):
            continue
        key=digest(session/"workbench/jobs"/command["job"]/"REQUEST.json")[:20]
        folder=session.parent/"prelude_methods"
        folder.mkdir(exist_ok=True)
        row={"id":"case:"+key,"name":name,"version":item["version"],"method":item["method"],
             "summary":item["method"],"scope":"same_source","source":source,"based_on":refs,
             "applicability":item.get("applicability",item.get("recheck","")),"validated_inputs":inputs,
             "code":{n:bind(p) for n,p in scripts.items()},
             "paths":["case/"+key+"/"+n for n in scripts],"workbench_job":command,
             "input_handles":list(request["inputs"]),
             "input_sha256":{name:record["sha256"] for name,record in request["inputs"].items()},
             "argv":request["argv"],"timeout_s":request["timeout_s"],
             "declared_outputs":request.get("declared_outputs",[])}
        output=folder/(key+".json")
        dump(output,row)
        approved.append(bind(output))
    return approved
