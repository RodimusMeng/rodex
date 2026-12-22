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


def tools(session, source, workbench=None, *, project_methods=False, task_experiences=False):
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
            words=set(re.findall(r"[a-z0-9_]+",json.dumps(row,ensure_ascii=False).lower()))
            aliases = row.get("aliases", ())
            matches = sum(any(alias in phrase or phrase in alias for alias in aliases)
                          for phrase in phrases)
            score = len(keys & words) + matches
            if score or not (keys or phrases):
                rows.append((score,row))
        rows.sort(key=lambda x:({"same_source":0,"project":1,"upstream":2}[x[1]["scope"]], -x[0], x[1]["id"]))
        result={"upstream_commit":(DEX.parent/"UPSTREAM_COMMIT").read_text().strip(),
                "matches":[row for _,row in rows[:limit]],
                "note":"Check model bindings and task before adapting an upstream fixture or a project method."}
        if task_experiences and scope in ('all','project'):
            from .task_experience import search
            result['task_experience']=search(query,limit=min(3,limit),route='prelude')
        return result

    def read(path,start=1,lines=100):
        if task_experiences and path.startswith(('task-case/','task-guide/','task-code/')):
            from .task_experience import read as read_task
            try:return read_task(path.replace('/',':',1),route='prelude')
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
        Tool("read_prelude_skill","Read original or adapted skill code in bounded pages. Returned workbench paths can be executed or imported inside the case sandbox." + (" Read task-case/task-guide paths returned by search to see concrete task memories." if task_experiences else ""),
             read,{"type":"object","properties":{"path":text,"start":integer(200000),"lines":integer(180)},"required":["path"],"additionalProperties":False},result),
    ]
    if workbench is None:
        return result_tools

    def run_approved(method, input_handles, reason):
        known={row["id"]:row for row in methods_index(session,source)}
        if method not in known:
            raise ToolFeedbackError("Choose an approved case method for this exact source.")
        entry=known[method]
        required=entry.get("input_handles")
        if required is None:
            raise ToolFeedbackError("This earlier method supports source inspection. Re-register its verified job to enable direct reuse.")
        if set(input_handles)!=set(required):
            raise ToolFeedbackError("Supply the exact handles of the archived method: "+", ".join(required))
        current=workbench.inputs()
        scripts={}
        for name,ref in entry["code"].items():
            path=Path(ref["path"])
            if digest(path)!=ref["sha256"]:
                raise ToolFeedbackError("Archived method code changed.")
            scripts[name]=path
        try:
            signatures={name:digest(current[name][0]) for name in required}
        except KeyError as e:
            raise ToolFeedbackError("Requested handle is absent in the current scene workbench.") from e
        if signatures==entry["input_sha256"]:
            return {"status":"already_verified","verification":entry["workbench_job"],
                    "method":method,"applicability":entry["applicability"]}
        return workbench.launch(entry["argv"],input_handles,scripts,reason,entry["timeout_s"],0,None,
                                 expected_input_digests=signatures,declared_outputs=entry["declared_outputs"])

    result_tools.append(
        Tool("run_verified_prelude_skill","Re-use an approved same-source method. Identical inputs return its original receipt. Changed current inputs run the saved code for rechecking.",
             run_approved,{"type":"object","properties":{"method":text,"input_handles":{"type":"array","items":text,"uniqueItems":True,"maxItems":48},
             "reason":text},"required":["method","input_handles","reason"],"additionalProperties":False},result))
    return result_tools


def promote(session, source, prepared):
    """Keep an authored replacement only when its job used the accepted scene, for this source."""
    from .case_workbench import CaseWorkbench
    from .prelude_delivery import dump,bind

    inventory=session/"CASE_SKILLS.json"
    if not source or not inventory.is_file():
        return []
    inputs={
        "compiled_model.mjb":digest(prepared/"model.mjb"),
        "compiled_INITIALIZATION.npz":digest(prepared/"INITIALIZATION.npz"),
    }
    approved=[]
    project_index=json.loads((LOCAL/'index.json').read_bytes())
    project_ids={SEED['id'], *(row['id'] for row in project_index)}
    bench=CaseWorkbench(session,lambda:{},lambda:{},lambda:{})
    for name,versions in json.loads(inventory.read_bytes()).items():
        item=versions[-1]
        refs=[r for r in item["source_refs"] if r.startswith("dexagent:") or r in project_ids]
        command=item.get("command")
        if not refs or not command:
            continue
        try:
            request,scripts,witness=bench.reviewed_command(command["job"])
        except ToolFeedbackError:
            continue
        if witness!=command or any(request["inputs"].get(n,{}).get("sha256")!=h for n,h in inputs.items()):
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
