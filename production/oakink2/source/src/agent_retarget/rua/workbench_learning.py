"""Preserve case work and publish only methods selected by the delivering owner."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from agent_retarget.common import atomic_text, dump
from .case_workbench import file_hash, relative_path
from .program import Tool, ToolFeedbackError


def checked_predecessors(root, request, predecessors):
    """Resolve explicitly assigned histories of the same signed experiment."""
    scope_keys = ('source_manifest_sha256', 'reference_sha256', 'first_native_reference_sha256',
                  'kinematic_delivery')
    if not all(request.get(key) for key in scope_keys):
        if predecessors:
            raise ValueError('Workbench continuation requires a signed kinematic delivery.')
        return []
    def case_workspace(path):
        for candidate in path.parents:
            if (candidate/'owner.lock').is_file() and (candidate.parent/'BATCH.json').is_file():
                return candidate
        return None

    def same_reissued_delivery(previous):
        from agent_retarget.common import verified_digest

        current=request['kinematic_delivery']
        original=previous.get('kinematic_delivery')
        def checked(receipt):
            path=Path(receipt['path'])
            if verified_digest(path)!=receipt['sha256']:
                raise ValueError('Changed same-case kinematic receipt.')
            return json.loads(path.read_bytes())
        a=checked(current)
        if not original or a.get('prior_same_scene_kinematics')!=original:
            return False
        b=checked(original)
        if (a['prepared']!=b['prepared'] or a['prepared_sha256']!=b['prepared_sha256']
                or a['prelude_input']['sha256']!=request['reference_sha256']
                or b['prelude_input']['sha256']!=previous['reference_sha256']
                or a['source_task_card']!=b['source_task_card']):
            return False
        src_before,src_now=map(checked,(b['prelude_input'],a['prelude_input']))
        audit_keys={'input_sha256','scene_review'}
        old={key:value for key,value in src_before.items() if key not in audit_keys}
        current={key:value for key,value in src_now.items() if key not in audit_keys}
        review_files={src_before['scene_review'],src_now['scene_review']}
        hashes_before={key:value for key,value in src_before['input_sha256'].items() if key not in review_files}
        hashes_now={key:value for key,value in src_now['input_sha256'].items() if key not in review_files}
        return old==current and hashes_before==hashes_now

    histories = []
    for folder in dict.fromkeys(Path(path).resolve(strict=True) for path in predecessors):
        common=case_workspace(root)
        if folder==root or (folder.parent!=root.parent and (common is None or case_workspace(folder)!=common)):
            raise ValueError('Choose an explicit predecessor in the same native case workspace.')
        predecessor = folder/'NATIVE_DYNAMICS_INPUT.json'
        previous = json.loads(predecessor.read_bytes())
        differs=any(previous.get(key)!=request[key] for key in scope_keys)
        same_motion=all(previous.get(key)==request[key] for key in ('source_manifest_sha256','first_native_reference_sha256'))
        if differs and not (same_motion and same_reissued_delivery(previous)):
            raise ValueError('The predecessor uses a different source, scene, or kinematic delivery.')
        session = folder/'operation_cycle/session'
        if not session.is_dir() or not session.resolve().is_relative_to(folder):
            raise ValueError('The predecessor has no native owner session.')
        histories.append(dict(session=str(session), input_sha256=file_hash(predecessor)))
    return histories


def carry_workbench(bench, histories):
    """Give the successor a private editable copy and access to sealed command snapshots."""
    from .case_workbench import CaseWorkbench

    if not histories:
        return
    receipt = bench.root/'PREDECESSORS.json'
    if receipt.is_file():
        if json.loads(receipt.read_bytes()) != histories:
            raise ValueError('The case workbench predecessors changed on resume.')
        return
    bench.work.mkdir(parents=True, exist_ok=True)
    methods = {}
    for history in histories:
        old_root = Path(history['session'])
        old = CaseWorkbench(old_root, dict, dict, dict)
        origin = old_root.parents[1].name
        if old.work.is_dir():
            for source in sorted(old.work.rglob('*')):
                if source.is_symlink() or not source.is_file():
                    continue
                name = source.relative_to(old.work)
                if name.parts[0] == 'retained':
                    continue  # Earlier sessions have their own explicit provenance.
                target = relative_path(bench.work, Path('retained')/origin/name)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(dir=target.parent) as pending:
                        staged = Path(pending)/target.name
                        shutil.copyfile(source, staged)
                        if file_hash(source) != file_hash(staged):
                            raise ValueError(f'Predecessor file changed during transfer: {name}')
                        staged.replace(target)
        saved = old_root/'CASE_SKILLS.json'
        if saved.is_file():
            for name, versions in json.loads(saved.read_bytes()).items():
                alias = name if name not in methods or methods[name] == versions else f'{origin}/{name}'
                methods[alias] = versions
    saved = bench.root.parent/'CASE_SKILLS.json'
    if methods and not saved.exists():
        dump(saved, methods)
    dump(receipt, histories)


def project_skill_roots():
    """Use the project library only for installed runtimes in this project."""
    for parent in Path(__file__).resolve().parents:
        if (parent/'START_HERE.md').is_file() and (parent/'infra').is_dir():
            configured = os.environ.get('DEX_RUA_SCOPED_DYNAMIC_LIBRARY')
            if not configured:
                return (parent/'library'/'workbench-skills',)
            library = Path(configured).resolve()
            if not library.is_relative_to(parent) or not (library/'workbench-skills').is_dir():
                raise ValueError('Use an existing scoped workbench library within this project.')
            return tuple(dict.fromkeys((parent/'library'/'workbench-skills', library/'workbench-skills')))
    return ()


def project_skill_root():
    roots = project_skill_roots()
    return roots[-1] if roots else None


def promotion_methods(*, exact=None):
    """Read a fresh, ordered catalog or just the requested published ID.

    Open each configured root with the same read permission needed for
    enumeration. Never use a caller-supplied path, even for a single lookup.
    """
    entries = {}
    roots = project_skill_roots()
    if exact is not None:
        if not isinstance(exact, str) or not exact.startswith('workbench:'):
            return entries
        key = exact.removeprefix('workbench:')
        if key in ('', '.', '..') or '/' in key or '\x00' in key:
            return entries
    for root in roots:
        try:
            fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            continue
        try:
            if exact is None:
                with os.scandir(fd) as listing:
                    names = sorted(e.name for e in listing)
            else:
                names = (key,)
            def relative_open(path, flags):
                return os.open(path, flags, dir_fd=fd)
            for name in names:
                if 'workbench:'+name in entries:
                    continue
                try:
                    with open(name+'/PROVENANCE.json', 'rb', opener=relative_open) as source:
                        value = json.loads(source.read())
                    if value['schema'] == 'dex-workbench-skill-v1' and name == value['id']:
                        entries['workbench:'+name] = (root/name, value)
                        if exact is not None:
                            return entries
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        finally:
            os.close(fd)
    return entries


def _promotion_files(folder, value):
    skill = folder/'SKILL.md'
    if file_hash(skill) != value['skill_sha256']:
        raise ToolFeedbackError('The reusable Skill documentation differs from its recorded digest.')
    scripts = {name:relative_path(folder/'scripts', name) for name in value['code']}
    if any(file_hash(path) != value['code'][name]['sha256'] for name,path in scripts.items()):
        raise ToolFeedbackError('Published workbench code differs from the tested snapshot.')
    return skill, scripts


def published_code(reference, *, require_script=False):
    # The ID is the existing library index key, not a filesystem selector.
    # All published code and doc identities are checked before either reading
    # source or mounting it under /code in an ordinary command.
    name,separator,script=reference.partition('/')
    methods=promotion_methods(exact=name)
    if name not in methods:
        raise ToolFeedbackError('Use an exact published workbench: method ID from read_operation_method.')
    folder,value=methods[name]
    _,scripts=_promotion_files(folder,value)
    if separator:
        if script not in scripts:
            raise ToolFeedbackError('Use a published script path from the method code list.')
        scripts={script:scripts[script]}
    elif require_script:
        raise ToolFeedbackError('Append an exact /script path from the published method.')
    if not scripts:
        raise ToolFeedbackError('This published method has no executable source.')
    return scripts,{key:value['code'][key]['sha256'] for key in scripts}


def read_project_skill(name, start_line):
    return _describe_project_skill(name, start_line, promotion_methods(exact=name)[name])


def _describe_project_skill(name, start_line, record):
    folder, value = record
    try:
        skill, _ = _promotion_files(folder, value)
    except (OSError, ValueError) as error:
        raise ToolFeedbackError(str(error)) from error
    lines = skill.read_text().splitlines()
    stop = start_line - 1 + 60
    return dict(name=name, skill=value['name'], guidance='\n'.join(lines[start_line-1:stop]),
                when=value['applicability'], start_line=start_line,
                next_line=stop+1 if stop<len(lines) else None, code=value['code'],
                example_argv=value['example_argv'], recheck=value['recheck'], declared_outputs=value.get('declared_outputs',[]),
                source_job=value['source_job'],transfer=value.get('transfer'),
                **(dict(next_tool='run_case_skill',code_mounts=dict(code_files=[name],
                        read={script:name+'/'+script for script in value['code']})) if value['code'] else
                   dict(invoke='Apply the procedure using its named native evidence tools on the current candidate.')))


def invocation_roles(template):
    # Use the actual CLI flag names as concise role keys. A multi-value flag
    # (e.g. two opposed pads) retains its ordering; no geometry is guessed.
    groups={};flag=None
    for arg in template:
        if arg.startswith('--'):
            flag=arg.removeprefix('--').replace('-','_')
        elif arg.startswith('<') and arg.endswith('>'):
            groups.setdefault(flag or arg,[]).append(arg)
    return {name:tuple(values) for name,values in groups.items()}


def bind_project_invocation(template, role_values=None, input_overrides=None, *, known_roles=None):
    """Expand owner choices and previously bound exact roles; never infer a physical decision."""
    values=dict(role_values or {});overrides=input_overrides or {}
    for key,slots in invocation_roles(template).items():
        if key in values and key not in slots:
            selected=values.pop(key)
            if len(slots)==1:
                selected=[selected]
            elif not isinstance(selected,list) or len(selected)!=len(slots):
                raise ToolFeedbackError(f'Provide {len(slots)} ordered values for {key}.')
            for slot,value in zip(slots,selected):
                if slot in values and values[slot]!=value:
                    raise ToolFeedbackError(f'Conflicting role values for {key}.')
                values[slot]=value
    for slot,val in (known_roles or {}).items():
        if slot in template:values.setdefault(slot,val)
    placeholders={x for x in template if isinstance(x,str) and x.startswith('<') and x.endswith('>')}
    unknown=set(values)-placeholders
    missing=placeholders-set(values)
    if unknown or missing:
        fields={key:(slots[0] if len(slots)==1 else list(slots)) for key,slots in invocation_roles(template).items() if any(v in missing for v in slots)}
        raise ToolFeedbackError(f'Supply role_values with your choices: {fields}. Unknown: {sorted(unknown)}.')
    mounts={x.removeprefix('/inputs/') for x in template if isinstance(x,str) and x.startswith('/inputs/')}
    if set(overrides)-mounts:raise ToolFeedbackError('Choose an input alias from the displayed Skill template.')
    argv=[]
    for arg in template:
        if arg in placeholders:
            value=values[arg]
            if 'separate argv values' in arg and isinstance(value,list):
                if not all(isinstance(x,str) for x in value):raise ToolFeedbackError('Separate argv values must be strings.')
                argv.extend(value)
            else:
                argv.append(value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,separators=(',',':')))
        elif arg.startswith('/inputs/') and arg.removeprefix('/inputs/') in overrides:
            argv.append('/inputs/'+overrides[arg.removeprefix('/inputs/')].removeprefix('/inputs/'))
        else:argv.append(arg)
    return argv


# Explicit archive roles already named by the released templates. This is an
# input binding convenience, never an inferred object, contact or control parent.
PROBE_MOUNT_ROLES={
    '<current sealed result.json mount path>':'result.json',
    '<current sealed poses.npz mount path>':'poses.npz',
    '<current sealed contact_events.npz mount path>':'contact_events.npz',
    '<current sealed model.mjb mount path>':'model.mjb',
    '<current sealed reference.npz mount path>':'reference.npz',
    '<current sealed INITIALIZATION.npz mount path>':'INITIALIZATION.npz',
    '<current sealed BINDINGS.json mount path>':'BINDINGS.json',
}


def probe_mount_roles(method):
    argv=method.get('example_argv') or []
    placeholders={key:PROBE_MOUNT_ROLES[key] for key in argv if key in PROBE_MOUNT_ROLES}
    aliases={}
    # This measured-material follower's motion contract accepts real probe FK
    # poses; a generic draft-dependent method need not accept that archive.
    if (method.get('name')=='follow-witnessed-moving-material-station' or
            str(method.get('name','')).startswith('workbench:follow-witnessed-moving-material-station-')):
        if '/inputs/draft_execution.npz' in argv:
            aliases['draft_execution.npz']='poses.npz'
    return placeholders,aliases


MATERIAL_FIT = 'workbench:source-relative-material-jacobian-97ccd689bb5669b8'
MATERIAL_SPEC = ('spec_json is a JSON string with side, digits, window_s, end (retain/return), '
                 'anchors=[{time_s,stations:[{hand_geom,local_m,target_world_m,weight?}]}]. '
                 'Use ordered anchors inside both window_s and the saved pose samples.')


def material_failure_hint(folder, request, tail):
    # Explain only a known failure of the sealed published script. No changes
    # to the request, measured samples, control or the original worker log.
    code=(request.get('shared_code') or {}).get('fit_measured_stations.py') or {}
    if code.get('method') != MATERIAL_FIT:
        return ''
    if 'KeyError:' in tail:
        return MATERIAL_SPEC
    if 'Anchor outside measured pose clock.' not in tail:
        return ''
    argv=request.get('argv') or []
    if argv.count('--poses')==1 and argv.index('--poses')+1<len(argv):
        name=argv[argv.index('--poses')+1].removeprefix('/inputs/')
        if re.fullmatch(r'probe_[0-9a-f]{20}_[0-9a-f]{64}_poses[.]npz',name):
            path=folder/'inputs'/name
            from zipfile import BadZipFile
            try:
                if file_hash(path)==request['inputs'][name]['sha256']:
                    import numpy as np
                    with np.load(path,allow_pickle=False) as data:
                        t=data['time_s'].ravel()
                    if t.size and np.isfinite(t).all() and (np.diff(t)>0).all():
                        return f'Selected poses.npz covers [{float(t[0])}, {float(t[-1])}] s. Use measured anchors or select a probe covering the desired times.'
            except (OSError,ValueError,KeyError,EOFError,BadZipFile):
                pass
    return MATERIAL_SPEC


def resolve_skill_probe(bench, probe, suffix):
    prefix='probe_'+probe['preflight_id'][:20]+'_'+probe['probe_id']+'_'
    handle=prefix+suffix
    bound=bench.resolve_input(handle)
    if not bound or bound.get('preflight_id')!=probe['preflight_id']:
        raise ToolFeedbackError('Select an actual sealed probe and its available input role.')
    return handle


MATERIAL_STATIONS = 'workbench:material-station-clearance-and-retained-grip-10e219b7a0d74163'
STATION_SPEC = ('spec_json: choose object_body or object_id; choose joints or side and digits (include_wrist optional); '
                'hand_capsules can be derived from the selected hand; stations=[{geom,end_sign or distal_reference_geom}], '
                'anchors=[{time_s,station_targets_object_m:[[x,y,z],...]}]. Targets are capsule centerline ends in object coordinates.')


def bind_material_stations(bench, argv, selected):
    """Bind only identities determinable from the actual selected model."""
    if argv.count('--spec-json')!=1:
        raise ToolFeedbackError(STATION_SPEC)
    index=argv.index('--spec-json')+1
    if index>=len(argv):
        raise ToolFeedbackError(STATION_SPEC)
    try:
        spec=json.loads(argv[index])
        if not isinstance(spec,dict):
            raise ValueError('The material specification must be an object.')
        known=bench.inputs()
        def mounted(handle):
            entry=known.get(handle)
            if entry is None and bench.resolve_input:
                item=bench.resolve_input(handle)
                if item:
                    entry=(Path(item['path']),item)
            if entry is None:
                raise ValueError('Input unavailable: '+handle)
            path,receipt=entry
            if receipt and file_hash(path)!=receipt['sha256']:
                raise ValueError('Input digest changed: '+handle)
            return path
        import mujoco as mj
        from ..retarget.hand_model import inventory
        for flag,key in (('--model','model_sha256'),('--reference','reference_sha256')):
            if argv.count(flag)!=1 or argv.index(flag)+1>=len(argv):
                raise ValueError('Choose a single sealed '+flag+' mount.')
            handle=argv[argv.index(flag)+1]
            if not handle.startswith('/inputs/') or file_hash(mounted(handle.removeprefix('/inputs/'))) != selected[key]:
                raise ValueError(flag+' conflicts with the chosen control parent.')
        model=mounted(selected['model_handle'])
        if file_hash(model)!=selected['model_sha256']:
            raise ValueError('The selected control model changed.')
        m=mj.MjModel.from_binary_path(str(model))
        if 'object_id' in spec:
            object_id=spec.pop('object_id')
            handle=selected['reference_handle'].removesuffix('reference.npz')+'BINDINGS.json'
            if not handle.startswith(('probe_','preflight_')):
                handle='compiled_BINDINGS.json'
            rows=json.loads(mounted(handle).read_bytes())
            matches={row['body_name'] for row in rows if row['object_id']==object_id and row.get('body_name')}
            if len(matches)!=1:
                raise ValueError('Choose one compiled object body for this object ID.')
            body=next(iter(matches))
            if spec.get('object_body',body)!=body:
                raise ValueError('object_id and object_body conflict.')
            spec['object_body']=body
        if 'side' in spec:
            side=spec.pop('side')
            h=inventory(m,side)
            digits=spec.pop('digits',None)
            wrist=spec.pop('include_wrist',False)
            if 'joints' not in spec and digits is not None:
                if not isinstance(digits,list) or not digits or len(set(digits))!=len(digits) or not set(digits)<=h['actors'].keys():
                    raise ValueError('Select actual fingers from '+str(list(h['actors'])))
                joints=[j for digit in digits for j in h['actors'][digit]['joints']]
                if wrist:joints=h['wrist_coordinates']+joints
                spec['joints']=[j['name'] for j in joints if j['scalar'] and j['actuators']]
            if 'hand_capsules' not in spec:
                geoms=list(h['palm_surfaces'])+[g['geometry_id'] for digit in h['actors'].values() for g in digit['surfaces']]
                spec['hand_capsules']=[m.geom(g).name for g in geoms if m.geom_type[g]==mj.mjtGeom.mjGEOM_CAPSULE and m.geom(g).name]
        missing={'object_body','joints','hand_capsules','stations','anchors'}-spec.keys()
        if missing:
            raise ValueError('Missing '+str(sorted(missing)))
        if not all(spec[k] for k in ('joints','hand_capsules','stations','anchors')):
            raise ValueError('Select nonempty joints, physical capsules, stations and source-clock anchors.')
        m.body(spec['object_body'])
        for name in spec['joints']:m.joint(name)
        for name in spec['hand_capsules']:m.geom(name)
        for station in spec['stations']:
            m.geom(station['geom'])
            if station['geom'] not in spec['hand_capsules']:
                raise ValueError('Station geom is not a selected physical capsule.')
            if 'end_sign' not in station and 'distal_reference_geom' not in station:
                raise ValueError('Choose end_sign or distal_reference_geom for each station.')
        for anchor in spec['anchors']:
            if 'time_s' not in anchor or len(anchor.get('station_targets_object_m',[]))!=len(spec['stations']):
                raise ValueError('Each anchor needs source time and one object-local target per station.')
    except (ValueError,KeyError,TypeError,IndexError) as e:
        raise ToolFeedbackError(str(e)+'. '+STATION_SPEC) from e
    return [*argv[:index],json.dumps(spec,separators=(',',':')),*argv[index+1:]]


def run_project_skill(bench, name, input_handles, reason, argv, phase_id, wait_s=0, control_reference=None,
                      role_values=None,input_overrides=None,extra_argv=(),probe=None):
    methods = promotion_methods(exact=name)
    if name not in methods:
        raise ToolFeedbackError('Find a reusable workbench Skill with read_operation_method.')
    folder, value = methods[name]
    try:
        _, scripts = _promotion_files(folder, value)
        if not scripts:
            raise ToolFeedbackError('This is a procedure with no script; use the native tools named in its guidance.')
        use_saved_template=argv is None
        known={'<current source phase>':phase_id} if phase_id is not None else {}
        if probe is not None:
            if argv is not None:
                raise ToolFeedbackError('Use the retained Skill template with a probe, or provide explicit argv.')
            if not bench.resolve_input:
                raise ToolFeedbackError('This role has no bound real probe resolver.')
            template_inputs={x.removeprefix('/inputs/') for x in value['example_argv'] if x.startswith('/inputs/')}
            placeholders,default_aliases=probe_mount_roles(value)
            for slot,suffix in placeholders.items():
                known[slot]='/inputs/'+resolve_skill_probe(bench,probe,suffix)
            # Supplying a contradictory trace role with an explicit probe must
            # not silently replace the observed identity.
            for key,slots in invocation_roles(value['example_argv']).items():
                if len(slots)==1 and slots[0] in known and slots[0] in placeholders:
                    for alias in (key,slots[0]):
                        if role_values and alias in role_values and role_values[alias]!=known[slots[0]]:
                            raise ToolFeedbackError('Explicit archive role conflicts with the selected sealed probe.')
            # Probe role mappings are explicit measured inputs. When the
            # method constructs control, conventional model/reference/reset
            # aliases must instead describe the owner's chosen control parent.
            is_control=any(Path(x).name in ('control_edits.json','edits.json') for x in value['declared_outputs'])
            standard=('compiled_model.mjb','compiled_reference.npz','compiled_INITIALIZATION.npz','compiled_BINDINGS.json')
            aliases={} if is_control else {k:k.removeprefix('compiled_') for k in standard if k in template_inputs}
            aliases.update(default_aliases)
            aliases.update(probe.get('input_roles',{}))
            overrides=dict(input_overrides or {})
            if is_control:
                chosen,control=bench.bind_control_inputs([],control_reference)
                control_reference=control['reference_handle']
                ref=control['reference_handle']
                parent_prefix=ref.removesuffix('reference.npz')
                canonical={'compiled_model.mjb':control['model_handle'],'compiled_reference.npz':ref}
                for k in standard[2:]:
                    h=parent_prefix+k.removeprefix('compiled_')
                    if h in chosen:canonical[k]=h
                for alias,h in canonical.items():
                    if alias not in template_inputs:continue
                    if alias in aliases:raise ToolFeedbackError('Use a separate evidence input role; the conventional compiled input belongs to the selected control parent.')
                    if alias in overrides and overrides[alias].removeprefix('/inputs/')!=h:
                        raise ToolFeedbackError('An explicit control-reference input conflicts with the selected parent.')
                    overrides[alias]=h
            for alias,suffix in aliases.items():
                handle=resolve_skill_probe(bench,probe,suffix)
                if alias in overrides and overrides[alias].removeprefix('/inputs/')!=handle:
                    raise ToolFeedbackError('Conflicting explicit probe and input override.')
                # A probe card can repeat its own filenames. They have already
                # passed sealed identity checks. Only template aliases override argv.
                if alias not in template_inputs:
                    if alias == suffix and suffix in PROBE_MOUNT_ROLES.values():
                        continue
                    raise ToolFeedbackError('Use probe={preflight_id,probe_id} for automatic mounts. '
                                            'input_roles keys must be exact template input aliases: '
                                            + str(sorted(template_inputs)))
                overrides[alias]=handle
            input_overrides=overrides
        if argv is None and control_reference is not None and any(
                Path(x).name in ('control_edits.json','edits.json') for x in value['declared_outputs']):
            handles, selected_parent=bench.bind_control_inputs(input_handles or [],control_reference)
            control_reference=selected_parent['reference_handle']
            aliases={'compiled_model.mjb':selected_parent['model_handle'],
                     'compiled_reference.npz':control_reference}
            prefix=control_reference.removesuffix('reference.npz')
            for alias in ('compiled_INITIALIZATION.npz','compiled_BINDINGS.json'):
                handle=prefix+alias.removeprefix('compiled_')
                if handle in handles:aliases[alias]=handle
            overrides=dict(input_overrides or {})
            for alias,handle in aliases.items():
                if '/inputs/'+alias not in value['example_argv']:continue
                if alias in overrides and overrides[alias].removeprefix('/inputs/')!=handle:
                    raise ToolFeedbackError('An explicit Skill input conflicts with the chosen control parent.')
                overrides[alias]=handle
            input_overrides=overrides
        if argv is None:
            argv=[*bind_project_invocation(value['example_argv'],role_values,input_overrides,known_roles=known),*extra_argv]
        elif role_values is not None or input_overrides is not None or extra_argv:
            raise ToolFeedbackError('Use role_values/input_overrides with the saved template, or explicit argv, not both.')
        # The selected command determines its actual input handles. Explicit
        # additional input_handles remain supported for self-authored code.
        literal={x.removeprefix('/inputs/') for x in argv if x.startswith('/inputs/')}
        # An explicit source inspection/help is not the original solver
        # invocation. Prefer direct read_case_file; this compatibility path
        # must not require the solver inputs or promise its control outputs.
        diagnostic=not use_saved_template and control_reference is None and (
            len(argv)>1 and (argv[1]=='-c' or '--help' in argv or '-h' in argv))
        if not diagnostic:
            literal.update(bench.available_script_inputs(argv,scripts))
        elif argv[1]=='-c':
            literal.update(bench.script_input_names(argv,{}))
        input_handles=list(dict.fromkeys([*(input_handles or []),*sorted(literal)]))
        selected=None
        declared=[] if diagnostic else value['declared_outputs']
        outputs=[x for x in declared if Path(x).name in ('control_edits.json','edits.json')]
        control_output=outputs[0] if len(outputs)==1 else None
        if control_output is None and control_reference is not None:
            json_outputs=[x for x in declared if x.endswith('.json')]
            if len(json_outputs)==1:control_output=json_outputs[0]
        if control_output:
            input_handles,selected=bench.bind_control_inputs(input_handles,control_reference)
            # For a saved method's conventional control inputs, confirm its
            # actual command is constructing for the recorded control parent.
            # Separate measured poses/trace may intentionally use another probe.
            if use_saved_template:
                for flag,expected in (('--model',selected['model_sha256']),('--reference',selected['reference_sha256'])):
                    if value['example_argv'].count(flag)!=1 or flag not in argv:continue
                    old=value['example_argv'][value['example_argv'].index(flag)+1]
                    if old not in ('/inputs/compiled_model.mjb','/inputs/compiled_reference.npz'):continue
                    handle=argv[argv.index(flag)+1].removeprefix('/inputs/')
                    mounted=bench.inputs().get(handle)
                    if mounted is not None:digest=mounted[1]['sha256'] if mounted[1] else file_hash(mounted[0])
                    elif bench.resolve_input:
                        resolved=bench.resolve_input(handle);digest=resolved.get('sha256') if resolved else None
                    else:digest=None
                    if digest!=expected:
                        raise ToolFeedbackError('The method model/reference conflicts with the selected control parent; choose matching construction inputs.')
        elif control_reference is not None:
            raise ToolFeedbackError('Use control_reference only with a control construction Skill.')
        if name==MATERIAL_STATIONS and not diagnostic and selected:
            argv=bind_material_stations(bench,argv,selected)
        return bench.launch(argv, input_handles, scripts, reason, value['timeout_s'], wait_s, phase_id,
                            declared_outputs=declared,control_parent=selected,control_output=control_output,
                            expected_code_digests={key:value['code'][key]['sha256'] for key in scripts},
                            shared_code={key:dict(method=name,sha256=value['code'][key]['sha256']) for key in scripts})
    except (OSError, ValueError) as error:
        raise ToolFeedbackError(str(error)) from error


def retrospective_tool(bench, terminal_result, *, method_feedback=False, probe_provenance=False, task_experiences=False, task_origin=None):
    def save(summary, reusable, method_feedback=None, walkthrough=None, task_memory=None, family_updates=None):
        receipt = bench.root.parent/'CASE_RETROSPECTIVE.json'
        terminal=terminal_result()
        if not terminal or terminal.get('state')!='ready':
            raise ToolFeedbackError('First select the whole action in this same role. Continue in the same program to record your retrospective.')
        if receipt.is_file():
            return json.loads(receipt.read_bytes())
        if not summary.strip():
            raise ToolFeedbackError('Summarize what changed the outcome and what belongs only to this case.')
        root = project_skill_root()
        promotions = []
        for row in reusable:
            if root is None:
                raise ToolFeedbackError('This runtime has no installed project Skill library.')
            try:
                promotions.append(_publish(root, bench, row))
            except (OSError, ValueError) as error:
                raise ToolFeedbackError(str(error)) from error
        value = dict(status='recorded', summary=summary, skills=promotions)
        if method_feedback:
            value['method_feedback']=method_feedback
        if task_experiences:
            from .task_experience import root_path, publish_case, publish_guide, publish_task_code, canonical, digest
            home=root_path()
            origin=dict(task_origin or {},owner_session=str(bench.root.parent),terminal_sha256=digest(canonical(terminal)),author='original_stage_owner')
            if walkthrough is not None:
                path=receipt.with_name('CASE_WALKTHROUGH.json')
                dump(path,dict(schema='dex-case-walkthrough-v1',**walkthrough))
                value['walkthrough']={'path':str(path),'sha256':file_hash(path)}
            if task_memory is not None:
                try:
                    if walkthrough is None:raise ValueError('Choose the same case walkthrough for task memory')
                    ids=[];failures=[]
                    for job in task_memory.get('code_jobs',[]):
                        try:
                            req,scripts,jrec=bench.reviewed_command(job)
                            res=json.loads((bench.job(job)/'RESULT.json').read_bytes())
                            code=publish_task_code(home,source_id=origin.get('source_id') or origin['owner_session'],job=job,request=req,receipt=jrec,scripts=scripts,result=res)
                            ids.append(code['id'])
                        except (OSError,ValueError,KeyError,TypeError) as error:failures.append(dict(job=job,error=str(error)))
                    if ids:origin['task_code_ids']=ids
                    if failures:value['task_code_errors']=failures
                    value['task_experience']=publish_case(home,task=task_memory,walkthrough=walkthrough,summary=summary,skills=promotions,origin=origin)
                except (OSError,ValueError,KeyError,TypeError) as error:value['task_experience_write_error']=str(error)
            if family_updates:
                guides=[];errors=[];known_methods=None
                for guide in family_updates:
                    try:
                        if known_methods is None:known_methods=promotion_methods()
                        guides.append(publish_guide(home,guide,current_case=(value.get('task_experience') or {}).get('id'),known_methods=known_methods,origin=origin))
                    except (OSError,ValueError,KeyError,TypeError) as error:errors.append(dict(title=guide.get('title'),error=str(error)))
                if guides:value['task_guides']=guides
                if errors:value['task_guide_write_errors']=errors
        dump(receipt, value)
        return value

    field = dict(type='string', minLength=1, maxLength=8000)
    row = dict(type='object', additionalProperties=False, properties=dict(
        name=dict(type='string',pattern='^[a-z][a-z0-9-]{1,54}$'), job=dict(type='string',pattern='^[a-f0-9]{24}$'),
        applicability=field, method=field, recheck=field))
    row['required'] = list(row['properties'])
    if probe_provenance:
        digest = dict(type='string',pattern='^[a-f0-9]{64}$')
        row['properties']['probe'] = dict(type='object',additionalProperties=False,
            required=['preflight_id','probe_id','phase_id','object_id'],
            properties=dict(preflight_id=digest,probe_id=digest,
                phase_id=dict(type='string',minLength=1,maxLength=120),
                object_id=dict(type='string',minLength=1,maxLength=120)))
        row['required'].remove('job')
        row['oneOf']=[dict(required=['job']),dict(required=['probe'])]
    experience_fields={}
    if task_experiences:
        from .task_experience import schema
        task,guide=schema()
        experience_fields=dict(walkthrough=dict(type='object',additionalProperties=False,
            required=['problem','obstacles_and_attempts','resolution','remaining_limits','evidence'],
            properties=dict(problem=field,obstacles_and_attempts=dict(type='array',maxItems=12,items=field),resolution=field,remaining_limits=field,evidence=dict(type='array',maxItems=20,items=field))),
            task_memory=task,family_updates=dict(type='array',maxItems=4,items=guide))
    return Tool('record_case_retrospective',
        'After selecting the accepted action, record the decisive experiment and local limitations. '
        'Name the methods that changed your decision and the measured evidence, including useful counterexamples. '
        'For each generally useful tested diagnostic, write the observable trigger in applicability, a positive reusable procedure '
        'in method, and a counterexample plus the observation that distinguishes it in recheck. Use object, hand, material and phase roles; '
        'leave episode-specific offsets, IDs and timestamps in the source receipt. Use reusable=[] when nothing transfers.'
        + (' Also record walkthrough and task_memory with exact tested construction, failures, fast_path and canonical multi-facet tags; code_jobs are verified workbench scripts. Use family_updates only when an explicit scoped improvement replaces earlier guidance; a genuinely new scenario remains a new case/guide. See library-protocol.md.' if task_experiences else ''),
        save, dict(type='object', additionalProperties=False, required=['summary','reusable'],
                   properties=dict(summary=field, reusable=dict(type='array',maxItems=6,items=row),
                       **experience_fields, **({'method_feedback':dict(type='array',maxItems=8,items=dict(type='object',
                            required=['method','effect','evidence'],additionalProperties=False,properties=dict(
                                method=dict(type='string',maxLength=160),effect=dict(enum=['useful','misleading','wrong','not_applicable']),
                                evidence=dict(type='string',maxLength=740))))} if method_feedback else {}))), dict(type='object'))


def _publish(root, bench, row):
    if not all(row[key].strip() for key in ('applicability','method','recheck')):
        raise ToolFeedbackError('Explain the applicability, procedure and cross-case validation.')
    native_root = bench.root.parent.parents[1]
    accepted = native_root/'operation_cycle/CYCLE_STATE.json'
    files={}
    if 'probe' in row:
        from .operation_control_probe_view import sealed_probe
        ref=row['probe']
        preflight_path=native_root/'operation_cycle/preflight'/ref['preflight_id']/'PREFLIGHT.json'
        pf=json.loads(preflight_path.read_bytes())
        result,seal=sealed_probe(pf,ref['phase_id'],ref['probe_id'])
        if pf['id']!=ref['preflight_id'] or result['target']!=ref['object_id']:
            raise ValueError('Choose a measured probe for that object in this case.')
        scripts={}; job=dict(code={},probe=dict(ref,result_sha256=seal['sha256']))
        request=dict(timeout_s=0,argv=[],declared_outputs=[])
        files['SOURCE_PROBE_COMPLETION.json']=Path(seal['path']).with_name('completed.json')
    else:
        request,scripts,job=bench.reviewed_command(row['job'])
        source=bench.job(row['job'])
        files=dict(SOURCE_REQUEST=source/'REQUEST.json', SOURCE_RESULT=source/'RESULT.json')
        if file_hash(files['SOURCE_REQUEST'])!=job['request_sha256'] or file_hash(files['SOURCE_RESULT'])!=job['result_sha256']:
            raise ValueError('The original workbench receipt changed while preserving the method.')
        files={key+'.json':value for key,value in files.items()}
    origin = dict(stage='reference.native_operation',case_input_sha256=file_hash(native_root/'NATIVE_DYNAMICS_INPUT.json'),
                  selected_state_sha256=file_hash(accepted), **job)
    readme = ('---\nname: '+row['name']+'\ndescription: '+json.dumps(row['applicability'], ensure_ascii=False)
              +'\n---\n\n'+row['method']+'\n\n## Recheck\n\n'+row['recheck']
              +'\n\nUse the current case mounts. Confirm results against the active replay and source evidence.\n')
    value = dict(schema='dex-workbench-skill-v1', name=row['name'], applicability=row['applicability'],
                 recheck=row['recheck'], code=job['code'], source_job=origin, timeout_s=request['timeout_s'],
                 example_argv=request['argv'], declared_outputs=request.get('declared_outputs', []),
                 skill_sha256=hashlib.sha256(readme.encode()).hexdigest())
    fingerprint = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]
    value['id'] = row['name']+'-'+fingerprint
    root.mkdir(parents=True, exist_ok=True)
    destination = root/value['id']
    with TemporaryDirectory(dir=bench.root) as pending:
        staged = Path(pending)/value['id']
        staged.mkdir()
        atomic_text(staged/'SKILL.md', readme)
        for name, original in scripts.items():
            target = relative_path(staged/'scripts',name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original,target)
        for name, original in files.items():
            target=staged/name
            identity=file_hash(original)
            shutil.copyfile(original,target)
            if file_hash(target)!=identity:
                raise ToolFeedbackError('Source evidence changed while preserving the method.')
        _promotion_files(staged,value)
        dump(staged/'PROVENANCE.json', value)
        if not destination.exists():
            try:
                staged.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
    if json.loads((destination/'PROVENANCE.json').read_bytes()) != value:
        raise ToolFeedbackError('An existing reusable Skill has different provenance.')
    _promotion_files(destination,value)
    return dict(name='workbench:'+value['id'], skill_sha256=value['skill_sha256'], code=value['code'])
