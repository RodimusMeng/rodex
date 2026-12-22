"""Content-bound program bundles; only the host can promote RSI candidates.

Programs, application conditions and dependency names are public. Development
traces, scores, host paths and agent histories are not task-stage context.
"""
from pathlib import Path
import hashlib
import json
import time

from agent_retarget.rgbd.visual_evidence import digest, write


ROLES = ('reference', 'retarget', 'recovery')
REFERENCE_SKILLS = {
    'ground-reference-events': 'Establish source-clock action checkpoints and evidence needs.',
    'build-calibrated-rgbd': 'Check same-stream depth, source frames and camera calibration.',
    'establish-coarse-motion-reference': 'Preserve and inspect the first consistent source trajectory.',
    'plan-contact-observation': 'Choose useful source and current-candidate views for a contact question.',
    'inspect-and-repair-held-contact': 'Review coupled hand–object contact, support and perspective.',
    'review-functional-face-contact': 'Check a named target surface, actual load direction, operation and withdrawal.',
}


def guidance(role, output, *, on_demand=False):
    """Snapshot the actual library entry, separate from capabilities/contracts."""
    if role not in (*ROLES,'rsi'):
        raise ValueError('Unknown library role')
    library=Path(__file__).resolve().parents[3]/'library'
    if on_demand:
        value=dict(role=role,delivery='on_demand',reader='read_operation_method',skills=[
            dict(name=name, when=when, sha256=digest(library/'skills'/name/'SKILL.md'))
            for name,when in REFERENCE_SKILLS.items()])
        # The session already injects the current constitution separately.
        return _bind_guidance(output,value)
    source=library/'AGENTS.md'
    text=source.read_text()
    if not text.strip() or len(text.encode())>24000:
        raise ValueError('Library entry must be a bounded nonempty guide')
    value=dict(role=role,text=text,sha256=digest(source),
        authority='Library usage guidance only; host tool permissions and output contracts remain separate')
    if role in ('rsi','reference'):
        names=['learn-reusable-pipelines'] if role=='rsi' else REFERENCE_SKILLS
        value['skills']=[]
        for skill_name in names:
            skill=source.parent/'skills'/skill_name/'SKILL.md'
            body=skill.read_text()
            if not body.strip():
                raise ValueError('RSI workflow guidance must be nonempty')
            encoded=body.encode()
            entry=dict(name=skill_name,text=body,sha256=digest(skill))
            if len(encoded)>16000:
                preview=encoded[:16000].decode(errors='ignore')
                if '\n' in preview:
                    preview=preview.rsplit('\n',1)[0]+'\n'
                entry.update(text=preview, excerpt=True, next_line=preview.count('\n')+1)
            value['skills'].append(entry)
    return _bind_guidance(output,value)


def _bind_guidance(output,value):
    target=Path(output)/'LIBRARY_GUIDANCE.json'
    if target.exists():
        if json.loads(target.read_text())!=value:
            raise ValueError('A session cannot silently change its library entry')
    else:write(target,value)
    return value


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def validate_entry(entry):
    required = {'name', 'role', 'kind', 'program', 'explanation', 'conditions', 'dependencies'}
    if set(entry) != required or entry['role'] not in ROLES:
        raise ValueError('Explicit program responsibility and closed public fields required')
    if entry['kind'] not in ('selector', 'skill', 'procedure'):
        raise ValueError('Unsupported executable program kind')
    if entry['role'] == 'reference' and entry['kind'] != 'procedure':
        raise ValueError('Reference experience is a tool-using procedure')
    for key in ('name', 'program', 'explanation', 'conditions'):
        if not isinstance(entry[key], str) or not entry[key].strip():
            raise ValueError('Missing program field: '+key)
    if not isinstance(entry['dependencies'], list) or any(
            not isinstance(x, str) or not x for x in entry['dependencies']):
        raise ValueError('Dependency names must be explicit')
    # Procedures are checked against the actual stage tool registry on use.
    if entry['kind'] != 'procedure':
        from .program_worker import validate_program
        validate_program(entry['program'], ())


def materialize(entries, output, *, parent=None, status='candidate', evidence=None):
    """Merge named revisions with the exact parent, preserving unmodified skills."""
    if status not in ('candidate', 'released'):
        raise ValueError('Invalid bundle status')
    prior = load(parent, allow_candidate=True) if parent else None
    merged = {} if prior is None else {(e['role'], e['name']): e for e in prior['entries']}
    names = set()
    for entry in entries:
        validate_entry(entry)
        key = (entry['role'], entry['name'])
        if key in names:
            raise ValueError('Ambiguous duplicate program revision')
        names.add(key); merged[key] = entry
    values = [merged[k] for k in sorted(merged)]
    for entry in values:
        available = {e['name'] for e in values if e['role'] == entry['role']}
        if not set(entry['dependencies']) <= available:
            raise ValueError('Program dependency missing from merged bundle')
    visited, visiting = set(), set()
    def visit(key):
        if key in visiting:
            raise ValueError('Cyclic program dependency')
        if key in visited:
            return
        visiting.add(key)
        for name in merged[key]['dependencies']:
            visit((key[0], name))
        visiting.remove(key); visited.add(key)
    for key in merged:
        visit(key)
    if status == 'released' and values:
        if not evidence:
            raise ValueError('A nonempty release needs host full-task validation evidence')
        gate = json.loads(Path(evidence).read_text())
        if gate.get('accepted') is not True or gate.get('candidate_content_sha256') != fingerprint(values):
            raise ValueError('Full-task validation does not admit this exact merged bundle')
        _verify_gate(gate)
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    record = dict(schema='dex-rua-experience-v1', status=status, entries=values,
        content_sha256=fingerprint(values), parent_sha256=digest(parent) if parent else None,
        validation=str(Path(evidence).resolve()) if evidence else None,
        validation_sha256=digest(evidence) if evidence else None)
    write(output/'EXPERIENCE.json', record)
    return output/'EXPERIENCE.json'


def load(path, *, allow_candidate=False):
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    if value.get('schema') != 'dex-rua-experience-v1':
        raise ValueError('Unknown experience bundle')
    if value['status'] != 'released' and not (allow_candidate and value['status'] == 'candidate'):
        raise ValueError('An unpromoted candidate is restricted to declared development runs')
    for entry in value['entries']:
        validate_entry(entry)
    if value['content_sha256'] != fingerprint(value['entries']):
        raise ValueError('Frozen experience content changed')
    if value['status'] == 'released' and value['entries']:
        if digest(value['validation']) != value['validation_sha256']:
            raise ValueError('Experience validation changed')
        gate = json.loads(Path(value['validation']).read_text())
        if not gate['accepted'] or gate['candidate_content_sha256'] != value['content_sha256']:
            raise ValueError('Release is not backed by its actual merged-system validation')
        _verify_gate(gate)
    return value


def _verify_gate(gate):
    if (gate.get('merged_system_validated') is not True or gate.get('source_denominator',0) < 2
            or gate.get('final_test_used_for_revision') is not False or not gate.get('input_sha256')):
        raise ValueError('Promotion requires actual cross-task merged-system evidence')
    for name, signature in gate['input_sha256'].items():
        if digest(name) != signature:
            raise ValueError('Validation task evidence changed')
        row = json.loads(Path(name).read_text())
        for child, child_hash in row.get('input_sha256',{}).items():
            if digest(child) != child_hash:
                raise ValueError('Underlying validation task evidence changed')


def retrieve(path, role, output, *, development=False):
    if role not in ROLES:
        raise ValueError('Unknown stage responsibility')
    value = load(path, allow_candidate=development)
    entries = [e for e in value['entries'] if e['role'] == role]
    write(Path(output)/'EXPERIENCE_INPUT.json', dict(
        bundle_sha256=digest(path), content_sha256=value['content_sha256'],
        role=role, entries=entries, development_candidate=value['status'] == 'candidate'))
    return entries


def procedure_tool(entries, context, tools, output, *, wall_s):
    """Execute a frozen procedure via the existing isolated program worker.

    No imports/new executor; exactly the current stage's tools and numerical
    budgets. Procedures cannot call this wrapper recursively.
    """
    from .program import Tool, ToolFeedbackError, execute
    from .observe import obj
    procedures={e['name']:e for e in entries if e['kind']=='procedure'}
    if not procedures:
        return None
    registry=list(tools); calls=0
    def invoke(name, arguments, *, parent=None, deadline=None):
        nonlocal calls
        if name not in procedures or calls >= 4:
            raise ToolFeedbackError('Unknown frozen procedure or four-call procedure budget exhausted')
        if parent is not None and name not in procedures[parent]['dependencies']:
            raise ToolFeedbackError('Only this procedure\'s declared same-stage dependencies may be called')
        if deadline is None:deadline=time.monotonic()+wall_s
        remaining=deadline-time.monotonic()
        if remaining<=0:raise ToolFeedbackError('The shared frozen-procedure deadline is exhausted')
        path=Path(output)/f'call_{calls:03d}'; calls+=1
        current=list(registry)
        dependencies=[d for d in procedures[name]['dependencies'] if d in procedures]
        if dependencies:
            def dependency(name, arguments):
                return invoke(name,arguments,parent=procedure_name,deadline=deadline)
            procedure_name=name
            current.append(Tool('run_dependency','Execute an explicitly declared frozen procedure with the current stage tools. Calls and deadline are shared with the caller; physics and tool budgets are unchanged.',
                dependency,obj(dict(name=dict(enum=dependencies),arguments=dict(type='object'))),dict(type='object')))
        result=execute(procedures[name]['program'],dict(context,arguments=arguments),current,path,
            output_schema=dict(type='object'),wall_s=remaining)
        write(path/'EXPERIENCE_CALL.json',dict(name=name,parent=parent,
            entry_sha256=fingerprint(procedures[name]),shared_call_budget=4,
            role=procedures[name]['role'],declared_dependencies=procedures[name]['dependencies']))
        # Host paths never become tool capabilities in generated code.
        return dict(ok=result['ok'],value=result['value'],error=result['error'],
                    name=name,task_success=None)
    def root(name, arguments):
        return invoke(name,arguments)
    return Tool('run_experience','Run an immutable procedure from this stage\'s frozen experience using its current real tools. Numerical/observation budgets remain shared. Tool errors and partial effects are retained; a procedure result is not a stage delivery.',
        root,obj(dict(name=dict(enum=list(procedures)),arguments=dict(type='object'))),dict(type='object'))
