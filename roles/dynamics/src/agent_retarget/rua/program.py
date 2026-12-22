"""Host-owned stage tools, JSON contracts and isolated generated-program runs."""
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import time

import jsonschema

from .program_worker import BUILTINS, TOOL_DISPATCH, validate_program
from agent_retarget.rgbd.visual_evidence import write, digest


current_tool_call = ContextVar('current_tool_call', default=None)
# Private execution budget only; no new tool, agent state or receipt field.
current_program_deadline = ContextVar('current_program_deadline', default=None)


def record_tool_time(phase, seconds):
    call = current_tool_call.get()
    if call is not None:
        timings = call['timing_s']
        timings[phase] = timings.get(phase, 0) + seconds


def record_dispatch(provider, key):
    call = current_tool_call.get()
    if call is not None and key:
        call.setdefault('dispatches', []).append(dict(provider=provider, exact_input=key))


class ToolFeedbackError(ValueError):
    """Provider-declared public feedback; never include private paths or secrets."""


# Only these exact, static Workbench hints identify the public log.
# Other messages (including appended text) keep the full path filter.
PUBLIC_JOB_LOG_HINTS = (
    'This job has no completed result. Check its status or /job/output.log.',
    'Choose an exact sealed_artifacts path on the same job. Use /job/output.log for stdout.',
)


def public_tool_feedback(error):
    import re
    message = str(error)
    if type(error) is ToolFeedbackError and message in PUBLIC_JOB_LOG_HINTS:
        return message
    message = re.sub(r'(?<![\w])/[A-Za-z0-9_.~-]+[^\s]*', '<private-artifact>', message)
    return re.sub(r'[A-Za-z]:\\[^\s]+', '<private-artifact>', message)


class InfrastructureToolError(RuntimeError):
    """Host execution is unavailable; another model answer cannot repair it."""


class ProgramArtifactError(RuntimeError):
    """Host evidence failure, not a request to generate another program.

    The actual program/tool outcome remains available even if its archive could
    not be sealed. Stage sessions already treat raised host errors as terminal
    infrastructure failures instead of feeding them back for another model call.
    """

    def __init__(self, message, result):
        super().__init__(message)
        self.result = result


def _check_inputs(output, identities):
    """Recheck immutable receipts; retry one failed read, never changed bytes."""
    checks = {}
    for name, expected in identities.items():
        row = dict(expected_sha256=expected, read_errors=[])
        for attempt in range(2):
            try:
                observed = digest(output/name)
            except OSError as exc:
                row['read_errors'].append(type(exc).__name__)
                if attempt == 1:
                    row['status'] = 'unavailable'
            else:
                row.update(observed_sha256=observed,
                           status='verified' if observed == expected else 'changed')
                break
        checks[name] = row
    return dict(verified=all(row['status'] == 'verified' for row in checks.values()),
                inputs=checks, read_retry_limit=1)


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    function: object
    arguments: dict
    returns: dict

    def public(self):
        return dict(name=self.name, description=self.description,
                    arguments=self.arguments, returns=self.returns)

    @classmethod
    def from_callable(cls, name, description, function, arguments, returns):
        """Generate callable parameter names/required fields; retain domain constraints."""
        signature=inspect.signature(function)
        props=arguments.get('properties',{})
        parameters=signature.parameters
        if not any(p.kind==p.VAR_KEYWORD for p in parameters.values()):
            unknown=set(props)-set(parameters)
            if unknown:raise ValueError(f'{name}: schema names not callable: {sorted(unknown)}')
        schema=deepcopy(arguments)
        mandatory=[k for k,p in parameters.items() if p.default is p.empty and p.kind in (p.POSITIONAL_OR_KEYWORD,p.KEYWORD_ONLY)]
        absent=set(mandatory)-set(props)
        if absent:raise ValueError(f'{name}: required callable arguments not declared: {sorted(absent)}')
        schema['required']=list(dict.fromkeys([*schema.get('required',()),*mandatory]))
        return cls(name,description,function,schema,returns)

    def canonical_call(self, args, kwargs):
        if len(args) != 1 or kwargs or not isinstance(args[0], dict):
            return args, kwargs
        signature = inspect.signature(self.function)
        fields = self.arguments.get('properties', {})
        proposed = args[0]
        if not proposed.keys() <= fields.keys():
            return args, kwargs
        try:
            keyword_call = signature.bind(**proposed)
        except TypeError:
            return args, kwargs
        try:
            positional = signature.bind(*args)
        except TypeError:
            return [], proposed
        # A single positional object can be a real payload (query, plan, etc.)
        # or a decoded wire argument object. Prefer the original payload if the
        # declared field admits it; otherwise use the admitted keyword shape.
        field = next(iter(positional.arguments))
        if field in fields and not jsonschema.Draft202012Validator(fields[field]).is_valid(proposed):
            if (field in keyword_call.arguments or not proposed
                    or field not in self.arguments.get('required', ())):
                return [], proposed
        return args, kwargs

    def invoke(self, args, kwargs):
        args, kwargs = self.canonical_call(args, kwargs)
        signature = inspect.signature(self.function)
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError as exc:
            names = ', '.join(signature.parameters)
            if str(exc).startswith('missing a required argument:'):
                raise ToolFeedbackError(f'{self.name}: {exc}. Parameters: {names}.') from exc
            raise ToolFeedbackError(f'{self.name} rejected its argument list. Call with the declared keyword names: {names or "(none)"}.') from exc
        supplied = set(bound.arguments)
        bound.apply_defaults()
        try:
            validated = supplied.union(self.arguments.get('required', ()))
            arguments = {key: list(value) if key not in supplied and isinstance(value, tuple) else value
                         for key, value in bound.arguments.items() if key in validated}
            if self.name in ('prepare_operation_trial', 'inspect_operation_material'):
                from .native_operation_plan_schema import static_issues
                errors = jsonschema.Draft202012Validator(self.arguments).iter_errors(arguments)
                issues = static_issues(errors)
                if issues:
                    raise ToolFeedbackError(self.name + ' static errors: ' + ' | '.join(issues))
            else:
                jsonschema.validate(arguments, self.arguments)
        except jsonschema.ValidationError as exc:
            while exc.validator in {'anyOf', 'oneOf'}:
                nested = [error for error in exc.context
                          if len(error.absolute_path) > len(exc.absolute_path)]
                if not nested:
                    break
                exc = max(nested, key=lambda error: len(error.absolute_path))

            from .history import history_argument_hint
            if hint := history_argument_hint(exc.instance):
                raise ToolFeedbackError(f'{self.name}: {hint}') from exc

            def location_piece(value):
                if type(value) is int:
                    return f'[{value}]'
                return '.'+value if value.isidentifier() else '.[field]'

            location='arguments'+''.join(map(location_piece,exc.absolute_path))
            details=''
            if exc.validator=='required' and isinstance(exc.instance,dict):
                missing=sorted(set(exc.validator_value)-exc.instance.keys())
                details=' Missing required fields: '+', '.join(missing)+'.'
            elif exc.validator == 'additionalProperties' and isinstance(exc.instance, dict):
                allowed = sorted(exc.schema.get('properties', {}))
                if allowed and not exc.schema.get('patternProperties'):
                    details = ' Allowed fields: ' + ', '.join(allowed) + '.'
            elif (self.name == 'run_case_command' and exc.validator == 'maxLength'
                  and list(exc.absolute_path) == ['argv', 2]
                  and arguments.get('argv', [])[:2] == ['python', '-c']):
                details = (f' Each argument is limited to {exc.validator_value} characters. '
                           'Save this Python source with write_case_file, then invoke '
                           "argv=['python', '/code/diagnose.py'] and include diagnose.py in code_files. "
                           'Keep the same input_handles, phase_id and declared_outputs.')
            elif exc.validator in {'minItems','maxItems','minimum','maximum','minLength','maxLength'}:
                details=f' Required limit: {exc.validator_value}.'
            elif exc.validator=='type':
                details=f' Expected type: {exc.validator_value}.'
            elif exc.validator=='pattern':
                details=f' Expected identifier format: {exc.validator_value}. Resolve the current handle in the stage inventory.'
            elif exc.validator in {'enum','const'}:
                expected = json.dumps(exc.validator_value,separators=(',',':'))
                if len(expected)<=480:
                    details=f' Allowed values: {expected}.' if exc.validator=='enum' else f' Required value: {expected}.'
            elif exc.validator in {'anyOf', 'oneOf'} and isinstance(exc.instance, dict):
                object_branches = [
                    branch for branch in exc.validator_value if branch.get('type') == 'object'
                ]
                if len(object_branches) == 1:
                    branch = object_branches[0]
                    fields = {
                        key: {k: v for k, v in branch.get('properties', {}).get(key, {}).items()
                              if k in {'type', 'enum', 'const'}}
                        for key in branch.get('required', ())
                    }
                    if fields:
                        contract = json.dumps(fields, separators=(',', ':'))
                        if len(contract) <= 480:
                            details = f' Object branch required fields: {contract}.'
            raise ToolFeedbackError(f'{self.name} {location} failed schema check {exc.validator}.'
                                    f'{details} Use the declared argument schema.') from exc
        value = self.function(*bound.args, **bound.kwargs)
        jsonschema.validate(value, self.returns)
        # No simulator, file or provider object can be returned to the worker.
        return json.loads(json.dumps(value, allow_nan=False))


def execute(source, context, tools, output, *, output_schema, wall_s=60, cpu_s=15,
            memory_bytes=512*1024*1024, max_tool_calls=16):
    """Execute one program, returning real tool feedback and an attributed result.

    Stage providers enforce their own numerical budgets and mutation contracts.
    This runner never rolls back successful tool calls after a later program
    error, and never interprets a program's success as physical/task success.
    """
    if wall_s <= 0 or cpu_s < 1 or memory_bytes < 64*1024*1024 or max_tool_calls < 1:
        raise ValueError('Positive host execution limits required')
    registry = {t.name: t for t in tools}
    if len(registry) != len(tools) or any(not n.isidentifier() or n.startswith('_') or n in set(BUILTINS)|{'run','math',TOOL_DISPATCH} for n in registry):
        raise ValueError('Tools need unique public names distinct from program builtins')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output/'program.py').write_text(source)
    write(output/'CONTEXT.json', context)
    from . import tool_snapshot
    public_tools = [t.public() for t in tools]
    shared_tools = tool_snapshot.snapshot(output, public_tools)
    write(output/'OUTPUT_CONTRACT.json', output_schema)
    # Bind the bytes before any potentially hours-long numerical tool call.
    # The existing policy receipt makes the input identity durable without
    # depending on a successful end-of-program archive.
    identities = {name:digest(output/name) for name in
                  ('program.py', 'CONTEXT.json', 'TOOLS.json', 'OUTPUT_CONTRACT.json')}
    if shared_tools is not None and identities['TOOLS.json'] != shared_tools:
        # A changed source is not an input for this round. Replace only this new file.
        write(output/'TOOLS.json', public_tools)
        identities['TOOLS.json'] = digest(output/'TOOLS.json')
        if identities['TOOLS.json'] != shared_tools:
            raise ValueError('Tool table changed while preparing the program')
    del public_tools
    limits = dict(wall_s=wall_s, cpu_s=cpu_s, memory_bytes=memory_bytes, max_tool_calls=max_tool_calls)
    write(output/'EXECUTION_POLICY.json', dict(limits=limits, process_environment='empty except LANG',
        python_isolated_mode=True, os_sandbox=False, mutations='Only through host-registered tools',
        input_sha256=identities))
    identities['EXECUTION_POLICY.json'] = digest(output/'EXECUTION_POLICY.json')
    start = time.monotonic()
    trace = []
    physics_wait_s = 0.0
    result = dict(ok=False, value=None, error=None, task_success=None)
    proc = None
    try:
        validate_program(source, registry)
        # Force serialization before starting: worker receives no live host object.
        request = json.dumps(dict(source=source, context=context, tool_names=list(registry), limits=limits), allow_nan=False)
        cwd = output/'worker'; cwd.mkdir()
        with (output/'stderr.txt').open('w') as errors:
            proc = subprocess.Popen([sys.executable, '-I', '-B', str(Path(__file__).with_name('program_worker.py'))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, cwd=cwd,
                env={'LANG':'C.UTF-8'}, start_new_session=True)
            def reply(value):
                proc.stdin.write((json.dumps(value, allow_nan=False)+'\n').encode())
                proc.stdin.flush()
            proc.stdin.write((request+'\n').encode()); proc.stdin.flush()
            pending = b''; finished = False
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                while not finished:
                    remaining = wall_s+physics_wait_s-(time.monotonic()-start)
                    if remaining <= 0 or not selector.select(remaining):
                        raise TimeoutError('Generated program exceeded host wall-clock limit')
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    if not chunk:
                        raise RuntimeError('Program worker exited without a final result')
                    pending += chunk
                    if len(pending) > 4*1024*1024:
                        raise ValueError('Program RPC message exceeds boundary')
                    while b'\n' in pending:
                        line, pending = pending.split(b'\n',1)
                        message = json.loads(line)
                        if message['kind'] == 'result':
                            if message['ok']:
                                jsonschema.validate(message['value'], output_schema)
                                result.update(ok=True, value=message['value'])
                            else:
                                result['error'] = message['error']
                            finished = True
                            break
                        if message['kind'] != 'tool' or message['name'] not in registry:
                            raise ValueError('Unregistered worker request')
                        if len(trace) >= max_tool_calls:
                            raise ValueError('Host tool-call budget exhausted')
                        call_start = time.monotonic()
                        tool = registry[message['name']]
                        args, kwargs = tool.canonical_call(message['args'], message['kwargs'])
                        entry = dict(name=message['name'], args=deepcopy(args), kwargs=deepcopy(kwargs))
                        if (args, kwargs) != (message['args'], message['kwargs']):
                            entry['authored_arguments'] = dict(args=deepcopy(message['args']), kwargs=deepcopy(message['kwargs']))
                        entry['call_id'] = sha256(f'{output.resolve()}\0{len(trace)}'.encode()).hexdigest()
                        write(output/'TOOL_INTENT.json', dict(index=len(trace), tool=entry,
                              program_sha256=identities['program.py']))
                        entry['timing_s'] = {}
                        token = current_tool_call.set(entry)
                        upstream_deadline = current_program_deadline.get()
                        deadline = start + wall_s + physics_wait_s
                        budget_token = current_program_deadline.set(
                            min(deadline, upstream_deadline) if upstream_deadline is not None else deadline)
                        try:
                            invoked = time.monotonic()
                            value = tool.invoke(args, kwargs)
                            elapsed = time.monotonic() - invoked
                            # Only completed native physics can suspend the outer worker
                            # clock. No change to solver, workbench or nested deadlines.
                            if upstream_deadline is None and isinstance(value, dict) and (
                                (tool.name == 'run_operation_trial' and value.get('completed_replay') is True)
                                or (tool.name == 'run_operation_draft_diagnostic'
                                    and type(value.get('new_solver_microsteps')) is int
                                    and value['new_solver_microsteps'] > 0)
                                or (tool.name == 'probe_operation_control_window'
                                    and type(value.get('simulated_microsteps_this_call')) is int
                                    and value['simulated_microsteps_this_call'] > 0)
                            ):
                                physics_wait_s += elapsed
                            feedback = dict(ok=True, value=deepcopy(value))
                        except (ProgramArtifactError,InfrastructureToolError) as exc:
                            # Library procedures reuse this executor. A nested
                            # host archive failure is not a catchable action
                            # rejection and must not trigger another solve.
                            entry.update(feedback=dict(ok=False, error=('Host execution is unavailable' if isinstance(exc,InfrastructureToolError) else 'Host program evidence could not be sealed')),
                                         wall_s=time.monotonic()-call_start)
                            trace.append(entry)
                            write(output/'TOOL_TRACE.json', trace)
                            raise
                        except Exception as exc:
                            # Private provider errors remain in host logs; no raw
                            # traceback/path/evaluator detail enters model context.
                            (output/f'tool_error_{len(trace):03d}.txt').write_text(f'{type(exc).__name__}: {exc}')
                            if (os.environ.get('DEX_RUA_STOP_ON_INFRASTRUCTURE') == '1'
                                    and isinstance(exc, (OSError, ImportError))):
                                entry.update(feedback=dict(ok=False, error='Host execution is unavailable'),
                                             wall_s=time.monotonic()-call_start)
                                trace.append(entry)
                                write(output/'TOOL_TRACE.json', trace)
                                raise InfrastructureToolError('Repair the host dependency recorded for this tool call') from exc
                            if isinstance(exc, ToolFeedbackError):
                                # A slash in a domain term (RGB/Depth, joint/actuator)
                                # is not a filesystem capability. Explicit public
                                # feedback still cannot expose absolute host paths.
                                safe = public_tool_feedback(exc)
                            else:
                                safe = str(exc) if isinstance(exc, (ValueError, TypeError)) and '/' not in str(exc) and '\\' not in str(exc) else 'Provider failed; host diagnostic recorded'
                            feedback = dict(ok=False, error=f'{type(exc).__name__}: {safe}')
                        finally:
                            current_program_deadline.reset(budget_token)
                            current_tool_call.reset(token)
                        entry.update(feedback=feedback, wall_s=time.monotonic()-call_start)
                        trace.append(entry); write(output/'TOOL_TRACE.json', trace)
                        reply(feedback)
            proc.stdin.close()
            proc.wait(timeout=max(.1, wall_s+physics_wait_s-(time.monotonic()-start)))
            if proc.returncode != 0:
                raise RuntimeError(f'Worker terminated with return code {proc.returncode}')
    except (ProgramArtifactError,InfrastructureToolError) as exc:
        result.update(ok=False, value=None, error=('InfrastructureToolError: host tool execution unavailable' if isinstance(exc,InfrastructureToolError) else 'ProgramArtifactError: nested program evidence could not be sealed'))
        raise
    except Exception as exc:
        result.update(ok=False, value=None, error=f'{type(exc).__name__}: {exc}')
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.kill(); proc.wait()
            if proc.stdin and not proc.stdin.closed: proc.stdin.close()
            if proc.stdout: proc.stdout.close()
        result.update(returncode=None if proc is None else proc.returncode,
                      wall_s=time.monotonic()-start, tool_calls=trace,
                      program_sha256=identities['program.py'],
                      context_sha256=identities['CONTEXT.json'],
                      output_contract_sha256=identities['OUTPUT_CONTRACT.json'],
                      tools_sha256=identities['TOOLS.json'],
                      execution_policy_sha256=identities['EXECUTION_POLICY.json'],
                      numerical_budget_authority='Host stage providers', os_sandbox=False)
        integrity = _check_inputs(output, identities)
        result['artifact_integrity'] = integrity
        if not integrity['verified']:
            # Keep the completed numerical feedback and program return distinct
            # from an unsealed archive; never turn this into a fresh model round.
            result['program_outcome'] = {key:result[key] for key in ('ok', 'value', 'error')}
            result.update(ok=False, value=None,
                          error='ProgramArtifactError: immutable program evidence changed or remains unreadable')
        try:
            write(output/'RESULT.json', result)
        except OSError as exc:
            result.setdefault('program_outcome', {key:result[key] for key in ('ok', 'value', 'error')})
            result.update(ok=False, value=None,
                          error='ProgramArtifactError: could not persist the program result',
                          archive_error=type(exc).__name__)
            raise ProgramArtifactError(result['error'], result) from exc
        if not integrity['verified']:
            raise ProgramArtifactError(result['error'], result)
    tool_snapshot.committed(output, identities['TOOLS.json'])
    return result
