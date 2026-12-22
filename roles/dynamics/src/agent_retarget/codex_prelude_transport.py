"""Fresh Codex CLI invocations as an opt-in RUA model transport."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import time
import sys

from .astra_client import AstraError

PROVIDER = 'codex_cli'
BASE_URL = 'codex://local'
CARD_RECEIVER = 'codex_app_server_stdio'
MODEL = os.environ.get('DEX_RUA_CODEX_MODEL', 'model-current')
if MODEL!='model-current': raise ValueError('Use the fixed model in this isolated bundle')
if MODEL not in {'model-prior', 'model-secondary', 'model-current'}:
    raise ValueError('Choose an explicitly supported Codex model')
ROUTE = (PROVIDER, BASE_URL, MODEL)
TARGET = dict(provider=PROVIDER, base_url=BASE_URL, model=MODEL, endpoint=None,
              protocol='codex_exec_jsonl', response_mode='json',
              accepted_response_models=[MODEL], fresh_context=True)


def private_dir(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700 or info.st_uid != os.getuid():
        raise ValueError('Codex profile and state must be private directories owned by the invoking user')
    return path


def parse_events(stdout):
    """Use only the completed turn and its final message; retain reported usage."""
    events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    threads = [event['thread_id'] for event in events if event.get('type') == 'thread.started']
    completed = [event for event in events if event.get('type') == 'turn.completed']
    messages = [event['item']['text'] for event in events
                if event.get('type') == 'item.completed'
                and event.get('item', {}).get('type') == 'agent_message']
    forbidden = {'command_execution', 'file_change', 'mcp_tool_call', 'web_search', 'collab_tool_call'}
    if any(event.get('item', {}).get('type') in forbidden for event in events):
        raise ValueError('Unexpected tool activity in the Codex inference turn')
    if len(threads) != 1 or len(completed) != 1 or not messages or not messages[-1].strip():
        raise ValueError('Codex did not return one complete turn and final answer')
    terminal = events.index(completed[0])
    for index, event in enumerate(events):
        kind = event.get('type')
        item = event.get('item') or {}
        if kind == 'turn.failed':
            raise ValueError('Codex reported an error in the inference turn')
        if kind == 'error' or item.get('type') == 'error':
            message = event.get('message') if kind == 'error' else item.get('message')
            if index >= terminal or not isinstance(message, str):
                raise ValueError('Codex reported an error in the inference turn')
            retrying = re.fullmatch(
                r'Reconnecting\.\.\. [1-9][0-9]*/[1-9][0-9]* \(stream disconnected before completion: .+\)', message)
            fallback_reason = message.removeprefix('Falling back from WebSockets to HTTPS transport. ')
            falling_back = (kind == 'item.completed' and fallback_reason != message and
                            (fallback_reason == "websocket request exceeds the peer's message size limit" or
                             re.fullmatch(r'stream disconnected before completion: Connection reset by peer \(os error (?:54|104)\)', fallback_reason)))
            if not retrying and not falling_back:
                raise ValueError('Codex reported an error in the inference turn')
            if not any(later.get('type') == 'item.completed' and
                       later.get('item', {}).get('type') == 'agent_message' and
                       later.get('item', {}).get('text', '').strip() for later in events[index+1:terminal]):
                raise ValueError('Codex transport warning has no subsequent completed model answer')
    usage = completed[0].get('usage')
    if isinstance(usage, dict) and all(type(usage.get(key)) is int and usage[key] >= 0
                                       for key in ('input_tokens', 'output_tokens')):
        usage = dict(usage, total_tokens=usage['input_tokens'] + usage['output_tokens'])
    return threads[0], messages[-1], usage


def isolated_command(root, workspace, binary, state):
    if sys.platform != 'linux':
        return [], workspace, binary, state
    bwrap = root/'bin/bwrap'
    if not bwrap.is_file() or not os.access(bwrap, os.X_OK):
        raise ValueError('Install the pinned bwrap executable before using the Linux transport')
    prefix = [str(bwrap), '--die-with-parent', '--unshare-pid',
              '--ro-bind', '/usr', '/usr', '--ro-bind-try', '/bin', '/bin',
              '--ro-bind-try', '/lib', '/lib', '--ro-bind-try', '/lib64', '/lib64',
              '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
              '--dir', '/tmp/codex-db', '--dir', '/tmp/codex-log']
    for path in ('/etc/ssl/certs', '/etc/resolv.conf', '/etc/hosts', '/etc/nsswitch.conf'):
        prefix += ['--ro-bind-try', path, path]
    prefix += ['--ro-bind', str(root/'bin'), '/runtime', '--ro-bind', str(workspace), '/input',
               '--bind', str(state), '/state', '--chdir', '/input']
    return prefix, Path('/input'), Path('/runtime/codex'), Path('/state')


def _recorded_call(command, prompt, workspace, environment, timeout, trace, provenance):
    """Keep the actual CLI events and timings even if the caller times out."""
    from .common import dump

    trace = Path(trace)
    trace.mkdir(mode=0o700, parents=True, exist_ok=False)
    stdout, stderr = trace/'stdout.jsonl', trace/'stderr.log'
    started = time.monotonic()
    dump(trace/'REQUEST.json', dict(model=MODEL, timeout_s=timeout,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
    timed_out = False
    with stdout.open('x') as out, stderr.open('x') as err:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=out, stderr=err, text=True,
                              cwd=workspace, env=environment, start_new_session=True) as process:
            try:
                process.communicate(prompt, timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    output = stdout.read_text()
    event_types = []
    for line in output.splitlines():
        try:
            event_types.append(json.loads(line).get('type'))
        except ValueError:
            continue
    record = dict(mode='codex_exec_jsonl', model=MODEL, returncode=process.returncode,
                  subprocess_wall_s=time.monotonic()-started, timed_out=timed_out,
                  events=event_types, stdout_bytes=stdout.stat().st_size, stderr_bytes=stderr.stat().st_size)
    provenance['transport'] = record
    dump(trace/'TRANSPORT.json', record)
    if timed_out and 'turn.completed' not in event_types:
        raise ValueError(f'Codex did not complete within the {timeout:g} second stage deadline')
    if process.returncode and not timed_out:
        raise ValueError(f'Codex CLI exited with status {process.returncode}')
    return output


def infer(profile, prompt, images=None, timeout=300, output_schema=None, *, before_dispatch=None, trace_dir=None):
    if trace_dir and Path(trace_dir).name.startswith('02_card_'):
        from .codex_card_stream import infer as receive_card
        if before_dispatch is not None:before_dispatch(dict(TARGET,protocol=CARD_RECEIVER))
        try:
            return receive_card(profile,prompt,images or [],output_schema,trace_dir,timeout or 600)
        except Exception as exc:
            # A transport failure is not a malformed author proposal. Never infer a retry here.
            raise AstraError('Codex author turn unsealed: '+str(exc)[:280], status='codex_cli_failed') from exc
    started = time.monotonic()
    provenance = dict(provider=PROVIDER, base_url=BASE_URL, model=MODEL, usage=None,
                      latency_s=0., http_request_started=None, request_target=dict(TARGET))
    try:
        root = private_dir(Path(profile).absolute())
        state = private_dir(root/'state')
        cli = private_dir(Path(__file__).resolve().parents[3]/'cli')
        auth = state/'auth.json'
        if not auth.is_file() or auth.is_symlink():
            raise ValueError('Expected an existing local Codex login')
        binary = (cli/'bin/codex').resolve(strict=True)
        if binary.parent != (cli/'bin').resolve() or not os.access(binary, os.X_OK):
            raise ValueError('Invalid pinned Codex CLI executable')
        if not isinstance(prompt, str) or not prompt.strip() or (timeout is not None and timeout <= 0):
            raise ValueError('Provide a nonempty prompt and, if configured, a positive timeout')
        if before_dispatch is not None:
            before_dispatch(dict(TARGET))
        with tempfile.TemporaryDirectory(prefix='dex-prelude-call-') as work:
            workspace = Path(work)
            state_dir = workspace/'private-state'
            state_dir.mkdir(mode=0o700)
            prefix, guest_work, guest_binary, auth_dir = isolated_command(cli, workspace, binary, state_dir)
            if not prefix:raise ValueError('The trial requires server isolation')
            prefix += ['--ro-bind', str(auth), str(auth_dir/'auth.json')]
            command = [*prefix, str(guest_binary), 'exec', '--ephemeral', '--ignore-user-config',
                       '--skip-git-repo-check', '--sandbox', 'read-only',
                       '--disable', 'shell_tool', '--disable', 'multi_agent',
                       '--disable', 'multi_agent_v2', '--disable', 'skill_search',
                       '--ignore-rules','--disable','memories','--disable','apps','--disable','plugins',
                       '-c', 'web_search="disabled"', '-c', 'forced_login_method="chatgpt"',
                       '-c', 'skills.include_instructions=false',
                       '-C', str(guest_work), '--model', MODEL, '--json']
            bindings = []
            for i, image in enumerate(images or []):
                source = Path(image)
                if source.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
                    raise ValueError('The Codex transport accepts only declared image attachments')
                copy = workspace/f'image-{i:03d}{source.suffix.lower()}'
                shutil.copyfile(source, copy)
                bindings.append(hashlib.sha256(copy.read_bytes()).hexdigest())
                command += ['--image', str(guest_work/copy.name)]
            if output_schema is not None:
                schema = workspace/'output-schema.json'
                schema.write_text(json.dumps(output_schema))
                command += ['--output-schema', str(guest_work/schema.name)]
            # Let the official CLI load its own device-auth session. No API key
            # or proxy environment from the host contract is inherited.
            environment = {k: os.environ[k] for k in ('PATH', 'LANG', 'LC_ALL', 'TERM', 'TZ') if k in os.environ}
            environment['CODEX_HOME'] = str(auth_dir)
            if prefix:
                environment['CODEX_SQLITE_HOME'] = '/tmp/codex-db'
                command += ['-c', 'log_dir="/tmp/codex-log"']
            if trace_dir is not None:
                output = _recorded_call([*command, '-'], prompt, workspace, environment, timeout,
                                        trace_dir, provenance)
            else:
                proc = subprocess.run([*command, '-'], input=prompt, cwd=workspace, env=environment,
                                      capture_output=True, text=True, timeout=timeout)
                if proc.returncode:
                    provenance['transport'] = dict(mode='codex_exec_jsonl', returncode=proc.returncode,
                                                   stdout_bytes=len(proc.stdout), stderr_bytes=len(proc.stderr))
                    raise ValueError(f'Codex CLI exited with status {proc.returncode}')
                output = proc.stdout
            thread, text, usage = parse_events(output)
        provenance.update(latency_s=time.monotonic()-started, usage=usage)
        raw = dict(provider=PROVIDER, model=MODEL, thread_id=thread, output_text=text,
                   usage=usage, image_sha256=bindings, fresh_context=True)
        return dict(provenance, text=text, raw_response=raw)
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        provenance['latency_s'] = time.monotonic()-started
        # The CLI can exit after sending an upstream request. The absence of a
        # usable turn never authorizes automatically resending this round.
        raise AstraError('Codex CLI inference failed: '+str(exc), status='codex_cli_failed',
                         provenance=provenance) from None
