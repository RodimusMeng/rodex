"""A private, append-only Codex thread for one frozen RUA stage."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from functools import partial

from .astra_client import AstraError
from .codex_prelude_transport import BASE_URL, MODEL, PROVIDER, TARGET, isolated_command, parse_events, private_dir
from .common import digest, dump


PROTOCOL = 'codex_exec_stage_thread_v1'
USAGE_FIELDS = ('input_tokens', 'cached_input_tokens', 'cache_write_input_tokens',
                'output_tokens', 'reasoning_output_tokens')


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def continuation_prompt(previous_public, current_public, index):
    """Append model-visible changes; keep the complete input in the host archive."""
    previous, current = previous_public['context'], current_public['context']
    for key in ('stage', 'tools', 'program_output_contract'):
        if previous_public[key] != current_public[key]:
            raise ValueError('Codex continuation cannot change its stage or tool contract')
    recent = next((row for row in reversed(current.get('previous_rounds', []))
                   if row.get('round') == index - 1), None)
    if recent is None:
        raise ValueError('Codex continuation requires the immediately preceding committed program')
    update = {
        'logical_round': index,
        'changed_context': {key: value for key, value in current.items()
                            if key != 'previous_rounds' and (key not in previous or previous[key] != value)},
        'cleared_fields': sorted(previous.keys() - current.keys() - {'previous_rounds'}),
        'last_committed_program': recent,
    }
    return (
        'Continue the same stage and tool contract. Replace the named current fields with these values; '
        'cleared fields are absent. Preserve the retained source evidence and control parent. '
        'Use the latest actual program result and new attachments for the next JSON proposal.\n'
        + _json(update)
    )


def round_prompt(original, index, context):
    """Send this turn's evidence while leaving the host program context intact."""
    if index == 0:
        return original + (
            '\n\nThis is the first turn of a private stage thread. The host will append current '
            'round state and the latest measured tool results. Treat those results as evidence, '
            'and treat an updated version as superseding its parent. The Python program still '
            'receives the full current host context. Only this turn\'s attachments are new visual receipts.'
        )
    newest = context['previous_rounds'][-1]
    delta = {
        'logical_round': index,
        'previous_execution': {key: newest[key] for key in ('accepted_by_host', 'host_feedback', 'execution')
                               if key in newest},
        'recent_tool_feedback': [row for row in context.get('recent_tool_feedback', [])
                                 if row['round_index'] == index - 1],
        **{key: context[key] for key in ('attached_images', 'image_delivery', 'model_calls_remaining', 'stage_recovery',
                                        'host_progress_feedback') if key in context},
    }
    return (
        'Continue the same frozen stage and tool contract. Preserve the original RGB operation and '
        'supported coarse motion, source clock and role permissions. Use only current, witnessed '
        'evidence for decisions, and meet the original stage acceptance checks. '
        'This message contains the new host '
        'feedback and current round state. Use the newly attached images and retained evidence '
        'for the current versions. Return the next JSON proposal.\n' + _json(delta)
    )


def _totals(record):
    if not isinstance(record, dict):
        raise ValueError('Codex did not report token usage')
    counts = {key: record.get(key) for key in USAGE_FIELDS}
    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise ValueError('Codex token usage is incomplete')
    return counts


def _rollout_metrics(rollout, offset):
    """Read only token counters from the private local transcript."""
    if rollout is None:
        return []
    reports = []
    with rollout.open('rb') as stream:
        stream.seek(offset)
        for line in stream:
            event = json.loads(line)
            row = event.get('payload') or {}
            if event.get('type') != 'event_msg' or row.get('type') != 'token_count':
                continue
            info = row.get('info')
            if info and info.get('last_token_usage') and info.get('total_token_usage'):
                pair = (_totals(info['total_token_usage']), _totals(info['last_token_usage']))
                if not reports or reports[-1] != pair:
                    reports.append(pair)
    return reports


def usage_delta(cli_usage, reports, prior):
    """Resolve restored versus reset cumulative counters from rollout witnesses."""
    total = _totals(cli_usage)
    if not reports or reports[-1][0] != total:
        raise ValueError('Codex turn has no matching rollout token counters')
    baselines = [{key: 0 for key in USAGE_FIELDS}]
    if prior and prior != baselines[0]:
        baselines.append(prior)
    for before in baselines:
        cursor = before
        for cumulative, last in reports:
            if cumulative == cursor:  # A telemetry/limit update can repeat the preceding snapshot.
                continue
            if any(cumulative[k] - cursor[k] != last[k] for k in USAGE_FIELDS):
                break
            cursor = cumulative
        else:
            if cursor == total and total != before:
                counts = {key: total[key] - before[key] for key in USAGE_FIELDS}
                counts['total_tokens'] = counts['input_tokens'] + counts['output_tokens']
                return counts
    raise ValueError('Codex token counters did not establish the cost of this turn')


class StageThread:
    def __init__(self, root, profile, scope, *, reasoning_effort=None):
        if reasoning_effort not in (None, 'high'):
            raise ValueError('Unsupported explicit Codex reasoning effort')
        self.root = Path(root).resolve()
        self.profile = private_dir(Path(profile).absolute())
        identity = {'directory': str(self.root), 'scope': scope, 'profile': str(self.profile), 'model': MODEL}
        if reasoning_effort is not None:
            identity['reasoning_effort'] = reasoning_effort
        self.scope = _hash(_json(identity))
        self.reasoning_effort = reasoning_effort
        self.root.mkdir(mode=0o700, exist_ok=True)
        private_dir(self.root)
        self.home = self.root/'home'
        self.input = self.root/'input'
        for path in (self.home, self.input):
            path.mkdir(mode=0o700, exist_ok=True)
            private_dir(path)

    def bind(self, index):
        return partial(self.infer, index)

    def _read(self, path):
        return json.loads(path.read_text())

    def _rollout(self, thread):
        if not re.fullmatch(r'[a-f0-9-]{36}', thread):
            raise ValueError('Expected an exact Codex thread UUID')
        rows = list((self.home/'sessions').rglob(f'*-{thread}.jsonl'))
        if len(rows) != 1:
            raise ValueError('Cannot locate one private rollout for the pinned thread')
        return rows[0]

    def _rejected_ranges(self, folder, request):
        """Account for each earlier rejected attempt without editing the provider transcript."""
        offset = request['rollout_start']
        while True:
            prior = folder.parent / f'{folder.name}.quota_{offset}' / 'rejection.json'
            if not prior.is_file():
                return offset
            record = self._read(prior)
            if (self._read(prior.parent/'request.json') != request
                    or record.get('request_sha256') != digest(prior.parent/'request.json')
                    or record.get('stdout_sha256') != digest(prior.parent/'stdout.jsonl')
                    or record.get('thread_id') != request['previous_thread']
                    or record.get('start') != offset or record.get('end', 0) <= offset):
                raise ValueError('The archived quota-rejection chain changed')
            with self._rollout(request['previous_thread']).open('rb') as stream:
                stream.seek(offset)
                content = stream.read(record['end'] - offset)
            if hashlib.sha256(content).hexdigest() != record['rollout_suffix_sha256']:
                raise ValueError('The archived provider rejection no longer matches its transcript')
            offset = record['end']

    def undispatched_after_lock_contention(self, index, ledger, call):
        target = ledger.get('request_target') or {}
        if (index <= 0 or ledger.get('status') != 'codex_cli_failed'
                or ledger.get('transport_error') != 'Scoped Codex turn halted: [Errno 11] Resource temporarily unavailable'
                or target.get('logical_round') != index or target.get('stage_scope_sha256') != self.scope
                or (call/'dispatch_target.json').exists() or (call/'dispatch_targets').exists()
                or any(self.root.glob(f'turn_{index:03d}*'))):
            return False
        try:
            last = self._read(self.root/f'turn_{index-1:03d}'/'completed.json')
            return (last['stage_scope_sha256'] == self.scope and last['logical_round'] == index - 1
                    and self._rollout(last['thread_id']).stat().st_size == last['rollout_end'])
        except (OSError, ValueError, KeyError):
            return False

    def quota_rejection(self, index):
        """Only a provider-confirmed admission failure with a matching input and no model/tool output."""
        if index <= 0:
            return None
        folder = self.root / f'turn_{index:03d}'
        if (folder/'completed.json').exists():
            return None
        try:
            request = self._read(folder/'request.json')
            previous = self._read(self.root/f'turn_{index-1:03d}'/'completed.json')
            parent = previous['thread_id']
            if (previous['stage_scope_sha256'] != self.scope or previous['logical_round'] != index - 1
                    or request['scope_sha256'] != self.scope or request['index'] != index
                    or request['previous_thread'] != parent or request['rollout_start'] != previous['rollout_end']):
                return None
            cli = [json.loads(line) for line in (folder/'stdout.jsonl').read_text().splitlines()]
            if ([event['type'] for event in cli] != ['thread.started', 'turn.started', 'error', 'turn.failed']
                    or cli[0]['thread_id'] != parent or not isinstance(cli[2].get('message'), str)
                    or cli[3]['error']['message'] != cli[2]['message']):
                return None
            start = self._rejected_ranges(folder, request)
            with self._rollout(parent).open('rb') as stream:
                stream.seek(start)
                suffix = stream.read(8 * 1024 * 1024 + 1)
            if len(suffix) > 8 * 1024 * 1024:
                return None
            log = [json.loads(line) for line in suffix.splitlines()]
            expected = [('event_msg', 'thread_settings_applied'), ('event_msg', 'task_started'),
                        ('response_item', 'message'), ('event_msg', 'item_completed'), ('event_msg', 'task_complete')]
            if [(row['type'], row['payload']['type']) for row in log] != expected:
                return None
            settings, started, user, item, end = [row['payload'] for row in log]
            if (settings['thread_id'] != parent or item['thread_id'] != parent
                    or not started['turn_id'] or started['turn_id'] != item['turn_id']
                    or started['turn_id'] != end['turn_id'] or user['role'] != 'user'
                    or item['item']['type'] != 'UserMessage' or end.get('last_agent_message')
                    or end['error']['codex_error_info'] != 'usage_limit_exceeded'
                    or end['error']['message'] != cli[2]['message']):
                return None
            parts = user['content']
            if (any(part['type'] not in {'input_text', 'input_image'} for part in parts)
                    or [_hash(part['text']) for part in parts if part['type'] == 'input_text'] != [request['prompt_sha256']]):
                return None
            return dict(thread_id=parent, start=start, end=start + len(suffix),
                        request_sha256=digest(folder/'request.json'), stdout_sha256=digest(folder/'stdout.jsonl'),
                        rollout_suffix_sha256=hashlib.sha256(suffix).hexdigest())
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def recoverable(self, index):
        """A completed stream can be recovered locally after the host loses its response."""
        folder = self.root/f'turn_{index:03d}'
        try:
            request = self._read(folder/'request.json')
            thread, _, _ = parse_events((folder/'stdout.jsonl').read_text())
        except (OSError, ValueError, KeyError):
            return False
        return (request.get('scope_sha256') == self.scope and request.get('index') == index
                and request.get('previous_thread') in (None, thread))

    def infer(self, index, prompt, images=None, timeout=300, output_schema=None, *,
              before_dispatch=None):
        target = dict(TARGET, protocol=PROTOCOL, fresh_context=index == 0,
                      stage_scope_sha256=self.scope, logical_round=index)
        if self.reasoning_effort is not None:
            target['reasoning_effort'] = self.reasoning_effort
        started = time.monotonic()
        provenance = dict(provider=PROVIDER, base_url=BASE_URL, model=MODEL, usage=None,
                          request_target=target, http_request_started=None)
        try:
            with (self.root/'lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = self._turn(index, prompt, images or [], timeout, output_schema,
                                    target, before_dispatch)
            return provenance | result | {'latency_s': time.monotonic() - started}
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
            provenance['latency_s'] = time.monotonic() - started
            raise AstraError('Scoped Codex turn halted: '+str(exc), status='codex_cli_failed',
                             provenance=provenance) from None

    def _turn(self, index, prompt, images, timeout, schema, target, before_dispatch):
        if sys.platform != 'linux':
            raise ValueError('Scoped Codex sessions require the isolated Linux host')
        previous = None
        rollout_offset = 0
        if index:
            previous = self._read(self.root/f'turn_{index-1:03d}'/'completed.json')
            if previous['stage_scope_sha256'] != self.scope or previous['logical_round'] != index - 1:
                raise ValueError('The preceding Codex turn belongs to another stage or round')
            rollout_offset = previous['rollout_end']
        parent = previous['thread_id'] if previous else None
        # Only the disposable testing rig changes CLI; existing login is bound read-only.
        cli=private_dir(Path(__file__).resolve().parents[3]/'cli')
        binary = (cli/'bin/codex').resolve(strict=True)
        if binary.parent != (cli/'bin').resolve():
            raise ValueError('Invalid pinned Codex CLI executable')
        auth = private_dir(self.profile/'state')/'auth.json'
        if not auth.is_file() or auth.is_symlink():
            raise ValueError('Scoped Codex requires the server\'s existing file-based login')
        sand, guest_work, guest_binary, auth_dir = isolated_command(cli, self.input, binary, self.home)
        sand += ['--ro-bind', str(auth), str(auth_dir/'auth.json')]
        command = [*sand, str(guest_binary), 'exec', '--sandbox', 'read-only', '-C', str(guest_work)]
        if parent:
            command.append('resume')
        command += [
            '--ignore-user-config', '--ignore-rules', '--skip-git-repo-check',
            '--disable', 'shell_tool', '--disable', 'multi_agent', '--disable', 'multi_agent_v2',
            '--disable', 'skill_search', '--disable', 'memories', '--disable', 'apps', '--disable', 'plugins',
            '-c', 'web_search="disabled"', '-c', 'forced_login_method="chatgpt"',
            '-c', 'skills.include_instructions=false', '-c', 'log_dir="/tmp/codex-log"',
            '--model', MODEL, '--json',
        ]
        if self.reasoning_effort is not None:
            command += ['-c', 'model_reasoning_effort='+_json(self.reasoning_effort)]
        image_hashes = []
        for image in images:
            image = Path(image)
            if image.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
                raise ValueError('Unsupported image attachment')
            signature = digest(image)
            name = signature + image.suffix.lower()
            copy = self.input/name
            if not copy.exists():
                shutil.copyfile(image, copy)
            if digest(copy) != signature:
                raise ValueError('The staged image differs from the authorized evidence')
            image_hashes.append(signature)
            command += ['--image', str(guest_work/name)]
        if schema is not None:
            name = _hash(_json(schema))+'.schema.json'
            schema_path = self.input/name
            if not schema_path.exists():
                dump(schema_path, schema)
            if self._read(schema_path) != schema:
                raise ValueError('The pinned proposal schema changed')
            command += ['--output-schema', str(guest_work/name)]
        if parent:
            command.append(parent)
        folder = self.root/f'turn_{index:03d}'
        folder.mkdir(mode=0o700, exist_ok=True)
        request = dict(scope_sha256=self.scope, index=index, previous_thread=parent,
                       prompt_sha256=_hash(prompt), images=image_hashes, schema_sha256=_hash(_json(schema)),
                       rollout_start=rollout_offset)
        stdout = folder/'stdout.jsonl'
        intent = folder/'request.json'
        dispatch_offset = self._rejected_ranges(folder, request)
        if getattr(self, 'retry_rejected_round', None) == index:
            rejection = self.quota_rejection(index)
            if not rejection or self._read(intent) != request:
                raise ValueError('Cannot retry a turn without matching provider quota evidence and exact original inputs')
            dump(folder/'rejection.json', rejection)
            folder.rename(folder.parent / f"{folder.name}.quota_{rejection['start']}")
            folder.mkdir(mode=0o700)
            dispatch_offset = rejection['end']
            self.retry_rejected_round = None
        recovered = intent.exists()
        if recovered:
            if self._read(intent) != request:
                raise ValueError('The retained Codex request changed')
        else:
            if parent and self._rollout(parent).stat().st_size != dispatch_offset:
                raise ValueError('An unaccounted turn changed the scope rollout')
            if before_dispatch is not None:
                before_dispatch(target)
            dump(intent, request)
            env = {k: os.environ[k] for k in ('PATH', 'LANG', 'LC_ALL', 'TERM', 'TZ') if k in os.environ}
            env.update(CODEX_HOME=str(auth_dir), CODEX_SQLITE_HOME='/tmp/codex-db')
            try:
                with stdout.open('x') as out, (folder/'stderr.log').open('x') as err:
                    subprocess.run([*command, '-'], input=prompt, cwd=self.input, env=env,
                                   stdout=out, stderr=err, text=True, timeout=timeout, check=False)
            except subprocess.TimeoutExpired:
                if not self.recoverable(index):
                    raise
        thread, reply, raw_usage = parse_events(stdout.read_text())
        if parent is not None and thread != parent:
            raise ValueError('Codex returned a different thread on resume')
        rollout = self._rollout(thread)
        reports = _rollout_metrics(rollout, dispatch_offset)
        usage = usage_delta(raw_usage, reports, previous['cli_usage_total'] if previous else None)
        response = dict(provider=PROVIDER, model=MODEL, thread_id=thread, output_text=reply,
                        image_sha256=image_hashes, fresh_context=index == 0,
                        stage_scope_sha256=self.scope, logical_round=index,
                        parent_thread_id=parent, usage=usage, cli_usage_total=_totals(raw_usage),
                        rollout_end=rollout.stat().st_size, stdout_sha256=digest(stdout))
        completed = folder/'completed.json'
        if completed.exists():
            if self._read(completed) != response:
                raise ValueError('The completed Codex turn changed')
        else:
            dump(completed, response)
        return dict(text=reply, usage=usage, raw_response=response, dispatched_image_sha256=image_hashes,
                    transport=dict(mode=PROTOCOL, thread_id=thread,
                                   recovered_from_stdout=recovered, new_invocation=not recovered))
