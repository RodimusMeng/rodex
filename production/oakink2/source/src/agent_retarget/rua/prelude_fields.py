"""Dispatch an input-aware, evidence-bound Prelude plan against host providers."""
from collections.abc import Mapping
import json
from pathlib import Path
import time

from agent_retarget.common import digest, dump


class PreparationError(ValueError):
    """A source dependency or host result needs attention before publishing."""


def bind_files(paths):
    files = {}
    for key, path in paths.items():
        file = Path(path).resolve(strict=True)
        if not file.is_file():
            raise PreparationError(f'Expected a source artifact for {key}')
        files[key] = dict(path=str(file), sha256=digest(file))
    return files


def verify_files(files):
    for field, record in files.items():
        if digest(Path(record['path'])) != record['sha256']:
            raise PreparationError(f'{field} changed during Prelude')
    return {key: Path(row['path']) for key, row in files.items()}


def prepare_fields(*, output, source, fields, providers, plan, required, review=None, resume=False):
    """Run the agent's ordered source plan, retaining actual receipts on failure.

    A provider entry is (required fields, callable). It may return new artifact
    paths, but it cannot replace a supplied input without an explicit update
    tool and separate approval in the caller's provider catalog.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    if 'source' in fields:
        raise PreparationError('Source identity is reserved for the source manifest')
    source_file = bind_files({'source': source})
    inputs = bind_files(fields)
    inventory = dict(inputs)
    decision=plan['result']
    if inputs.get('source_task_card'):
        from .prelude_semantic_handoff import SourceOperation
        operation=SourceOperation(inputs['source_task_card'],source)
        decision=dict(decision,source_operation=operation.overview())
    request = {'source':source_file, 'fields':inputs, 'decision':plan,
               'required':sorted(required)}
    request_path = output/'INPUTS.json'
    if request_path.exists():
        if json.loads(request_path.read_text()) != request:
            raise PreparationError('Resume requires the exact original input scope and decision')
    else:
        dump(request_path, request)
    steps = plan['result']['steps']
    if len(steps) < 2 or steps[-2:] != ['review_handoff', 'seal'] or 'seal' in steps[:-1]:
        raise PreparationError('Agent must review and seal its current handoff')
    if set(steps[:-1])-set(providers):
        raise PreparationError('Agent selected a tool the host does not provide')
    for index, step in enumerate(steps[:-1]):
        needs, provider = providers[step]
        target = output/f'{index:02d}_{step}.json'
        error = set(needs)-set(inventory)
        if error:
            dump(target, dict(step=step, state='blocked', missing=sorted(error)))
            raise PreparationError(f'{step} is missing {", ".join(sorted(error))}')
        if target.is_file():
            prior = json.loads(target.read_text())
            if prior.get('state') == 'complete' and prior['step'] == step:
                verify_files(prior['files'])
                inventory.update(prior['files'])
                continue
            raise PreparationError(f'Inspect the retained {step} attempt before authorizing a revision')
        before = time.monotonic()
        try:
            live = verify_files(inventory)
            result = provider(live, decision)
            if not isinstance(result, Mapping):
                raise PreparationError(f'{step} did not return a tool receipt')
            produced = bind_files(result.get('files', {}))
            if 'source' in produced:
                raise PreparationError('Providers cannot replace the source identity')
            changed = {key for key in set(produced)&set(inventory) if produced[key] != inventory[key]}
            if changed:
                raise PreparationError(f'{step} tried to replace admitted fields: {sorted(changed)}')
            verify_files(inventory)
        except Exception as exc:
            dump(target, dict(step=step, state='failed', error=str(exc),
                              wall_s=time.monotonic()-before))
            raise
        dump(target, dict(step=step, state='complete', files=produced,
                          evidence=result.get('evidence'), wall_s=time.monotonic()-before))
        inventory.update(produced)
    missing = set(required)-set(inventory)
    if missing:
        raise PreparationError(f'Cannot seal missing source fields: {", ".join(sorted(missing))}')
    verify_files({**source_file, **inventory})
    if review is not None:
        receipt = review(verify_files(inventory), decision)
        if receipt.get('accepted') is not True:
            dump(output/'REVIEW.json',receipt)
            raise PreparationError('Agent did not accept this prepared version')
        dump(output/'REVIEW.json',receipt)
    handoff = dict(schema='dex-prelude-preparation-handoff-v1', source=source_file['source'],
                   inputs=inputs, fields=inventory, completed_steps=steps[:-1],
                   omitted_tools=sorted(set(providers)-set(steps[:-1])),
                   physical_success=None, decision_thread=plan.get('thread_id'))
    dump(output/'PRELUDE_HANDOFF.json',handoff)
    return handoff
