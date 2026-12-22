"""Shared bounded review specification; execution/accounting stay in session/Budget.

The allocation is per logical review, not per output directory. A continuation
must supply its audited inherited calls and use the original parent budget.
This module does not judge a scene, run a model, or create another ledger.
"""
import json
from pathlib import Path

from agent_retarget.common import dump


_METHODS = {
    'scene_integrity': [
        'Read the original source over its full timeline, including both endpoints.',
        'Inventory manipulated objects, initial containers, supports, destinations and nearby obstacles.',
        'Bind each represented entity to actual model bodies; compare visual and collision geometry.',
        'Inspect the actual initialization and relevant interaction transitions with attributed numerical evidence.',
        'Return represented/missing/incorrect/uncertain findings with witnessed evidence and actionable changes.',
    ],
    'source_execution_fidelity': [
        'Read the frozen interaction specification and complete independently replayed execution.',
        'Inspect synchronized original RGB/available Depth and actual execution, including both endpoints.',
        'Cover every interaction interval: acquisition, continued hand-object relation, motion, release and support.',
        'Read the complete recorded contact timeline and inspect event windows alongside synchronized images; contact alone is not grasp success.',
        'Retain unavailable channels, control-endpoint sampling and visibility limitations; do not infer between-sample forces.',
        'Return preserved/violated/undetermined for every interval with witnessed evidence.',
    ],
}

# A continuation keeps the method it originally received; this revision is
# applied only to a newly allocated scene review.
_SCENE_FUNCTIONAL_METHOD = [
    'Read the original source over its full timeline, including both endpoints.',
    'Inventory manipulated objects, source-established initial/final containers and supports, and obstacles that could materially affect the interaction; assess uncertainty using source and task evidence.',
    'Bind relevant represented entities to actual model bodies; compare visual and collision geometry. Record evidence for omitted unrelated items; unknown relevance is not proof of irrelevance.',
    'A common work plane may represent a table only with source-bound coordinates, scale, coverage and contact; retain actual steps, recesses and movable supports.',
    'Inspect actual initialization and relevant interactions; do not invent a separate destination without source or task evidence.',
    'Return represented/missing/incorrect/uncertain findings with witnessed evidence and actionable changes.',
]


def source_outcome(review):
    """Keep an inconclusive review distinct from a witnessed contradiction.

    This describes an existing review, not task success or a new evaluator.
    An absent/malformed/exhausted review cannot authorize a physical repair.
    """
    if not isinstance(review, dict) or review.get('status') != 'stage_complete':
        return 'incomplete'
    value = review.get('review')
    findings = value.get('findings') if isinstance(value, dict) else None
    if not isinstance(findings, list) or not findings or any(not isinstance(row, dict) for row in findings):
        return 'incomplete'
    verdicts = [row.get('verdict') for row in findings]
    if any(v not in ('preserved', 'violated', 'undetermined') for v in verdicts):
        return 'incomplete'
    if type(review.get('passed')) is not bool or (review.get('passed') is True
            and any(v != 'preserved' for v in verdicts)):
        return 'incomplete'
    if 'violated' in verdicts:
        return 'violated'
    if 'undetermined' in verdicts:
        return 'undetermined'
    return 'preserved' if review.get('passed') is True else 'incomplete'


def specification(kind, *, inherited_model_calls=0, maximum_new_calls=None,
                  maximum_source_frames=24, maximum_queries=3):
    if kind not in _METHODS:
        raise ValueError('Unknown independent review method')
    # Scene integrity retains its original policy. Source execution review is
    # one initial request with up to five candidate-scoped additional requests.
    total=6 if kind=='source_execution_fidelity' else 4
    if type(inherited_model_calls) is not int or not 0 <= inherited_model_calls <= total:
        raise ValueError('Audited inherited calls must fit the review allocation')
    remaining = total-inherited_model_calls
    calls = remaining if maximum_new_calls is None else maximum_new_calls
    if type(calls) is not int or not 0 <= calls <= remaining:
        raise ValueError('A continuation cannot reset or enlarge its logical review allocation')
    if (type(maximum_source_frames) is not int or maximum_source_frames<1
            or kind=='scene_integrity' and maximum_source_frames>24):
        raise ValueError('Source observation bounds are invalid for the selected review method')
    if (type(maximum_queries) is not int or maximum_queries<1
            or kind=='scene_integrity' and maximum_queries>3):
        raise ValueError('Observation query bounds are invalid for the selected review method')
    return dict(
        schema='dex-independent-review-protocol-v1', kind=kind,
        maximum_total_model_calls=total, inherited_model_calls=inherited_model_calls,
        maximum_new_model_calls=calls, maximum_source_frames=maximum_source_frames,
        maximum_observation_queries=maximum_queries, program_wall_s=600,
        method_steps=list(_SCENE_FUNCTIONAL_METHOD if kind=='scene_integrity' and inherited_model_calls==0 else _METHODS[kind]),
        stops=['Completed evidence-grounded review, including a negative or undetermined conclusion',
               'Original model/observation/parent-budget allocation exhausted',
               'Input identity mismatch or unclassified infrastructure failure'],
        continuation_rules=[
            'Keep all substantive answers, executed tool results and original image identities.',
            'Inherit spent calls, observed-frame union and query use; a new directory grants no quota.',
            'Use the original session and parent Budget callbacks; count transport failures under that allocation.',
            'Reuse an unchanged completed conclusion; do not redraw a negative answer.',
            'A changed scene is a new condition with an explicit prior allocation, not a retry with a reset counter.',
        ],
        accounting_owner='Existing session records and task Budget; no separate review cost ledger',
        batch_accounting=('One initial and at most five additional requests per identical actual candidate; '
                          'stop earlier when no new discriminating evidence' if kind=='source_execution_fidelity'
                          else 'Sum the fixed scene-review allocations; batch size never changes the cap'),
        score_scope='Qualitative review, separate from frozen numerical metrics and task-success adjudication',
    )


def bind(output, kind, input_sha256, *, prior_method_steps=None, **limits):
    """Freeze the method/limits beside existing evidence before a model request.

    The caller audits continuation provenance and enforces this allocation using
    the existing session max_rounds and parent before_model_call callback.
    """
    record = dict(specification(kind, **limits), input_sha256=dict(input_sha256))
    if prior_method_steps is not None:
        allowed=[_METHODS[kind]] + ([_SCENE_FUNCTIONAL_METHOD] if kind=='scene_integrity' else [])
        if prior_method_steps not in allowed or not limits.get('inherited_model_calls'):
            raise ValueError('Continuation must retain a recognized original review method')
        record['method_steps']=list(prior_method_steps)
    path = Path(output)/'REVIEW_PROTOCOL.json'
    if path.exists():
        old=json.loads(path.read_text())
        if (kind=='source_execution_fidelity' and old.get('maximum_total_model_calls')==4
                and old.get('kind')==kind and old.get('input_sha256')==record['input_sha256']
                and old.get('inherited_model_calls')==record.get('inherited_model_calls')):
            return old
        if old != record:
            raise ValueError('Frozen review method, allocation or evidence identity changed')
    else:
        dump(path, record)
    return record
