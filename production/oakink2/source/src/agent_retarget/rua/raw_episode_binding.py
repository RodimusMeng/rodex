"""Bind a raw episode to its explicit frozen package and private account profile."""
from pathlib import Path
import json
from agent_retarget.common import verified_digest
from agent_retarget.astra_client import load_config,formal_responses

def identity():
    root=Path(__file__).resolve().parents[3]
    sha=verified_digest(root/'RELEASE_MANIFEST.json')
    if root.name!='runtime_release_'+sha[:20]:
        raise ValueError('Raw execution requires the pinned frozen runtime')
    config=load_config()
    target=config.target()
    if not formal_responses(target):
        raise ValueError('Raw agent roles require Astra 6.2 medium on the assigned Responses account')
    return dict(release=root.name,sha256=sha,profile=str(config.profile_directory),target=target)

def check(plan, *, source_plan=None, checkpoint=None):
    current = identity()
    original = plan.get('raw_execution_identity')
    boundary = None
    if original != current:
        # A compiled same-case handoff may change code. Account and all original inputs stay pinned.
        import os
        handoff = os.environ.get('OAK_PRELUDE_RELEASE_HANDOFF')
        if source_plan and checkpoint and not checkpoint.is_file() and handoff:
            from .raw_semantic_stage_handoff import check_semantic_boundary
            boundary = check_semantic_boundary(handoff, current, original, source_plan, checkpoint)
        elif not (handoff and source_plan and checkpoint and checkpoint.is_file()
                and verified_digest(handoff)==os.environ.get('OAK_PRELUDE_RELEASE_HANDOFF_SHA256')):
            raise ValueError('The raw episode belongs to a different runtime or account')
        else:
            receipt = json.loads(Path(handoff).read_bytes())
            canonical = Path(source_plan).resolve(strict=True)
            prior = Path(receipt['parent_release']).resolve(strict=True)
            expected = dict(current,release=prior.name,sha256=receipt['parent_sha256'])
            if (original != expected or receipt['release_sha256']!=current['sha256']
                    or prior.name!='runtime_release_'+receipt['parent_sha256'][:20]
                    or verified_digest(prior/'RELEASE_MANIFEST.json')!=receipt['parent_sha256']
                    or canonical!=Path(receipt['case'])/'SOURCE_PLAN.json' or verified_digest(canonical)!=receipt['plan_sha256']
                    or checkpoint.resolve()!=canonical.parent/'run/stages/prelude_raw/COMPILED_PLAN.json'
                    or verified_digest(checkpoint)!=receipt['retained'].get(str(checkpoint.resolve()))):
                raise ValueError('Compiled Prelude handoff failed release, account, case or input verification')
    if any(k in plan for k in ('source_task_card','prelude_semantic_prior_drafts','prelude_semantic_continuation','prelude_handoff','published_reference','provided_source')):
        raise ValueError('A fresh raw episode may only restore source evidence from its own checkpoint')
    if __import__('os').environ.get('OAK_AUTHOR_RESPONSE_PARENT'):
        raise ValueError('Cross-episode author receipts are disabled on the raw entry')
    return boundary
