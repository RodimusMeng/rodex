"""Resume a sealed raw semantic output across a host-only first compile fix."""
import json
import os
from pathlib import Path

from agent_retarget.common import verified_digest


def check_semantic_boundary(handoff, current, original, source_plan, checkpoint):
    path = Path(handoff).resolve(strict=True)
    if verified_digest(path) != os.environ.get('OAK_PRELUDE_RELEASE_HANDOFF_SHA256'):
        raise ValueError('Raw semantic handoff receipt changed')
    receipt = json.loads(path.read_bytes())
    canonical = Path(source_plan).resolve(strict=True)
    raw_stage = canonical.parent/'run/stages/prelude_raw'
    prior = Path(receipt['parent_release']).resolve(strict=True)
    manifest = prior/'RELEASE_MANIFEST.json'
    semantic_root = raw_stage/'semantics'
    semantic_stage = semantic_root/'source_semantics'
    if transport := receipt.get('semantic_stage'):
        stage = Path(transport).resolve(strict=True)
        attempts = [semantic_stage, *sorted(semantic_root.glob('source_semantics_retry_*'))]
        if stage.parent != semantic_root or stage != attempts[-1]:
            raise ValueError('The saved semantic stage is not the current same-case checkpoint')
        semantic_stage = stage
    card = semantic_stage/'TASK_CARD.json'
    if receipt['kind'] == 'raw_semantics_transport':
        card = Path(receipt['semantic_failure']).resolve(strict=True)
        if not card.is_relative_to(semantic_stage/'transport') or card.name != 'ERROR.json':
            raise ValueError('Semantic transport failure is outside the original role')
        if (semantic_stage/'TASK_CARD.json').exists():
            raise ValueError('The source author already delivered the semantic card')
    origin = raw_stage/'RAW_PLAN_ORIGIN.json'
    expected = dict(current, release=prior.name, sha256=receipt['parent_sha256'])
    kind = receipt['kind']
    if kind in ('raw_sealed_semantics_author_transport','raw_semantics_transport') and original.get('target',{}).get('max_concurrent_requests') is not None:
        # The case already finished both source-author roles. Keep the same
        # provider and all previous artifacts while the next stage drops its local slot count.
        expected = dict(expected,target={**expected['target'],
            'max_concurrent_requests':original['target']['max_concurrent_requests']})
    if assigned := receipt.get('assigned_account'):
        failure = receipt['failed_author']
        failure_path = Path(failure['path']).resolve(strict=True)
        if (kind != 'raw_sealed_semantics_author_transport' or assigned != current['target']['account_id']
                or assigned != 'gateway_profile' or original['target']['provider'] != 'nvidia'
                or not failure_path.is_relative_to(raw_stage)
                or verified_digest(failure_path) != failure['sha256']):
            raise ValueError('Author fallback does not bind the same-source transport failure')
        broken = json.loads(failure_path.read_bytes())
        if broken.get('provider')!='nvidia' or 'NvidiaRequestError' not in broken.get('error',''):
            raise ValueError('The previous author recorded no supported transport failure')
        expected = dict(expected,profile=original['profile'],target=original['target'])
    if (kind not in ('raw_sealed_semantics_host_fix', 'shadow_sealed_semantics_collision_cache_recovery', 'raw_sealed_semantics_author_transport', 'raw_semantics_transport')
            or prior.name != 'runtime_release_'+receipt['parent_sha256'][:20]
            or verified_digest(manifest) != receipt['parent_sha256']
            or original != expected or receipt['release_sha256'] != current['sha256']
            or canonical != Path(receipt['case'])/'SOURCE_PLAN.json'
            or checkpoint.resolve() != raw_stage/'COMPILED_PLAN.json'
            or any(verified_digest(f) != receipt['retained'].get(str(f)) for f in (canonical, card, origin))):
        raise ValueError('Raw semantic handoff failed release, account or retained evidence verification')
    if kind == 'shadow_sealed_semantics_collision_cache_recovery':
        raw = json.loads(canonical.read_bytes())['oakink2_raw']
        case = canonical.parent
        preflight = case/'CLEAN_PREFLIGHT.json'
        source = json.loads(Path(raw['path']).read_bytes())['source_id'].split('__')[2]
        project = prior.parents[2]
        if (case != project/'runs'/('legacy_order_'+source)
                or receipt['retained'].get(str(preflight)) != verified_digest(preflight)
                or receipt['retained'].get(raw['path']) != raw['sha256']
                or verified_digest(raw['path']) != raw['sha256']
                or Path(receipt['collision_cache']).resolve() != case/'collision_cache'):
            raise ValueError('Expected the same admitted raw shadow episode and its case-local collision cache')
        clean = json.loads(preflight.read_bytes())
        if (clean['source'] != source or clean['source_plan'] != {'path':str(canonical), 'sha256':verified_digest(canonical)}
                or clean['raw_seed'] != raw or clean.get('formal_production_modified') is not False):
            raise ValueError('The original isolated intake did not admit this raw plan')
        return receipt
    before = json.loads(manifest.read_bytes())['files']
    after = json.loads((prior.parent/current['release']/'RELEASE_MANIFEST.json').read_bytes())['files']
    changed = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    if kind in ('raw_sealed_semantics_author_transport','raw_semantics_transport'):
        draft = raw_stage/'parallel_initial_orders/DRAFT.json'
        if verified_digest(draft) != receipt['retained'].get(str(draft)):
            raise ValueError('The original author work order changed')
        permitted = {'usdcraft_pair_provider', 'src/agent_retarget/rua/session.py',
                     'src/agent_retarget/rua/raw_semantic_stage_handoff.py',
                     'src/agent_retarget/rua/prelude_oakink_raw.py', 'src/agent_retarget/rua/semantic_reconnect.py', 'src/agent_retarget/rua/prelude_skill_library.py', 'src/agent_retarget/rua/scene_completion.py'}
        provider_transport = {
            'src/agent_retarget/astra_client.py', 'src/agent_retarget/decision_call.py',
            'src/agent_retarget/rua/semantic_reconnect.py', 'src/agent_retarget/rua/transport_allowance.py'}
        if changed not in (permitted,permitted | provider_transport):
            raise ValueError('Author transport handoff changed unrelated runtime files')
        return receipt
    permitted = {'prelude_oakink_raw.py', 'raw_episode_binding.py', 'raw_semantic_stage_handoff.py'}
    if changed != {'src/agent_retarget/rua/'+name for name in permitted}:
        raise ValueError('Raw semantic handoff only permits the scoped asset authoring fix')
