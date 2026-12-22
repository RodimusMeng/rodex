"""Stage admission and handoff on the single active production release.

Origin cohort, original raw input and old signed references remain evidence.
They never choose the next executable package.
"""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from unified_production import active,bind,bound,read,target,require


def checked(case,pool,pin):
    runtime=target(pool,'P')
    return Path(runtime['path']).parent,runtime['sha256']


def fresh_native_owner(pool):return target(pool,'D')


def qualified_fresh_stage_intake(pool,qualification):
    reference,release,pair=active(pool)
    if qualification!=reference:raise ValueError('Stage intake points to a retired production release')
    entry=dict(format='dex-unified-production-v1',runtime=release['stages']['P']['runtime'],
        stage_pair=release['stage_pair'],library_generation=release['library_generation'],
        prelude_consumer=release['launchers']['prelude'],downstream_consumer=release['launchers']['downstream'],
        downstream_launcher=release['launchers']['downstream_launch'])
    return entry,pair


def fresh_stage_intake(pool,scene,previous_pair):
    ref,release,pair=active(pool)
    return dict(qualification=ref,runtime=release['stages']['P']['runtime'],
        stage_pair={'qualification':release['stage_pair']},pair=pair,
        prelude_consumer=release['launchers']['prelude'],prelude_audit=release['launchers']['prelude_audit'],cohort_follow=release['launchers']['cohort_follow'],consumer=release['launchers']['downstream'],
        launcher=release['launchers']['downstream_launch'],pointer_sha256=bind(Path(pool)/'ACTIVE_PRODUCTION_RELEASE.json')['sha256'])


def cohort_stage_intake(pool,cohort,manifest,uid=None):
    """Binds the original source cohort, independently of its historical pair."""
    pool=Path(pool).resolve(strict=True);cohort=Path(cohort).resolve(strict=True)
    if cohort.parent!=pool/'repairs':raise ValueError('Original cohort outside production source pool')
    origin=cohort/'COHORT.json'
    if bind(origin)!=manifest['cohort']:raise ValueError('Original source cohort changed')
    old=read(origin)['sources']
    if uid is not None:
        rows=[r for r in manifest['cases'] if r['source']==uid]
        if uid not in old or len(rows)!=1 or rows[0]['original_source']!=old[uid]['source']:
            raise ValueError('Receiving pair does not bind the same original source')
    reference,release,pair=active(pool)
    return dict(qualification=reference,stage_pair=release['stage_pair'],runtime=pair['native'],
                pair=pair,prelude=pair['prelude'])


def fresh_native_cohort_owner(pool,session):
    pool=Path(pool).resolve(strict=True);session=Path(session).resolve(strict=True)
    parts=session.relative_to(pool/'repairs').parts
    if len(parts)<6 or parts[1]!='downstream':return None
    cohort=pool/'repairs'/parts[0];uid=parts[2];manifest=read(cohort/'downstream/BATCH.json')
    entry=cohort_stage_intake(pool,cohort,manifest,uid)
    launched=read(cohort/'downstream/LAUNCH.json')[uid]
    if cohort/'downstream'/uid/launched.get('native_subdir','native')!=session.parents[1]:
        raise ValueError('Original native attempt changed')
    return entry['runtime']


def verified_migration_pending(pool,row):
    # An old row is never resumed by the ordinary downstream first-admission
    # worker. The single native sweep owns its exact migration receipt.
    return row.get('native_owner_runtime')!=target(pool,'D')
