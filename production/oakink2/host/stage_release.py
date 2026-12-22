"""Use the measured new intake release for fresh sources and preserve prior intake identities."""
from pathlib import Path
import hashlib,json
def checked(case,pool,pin):
    wave=pool.parents[1]/'infra/releases'
    revisions={pin['package']:pin['sha256']}
    new=None
    admitted=[pin.get('qualified_new_intake'),*pin.get('intake_history',[]),pin.get('next_intake')]
    for item in admitted:
        if not item:continue
        new=item
        receipt=Path(new['qualification'])
        if not receipt.is_relative_to(pool/'repairs') or hashlib.sha256(receipt.read_bytes()).hexdigest()!=new['qualification_sha256']:
            raise ValueError('Unverified new-intake release')
        revisions[new['runtime']]=new['sha256']
    raw=case/'RAW_INPUTS.json'
    name=json.loads(raw.read_bytes())['runtime'] if raw.is_file() else (new['runtime'] if new else pin['package'])
    if name not in revisions or name!='runtime_release_'+revisions[name][:20]:raise ValueError('Case intake runtime is outside the cohort')
    root=wave/name
    if hashlib.sha256((root/'RELEASE_MANIFEST.json').read_bytes()).hexdigest()!=revisions[name]:
        raise ValueError('Intake runtime manifest changed')
    return root,revisions[name]

def fresh_native_owner(pool):
    """Deterministic admission pin; only the caller selects a never-started row."""
    pool=Path(pool)
    pointer=pool/'NEXT_NATIVE_OWNER_RUNTIME.json'
    if not pointer.is_file():
        return None
    release=json.loads(pointer.read_bytes())
    ref=release['runtime']
    qualification=Path(release['qualification']['path']).resolve(strict=True)
    if (not qualification.is_relative_to(pool/'repairs')
            or hashlib.sha256(qualification.read_bytes()).hexdigest()!=release['qualification']['sha256']):
        raise ValueError('Fresh native release qualification changed')
    manifest=Path(ref['path']).resolve(strict=True)
    wave=(pool.parent/'releases').resolve(strict=True)
    if (manifest.parent.parent!=wave or manifest.name!='RELEASE_MANIFEST.json'
            or manifest.parent.name!='runtime_release_'+ref['sha256'][:20]
            or hashlib.sha256(manifest.read_bytes()).hexdigest()!=ref['sha256']):
        raise ValueError('Fresh native operation package identity changed')
    return ref

def adopt_verified_native_epoch(pool,batch,ids=()):
    """Prefer the already verified same-owner migration on the existing recovery route.

    This does not create or qualify another checkpoint. The original owner
    lease, exact hashes, provider cooldown and normal admission are checked
    by the existing migration command. Unavailable/stale candidates leave the
    previous recovery path unchanged.
    """
    import importlib.util,subprocess,sys
    pool=Path(pool)
    try:
        if fresh_native_owner(pool) is None:return
        pin=json.loads((pool/'NEXT_NATIVE_OWNER_RUNTIME.json').read_bytes())
        helper=Path(pin['qualification']['path']).parent/'adopt_verified_queue.py'
        if not helper.is_file() or not helper.is_relative_to(pool/'repairs'):return
        spec=importlib.util.spec_from_file_location('operator_capacity',pool/'operator_capacity.py')
        capacity=importlib.util.module_from_spec(spec);spec.loader.exec_module(capacity)
        if capacity.available('downstream')<=0:return
        # Routine batch sweeps share the existing global, long-tail-first
        # migration queue; an explicitly requested subset retains its scope.
        scope=['--batch',batch,'--ids',*sorted(ids)] if ids else []
        subprocess.run([sys.executable,'-IBu',str(helper),*scope],
                       stdin=subprocess.DEVNULL,check=False)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print('Verified epoch adoption unavailable; keep existing recovery:',type(exc).__name__,str(exc),flush=True)


def verified_migration_pending(pool, row):
    """Use an existing exact verified recovery route, not an old runtime retry.

    This is a dispatch preference only. A changed or unavailable receipt falls
    through to the original recovery. The adopter owns all actual lock and
    receipt checks; this function only prevents a race at admission.
    """
    pool=Path(pool)
    try:
        pin=json.loads((pool/'NEXT_NATIVE_OWNER_RUNTIME.json').read_bytes())
        ref=pin['runtime']
        if row.get('native_owner_runtime')==ref:return False
        q=Path(pin['qualification']['path']).parent
        queue=json.loads((q/'MIGRATION_QUEUE.json').read_bytes())
        if queue['runtime']!=ref:return False
        item=queue['eligible'].get(row['source'])
        if not item or item['lane']!=row['lane']:return False
        session=Path(item['session'])
        if item.get('native_subdir','native')!=row.get('native_subdir','native'):return False
        payload=(session/'SESSION.json').read_bytes()
        n=len(json.loads(payload)['rounds'])
        spot=session.parents[2]/'runtime_epoch'/f"pending_history_{n:03d}_{ref['sha256'][:10]}"
        bp=spot/'BOUNDARY.json';raw=bp.read_bytes();bd=json.loads(raw)
        receipt=json.loads((spot/'VERIFIED.json').read_bytes())
        same=(receipt.get('boundary')=={'path':str(bp),'sha256':hashlib.sha256(raw).hexdigest()}
            and bd.get('case')==row['source'] and bd.get('session')==str(session)
            and bd.get('previous_runtime')==row['native_owner_runtime']
            and bd.get('target_runtime')==ref
            and bd.get('session_files',{}).get('SESSION.json')==hashlib.sha256(payload).hexdigest())
        if not same:return False
        def digest(path):
            with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
        if any(digest(session/k)!=v for k,v in bd['session_files'].items() if k!='SESSION.json'):return False
        if any(digest(session.parent/k)!=v for k,v in bd['cycle_files'].items()):return False
        if digest(session.parents[1]/'NATIVE_DYNAMICS_INPUT.json')!=bd['native_input_sha256']:return False
        current=session/f'round_{n:03d}'
        if bd.get('empty_tls'):
            return hashlib.sha256((current/'model/call.json').read_bytes()).hexdigest()==bd['empty_tls']['call_sha256']
        return not ((current/'program').exists() or (current/'model/call.json').is_file() or any((current/'model/requests').glob('*.json')))
    except (OSError,ValueError,KeyError,TypeError):return False

def qualified_workbench_successors(pool):
    """Only approved direct descendants of the two current transport packages."""
    p=pool/'repairs/workbench_continuity/FORMAL_WORKBENCH_PUBLISHED.json'
    if not p.is_file():return {}
    data=json.loads(p.read_bytes())
    q=data['qualification'];raw=Path(q['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=q['sha256']:
        raise ValueError('Changed workbench release qualification')
    proof=json.loads(raw)
    if proof['status']!='qualified_for_isolated_engineering_release':
        raise ValueError('Workbench descendant is not qualified')
    mapping={x['frozen']['parent']['sha256']:x['frozen']['runtime'] for x in proof['releases']}
    if mapping!=data['successors']:
        raise ValueError('Workbench release lineage differs')
    for v in mapping.values():
        if hashlib.sha256(Path(v['path']).read_bytes()).hexdigest()!=v['sha256']:
            raise ValueError('Changed qualified workbench runtime')
    return mapping

def qualified_outage_successors(pool):
    base=pool/'repairs/continuous_terminal_refill'
    paths=(base/'outage_first_output_1210/OUTAGE_TRANSPORT_PUBLISHED.json',
           base/'LOCAL_SSE_TRANSPORT_PUBLISHED.json', base/'LEGACY_SEALED_HEADERS_PUBLISHED.json',
           base/'COMMENTARY_HTTP2_1211_PUBLISHED.json', base/'RAMP50_EXACT_TRANSPORT_PUBLISHED.json')
    result={}
    for path in paths:
        if not path.is_file():continue
        v=json.loads(path.read_bytes());q=v['qualification'];raw=Path(q['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=q['sha256']:raise ValueError('Changed transient recovery qualification')
        a=json.loads(raw);mapping=a['successors']
        if a['status']!='qualified_exact_transient_provider_recovery' or mapping!=v['successors']:
            raise ValueError('Transient provider recovery not qualified')
        for ref in mapping.values():
            if hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()!=ref['sha256']:
                raise ValueError('Changed transient provider runtime')
        result.update(mapping)
    return result


def qualified_cost_successors(pool):
    """Exact direct context/transport-only descendants of independently released packages."""
    p=pool/'repairs/api_cost_audit/COST_ECONOMICS_PUBLISHED.json'
    if not p.is_file():return {}
    v=json.loads(p.read_bytes());q=v['qualification'];raw=Path(q['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=q['sha256']:raise ValueError('Changed cost release proof')
    a=json.loads(raw)
    mapping={x['parent']['sha256']:x['candidate'] for x in a['releases']}
    if mapping!=v['successors'] or not all(x.get('protected_equal') for x in a['releases']):
        raise ValueError('Cost-only release identity differs')
    for r in mapping.values():
        if hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Changed cost runtime')
    projection=pool/'repairs/api_cost_audit/cache_miss_audit/PROJECTION_PUBLISHED.json'
    if projection.is_file():
        proof_link=json.loads(projection.read_bytes())['qualification']
        receipt=Path(proof_link['path']).read_bytes()
        if hashlib.sha256(receipt).hexdigest()!=proof_link['sha256']:
            raise ValueError('Changed native projection qualification')
        for row in json.loads(receipt)['releases']:
            parent=row['parent']
            child=row['candidate']
            if parent not in mapping.values() or not row['protected_equal']:
                raise ValueError('Projection package is outside the cost lineage')
            if hashlib.sha256(Path(child['path']).read_bytes()).hexdigest()!=child['sha256']:
                raise ValueError('Changed native projection package')
            mapping[parent['sha256']]=child
    return mapping

def preferred_native_successors(pool):
    # Keep the already qualified workbench/transport lineage. A cost child
    # must never send an owner backwards or bypass its recovery proof.
    original={**qualified_workbench_successors(pool),**qualified_outage_successors(pool)}
    cost=qualified_cost_successors(pool)
    def latest(ref):
        while ref['sha256'] in cost:
            ref=cost[ref['sha256']]
        return ref
    return {k:latest(v) for k,v in {**cost,**original}.items()}

def known_transport_successors(pool):
    # Reader allowlist keeps the original exact transport children as well
    # as the cost children, including intermediate old readers.
    old={**qualified_workbench_successors(pool),**qualified_outage_successors(pool)}
    return list({r['sha256']:r for r in [*old.values(),*qualified_workbench_successors(pool).values(),*qualified_cost_successors(pool).values()]}.values())
