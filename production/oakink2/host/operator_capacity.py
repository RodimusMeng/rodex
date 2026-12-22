"""Admission capacity based on existing workers and cgroup resources."""
from pathlib import Path
from contextlib import contextmanager
import json, fcntl, time, re, subprocess, os
POOL=Path(__file__).resolve().parent
CONTROL=POOL/'OPERATOR_CAPACITY.json'
def read(p):
    try:return json.loads(p.read_bytes())
    except (OSError,ValueError):return {}
def memory_budget(control=None, *, cgroup=Path('/sys/fs/cgroup')):
    """Estimate safe new-owner admission from the actual container allocation."""
    control=read(CONTROL) if control is None else control
    policy=control.get('memory_admission', {})
    enabled=bool(policy.get('enabled'))
    try:
        current=int((cgroup/'memory.current').read_text().strip())
        limit=int((cgroup/'memory.max').read_text().strip())
        if limit<=0 or current<0:raise ValueError('Invalid memory allocation')
    except (OSError, ValueError):
        return dict(enabled=enabled,available_workers=1000000,
                    state='cgroup_memory_unavailable')
    fraction=float(policy.get('soft_fraction',0.75))
    reserve=int(policy.get('new_owner_reserve_bytes',4*1024**3))
    if not 0<fraction<=1 or reserve<=0:raise ValueError('Invalid memory admission policy')
    soft=int(limit*fraction)
    slots=max(0,(soft-current)//reserve)
    return dict(enabled=enabled,limit_bytes=limit,current_bytes=current,
                soft_limit_bytes=soft,reserve_per_new_owner_bytes=reserve,
                available_workers=slots if enabled else 1000000,
                state='memory_admission_wait' if enabled and slots==0 else 'ready')

def memory_ready():
    return memory_budget()['available_workers']>0

def admission_ready(profile='gateway_profile'):
    return memory_ready() and profile_ready(profile)

def resource_snapshot(control=None, *, cgroup=Path('/sys/fs/cgroup')):
    state=memory_budget(control,cgroup=cgroup)
    for file,name,fields in [
        ('memory.stat','breakdown',('anon','file','shmem','kernel','slab_reclaimable','slab_unreclaimable')),
        ('memory.events','events',('high','max','oom','oom_kill'))]:
        try:
            raw=dict(line.split() for line in (cgroup/file).read_text().splitlines())
            state[name]={k:int(raw[k]) for k in fields if k in raw}
        except (OSError,ValueError):pass
    try:state['peak_bytes']=int((cgroup/'memory.peak').read_text())
    except (OSError,ValueError):pass
    return state

def profile_ready(profile='gateway_profile'):
    # Runtime writers hold this same lock while updating shared cooldown.
    # A temporarily unreadable file must not abort the whole intake sweep.
    folder=POOL/'profiles'/profile
    try:
        with (folder/'rate_limit.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_SH)
            path=folder/'rate_limit.json'
            if not path.exists():
                return True
            value=json.loads(path.read_text())
            until=value['until_unix_s']
            # An existing receipt must contain the writer's numeric deadline.
            # Missing files mean no established cooldown; malformed files hold.
            import math
            return type(until) in (int,float) and math.isfinite(until) and 0<=until<=time.time()
    except (OSError,ValueError,TypeError,AttributeError,KeyError,OverflowError):
        return False

def reentry_assigned_elsewhere(uid, batch):
    claims=read(POOL/'repairs/continuous_terminal_refill/PRELUDE_REENTRY_ASSIGNMENTS.json')
    plan=claims.get(uid)
    return bool(plan and plan.get('batch')!=batch)
def current():
    counts={'downstream':0,'prelude':0}
    seen=set()
    for b in (POOL/'repairs').glob('prelude*'):
        for kind,p in (('prelude',b/'LAUNCH.json'),('downstream',b/'downstream/LAUNCH.json')):
            for uid,x in read(p).items():
                if isinstance(x,list):
                    if not x:continue
                    x=x[-1]
                try:
                    pid=int(x['pid']);proc=Path('/proc')/str(pid)
                    if uid in seen:continue
                    st=(proc/'stat').read_text().partition(') ')[2].split()[0]
                    if st in ('T','t','Z','X') or uid.encode() not in (proc/'cmdline').read_bytes():continue
                    seen.add(uid);counts[kind]+=1
                except (OSError,ValueError,KeyError,TypeError,IndexError):continue
    # Independent R0/R1 experiment owners are intentionally separate from
    # the paused original downstream fleet. Their actual launcher PIDs
    # nevertheless use the same global task capacity.
    r=POOL/'repairs'
    for ledger in (r/'r0_245/isolated_reproduction/LAUNCHED.json',
                   r/'r1_gt_spec_restore/ADOPT_STATUS.json',
                   r/'concurrency100_partial/ADOPT_STATUS.json',
                   r/'operator_continuous_refill/ADOPT_STATUS.json',
                   r/'continuous_terminal_refill/ADOPT_STATUS.json',
                   r/'disk_archive_isolated_retest/LAUNCH.json',
                   r/'overnight_unified_skill/RETEST_SUCCESSORS.json'):
        for uid,x in read(ledger).items():
            if uid in seen or not isinstance(x,dict):continue
            try:
                pid=int(x['pid']);proc=Path('/proc')/str(pid)
                st=(proc/'stat').read_text().partition(') ')[2].split()[0]
                if st in ('T','t','Z','X') or uid.encode() not in (proc/'cmdline').read_bytes():continue
                seen.add(uid);counts['downstream']+=1
            except (OSError,ValueError,KeyError,TypeError,IndexError):continue
    # The existing ledgers may lag a successor worker during stage
    # handoff. Count genuine Python owner processes as well, by source,
    # rather than counting bwrap wrappers or subtools.
    rows=subprocess.check_output(['ps','-eo','stat=,args='],text=True)
    for line in rows.splitlines():
        fields=line.strip().split(None,1)
        if len(fields)!=2 or fields[0][0] in 'TtZX':continue
        cmd=fields[1]
        if '/envs/rua-sim/bin/python' not in cmd.split()[0]:continue
        match=re.search(r'(/[^ ]+/(?:worker.py|batch.py|run_epoch.py|adopt_owner.py))\s+(?:(?:--worker|worker|run)\s+)?([a-f0-9]{20})(?:\s|$)',cmd)
        if not match:continue
        worker=Path(match.group(1))
        if '--verify-native-epoch' in cmd or (worker.name=='worker.py' and any(z in cmd.split() for z in ('verify','verify_epoch'))):continue
        if not worker.is_relative_to(r):continue
        uid=match.group(2)
        if uid in seen:continue
        if worker.name=='worker.py' or worker.parent.name=='downstream':
            kind='downstream'
        elif worker.name=='run_epoch.py' or worker.name=='batch.py':
            kind='prelude'
        else:continue
        seen.add(uid);counts[kind]+=1
    return counts
def available(kind):
    c=read(CONTROL)
    if c.get('cost_review_hold',{}).get('active'):return 0
    memory_slots=memory_budget(c)['available_workers']
    if not c.get('enabled'):return memory_slots
    outage=c.get('provider_outage',{})
    if outage.get('active') and (not outage.get('reservation') or os.environ.get('OAKINK2_OUTAGE_RECOVERY_RESERVATION')!=outage['reservation']):return 0
    counts=current()
    total=min(memory_slots,max(0,int(c['total_worker_limit'])-sum(counts.values())))
    if kind=='downstream':
        return min(total,max(0,int(c['downstream_worker_limit'])-counts['downstream']))
    return total
@contextmanager
def admission():
    with (POOL/'operator_capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield
@contextmanager
def wait_admission(kind):
    # Existing launcher waits before publishing a worker, not inside an Agent.
    while True:
        with admission():
            if available(kind)>0:
                yield
                return
        time.sleep(5)
