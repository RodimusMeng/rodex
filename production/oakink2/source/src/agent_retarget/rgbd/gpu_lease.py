"""Run a research worker on the user-reserved devices with shared GPU locks."""
from pathlib import Path
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time


def pipeline_output_case(command):
    """Locate the declared case for ordinary runs or same-case predecision retry."""
    if command[1:3] != ['-m','agent_retarget.rua.pipeline']:
        return None
    paths=[]
    for flag in ('--output','--retry-before-first-decision'):
        if command.count(flag)>1:
            return None
        if flag in command:
            index=command.index(flag)+1
            if index>=len(command) or command[index].startswith('--'):
                return None
            paths.append(Path(command[index]).resolve())
    if not paths or any(path!=paths[0] for path in paths):
        return None
    return paths[0]


def main():
    p=argparse.ArgumentParser();p.add_argument('--shared-work',type=Path,required=True)
    p.add_argument('--label',required=True);p.add_argument('--status',type=Path,required=True)
    p.add_argument('--allow-busy',action='store_true',help='User-authorized shared-device request; retain memory checks and reserved-device bounds')
    p.add_argument('--gpus',help='User-reserved device indices for this research line')
    p.add_argument('--lease-scope',choices=('shared','node'),default='shared',
        help='node uses GPU UUID locks across nodes; all newly launched dispatchers must use this scope')
    p.add_argument('--minimum-free-memory-mb',type=int,help='Optional stricter admission than the shared pool; never lowers its memory requirement')
    p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    command=a.command[1:] if a.command[:1]==['--'] else a.command
    if not command:raise ValueError('Worker command is missing')
    reserved={int(x) for x in a.gpus.split(',')} if a.gpus else None
    if a.minimum_free_memory_mb is not None and a.minimum_free_memory_mb <= 0:raise ValueError('Positive memory admission required')
    if reserved is not None and (not reserved or not reserved.issubset(set(range(8)))):raise ValueError('Invalid reserved GPU set')
    sys.path.insert(0,str(a.shared_work));from gpu_resources import GpuPool
    class ResearchPool(GpuPool):
        def policy(self):
            policy=super().policy()
            if a.minimum_free_memory_mb is not None:
                policy['minimum_free_memory_mb']=max(policy['minimum_free_memory_mb'],a.minimum_free_memory_mb)
            if a.allow_busy and policy['mode']=='shared':
                policy['maximum_device_utilization_percent']=100
            if reserved is None:return policy
            # Explicit device reservations coexist with outside leases. Retain
            # the common device locks and memory checks while accounting for
            # leases outside that reservation separately. No shared policy file
            # is edited and no other device becomes a research candidate.
            outside=0
            for path in self.root.glob('gpu-*.lock'):
                if int(path.stem.split('-')[-1]) in reserved:continue
                with path.open('a+') as stream:
                    try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:outside+=1
                    else:fcntl.flock(stream,fcntl.LOCK_UN)
            policy['max_concurrent_jobs']=min(8,max(policy['max_concurrent_jobs'],outside+len(reserved)))
            policy['research_reserved_gpu_indices']=sorted(reserved)
            return policy
        def candidates(self):
            return [(index,uuid) for index,uuid in super().candidates() if reserved is None or index in reserved]
    pool=ResearchPool(a.shared_work/'gpu_auxiliary_leases')
    if a.lease_scope=='node':
        from .node_gpu_pool import NodeGpuPool
        pool=NodeGpuPool(pool)
    a.status.parent.mkdir(parents=True,exist_ok=True)
    def status(**data):
        tmp=a.status.with_suffix('.tmp');tmp.write_text(json.dumps(dict(label=a.label,allow_busy=a.allow_busy,lease_scope=a.lease_scope,reserved_gpu_indices=sorted(reserved) if reserved is not None else None,**data),indent=2));tmp.replace(a.status)
    status(state='waiting_for_shared_lease')
    while True:
        lease=pool.try_acquire('rgbd/'+a.label)
        if lease:break
        time.sleep(20)
    child=None
    def terminate(signum,frame):
        # Reentrant wait() from a signal handler can deadlock Popen's wait lock.
        if child is not None:child.terminate()
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGINT,terminate)
    try:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=lease.uuid,DEX_RGBD_GPU_LEASE=lease.uuid,
            MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=str(lease.index),
            DEX_RUA_RENDER_EGL_DEVICE_ID=str(lease.index),
            OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        status(state='running',gpu_uuid=lease.uuid)
        child=subprocess.Popen(command,env=env);code=child.wait()
        status(state='complete' if code==0 else 'failed',gpu_uuid=lease.uuid,returncode=code)
    finally:
        if child is not None:
            if child.poll() is None:child.terminate()
            child.wait()
        lease.close()
    # The actual worker has ended and GPU capacity is released before hashing
    # or publishing CPU-side artifacts. Existing non-RUA workers are unchanged.
    case=pipeline_output_case(command)
    if case is not None:
        if case.is_dir():
            try:
                from agent_retarget.rua.publication import record_exit,publish
                witness=record_exit(case,code,command)
                result=publish(case,process_exit=witness)
                status(state='complete' if code==0 else 'failed',gpu_uuid=lease.uuid,returncode=code,
                    publication=dict(delivery_complete=result['delivery_complete'],result=str(case/'metrics/RESULT.json')))
            except Exception as exc:
                from agent_retarget.common import dump
                dump(case/'provenance/PUBLICATION_ERROR.json',dict(error_type=type(exc).__name__,error=str(exc),
                    process_returncode=code,delivery_complete=False,physical_execution_repeated=False))
                status(state='complete' if code==0 else 'failed',gpu_uuid=lease.uuid,returncode=code,
                    publication=dict(delivery_complete=False,error_type=type(exc).__name__))
    return code


if __name__=='__main__':raise SystemExit(main())
