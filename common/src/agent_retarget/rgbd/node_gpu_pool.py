"""UUID leases across nodes, with conservative admission around legacy leases.

All new dispatchers in a migration must use this protocol. Unmodified legacy
dispatchers cannot see UUID locks; a free legacy index lock is also retained
when possible, but a foreign node's live index lock is never altered.
"""
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import time


def _lock(path):
    stream=path.open('a+')
    try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close();return None
    return stream


def _record(path):
    try:return json.loads(path.read_text())
    except (ValueError,OSError):return {}


class NodeLease:
    def __init__(self,index,uuid,streams):
        self.index,self.uuid,self.streams=index,uuid,streams

    def close(self):
        for stream in self.streams:
            if not stream.closed:stream.close()


class NodeGpuPool:
    def __init__(self,legacy,*,hostname=None,inventory=None,confirm_s=None):
        self.legacy=legacy;self.hostname=hostname or socket.gethostname()
        self.root=Path(legacy.root)/'uuid_leases';self.root.mkdir(parents=True,exist_ok=True)
        self.inventory=inventory or self._inventory
        self.confirm_s=legacy.confirm_s if confirm_s is None else confirm_s
        self.seen={}

    @staticmethod
    def _inventory():
        rows=subprocess.check_output(['nvidia-smi','--query-gpu=uuid',
            '--format=csv,noheader,nounits'],text=True).splitlines()
        return {row.strip() for row in rows if row.strip()}

    def try_acquire(self,label):
        # Legacy acquisition uses this same gate. Never modify a held record.
        with (Path(self.legacy.root)/'pool.lock').open('a+') as gate:
            fcntl.flock(gate,fcntl.LOCK_EX)
            local=set(self.inventory());blocked=set();active=set();held_free={}
            try:
                for path in Path(self.legacy.root).glob('gpu-*.lock'):
                    stream=_lock(path)
                    if stream is not None:
                        held_free[path]=stream;continue
                    identity=_record(path).get('uuid')
                    # A held record without a trustworthy identity is unsafe.
                    if not isinstance(identity,str) or not identity.startswith('GPU-'):
                        return None
                    blocked.add(identity)
                    if identity in local:active.add(identity)
                for path in self.root.glob('GPU-*.lock'):
                    stream=_lock(path)
                    if stream is not None:stream.close();continue
                    identity=path.stem
                    if identity in local:active.add(identity)
                if len(active)>=self.legacy.policy()['max_concurrent_jobs']:return None
                candidates=self.legacy.candidates();now=time.monotonic()
                eligible={uuid for _,uuid in candidates}
                self.seen={uuid:t for uuid,t in self.seen.items() if uuid in eligible}
                for index,uuid in candidates:
                    if uuid not in local or uuid in blocked:continue
                    if not uuid.startswith('GPU-') or '/' in uuid:raise ValueError('Invalid GPU identity')
                    first=self.seen.setdefault(uuid,now)
                    if now-first<self.confirm_s:continue
                    stream=_lock(self.root/f'{uuid}.lock')
                    if stream is None:continue
                    if (index,uuid) not in self.legacy.candidates():
                        stream.close();continue
                    bridge=held_free.pop(Path(self.legacy.root)/f'gpu-{index}.lock',None)
                    # An absent legacy index also needs a bridge against old
                    # dispatchers. A foreign-held existing index stays intact.
                    if bridge is None and not (Path(self.legacy.root)/f'gpu-{index}.lock').exists():
                        bridge=_lock(Path(self.legacy.root)/f'gpu-{index}.lock')
                    streams=[stream]+([bridge] if bridge is not None else [])
                    try:
                        data=dict(pid=os.getpid(),hostname=self.hostname,gpu=index,uuid=uuid,
                            study_job=label,claimed_unix_s=time.time(),scope='node_uuid',
                            policy=self.legacy.policy(),legacy_index_bridge=bridge is not None)
                        for target in streams:
                            target.seek(0);target.truncate();target.write(json.dumps(data));target.flush()
                        return NodeLease(index,uuid,streams)
                    except BaseException:
                        for target in streams:target.close()
                        raise
                return None
            finally:
                for stream in held_free.values():stream.close()
