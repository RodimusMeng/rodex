"""Native session commit tail. The original owner holds both mutation leases.
In-flight reads use summary(). External recovery calls materialize only under
the original locks. Full SESSION remains canonical at rest, transfer and exit.
"""
import json, hashlib, tempfile, os
from pathlib import Path
NAME = 'SESSION.tail.json'
STAGE = 'reference.native_operation'

def _sha(data):
    return hashlib.sha256(data).hexdigest()

def _encode(value):
    return json.dumps(value,separators=(',',':')).encode()

def _sync(root):
    fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def _store(path,data):
    from agent_retarget.storage_pressure import durable_write
    return durable_write(_write_tail, path, data)


def _write_tail(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.session-',delete=False) as f:
        t=Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            t.unlink(missing_ok=True)
            raise
    try:
        os.replace(t,path)
        _sync(path.parent)
    finally:t.unlink(missing_ok=True)

def _save(root,body):
    _store(root/NAME,_encode(dict(data=body,sha256=_sha(_encode(body)))))

def _get(root):
    a=json.loads((root/NAME).read_bytes())
    p=a['data']
    if (_sha(_encode(p))!=a['sha256'] or p['session']!=str(root) or p['schema']!=1
        or p['meta']['stage']!=STAGE or p['n']!=p['start']+len(p['rows'])):
        raise ValueError('Session tail identity changed')
    return p

def summary(root):
    p=_get(root)
    return dict(p['meta'],rounds=range(p['n']))

def _restore(root,p):
    raw=(root/'SESSION.json').read_bytes()
    digest=_sha(raw)
    if digest==p.get('published'):
        return None
    if digest!=p['base']:
        raise ValueError('Unexpected base checkpoint')
    state=json.loads(raw)
    rows=state['rounds']
    if state['stage']!=STAGE or len(rows)!=p['start']:
        raise ValueError('Session base mismatch')
    for item in p['rows']:
        i=len(rows)
        folder=root/f'round_{i:03d}'
        dec=json.loads((folder/'model/decision.json').read_bytes())
        execution=json.loads((folder/'program/RESULT.json').read_bytes())
        row=dict(round=i,explanation=dec['explanation'],program=dec['program'],execution=execution)
        row.update(item['host'])
        if (row['round']!=i or _sha(_encode(row))!=item['sha256'] or
            execution.get('tool_calls')!=json.loads((folder/'program/TOOL_TRACE.json').read_bytes())):
            raise ValueError('Original committed decision, result or tool evidence changed')
        rows.append(row)
    return dict(p['meta'],rounds=rows)

def materialize(root):
    """Idempotent after abrupt exit. No inference, tool execution or acceptance."""
    try:p=_get(root)
    except FileNotFoundError:return False
    state=_restore(root,p)
    if state is not None:
        from .session_writer import save_full
        save_full(root/'SESSION.json',state,pending=p,publish=_save)
    (root/NAME).unlink()
    _sync(root)
    return True

class SessionCommit:
    def __init__(self,root,state):
        self.root=root
        self.state=state
        self.pending=None
        self.enabled=state['stage']==STAGE
        self.base=None
        self.rows=[]
        self.extra_bytes=0
        if self.enabled and (root/NAME).exists():
            raise ValueError('Unmaterialized committed history at entry')

    def full(self):
        from .session_writer import save_full
        digest,size=save_full(self.root/'SESSION.json',self.state,pending=self.pending,publish=_save)
        if self.pending is not None:
            (self.root/NAME).unlink()
            _sync(self.root)
        self.pending=None
        self.start=len(self.state['rounds'])
        self.base=digest
        self.rows=[]
        self.extra_bytes=0
        self.size=size

    def checkpoint(self):
        if self.pending is not None:self.full()

    def commit(self):
        state=self.state
        rows=state['rounds']
        if (not self.enabled or self.base is None or state['status']!='running'
            or len(rows)-self.start>64):
            return self.full()
        i=self.start+len(self.rows)
        if len(rows)==i+1:
            row=rows[i]
            if row['round']!=i or row.get('accepted_by_host'):
                return self.full()
            # Use only the original sealed pair. Missing files or differing
            # serialization use the compatible full snapshot instead.
            folder=self.root/f'round_{i:03d}'
            try:
                dec=json.loads((folder/'model/decision.json').read_bytes())
                execution=json.loads((folder/'program/RESULT.json').read_bytes())
                host={k:v for k,v in row.items() if k not in ('round','program','explanation','execution')}
                rebuilt=dict(round=i,explanation=dec['explanation'],program=dec['program'],execution=execution,**host)
                data=_encode(row)
                valid=(_encode(rebuilt)==data and execution.get('tool_calls')==json.loads((folder/'program/TOOL_TRACE.json').read_bytes()))
            except (OSError,KeyError,ValueError,TypeError):
                valid=False
            if not valid:return self.full()
            self.rows.append(dict(host=host,sha256=_sha(data)))
            self.extra_bytes+=len(data)*2+4096
        elif len(rows)!=i:
            raise ValueError('Session index out of sequence')
        head=dict(schema=1,session=str(self.root),base=self.base,start=self.start,n=len(rows),
                  meta=dict(state,rounds=None),rows=list(self.rows))
        _save(self.root,head)
        self.pending=head

    def reserve(self):
        # The legacy preflight serialized all completed rounds a third time.
        # Retain its free space check, with an upper bound from original bytes.
        return self.size+self.extra_bytes+2*len(_encode(dict(self.state,rounds=None)))
