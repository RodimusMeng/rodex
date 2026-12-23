"""Offline storage candidate. Same JSON, file permissions, atomic publish and fsync."""
import hashlib,json,os,tempfile
from pathlib import Path

_MARK=b'\n  "rounds": [\n'
# Existing runtime dependency, solely for whitespace on the verified version.
# json.dumps remains authoritative for quoting, type conversions and numbers.
def _formatter():
    try:
        import msgspec
        if getattr(msgspec,'__version__','') == '0.22.0':
            return msgspec.json.format
    except (ImportError, OSError, AttributeError):
        pass
    return None

def _pretty(value,fmt):
    if fmt is not None:
        try:
            data=json.dumps(value,separators=(',',':')).encode()
            return fmt(data,indent=2)
        except (ValueError, OverflowError, RecursionError, TypeError):
            pass
    return json.dumps(value,indent=2).encode()

def parts(state):
    rows=state.get('rounds')
    if rows is None and isinstance(state.get('previous_session'),dict) and 'rounds'in state['previous_session']:
        # TRANSPORT_RETRY stores the exact previous session as a nested field.
        envelope=json.dumps(dict(state,previous_session=None),indent=2).encode()
        prefix,center,suffix=envelope.partition(b'\n  "previous_session": null')
        if center:
            yield prefix+b'\n  "previous_session": '
            for piece in parts(state['previous_session']):
                yield piece.replace(b'\n',b'\n  ')
            yield suffix
            return
    if not isinstance(rows,list) or not rows or any(not isinstance(k,str) for k in state):
        yield json.dumps(state,indent=2).encode()
        return
    # Small saves can finish before an optional cold import. This affects
    # whitespace generation only. No row is capped, skipped or compacted.
    import sys
    fmt=None if len(rows)<=12 and 'msgspec' not in sys.modules else _formatter()
    head=_pretty(dict(state,rounds=[]),fmt)
    before,sep,after=head.partition(b'\n  "rounds": []')
    if not sep:raise ValueError('missing rounds header')
    yield before+_MARK
    from .sealed_rows import SessionRows
    for i in range(len(rows)):
        # No string can contain a literal newline after JSON escaping.
        text=rows.emit(i,lambda v:_pretty(v,fmt)) if isinstance(rows,SessionRows) else _pretty(rows[i],fmt).replace(b'\n',b'\n    ')
        yield (b',\n    ' if i else b'    ')+text
    yield b'\n  ]'+after

def measure(state):
    rows=state.get('rounds')
    if not isinstance(rows,list):return len(json.dumps(state).encode())
    return (len(json.dumps(dict(state,rounds=[])).encode())+
            sum(len(json.dumps(r).encode()) for r in rows)+2*max(0,len(rows)-1))

def save_full(path,state,*,pending=None,publish=None):
    from agent_retarget.storage_pressure import durable_write
    return durable_write(_write_snapshot, path, state, pending=pending, publish=publish)


def _write_snapshot(path,state,*,pending=None,publish=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256();n=0;tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.session-',delete=False,buffering=1048576)as f:
            tmp=Path(f.name)
            for chunk in parts(state):
                f.write(chunk);h.update(chunk);n+=len(chunk)
            f.flush();os.fsync(f.fileno())
        sig=h.hexdigest()
        if pending is not None:
            if publish is None:raise ValueError('tail publisher required')
            publish(path.parent,dict(pending,published=sig))
        os.replace(tmp,path)
        fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
        return sig,n
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
