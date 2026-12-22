"""Versioned native contact endpoints in independently verifiable Arrow IPC batches."""
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .contact_legacy_index import LegacyRows, stamp

FORMAT = 'dex.contact-arrow.v1'
PATCH = ('other_geom','other_geom_id','object_geom_id','group','position_world_m',
         'normal_on_object_world','normal_force_n','wrench_world_com')
BATCH_BYTES = 1 << 20
SHARD_BYTES = 64 << 20


def _json(value):
    return json.dumps(value, ensure_ascii=True, separators=(',',':')).encode()


def _schema(pa):
    return pa.schema([('endpoint',pa.int32()),('object',pa.string()),('kind',pa.int8()),
        ('other_geom',pa.string()),('other_geom_id',pa.int64()),('object_geom_id',pa.int64()),
        ('group',pa.string()),('position_world_m',pa.list_(pa.float64())),
        ('normal_on_object_world',pa.list_(pa.float64())),('normal_force_n',pa.float64()),
        ('wrench_world_com',pa.list_(pa.float64())),('extra',pa.large_binary())])


def _sync_folder(path):
    fd=os.open(path,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


class ArrowContactWriter:
    """Called directly from the independent solver's endpoint observation callback."""
    def __init__(self,path,*,source_times,ticks,sim_times,dependencies=None):
        self.path=Path(path)
        self.clock={'source_s':list(map(float,source_times)), 'sim_s':list(map(float,sim_times))}
        step=0
        self.clock['end_microstep']=[]
        for n in ticks:
            step+=int(n); self.clock['end_microstep'].append(step)
        if len({len(x) for x in self.clock.values()})!=1:
            raise ValueError('Endpoint clocks must have identical length')
        self.dependencies=dependencies or {}
        self.count=0
        self.pending={'summary':[], 'patch':[]}
        self.estimate={'summary':0, 'patch':0}
        self.shards=[]; self.batches=[]
        self.temp=None; self.identity=None

    def __enter__(self):
        import pyarrow as pa
        self.pa=pa; self.schema=_schema(pa)
        return self

    def _add(self, oid, kind, values, raw=None, *, stream=None):
        stream=stream or ("summary" if kind in (0,2) else "patch")
        row={'endpoint':self.count,'object':oid,'kind':kind,**values,'extra':raw}
        self.pending[stream].append(row)
        self.estimate[stream]+=256+len((oid or '').encode())+len((values.get('other_geom') or '').encode())+len(raw or b'')
        if self.estimate[stream]>=BATCH_BYTES//2: self._flush(stream)

    def _patch(self, oid, patch):
        if (tuple(patch)==PATCH and type(patch['other_geom']) is str and type(patch['group']) is str and
            all(type(patch[k]) is int and -(1<<63)<=patch[k]<(1<<63) for k in PATCH[1:3]) and
            type(patch['normal_force_n']) is float and
            all(type(patch[k]) is list and len(patch[k])==n and all(type(v) is float for v in patch[k])
                for k,n in ((PATCH[4],3),(PATCH[5],3),(PATCH[7],6)))):
            self._add(oid,1,patch)
        else:
            # Preserve the full original record, including unknown fields, order and nulls.
            self._blob(oid,3,patch)

    def _blob(self,oid,kind,value):
        raw=_json(value)
        for start in range(0,len(raw),BATCH_BYTES//8):
            end=start+BATCH_BYTES//8
            self._add(oid,kind if end>=len(raw) else 4,{},raw[start:end],stream="summary" if kind==2 else "patch")

    def append_generated(self,object_ids,measure):
        if not object_ids: self._add(None,0,{})
        for oid in object_ids:
            fields=measure(oid,lambda p:self._patch(oid,p))
            if 'contacts' not in fields or fields['contacts'] is not None:
                raise ValueError('Expected streamed contact patches')
            self._blob(oid,2,fields)
        self.count+=1

    def append(self,row):
        def feed(oid,emit):
            fields=row[oid]
            for contact in fields['contacts']: emit(contact)
            return dict(fields,contacts=None)
        self.append_generated(row,feed)

    def _flush(self,stream):
        if self.pending[stream]:
            self._write_batch(self.pending[stream],stream)
            self.pending[stream]=[]; self.estimate[stream]=0

    def _write_batch(self,rows,stream):
        pa=self.pa
        batch=pa.RecordBatch.from_pylist(rows,schema=self.schema)
        sink=pa.BufferOutputStream()
        options=pa.ipc.IpcWriteOptions(compression='zstd')
        with pa.ipc.new_stream(sink,self.schema,options=options) as writer:
            writer.write_batch(batch)
        data=memoryview(sink.getvalue())
        if len(data)>BATCH_BYTES:
            if len(rows)==1: raise ValueError('One Arrow record exceeds the batch limit')
            mid=len(rows)//2
            self._write_batch(rows[:mid],stream); self._write_batch(rows[mid:],stream)
            return
        if self.temp and self.temp.tell()+len(data)>SHARD_BYTES: self._seal_shard()
        if not self.temp:
            self.temp=tempfile.NamedTemporaryFile(dir=self.path.parent,prefix='.contact-shard-',delete=False)
            self.shard_hash=hashlib.sha256()
        start=self.temp.tell()
        self.temp.write(data); self.shard_hash.update(data)
        pairs=sorted({(r['object_geom_id'],r['other_geom_id']) for r in rows if r['kind']==1})
        self.batches.append(dict(stream=stream,shard=len(self.shards),offset=start,bytes=len(data),
            sha256=hashlib.sha256(data).hexdigest(),first=rows[0]['endpoint'],last=rows[-1]['endpoint'],
            objects=sorted({r['object'] for r in rows if r['object'] is not None}),geom_pairs=pairs,
            untyped_contact=any(r['kind'] in (3,4) for r in rows)))

    def _seal_shard(self):
        handle=self.temp
        handle.flush(); os.fsync(handle.fileno())
        sha=self.shard_hash.hexdigest(); size=handle.tell()
        name='CONTACTS.'+sha+'.arrow'
        tmp=Path(handle.name); handle.close()
        try:
            try: os.chmod(tmp,0o444); os.link(tmp,self.path.parent/name)
            except FileExistsError:
                # A crashed earlier writer may have published the identical shard.
                with (self.path.parent/name).open('rb') as old:
                    if hashlib.file_digest(old,'sha256').hexdigest()!=sha:
                        raise ValueError('Existing content-addressed shard is corrupt')
        finally:
            tmp.unlink(missing_ok=True)
        self.temp=None
        self.shards.append(dict(name=name,bytes=size,sha256=sha))

    def __exit__(self,typ,exc,tb):
        try:
            if typ:return
            if self.count!=len(self.clock['source_s']):
                raise ValueError('Incomplete endpoint contact archive')
            for stream in self.pending: self._flush(stream)
            if self.temp: self._seal_shard()
            _sync_folder(self.path.parent)
            value=dict(format=FORMAT,endpoints=self.count,clocks=self.clock,batches=self.batches,
                shards=self.shards,dependencies=self.dependencies,coordinates='world',moment_origin='object COM',
                sampling='contacts observed at control endpoints after the indicated solver microstep')
            value['io']={'actual_ipc_bytes':sum(s['bytes'] for s in self.shards),'producer_hash_reread_bytes':0}
            payload=_json(value); self.signature=hashlib.sha256(payload).hexdigest()
            with tempfile.NamedTemporaryFile(dir=self.path.parent,delete=False) as f:
                tmp=Path(f.name)
                try:
                    f.write(payload); f.flush(); os.fsync(f.fileno())
                    os.chmod(tmp,0o444); os.link(tmp,self.path)
                finally: tmp.unlink(missing_ok=True)
            _sync_folder(self.path.parent)
            self.identity=stamp(self.path.stat())
        finally:
            if self.temp:
                self.temp.close(); Path(self.temp.name).unlink(missing_ok=True)

    def sealed_sha256(self):
        if self.identity is None or self.identity!=stamp(self.path.stat()):
            raise ValueError('Contact index has changed or is not sealed')
        return self.signature


class ArrowRows(Sequence):
    def __init__(self,path,expected=None):
        self.path=Path(path)
        raw=self.path.read_bytes(); self.sha256=hashlib.sha256(raw).hexdigest()
        if expected and self.sha256!=expected: raise ValueError('Changed contact manifest')
        self.manifest=json.loads(raw)
        if self.manifest['format']!=FORMAT: raise ValueError('Unknown contact manifest')
        self.batches=self.manifest['batches']
        self.by_stream={}
        for i,record in enumerate(self.batches):
            group=record.get('stream','mixed')
            ids,first,last=self.by_stream.setdefault(group,([],[],[]))
            ids.append(i); first.append(record['first']); last.append(record['last'])
        self.cached={}
        self.io=dict(index_bytes=len(raw),range_bytes=0,batch_reads=0)
    def __len__(self): return self.manifest['endpoints']
    def metadata(self): return self.manifest
    def _batch(self,i):
        group=self.batches[i].get('stream','mixed')
        if group not in self.cached or self.cached[group][0]!=i:
            import pyarrow as pa
            r=self.batches[i]; shard=self.manifest['shards'][r['shard']]
            if shard['name']!='CONTACTS.'+shard['sha256']+'.arrow' or len(shard['sha256'])!=64 or any(c not in '0123456789abcdef' for c in shard['sha256']):
                raise ValueError('Invalid shard identifier')
            with (self.path.parent/shard['name']).open('rb') as f:
                f.seek(r['offset']); data=f.read(r['bytes'])
            if hashlib.sha256(data).hexdigest()!=r['sha256']: raise ValueError('Corrupt contact batch')
            self.io['range_bytes']+=len(data); self.io['batch_reads']+=1
            batch=pa.ipc.open_stream(data).read_next_batch()
            if batch.schema!=_schema(pa): raise ValueError('Unexpected contact schema')
            frames=batch.column(0).to_pylist()
            self.cached[group]=i,batch,frames
        return self.cached[group][1:]
    def __getitem__(self,i):
        if isinstance(i,slice): return [self[k] for k in range(*i.indices(len(self)))]
        if i<0: i+=len(self)
        if not 0<=i<len(self): raise IndexError(i)
        return self._endpoint(i)
    def _endpoint(self,i,summary_only=False):
        result={}; patches={}
        for group in ('mixed','summary','patch'):
            if group not in self.by_stream or (summary_only and group=='patch'): continue
            ids,first,last=self.by_stream[group]
            pieces=bytearray()
            for idx in ids[bisect_left(last,i):bisect_right(first,i)]:
                batch,frames=self._batch(idx)
                lo,hi=bisect_left(frames,i),bisect_right(frames,i)
                for row in batch.slice(lo,hi-lo).to_pylist():
                    kind=row['kind']; oid=row['object']
                    if kind==1:
                        if not summary_only: patches.setdefault(oid,[]).append({k:row[k] for k in PATCH})
                    elif kind==4: pieces.extend(row['extra'])
                    elif kind in (2,3):
                        if pieces:
                            pieces.extend(row['extra']); value=json.loads(pieces); pieces.clear()
                        else: value=json.loads(row['extra'])
                        if kind==3:
                            if not summary_only: patches.setdefault(oid,[]).append(value)
                        else: result[oid]=value
                    elif kind!=0: raise ValueError('Unknown Arrow contact row')
            if pieces: raise ValueError('Incomplete Arrow contact field')
        if not summary_only:
            for oid,value in result.items(): value['contacts']=patches.pop(oid,[])
            if patches: raise ValueError('Missing Arrow endpoint summary')
        return result
    def summary(self, endpoint):
        if not 0 <= endpoint < len(self):
            raise IndexError(endpoint)
        return self._endpoint(endpoint,True)
    def summaries(self):
        for i in range(len(self)): yield self._endpoint(i,True)
    def rows(self,first_step=0,last_step=None):
        for i in range(first_step,len(self) if last_step is None else last_step+1): yield self[i]
    def materialize(self): return list(self)
    def __enter__(self): return self
    def __exit__(self,*exc): self.cached.clear()


def indexed_session(path,expected_sha256=None):
    path=Path(path)
    with path.open('rb') as f:
        while chunk:=f.read(128):
            if chunk.lstrip():
                return (ArrowRows if chunk.lstrip().startswith(b'{') else LegacyRows)(path,expected_sha256)
    raise ValueError('Empty contact archive')


def export_json(path,output,expected_sha256):
    """Explicit legacy export. Authenticate source ranges and reuse a sealed prior export."""
    from .contact_archive import ContactWriter
    from .contact_legacy_index import _publish
    import fcntl
    source=Path(path).resolve(strict=True)
    output=Path(output)
    if source==output.resolve(): raise ValueError('Choose a dedicated compatibility export')
    output.parent.mkdir(parents=True,exist_ok=True)
    side=output.with_suffix(output.suffix+'.export.json')
    with (output.parent/(output.name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with indexed_session(source,expected_sha256) as rows:
            if side.is_file() and output.is_file():
                previous=json.loads(side.read_bytes())
                if (previous['source_sha256']==rows.sha256 and
                        previous['file_identity']==stamp(output.stat())): return previous
                raise ValueError('Existing export belongs to a different archive or has changed')
            staged=side.with_suffix('.pending')
            artifact=output.with_suffix(output.suffix+'.exporting')
            if staged.is_file():
                pending=json.loads(staged.read_bytes())
                if pending['source_sha256']!=rows.sha256:
                    raise ValueError('Interrupted export belongs to another archive')
                if output.exists():
                    identity=stamp(output.stat())
                    if identity!=pending['file_identity']:
                        if identity[:4]!=pending['file_identity'][:4]:
                            raise ValueError('Published export changed after interruption')
                        with output.open('rb') as recovered:
                            checksum=hashlib.sha256()
                            while block:=recovered.read(2**20): checksum.update(block)
                        if checksum.hexdigest()!=pending['output_sha256'] or stamp(output.stat())!=identity:
                            raise ValueError('Interrupted export bytes changed')
                elif artifact.is_file() and stamp(artifact.stat())==pending['file_identity']:
                    os.rename(artifact,output)
                    _sync_folder(output.parent)
                else:
                    raise ValueError('Interrupted export has lost its verified data')
                # A rename can advance ctime; compare the retained inode and content
                # hash on recovery if timestamps differ. The ordinary path is single-pass.
                pending['file_identity']=stamp(output.stat())
                _publish(side,_json(pending))
                staged.unlink()
                return pending
            if output.exists(): raise FileExistsError(output)
            with ContactWriter(artifact) as writer:
                for endpoint in rows: writer.append(endpoint)
            binding=dict(source_sha256=rows.sha256,output_sha256=writer.sealed_sha256(),
                         file_identity=stamp(artifact.stat()),endpoints=len(rows))
            _publish(staged,_json(binding))
            os.rename(artifact,output)
            _sync_folder(output.parent)
            binding['file_identity']=stamp(output.stat())
            _publish(side,_json(binding))
            staged.unlink()
            return binding


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description='Export native contact evidence as legacy endpoint JSON')
    parser.add_argument('manifest',type=Path)
    parser.add_argument('sha256')
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    print(json.dumps(export_json(args.manifest,args.output,args.sha256)))
