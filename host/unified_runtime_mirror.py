"""Bind one fully qualified read-only release to its canonical src inside pfs_exec."""
from pathlib import Path
import hashlib,sys,fcntl,os,json,stat,shutil,tempfile
# Selection always comes from the single active release. Cache content is
# still verified against the complete released source inventory.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from unified_production import active
CACHE=Path('/tmp/rodex-src-'+str(os.getuid()))
def sha(b):return hashlib.sha256(b).hexdigest()
def manifest(ref):
 p=Path(ref['path']); raw=p.read_bytes()
 if (p.parent.name!='runtime_release_'+ref['sha256'][:20] or p.name!='RELEASE_MANIFEST.json' or sha(raw)!=ref['sha256']):raise ValueError('unexpected release identity')
 return {k:v for k,v in json.loads(raw)['files'].items() if k.startswith('src/')}
def mkdir(p):
 p.mkdir(exist_ok=True,mode=0o700)
 if p.is_symlink() or p.stat().st_uid!=os.getuid() or p.stat().st_mode & 0o077:raise ValueError('cache owner or permissions')
def verify(d,files):
 if d.is_symlink() or not d.is_dir() or (d/'src').is_symlink():raise ValueError('source root')
 got={}
 for p in (d/'src').rglob('*'):
  m=p.lstat().st_mode
  if stat.S_ISLNK(m) or m&0o222:raise ValueError('mutable source')
  if stat.S_ISDIR(m):continue
  if not stat.S_ISREG(m):raise ValueError('nonregular source')
  got[str(p.relative_to(d))]=dict(sha256=sha(p.read_bytes()),executable=bool(m&0o111))
 if got!=files:raise ValueError('source inventory differs from signed release')
def populate(ref,seed=None):
 files=manifest(ref);root=Path(ref['path']).parent;dest=CACHE/root.name
 mkdir(CACHE)
 if dest.exists():
  verify(dest,files)
  return dest
 with (CACHE/'build.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if dest.exists():
   verify(dest,files)
   return dest
  objects=CACHE/'objects';mkdir(objects)
  tmp=Path(tempfile.mkdtemp(dir=CACHE,prefix='.build-'))
  for n,spec in files.items():
   if '..' in Path(n).parts or str(Path(n))!=n:raise ValueError('invalid source path')
   p=tmp/n;p.parent.mkdir(parents=True,exist_ok=True)
   obj=objects/(spec['sha256']+str(int(spec['executable'])))
   if not obj.exists():
    src=(seed/obj.name if seed and (seed/obj.name).exists() else root/n)
    data=src.read_bytes()
    if src.is_symlink() or sha(data)!=spec['sha256']:raise ValueError('source digest')
    t=tmp/'object';t.write_bytes(data);t.chmod(0o555 if spec['executable'] else 0o444);t.replace(obj)
   os.link(obj,p)
  for p in tmp.rglob('*'):
   if p.is_dir():p.chmod(0o555)
  tmp.chmod(0o555);verify(tmp,files);tmp.rename(dest)
 return dest
def main():
 pool=Path(sys.argv[1]).resolve(strict=True)
 _,release,_=active(pool)
 seen=set()
 for stage in ('P','K','D'):
  ref=release['stages'][stage]['runtime']
  if ref['sha256'] in seen:continue
  seen.add(ref['sha256'])
  code=populate(ref)
  print(code,Path(ref['path']).parent)
if __name__=='__main__':
 main()
