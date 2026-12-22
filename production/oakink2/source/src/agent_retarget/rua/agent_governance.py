"""Bind the maintained upper-level agent guidance to actual request context."""
from pathlib import Path
import hashlib

def load(root=None):
 root=Path(root)if root is not None else Path(__file__).resolve().parents[3]/'library'
 p=root/'AGENT.md'
 if not p.is_file():raise RuntimeError('Agent constitution absent: freeze/copy library/AGENT.md with this runtime, or pass a verified governance record')
 text=p.read_text()
 if not text.strip():raise RuntimeError('Agent constitution is empty')
 return dict(schema='dex-agent-governance-v1',sha256=hashlib.sha256(p.read_bytes()).hexdigest(),text=text,authority='project operation principles; current user task and input permissions take precedence')

def load_prelude_role():
    path = Path(__file__).resolve().parents[3]/'library/prelude/AGENT.md'
    content = path.read_bytes()
    if not content.strip():
        raise ValueError('Prelude role charter is empty')
    return dict(schema='dex-prelude-role-v1',sha256=hashlib.sha256(content).hexdigest(),
                text=content.decode('utf-8'))


def verify(record):
 if record.get('schema')!='dex-agent-governance-v1' or hashlib.sha256(record['text'].encode()).hexdigest()!=record['sha256']:raise ValueError('Agent constitution text/hash differs')
 return record


def freeze_to(runtime, root=None):
 """Copy the actual constitution with a newly frozen runtime, never an active one."""
 import json
 record=load(root)
 target=Path(runtime)/'library'/'AGENT.md'
 if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()!=record['sha256']:
  raise ValueError('Runtime already contains another constitution; create a new runtime version')
 target.parent.mkdir(parents=True,exist_ok=True)
 target.write_text(record['text'])
 receipt=target.with_name('AGENT_BINDING.json')
 value=dict(schema=record['schema'],sha256=record['sha256'],path=str(target.resolve()))
 receipt.write_text(json.dumps(value,indent=2))
 return value
