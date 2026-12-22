"""Scope strong-input evidence and bound semantic revisions by observed progress."""
from pathlib import Path
import json
from agent_retarget.common import dump, verified_digest

EVIDENCE_RULE = (
    "Use original RGB for claims marked observed, including grip surfaces, occlusion, visible orientation and support. "
    "The supplied GT describes object-frame motion in world coordinates. Cite a GT row, reference, unit and source time "
    "for a quantitative target. Store such a target in the checkpoint/test with its GT basis. A GT height, quaternion or "
    "sub-millimetre drift is never a visible RGB fact. When GT and RGB disagree, retain each observation and its authority. "
    "Hands in the source are native hand roles. Only the supplied physical mesh IDs are eligible for the reuse disposition."
)

def revision_numbers(output, configured, adaptive):
    if not adaptive:
        yield from range(configured)
        return
    output = Path(output)
    best = None
    stale = 0
    history = []
    i = 0
    seen = set()
    while stale < 5:
        yield i
        val = output/f'02_validation_{i:02d}.json'
        gaps = output/f'03_gaps_{i:02d}.json'
        if gaps.is_file():
            issues = json.loads(gaps.read_bytes())['gaps']
            critical = sum(isinstance(x,dict) and x.get('severity')=='critical' for x in issues)
            score = (2,-critical,-len(issues))
        elif val.is_file():
            record = json.loads(val.read_bytes())
            issues = record.get('errors') or [record.get('error','invalid candidate')]
            score = (1 if 'errors' in record else 0,0,-len(issues))
        else:
            score = (0,0,-1)
        improved = best is None or score > best
        if improved:
            best = score
        # The count can stay constant while the owner is correcting different
        # entities. Only an already seen candidate, evidence and failure repeat.
        from hashlib import sha256
        card = output/f'02_card_{i:02d}.json'
        authored = json.loads(card.read_bytes()) if card.is_file() else {}
        fingerprint = sha256(json.dumps([authored.get('value'), authored.get('image_sha256'),
            issues if gaps.is_file() or val.is_file() else [], score],
            sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        repeated = fingerprint in seen
        seen.add(fingerprint)
        stale = stale+1 if repeated and not improved else 0
        history.append(dict(round=i,score=list(score),improved=improved,consecutive_without_improvement=stale, repeated_state=repeated, fingerprint=fingerprint))
        dump(output/'SEMANTIC_PROGRESS.json',dict(history=history,stop_after_stale=5,stalled=stale>=5))
        i+=1

def gt_source(descriptor):
    path=descriptor['motion']
    actual=verified_digest(path)
    if descriptor['input_sha256'].get(path)!=actual:
        raise ValueError('Changed object GT source')
    return dict(path=path,sha256=actual,units='metres',frame='world',
                role='object motion targets; original RGB is the authority for visible hand and object observations')
