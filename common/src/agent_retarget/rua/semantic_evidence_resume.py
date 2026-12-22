"""Restore the last author and reviewer and exactly the accumulated source images."""
from pathlib import Path

from ..common import digest, dump


def restore(old, output, frames, rotation, evidence, seen):
    from .prelude_semantics import load, render_samples, sample_queries
    needs=old/'NEEDS_EVIDENCE.json'
    if not needs.is_file():
        return None
    result=load(needs)
    history=result['receipts']
    for row in history:
        if digest(row['path'])!=row['sha256']:
            raise ValueError('Parent role receipt changed')
    drafts = [row for row in history if Path(row['path']).name.startswith(
        ('02_card_', 'REVIEW_CANDIDATE_', 'ENTITY_ID_CANDIDATE_'))]
    if not drafts:
        return None
    if result.get('evidence'):
        pages=result['evidence']
        if [x['sha256'] for x in pages[:len(evidence)]]!=[x['sha256'] for x in evidence]:
            raise ValueError('Parent source overview changed')
        for page in pages:
            if digest(page['path'])!=page['sha256'] or any(digest(frames[r['frame']]['path'])!=r['source_sha256'] for r in page['samples']):
                raise ValueError('Parent source page or original image changed')
        evidence[:]=pages
        seen.update((r['frame'],tuple(r['box'])) for page in pages for r in page['samples'])
    else:
        # Older reports bound the independent decisions and rendered JPEGs but
        # did not serialize page metadata. Replay each request against original pixels.
        for i,row in enumerate(history):
            review=Path(row['path'])
            if not review.name.startswith('03_review_'):
                continue
            old_review=load(review)
            if old_review['image_sha256'] != [p['sha256'] for p in evidence]:
                continue
            folder=old/('04_recovered_review' if review.parent!=old else review.stem.replace('03_review_','04_recheck_'))
            if not folder.is_dir():
                continue
            queries=sample_queries(old_review['value']['questions'],frames,seen,4)
            if not queries:continue
            pages=render_samples(frames,queries,output/f'prior_recheck_{i:02}',rotation)
            if [p['sha256'] for p in pages]!=[digest(p) for p in sorted(folder.glob('RGB_*.jpg'))]:
                raise ValueError('Recovered review questions did not reproduce the saved image pages')
            evidence.extend(pages)
    author_binding = drafts[-1]
    author=load(author_binding['path'])
    attachments=[page['sha256'] for page in evidence]
    from .semantic_wire import author_page_hashes
    expected=author_page_hashes(author,evidence) if author.get('host_repair_scope') else attachments[:len(author['image_sha256'])]
    if author['image_sha256']!=expected:
        raise ValueError('Cannot bind latest authored card to retained source images')
    dump(output/'RESTORED_ROLES.json',dict(parent=str(needs),parent_sha256=digest(needs),
         author=author_binding['path'],author_sha256=author_binding['sha256'],feedback=result['reason'],
         reviewer_receipts=[r for r in history if Path(r['path']).name.startswith('03_review_')],
         previously_received_by_author=author['image_sha256'],current_pages=attachments))
    return author['value'],result['reason'],history,author_binding


def restore_review_pages(old, frames, evidence, seen):
    """Restore original pages before matching the author of an interrupted review."""
    from .prelude_semantics import load
    errors=sorted(old.glob('transport/03_review_*/ERROR.json'),key=lambda p:p.stat().st_mtime)
    if not errors or (old/'NEEDS_EVIDENCE.json').is_file():
        return
    error=errors[-1]
    if error.with_name('RESPONSE.json').exists():
        return
    number=error.parent.name.removeprefix('03_review_')
    if not error.with_name('REQUEST.json').is_file():
        return
    expected=load(error.with_name('REQUEST.json'))['image_sha256']
    snapshot=old/f'REVIEW_PAGES_{number}.json'
    record=load(snapshot) if snapshot.is_file() else None
    author=Path(record['author']['path']) if record else old/f'02_card_{number}.json'
    if record and digest(author)!=record['author']['sha256']:
        raise ValueError('Author changed before review retry')
    if not author.is_file():
        return
    author_record=load(author)
    if not author_record.get('host_repair_scope') and author_record['image_sha256']!=expected:
        raise ValueError('Review and author attachments differ')
    if record:
        pages=record['evidence']
    elif (old/'RESTORED_ROLES.json').is_file():
        role=load(old/'RESTORED_ROLES.json')
        if digest(role['parent'])!=role['parent_sha256']:
            raise ValueError('Inherited review evidence changed')
        pages=load(role['parent']).get('evidence',[])
    else:
        return
    from .semantic_wire import author_page_hashes
    if author_record['image_sha256']!=author_page_hashes(author_record,pages):
        raise ValueError('Interrupted review lost the author evidence')
    if [page['sha256'] for page in pages]!=expected:
        return
    for page in pages:
        if digest(page['path'])!=page['sha256'] or any(digest(frames[r['frame']]['path'])!=r['source_sha256'] for r in page['samples']):
            raise ValueError('Source evidence changed before review retry')
    evidence[:]=pages
    seen.update((r['frame'],tuple(r['box'])) for page in pages for r in page['samples'])
