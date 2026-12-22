"""Same-role visual blobs and strictly ordered wire items; no receipt promotion."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
import os
import re
import shutil

from agent_retarget.common import verified_digest
from agent_retarget.image_payload import image_payload


MAX_ACTIVE_IMAGES = 15  # Keep the already qualified total dispatch count.
MAX_ACTIVE_ENCODED_BYTES = 12 * 1024 * 1024


def current_visual_metadata(path, expected_sha256):
    """Measure the current wire image independently of optional history storage."""
    path = Path(path)
    checksum, url = image_payload(path)
    if checksum != expected_sha256:
        raise ValueError('Current attachment differs from the image evidence.')
    return dict(sha256=checksum, bytes=path.stat().st_size, encoded_bytes=len(url))


class AttachmentStore:
    def __init__(self, root):
        self.directory = Path(root)/'response_attachments'

    def path(self, metadata):
        digest=metadata['sha256']
        if not re.fullmatch(r'[a-f0-9]{64}',digest):
            raise ValueError('Use a SHA-256 attachment identity.')
        path=self.directory/digest
        if path.stat().st_size!=metadata['bytes'] or verified_digest(path)!=digest:
            raise ValueError('Archived media does not match the sealed pixel identity.')
        return path

    def stage(self, paths, expected):
        if len(paths)!=len(expected):
            raise ValueError('Vision inputs and identities differ.')
        if not paths:return []
        self.directory.mkdir(exist_ok=True)
        result=[]
        for supplied, digest in zip(paths,expected,strict=True):
            path=Path(supplied).resolve(strict=True)
            metadata=current_visual_metadata(path,digest)
            checksum=metadata['sha256']
            target=self.directory/checksum
            if not target.is_file():
                # Copy to immutable storage, not a link to a possibly edited
                # workbench file. One content entry per hash within this case.
                with NamedTemporaryFile(dir=self.directory,prefix='.staging-',delete=False) as stream:
                    tmp=Path(stream.name)
                    try:
                        with path.open('rb') as source:shutil.copyfileobj(source,stream)
                        stream.flush()
                        if verified_digest(tmp)!=checksum:raise ValueError('Attachment changed while storing.')
                        stream.close()
                        tmp.chmod(0o444)
                        os.replace(tmp,target)
                    finally:tmp.unlink(missing_ok=True)
            self.path(metadata)
            result.append(metadata)
        return result

    def release_inactive(self, keep):
        """Remove only unused immutable request copies. Keep originals, receipts and the current epoch."""
        keep=set(keep)
        try:
            if not self.directory.is_dir() or self.directory.is_symlink():return
            for path in self.directory.iterdir():
                if path.name in keep or not re.fullmatch(r'[a-f0-9]{64}',path.name):continue
                if not path.is_symlink() and path.is_file():path.unlink(missing_ok=True)
        except OSError:
            pass  # Optional cache reclamation must not block a physical task.

    def retained_item(self, event, model_folder):
        media=event.get('visual_items_v1',[])
        if not media:return None
        if [item['sha256'] for item in media]!=event['attached_images']:
            raise ValueError('The old image item and its event do not match.')
        from .image_delivery import verify_received_images
        actual=verify_received_images(model_folder/'RECEIVED_IMAGES.json')
        if [row['image_sha256'] for row in actual]!=event['attached_images']:
            raise ValueError('Only the pixels actually received belong in history.')
        return dict(role='user',visual=media)

    def resolve(self, items):
        # Availability is checked once per distinct content identity.
        # Preserve item order and every exact evidence association on the wire.
        unique = {}
        for item in items:
            for row in item.get('visual',()):
                key=row['sha256']
                if key in unique and unique[key]!=row:raise ValueError('Image metadata disagrees for the same hash.')
                unique[key]=row
        if not unique:return items
        with ThreadPoolExecutor(max_workers=min(4,len(unique))) as pool:
            checked=dict(zip(unique,pool.map(self.path,unique.values()),strict=True))
        return [dict(role='user',image_paths=[dict(path=str(checked[row['sha256']]),sha256=row['sha256'])
                                             for row in item['visual']])
                if 'visual' in item else item for item in items]


def visual_compaction(items, current):
    retained=[row for item in items for row in item.get('visual',[])]
    active=retained+current
    return (len(active)>MAX_ACTIVE_IMAGES or sum(x['encoded_bytes'] for x in active)>MAX_ACTIVE_ENCODED_BYTES),retained


def history_wire_items(history):
    """Convert exactly to the wire representation used when the event was current."""
    result=[]
    for item in history:
        if set(item)=={'role','content'} and item['role'] in ('user','assistant') and isinstance(item['content'],str):
            content=([dict(type='input_text',text=item['content'])] if item['role']=='user' else item['content'])
            result.append(dict(role=item['role'],content=content))
        elif set(item)=={'role','image_paths'} and item['role']=='user' and isinstance(item['image_paths'],list):
            content=[]
            for row in item['image_paths']:
                checksum,url=image_payload(row['path'])
                if checksum!=row['sha256']:raise ValueError('Previously received image pixels changed.')
                content.append(dict(type='input_image',image_url=url))
            if not content:raise ValueError('Empty historical image item')
            result.append(dict(role='user',content=content))
        else:raise ValueError('History accepts only stage public text and sealed image items')
    return result
