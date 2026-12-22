"""Storage for verified camera bytes. Never unlink a published image handle."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from agent_retarget.common import digest, dump


@contextmanager
def render_inputs(output):
    """One private scratch directory for one consumer. Keep it through fallback rendering."""
    # A configured archive cache links its own files. Keep those links on the output FS.
    directory = None
    if os.environ.get('OAKINK2_VERIFIED_VIEW_CACHE'):
        Path(output).mkdir(parents=True, exist_ok=True)
        directory = output
    try:
        tmp = tempfile.TemporaryDirectory(prefix='.camera-read-', dir=directory, ignore_cleanup_errors=True)
    except OSError:
        if directory is not None:
            raise
        Path(output).mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix='.camera-read-', dir=output, ignore_cleanup_errors=True)
    with tmp as root:
        yield Path(root)/'calibrated'


def _exact_packet(owner, index):
    """Find a prior full, same-owner OakInk2 exposure. Recheck all clocks, pixels and transforms."""
    # Requests with a different image store, an explicit external index or a non-OakInk
    # source always run the original provider with its own authority checks.
    if (type(index) is not int or index < 0 or owner.cfg.get('observation_store')
            or os.environ.get('OAKINK2_CALIBRATED_INDEX')
            or os.environ.get('OAKINK2_VERIFIED_VIEW_CACHE')):
        return
    candidates = [info for name, info in reversed(owner.views.items())
                  if re.fullmatch(r'views_[0-9]+', name) and info.get('image_handles')
                  and owner.images[info['image_handles'][0]]['record'].get('frame_index') == index]
    if not candidates:
        return
    import numpy as np
    from agent_retarget.retarget.source_observations import _camera_inputs, calibrated_view_kind
    from agent_retarget.retarget.calibrated_contact_source import verified_oakink_views
    from agent_retarget.scene_init.source import world_from_source
    source = owner.source
    if calibrated_view_kind(source) != 'bound_remote_oakink2_cameras':
        return
    binding = _camera_inputs(source)['remote_camera_binding.json']
    spec = json.loads(Path(binding).read_bytes())
    if spec['source'] != source.original_source_id:
        return
    inputs = {**spec['input_sha256'], str(binding): digest(binding)}
    if any(digest(path) != sha for path, sha in inputs.items()):
        return
    clock = json.loads(Path(spec['clock']).read_bytes())
    with np.load(spec['camera'], allow_pickle=False) as camera:
        names = list(map(str, camera['camera_names']))
        if (not np.array_equal(camera['source_time_s'], [x['source_time_s'] for x in clock['frames']])
                or not np.array_equal(camera['image_frame_ids'], [x['source_frame_id'] for x in clock['frames']])):
            return
    world = world_from_source(source.motion).tolist()
    root = Path(owner.root).resolve()
    for info in candidates:
        receipt = Path(info['path'])
        if (receipt.name != 'VIEWS.json' or receipt.parent.parent != root or receipt.resolve() != receipt
                or not re.fullmatch(r'views_[0-9]+', receipt.parent.name) or digest(receipt) != info['sha256']):
            continue
        packet = json.loads(receipt.read_bytes())
        views = packet['views']
        if (packet['schema'] != 'dex-calibrated-multiview-source-v1'
                or packet['source_dataset'] != source.dataset
                or packet['input_sha256'] != inputs or packet['world_from_source'] != world
                or packet['source_id'] != spec['source'] or not packet['source_clock_unchanged']
                or len(info['image_handles']) != len(names) or not names
                or [x['view_id'] for x in views] != names or packet['available_view_count'] != len(names)
                or clock['view'] not in names):
            continue
        for handle, row in zip(info['image_handles'], views, strict=True):
            name = row['view_id']
            image = Path(row['image'])
            if (not re.fullmatch(r'[a-zA-Z0-9_-]+', name) or image != receipt.parent/(name + '.png')
                    or not stat.S_ISREG(image.lstat().st_mode) or str(image) != owner.images[handle]['path']
                    or row['image_sha256'] != owner.images[handle]['record']['image_sha256']
                    or (name == clock['view'] and row['archive_encoded_sha256'] != clock['frames'][index]['original_sha256'])):
                break
        else:
            verified_oakink_views(packet, spec, clock, index, source.motion)
            if digest(receipt) == info['sha256']:
                return packet


def calibrated_packet(owner, output, index):
    """Publish new handles/manifest at the usual paths. Share only existing sealed pixels."""
    from agent_retarget.retarget.source_observations import export_calibrated_views
    try:
        prior = _exact_packet(owner, index)
    except (OSError, ValueError, KeyError, AttributeError, IndexError, TypeError):
        prior = None
    if prior is not None:
        folder = Path(output).resolve()
        folder.mkdir(exist_ok=False)
        created = []
        try:
            for view in prior['views']:
                target = folder/(view['view_id'] + '.png')
                os.link(view['image'], target, follow_symlinks=False)
                created.append(target)
                if not stat.S_ISREG(target.lstat().st_mode) or digest(target) != view['image_sha256']:
                    raise ValueError('The linked view no longer matches its calibrated image.')
                view['image'] = str(target)
            packet = folder/'VIEWS.json'
            dump(packet, prior)
            return packet
        except (OSError, ValueError):
            for path in reversed(created):
                path.unlink(missing_ok=True)
            folder.rmdir()
    return export_calibrated_views(owner.source, output, index, image_store=owner.cfg.get('observation_store'))


def release_private_reports(root, rows):
    """Release only private renderer interchanges, after the matching IMAGES ledger commits.

    The public renderer and reference checkpoint tool still expose their sheets.
    The contact observer consumes individual views. No caller publishes the
    internal attempt list or the redundant sheet for those invocations.
    """
    folders = set()
    for item in rows.values():
        path = Path(item['path'])
        if (len(path.parts) != len(root.parts) + 4 or not path.is_relative_to(root)
                or path.parent.name != 'views' or path.parent.parent.name not in ('hardware', 'software')
                or not re.fullmatch(r'candidate_[0-9]+\.jpg', path.name)):
            continue
        folders.add(path.parent)
    for folder in folders:
        try:
            if folder.resolve(strict=True) != folder or '..' in folder.parts:
                continue
            report = folder/'VIEWS.json'
            if report.is_symlink():
                continue
            sheet = folder/'views.jpg'
            # Never follow paths read from a receipt, and leave all individual images in place.
            report.unlink(missing_ok=True)
            if not sheet.is_symlink():
                sheet.unlink(missing_ok=True)
        except OSError:
            continue

def _same_session_link(path, candidate, body):
    """Share only bytes from this role and registry. No paths are obtained from an agent."""
    if candidate == path:
        return False
    try:
        before = candidate.lstat()
        if (before.st_mode != 0o100600 or before.st_uid != os.geteuid()
                or before.st_size != len(body) or before.st_nlink >= 256
                or candidate.resolve(strict=True) != candidate or path.parent.resolve(strict=True) != path.parent
                or os.listxattr(candidate)):
            return False
        def identity(st):
            return st.st_dev,st.st_ino,st.st_mode,st.st_uid,st.st_gid,st.st_mtime_ns,st.st_size
        if candidate.read_bytes() != body or identity(candidate.lstat()) != identity(before):
            return False
        # Link only at a newly allocated name. The normal renderer never edits a prior inode.
        os.link(candidate, path, follow_symlinks=False)
    except OSError:
        return False
    try:
        if identity(path.lstat()) == identity(before) and path.read_bytes() == body:
            return True
    except OSError:
        pass
    path.unlink(missing_ok=True)
    return False


def save_pair(image, path):
    """Retain independent catalogue IDs and deliver exactly the original PNG.
    Repeated identical results cost a name, not a second payload. Keep no live pixel cache here.
    """
    import io
    import hashlib
    import uuid
    from agent_retarget.image_payload import role_pairs
    registry = next((p for p in path.parents if p.name in ('pairs', 'source_camera')), None)
    table = role_pairs() if registry is not None and path.is_absolute() else None
    with io.BytesIO() as stream:
        image.save(stream, format='PNG')
        body = stream.getvalue()
    if table is not None:
        key = (registry, hashlib.sha256(body).digest())
        candidate = table.get(key)
        if candidate is not None and _same_session_link(path, candidate, body):
            return
    try:
        dst = path.open('xb')
    except FileExistsError:
        # A retry after a crash may find a previous file. Never truncate its aliases.
        if not stat.S_ISREG(path.lstat().st_mode):
            raise
        reserve = path.with_name('.pair-'+uuid.uuid4().hex)
        with reserve.open('xb') as dst:
            try:
                dst.write(body)
                dst.close()
                os.replace(reserve, path)
            finally:
                reserve.unlink(missing_ok=True)
    else:
        try:
            with dst:
                dst.write(body)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    if table is not None:
        if len(table) >= 2048:
            table.pop(next(iter(table)))
        table[key] = path


def _pack_contact_views(data):
    """Private renderer receipt. Keep every field, including rejected camera attempts.

    All camera plans produced for one scene share one geometry list by reference.
    Store that list once. The public renderer and public diagnostic archives never
    use this wire form. Unrecognized layouts keep their ordinary JSON.
    """
    table = 'shared_framing_geom_ids_v1'
    key = 'framing_geom_ids'
    if (type(data) is not dict or data.get('schema') != 'dex-adaptive-native-contact-views-v2'
            or table in data or type(data.get('views')) is not list
            or type(data.get('attempts')) is not list):
        return data
    rows = data['views'] + data['attempts']
    if not all(type(r) is dict for r in rows):
        return data
    ids = [r[key] for r in rows if key in r]
    if len(ids)<2 or type(ids[0]) is not list or any(value is not ids[0] for value in ids):
        return data
    def pack(s):
        return [{**r, key: None} if key in r else r for r in s]
    return {**data, table:ids[0], 'views':pack(data['views']), 'attempts':pack(data['attempts'])}


def load_contact_views(path):
    """Read either the original renderer result or the short-lived internal packet."""
    data = json.loads(path.read_bytes())
    table = 'shared_framing_geom_ids_v1'
    if table not in data:
        return data
    ids = data.pop(table)
    if data.get('schema') != 'dex-adaptive-native-contact-views-v2' or type(ids) is not list:
        raise ValueError('Invalid contact geometry reference.')
    for row in data['views']+data['attempts']:
        if 'framing_geom_ids' in row:
            if row['framing_geom_ids'] is not None:
                raise ValueError('Conflicting contact geometry references.')
            row['framing_geom_ids'] = ids
    return data
