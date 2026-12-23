"""Reopen an installed construction without executing an earlier owner program."""
import json

from agent_retarget.common import dump


def _read(path):
    return json.loads(path.read_bytes())


def construction_workspace(root, handle, request):
    """Recover the fully committed scene for this exact request, even before STATE publication."""
    folders = [root/handle, *sorted(root.glob(handle+'_construction_*'))]
    for folder in folders:
        identity = folder/'CONSTRUCTION_REQUEST.json'
        revision = folder/'revision/REVISION.json'
        if identity.is_file() and _read(identity) == request and revision.is_file():
            return folder, revision
    folder = folders[0]
    if folder.exists():
        index = 1
        while (root/f'{handle}_construction_{index:03d}').exists():
            index += 1
        folder = root/f'{handle}_construction_{index:03d}'
    folder.mkdir()
    dump(folder/'CONSTRUCTION_REQUEST.json', request)
    return folder, None
