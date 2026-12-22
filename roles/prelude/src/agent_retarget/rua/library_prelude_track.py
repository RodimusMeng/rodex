"""Compatibility for the historical scene alias which names two different clocks/poses.
Only ordinary user Workbench scripts run this reader. No evidence type or stored file changes.
"""
import ast
from collections.abc import Mapping

ALIAS = 'prelude_source_motion.npz'
RAW = 'motion.npz'


class _Projection(Mapping):
    """Job-local arrays. Repeated indexed reads of ordinary fields stay independent."""
    def __init__(self, archive=None, **projected):
        self._archive = archive
        self._arrays = projected
        self.files = list(projected if archive is None else archive.files)

    def __iter__(self):
        return iter(self.files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, name):
        key = name.removesuffix('.npy') if isinstance(name, str) else name
        if key not in self.files:
            raise KeyError(f'{name} is not a file in the archive')
        if key not in self._arrays:
            if self._archive is None:
                raise ValueError('The current source track is closed.')
            value = self._archive[key]
            if value.dtype.hasobject:
                return value
            self._arrays[key] = value
        return self._arrays[key].copy(order='K')

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._archive is not None:
            self._archive.close()
            self._archive = None
        self._arrays.clear()


def world_motion(path, *args, **kwargs):
    """Keep canonical bytes when present. Project an explicit signed source clock and pose only."""
    import numpy as np
    archive = np.load(path, *args, **kwargs)
    keys = set(archive.files)
    world = {'object_transforms_world', 'time_s', 'object_ids'}
    if world <= keys:
        return _Projection(archive=archive) if world == keys else archive
    required = {'object_ids', 'object_transforms', 'source_time_s', 'world_from_source'}
    with archive:
        if not required <= keys or {'object_transforms_world', 'time_s'} & keys:
            raise ValueError('A complete world track or an explicit source clock and rigid pose is required.')
        src = {k: archive[k] for k in required}
    ids, poses = src['object_ids'], src['object_transforms']
    if (ids.ndim != 1 or not len(ids) or len(set(ids.astype(str))) != len(ids)
            or poses.shape != (len(src['source_time_s']), len(ids), 4, 4) or not np.isfinite(poses).all()):
        raise ValueError('Expected one source pose per timestamp and unique object ID.')
    # python -I ignores PYTHONPATH. Use the same verified runtime reader inside its sandbox.
    try:
        from agent_retarget.scene_init.source import source_times, world_from_source
    except ModuleNotFoundError as error:
        if error.name != 'agent_retarget':
            raise
        from runpy import run_path
        common = run_path('/project/src/agent_retarget/scene_init/source.py')
        source_times, world_from_source = common['source_times'], common['world_from_source']
    return _Projection(time_s=source_times(src), object_ids=ids,
                       object_transforms_world=world_from_source(src) @ poses)


def _name(node):
    return getattr(node, 'id', None)


def _literal(node):
    return node.value if isinstance(node, ast.Constant) else None


def _scene_path(path, tree, nodes):
    if _literal(path) == '/inputs/'+ALIAS:
        return True
    if not isinstance(path, ast.BinOp) or _literal(path.right) != ALIAS or not _name(path.left):
        return False
    var = _name(path.left)
    if sum(_name(n)==var and isinstance(n.ctx, ast.Store) for n in nodes if isinstance(n, ast.Name)) != 1:
        return False
    root = next((n.value for n in tree.body if isinstance(n, ast.Assign) and len(n.targets)==1
                 and _name(n.targets[0])==var and n.lineno<=path.lineno), None)
    if isinstance(path.op, ast.Add):
        return _literal(root) == '/inputs/'
    if isinstance(path.op, ast.Div) and isinstance(root, ast.Call) and len(root.args)==1:
        aliases = {a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom)
                   and n.module=='pathlib' for a in n.names if a.name=='Path'}
        return _name(root.func) in aliases and _literal(root.args[0]) in ('/inputs', '/inputs/')
    return False


def adapt(files, args, direct):
    """Resolve only a single explicit numpy.load on the active Python path, after agent edits."""
    pos = next((i for i, arg in enumerate(args) if isinstance(arg, str) and arg.startswith('/code/')), None)
    if not pos or any(not isinstance(x, str) or not x.startswith('-') for x in args[1:pos]):
        return
    name = args[pos].removeprefix('/code/')
    if name not in files or not name.endswith('.py'):
        return
    try:
        text = files[name].decode()
        tree = ast.parse(text)
    except (SyntaxError, UnicodeError, ValueError, RecursionError):
        return
    if ALIAS not in text and '/inputs/'+ALIAS not in args:
        # A saved method can import a reader. Only an explicitly imported, unambiguous
        # local module declaring the reader itself is eligible. Never patch passive code.
        imported = set()
        for n in tree.body:
            if isinstance(n, ast.ImportFrom) and not n.level and n.module:
                imported.add(n.module+'.py')
            elif isinstance(n, ast.Import):
                imported.update(alias.name+'.py' for alias in n.names)
        owners = [k for k in files if k.endswith('.py') and ALIAS.encode() in files[k]]
        if len(owners)!=1 or owners[0] not in imported or 'object_transforms' in text:
            return
        name = owners[0]
        try:
            text = files[name].decode()
            tree = ast.parse(text)
        except (SyntaxError, UnicodeError, ValueError, RecursionError):
            return
    if '_rua_world_motion' in text or 'from __future__' in text:
        return
    nodes = list(ast.walk(tree))
    keys = {_literal(n) for n in nodes if isinstance(n, ast.Constant)}
    poses = keys & {'object_transforms_world', 'object_transforms'}
    if len(poses) != 1:
        return
    target = poses.pop()
    aliases = {a.asname or a.name for n in tree.body if isinstance(n, ast.Import)
               for a in n.names if a.name == 'numpy'}
    for statement in tree.body:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            continue
        var, call = _name(statement.targets[0]), statement.value
        if not (var and isinstance(call, ast.Call) and call.args and isinstance(call.func, ast.Attribute)
                and _name(call.func.value) in aliases and call.func.attr == 'load'):
            continue
        path = call.args[0]
        path_index = None
        if (isinstance(path, ast.Subscript) and isinstance(path.value, ast.Attribute)
                and _name(path.value.value) == 'sys' and path.value.attr == 'argv'
                and type(_literal(path.slice)) is int and _literal(path.slice) > 0):
            path_index = pos + _literal(path.slice)
            if path_index >= len(args) or args[path_index] != '/inputs/'+ALIAS:
                continue
        elif not _scene_path(path, tree, nodes):
            continue
        if (sum(_name(n)==var and isinstance(n.ctx, ast.Store) for n in nodes if isinstance(n, ast.Name)) != 1
                or not any(isinstance(n, ast.Subscript) and _name(n.value) == var
                           and _literal(n.slice) == target for n in nodes)):
            return
        if text.count(ALIAS) + args.count('/inputs/'+ALIAS) != 1:
            return
        if target == 'object_transforms':
            if path_index is None:
                files[name] = text.replace(ALIAS, RAW).encode()
            else:
                args[path_index] = '/inputs/'+RAW
            direct[direct.index(ALIAS)] = RAW
            return 'raw'
        reader = ("import runpy as _rua_run; _rua_world_motion=_rua_run.run_path("
                  "'/project/src/agent_retarget/rua/library_prelude_track.py')['world_motion']\n"
                  if any('I' in flag or 'E' in flag for flag in args[1:pos]) else
                  'from agent_retarget.rua.library_prelude_track import world_motion as _rua_world_motion\n')
        if call.func.lineno != call.func.end_lineno:
            return
        lines = files[name].splitlines(keepends=True)
        i = call.func.lineno-1
        lines[i] = lines[i][:call.func.col_offset]+b'_rua_world_motion'+lines[i][call.func.end_col_offset:]
        files[name] = reader.encode()+b''.join(lines)
        return 'world'

