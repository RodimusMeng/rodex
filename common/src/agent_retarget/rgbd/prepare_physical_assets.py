"""Prepare reusable metric assets with the unchanged shared Flash CoACD profile."""
from pathlib import Path
import argparse
import fcntl
import json
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

# Fixed production Flash CoACD profile; no dependency on a study script.
PARAMETERS=dict(threshold=.07,max_convex_hull=32,preprocess_mode='auto',preprocess_resolution=50,resolution=2000,
    mcts_nodes=20,mcts_iterations=2000,mcts_max_depth=5,pca=False,merge=True,decimate=False,max_ch_vertex=256,extrude=False,apx_mode='ch',seed=1)


def _decompose(mesh_path, output, preprocess_mode):
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    import coacd
    import numpy as np
    import trimesh

    mesh = trimesh.load(mesh_path, force='mesh')
    coacd.set_log_level('warn')
    parts = coacd.run_coacd(
        coacd.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int32)),
        **{**PARAMETERS, 'preprocess_mode': preprocess_mode},
    )
    if not parts:
        raise ValueError('CoACD returned no collision hulls')
    for index, (vertices, faces) in enumerate(parts):
        trimesh.Trimesh(vertices, faces, process=False).export(output / f'{index}.obj')
    mesh.export(output / 'source.obj')


def prepare(mesh_path,cache):
    import hashlib
    from agent_retarget.scene_init.assets import sha

    source_hash = sha(mesh_path)
    key = hashlib.sha256((source_hash + json.dumps(PARAMETERS, sort_keys=True)).encode()).hexdigest()
    folder = Path(cache) / key
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _prepare_locked(mesh_path, source_hash, folder)


def prepare_uniform_scale(mesh_path, parent_receipt, factor, cache):
    """Reuse convex pieces under a verified uniform metric resize."""
    import hashlib
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree
    from agent_retarget.scene_init.assets import sha
    from agent_retarget.scene_init.pipeline import write

    mesh_path, parent_receipt = map(lambda p: Path(p).resolve(), (mesh_path, parent_receipt))
    parent = json.loads(parent_receipt.read_text())
    if not np.isfinite(factor) or factor <= 0 or parent['collision_parameters'] != PARAMETERS:
        raise ValueError('Positive uniform scale and matching convex-decomposition profile required')
    original = Path(parent['source_asset'])
    if sha(original) != parent['source_sha256']:
        raise ValueError('Original visual geometry changed')
    for name, expected in parent['files'].items():
        if sha(parent_receipt.parent/name) != expected:
            raise ValueError('Original collision geometry changed')
    prior = trimesh.load(original, force='mesh')
    current = trimesh.load(mesh_path, force='mesh')
    scaled = prior.vertices * factor
    if (len(current.faces) != len(prior.faces)
            or max(cKDTree(scaled).query(current.vertices)[0].max(),
                   cKDTree(current.vertices).query(scaled)[0].max()) > 2e-6):
        raise ValueError('Visual geometry is not a uniform resize of the original asset')
    source_hash = sha(mesh_path)
    key = hashlib.sha256((source_hash + json.dumps(PARAMETERS, sort_keys=True)).encode()).hexdigest()
    folder = Path(cache) / key
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder/'ASSET.json').exists():
            return _prepare_locked(mesh_path, source_hash, folder)
        paths = []
        for i, old_path in enumerate(parent['collision_paths']):
            old = parent_receipt.parent/Path(old_path).name
            hull = trimesh.load(old, force='mesh')
            if not hull.is_convex or not hull.is_watertight or hull.volume <= 0:
                raise ValueError('Uniform-scale reuse requires validated convex solid pieces')
            hull.apply_scale(factor)
            target = folder/f'{i}.obj'
            hull.export(target)
            paths.append(target)
        physical = folder/'source.obj'
        current.export(physical)
        data = dict(source_asset=str(mesh_path), source_sha256=source_hash,
                    physical_mesh=str(physical), collision_paths=list(map(str, paths)),
                    collision_parameters=PARAMETERS, hulls=len(paths), metric_geometry_preserved=True,
                    files={p.name: sha(p) for p in [physical, *paths]},
                    scaled_collision_parent=dict(path=str(parent_receipt), sha256=sha(parent_receipt),
                                                uniform_factor=float(factor)),
                    estimated_physical_properties=True, physics_or_task_thresholds_changed=False,
                    functional_affordance_proven=False)
        write(folder/'ASSET.json', data)
        return folder, data


def _prepare_locked(mesh_path, source_hash, folder):
    from agent_retarget.scene_init.assets import sha
    from agent_retarget.scene_init.pipeline import write

    record=folder/'ASSET.json'
    if record.exists():
        data=json.loads(record.read_text())
        if data.get('source_sha256')!=source_hash or data.get('collision_parameters')!=PARAMETERS:
            raise ValueError('Prepared asset source or decomposition profile differs')
        for path,value in data['files'].items():
            if sha(folder/path)!=value:raise ValueError('Prepared asset changed')
        # Preserve the immutable old receipt, return canonical current paths.
        data=dict(data,physical_mesh=str(folder/'source.obj'),
            collision_paths=[str(folder/Path(p).name) for p in data['collision_paths']],
            reused_asset_receipt=str(record.resolve()),reused_asset_receipt_sha256=sha(record))
        return folder,data
    # A native assertion must become tool feedback instead of killing the session.
    preprocess_mode = PARAMETERS['preprocess_mode']
    recovery = None
    with TemporaryDirectory(prefix='decompose-', dir=folder) as stage:
        staged = Path(stage)
        result = _run_worker(mesh_path, staged, preprocess_mode)
        if (result.returncode == -signal.SIGABRT and 'TriangleIntersects' in result.stderr
                and 'd0 != d2' in result.stderr):
            # Force the native remeshing pass for this failed triangle query.
            # Only collision proxies are rebuilt. The visual remains the input mesh.
            recovery = dict(initial_returncode=result.returncode,
                            reason='CoACD TriangleIntersects assertion d0 != d2')
            preprocess_mode = 'on'
            staged = staged / 'preprocessed'
            staged.mkdir()
            result = _run_worker(mesh_path, staged, preprocess_mode)
        _check_worker(result, mesh_path)
        hulls = sorted((path for path in staged.glob('*.obj') if path.stem.isdecimal()),
                       key=lambda path: int(path.stem))
        if not hulls or not (staged / 'source.obj').is_file():
            raise ValueError('CoACD worker did not publish a source mesh and collision hulls')
        if sha(mesh_path) != source_hash:
            raise ValueError('Source mesh changed during collision decomposition')
        paths = [path.replace(folder / path.name) for path in hulls]
        physical = (staged / 'source.obj').replace(folder / 'source.obj')
    data=dict(source_asset=str(Path(mesh_path).resolve()),source_sha256=source_hash,
        physical_mesh=str(physical),collision_paths=[str(x) for x in paths],
        collision_parameters=PARAMETERS,hulls=len(paths),metric_geometry_preserved=True,
        files={p.name:sha(p) for p in [physical,*paths]},estimated_physical_properties=True,
        physics_or_task_thresholds_changed=False,functional_affordance_proven=False)
    if recovery is not None:
        data.update(collision_recovery=recovery,
                    effective_collision_parameters={**PARAMETERS, 'preprocess_mode': preprocess_mode})
    write(record,data);return folder,data


def _run_worker(mesh_path, output, preprocess_mode):
    return subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), '--decompose',
         str(Path(mesh_path).resolve()), str(output), preprocess_mode],
        capture_output=True, text=True, errors='replace',
    )


def _check_worker(result, mesh_path):
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[-1200:]
        raise ValueError(
            f'CoACD worker failed ({result.returncode}) for {Path(mesh_path).name}. '
            'Verify the mesh or bind a compiled passive asset for this object. '
            f'{detail}'
        )


def main():
    p=argparse.ArgumentParser();p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--sensors',type=Path,required=True);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True);a=p.parse_args()
    sys.path[:0]=[str(a.runtime/'src'),str(a.runtime/'scripts')]
    rows=[]
    for case in json.loads(a.plan.read_text())['cases']:
        root=a.sensors/case['sequence'];m=json.loads((root/'OBJECT_INPUT.json').read_text())
        for asset in m['object_assets']:
            folder,result=prepare(root/asset['mesh'],a.cache)
            rows.append(dict(object_id=asset['object_id'],cache=str(folder),hulls=result['hulls']))
            print(json.dumps(rows[-1]),flush=True)
    (a.cache/'INDEX.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    if sys.argv[1:2] == ['--decompose']:
        _decompose(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    else:
        main()
