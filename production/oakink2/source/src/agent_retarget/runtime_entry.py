"""Run one RUA entry point from a selected checkout, ahead of site defaults."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys


STAGES = ('pipeline', 'prelude', 'kinematic_retarget', 'native_dynamics', 'reference')


def live_mode(environ):
    value = environ.get('DEX_RUA_LIVE_RUNTIME', '')
    if value not in ('', '0', '1'):
        raise ValueError('DEX_RUA_LIVE_RUNTIME must be 1 for live work or 0/unset for archived work. '
                         'Use live_environment to resolve the live profile. Put the checkout path in --source-root.')
    return value == '1'


def require_case_workbench(tool_names):
    required = {'inspect_case_workspace', 'write_case_file', 'run_case_command',
                'poll_case_command', 'observe_case_artifact', 'read_case_file', 'read_case_workbench_method'}
    missing = sorted(required.difference(tool_names))
    if missing:
        raise ValueError(f'Live case workspace is missing tools: {", ".join(missing)}. '
                         'Start a live capability epoch from the latest retained candidate and replay. '
                         'Keep prior receipts and remaining visual obligations with the handoff.')


def select_module(source_root, stage):
    root = Path(source_root).resolve(strict=True)
    package = root/'agent_retarget'
    expected = package/'rua'/f'{stage}.py'
    if stage not in STAGES or not expected.is_file():
        raise RuntimeError(f'RUA entry {stage!r} is unavailable in {root}')
    for name, loaded in list(sys.modules.items()):
        if name == 'agent_retarget' or name.startswith('agent_retarget.'):
            origin = getattr(loaded, '__file__', None)
            if not origin or not Path(origin).resolve().is_relative_to(package):
                raise RuntimeError(f'{name} was already loaded from {origin}; start a fresh pinned process')
    sys.path.insert(0, str(root))
    name = f'agent_retarget.rua.{stage}'
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.origin or Path(spec.origin).resolve() != expected:
        raise RuntimeError(f'Expected {name} at {expected}; found {getattr(spec, "origin", None)}')
    return name, expected


def live_environment(environ):
    """Resolve the live transport and provider lease before any model dispatch."""
    from agent_retarget.codex_prelude_transport import private_dir
    from agent_retarget.codex_stage_thread import PROTOCOL
    from agent_retarget.rgbd import stage_gpu

    if sys.platform != 'linux':
        raise ValueError('Live RUA requires the Linux host with its isolated Astra profile')
    if (Path(stage_gpu.__file__).resolve().parent!=Path(__file__).resolve().parent/'rgbd'
            or not callable(getattr(stage_gpu,'pin_visible_device',None))):
        raise ValueError('The live package is missing its matching GPU admission module')
    wave = Path(__file__).resolve().parents[3]
    installed = wave.parent if (wave/'tools/case_release.py').is_file() and (wave.parent/'gpu_resources.py').is_file() else None
    transport=environ.get('DEX_RUA_MODEL_TRANSPORT','codex')
    if transport not in ('codex','responses'):
        raise ValueError('Select the codex or responses live model transport')
    if transport=='responses':
        from agent_retarget.astra_client import load_config

        directory=environ.get('RODEX_PROFILE_DIR')
        if not directory or environ.get('DEX_RUA_CODEX_PROFILE'):
            raise ValueError('Live Responses requires one explicit RODEX_PROFILE_DIR and no Codex profile')
        config=load_config(directory)
        changes=dict(DEX_RUA_LIVE_RUNTIME='1',DEX_RUA_CODEX_STAGE_THREAD='0',
                     DEX_RUA_MODEL_TRANSPORT='responses',RODEX_PROFILE_DIR=str(config.profile_directory))
        explicit=environ.get('DEX_RUA_BWRAP')
        installed_sandbox = (installed/'prelude-tools/bin/bwrap',) if installed else ()
        candidates = (Path(explicit),) if explicit else (*installed_sandbox, Path('/usr/bin/bwrap'), Path('/bin/bwrap'))
        sandbox=next((path.resolve() for path in candidates
                      if path.is_absolute() and path.is_file() and os.access(path,os.X_OK)),None)
        if sandbox is None:
            raise ValueError('Set DEX_RUA_BWRAP to the installed case workbench sandbox')
        changes['DEX_RUA_BWRAP']=str(sandbox)
        lease_home=config.profile_directory.parent
        model_transport='host_scoped_responses_v1'
    else:
        changes,lease_home=_codex_environment(environ,private_dir)
        model_transport=PROTOCOL
    # The release owns host services. A provider lane only identifies an account.
    default_lease = installed if installed and transport == 'responses' else lease_home
    lease_work=Path(environ.get('DEX_STAGE_GPU_WORK') or default_lease).resolve()
    if not environ.get('DEX_RGBD_GPU_LEASE'):
        if not (lease_work/'gpu_resources.py').is_file():
            raise ValueError('Set DEX_STAGE_GPU_WORK to the installed GPU lease service before starting live RUA')
        leases=Path(environ.get('DEX_GPU_LEASE_ROOT') or lease_work/'gpu_leases').resolve()
        if not leases.is_dir() or not os.access(leases,os.W_OK):
            raise ValueError('Set DEX_GPU_LEASE_ROOT to the writable shared lease directory')
        changes.update(DEX_STAGE_GPU_WORK=str(lease_work),DEX_GPU_LEASE_ROOT=str(leases))
    return changes, dict(model_transport=model_transport, gpu_lease_service=bool(changes.get('DEX_STAGE_GPU_WORK')),
                         preleased_gpu=bool(environ.get('DEX_RGBD_GPU_LEASE')))


def _codex_environment(environ,private_dir):
    import stat

    provided = environ.get('DEX_RUA_CODEX_PROFILE')
    if not provided:
        raise ValueError('Set DEX_RUA_CODEX_PROFILE to the installed Astra profile before starting live RUA')
    profile = private_dir(Path(provided).absolute())
    state = private_dir(profile/'state')
    for path in (profile/'bin/codex', profile/'bin/bwrap'):
        if not path.is_file() or not os.access(path,os.X_OK) or path.resolve().parent!=(profile/'bin').resolve():
            raise ValueError(f'Live Astra profile lacks the pinned executable {path.name}')
    auth = state/'auth.json'
    if (auth.is_symlink() or not auth.is_file() or auth.stat().st_uid!=os.getuid()
            or stat.S_IMODE(auth.stat().st_mode) & 0o077):
        raise ValueError('Live Astra requires its existing private file-based login')
    if environ.get('DEX_RUA_CODEX_STAGE_THREAD','1')!='1':
        raise ValueError('Live RUA requires persistent stage threads')
    changes = dict(DEX_RUA_LIVE_RUNTIME='1', DEX_RUA_CODEX_STAGE_THREAD='1',DEX_RUA_MODEL_TRANSPORT='codex',
                   DEX_RUA_CODEX_PROFILE=str(profile))
    return changes,profile.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--check', action='store_true', help='Verify import origin without running the stage')
    parser.add_argument('--mode', choices=('live','archive'), default='live',
                        help='Archive mode retains historical transports and layouts for reproduction')
    parser.add_argument('--preflight', action='store_true', help='Check live host dependencies without starting a stage')
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('stage_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    name, origin = select_module(args.source_root, args.stage)
    if args.check:
        print(json.dumps(dict(stage=args.stage, module=name, origin=str(origin))))
        return
    if args.preflight or (args.mode=='live' and not any(a in ('-h','--help') for a in args.stage_args)):
        if args.mode!='live':
            parser.error('--preflight checks the live mode')
        try:
            changes, capabilities = live_environment(os.environ)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if args.preflight:
            names = (f'agent_retarget.rua.{stage}' for stage in STAGES) if args.stage == 'pipeline' else (name,)
            for entry in names:
                importlib.import_module(entry)
            print(json.dumps(dict(stage=args.stage, module=name, origin=str(origin), **capabilities)))
            return
        os.environ.update(changes)
    if args.mode=='archive':
        os.environ.pop('DEX_RUA_LIVE_RUNTIME',None)
    sys.argv = [name, *args.stage_args]
    runpy.run_module(name, run_name='__main__', alter_sys=True)


if __name__ == '__main__':
    main()
