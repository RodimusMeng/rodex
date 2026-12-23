"""The host's single current production release selector."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import re


POINTER = 'ACTIVE_PRODUCTION_RELEASE.json'
ROLES = {'P': 'reference.scene_completion', 'K': 'reference.kinematics',
         'D': 'reference.native_operation'}
ALIASES = {'prelude': 'P', 'kinematic': 'K', 'kinematics': 'K', 'native': 'D',
           'dynamics': 'D', **{v: k for k, v in ROLES.items()}}


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def bind(path):
    file = Path(path).resolve(strict=True)
    return {'path': str(file), 'sha256': digest(file)}


def bound(reference, within=None):
    if not isinstance(reference, dict) or set(reference) != {'path', 'sha256'}:
        raise ValueError('Invalid production release reference')
    path = Path(reference['path']).resolve(strict=True)
    if (str(path) != reference['path'] or not path.is_file()
            or not re.fullmatch('[0-9a-f]{64}', reference['sha256'])
            or (within is not None and not path.is_relative_to(within))
            or digest(path) != reference['sha256']):
        raise ValueError(f'Production release reference changed: {path}')
    return path


def stage_key(stage):
    key = ALIASES.get(stage, stage)
    if key not in ROLES:
        raise ValueError(f'Unknown production role {stage!r}')
    return key


def validate_runtime(pool, reference):
    wave = pool.parent/'releases'
    path = bound(reference, wave)
    if (path.parent.parent != wave or path.name != 'RELEASE_MANIFEST.json'
            or path.parent.name != 'runtime_release_'+reference['sha256'][:20]):
        raise ValueError('Production stage is not a frozen runtime')
    return path


def validate_library(pool, reference, *, verify_pointers=False):
    base = pool.parent/'oakink_library_releases'
    path = bound(reference, base)
    if (path.parent.parent != base or path.name != 'LIBRARY_RELEASE.json'
            or path.parent.name != reference['sha256']):
        raise ValueError('Production Library generation is not frozen')
    generation = read(path)
    domains = {'prelude': ROLES['P'], 'kinematics/strong': ROLES['K'],
               'kinematics/weak': ROLES['K'], 'dynamics': ROLES['D']}
    if generation.get('format') != 'oakink-library-generation-v1' or set(generation['libraries']) != set(domains):
        raise ValueError('Production Library roles differ')
    for name, role in domains.items():
        row = generation['libraries'][name]
        root = path.parent/name
        if not root.resolve(strict=True).is_relative_to(path.parent) or row['stage'] != role:
            raise ValueError('Incorrect production Library role binding')
        if verify_pointers:
            for key in ('CATALOG.json', 'LIBRARY_STAGE.json', 'task-experiences/method-index/current.json'):
                if digest(root/key) != row['pointers'][key]:
                    raise ValueError(f'Production Library changed: {name}/{key}')
    return path


def read_release(pool, reference, *, verify_library=False):
    pool = Path(pool).resolve(strict=True)
    path = bound(reference, pool/'repairs')
    release = read(path)
    if (release['format'] != 'dex-unified-production-v1' or set(release['stages']) != set(ROLES)):
        raise ValueError('Unknown unified production release')
    master = bound(release['runtime'], pool.parent)
    master_data = read(master)
    master_components=master_data.get('components')
    if not isinstance(master_components,dict) or set(master_components)!=set(ROLES):
        raise ValueError('The unified master inventory must bind all three stage components')
    for key, expected in ROLES.items():
        component = release['stages'][key]
        if (component['role'] != expected or not re.fullmatch('[0-9a-f]{64}', component['component_sha256'])):
            raise ValueError('Unified production component has another role')
        validate_runtime(pool, component['runtime'])
        pinned=master_components[key]
        if (not isinstance(pinned,dict) or pinned.get('runtime')!=component['runtime']
                or pinned.get('sha256')!=component['component_sha256']
                or pinned.get('role',expected)!=expected):
            raise ValueError('Component runtime or checksum differs from the unified master inventory')

    if master_data.get('library_generation')!=release['library_generation']:
        raise ValueError('Current Library differs from the unified master inventory')
    library = validate_library(pool, release['library_generation'], verify_pointers=verify_library)
    pair = read(bound(release['stage_pair'], pool/'repairs'))
    if (pair.get('format') != 'dex-fresh-stage-pair-v1'
            or pair.get('library_generation') != release['library_generation']
            or any(pair[name] != release['stages'][key]['runtime'] for name, key in
                   (('prelude','P'), ('kinematic','K'), ('native','D')))
            or Path(pair['dynamics_library']).resolve(strict=True) != library.parent/'dynamics'):
        raise ValueError('Stage pair belongs to a different production release or Library')
    launchers = release['launchers']
    required = {'prelude', 'prelude_owner', 'prelude_audit', 'cohort_follow', 'downstream', 'downstream_launch', 'kinematic_worker', 'kinematic_transport', 'native_owner'}
    if not required <= launchers.keys() or pair['kinematic_worker'] != launchers['kinematic_worker']:
        raise ValueError('Unified production launchers differ')
    for item in launchers.values():
        bound(item, pool/'repairs')
    return release, pair


def continuation_record(pool, prior_release, selected):
    """Pin a tested Dynamics predecessor to this exact destination at release assembly."""
    prior, _ = read_release(pool, prior_release)
    previous = prior["stages"]["D"]["runtime"]
    return _transition(pool, previous, selected)


def _transition(pool, previous, selected):
    if previous == selected:
        raise ValueError("A continuation needs two different runtime manifests")
    old = read(validate_runtime(pool, previous))
    new = read(validate_runtime(pool, selected))
    left, right = old.pop("files"), new.pop("files")
    if old != new or not isinstance(left, dict) or not isinstance(right, dict) or not left or not right:
        raise ValueError("The two runtime inventories have different formats")
    changed = {path: [left.get(path), right.get(path)]
               for path in left.keys() | right.keys() if left.get(path) != right.get(path)}
    proof = hashlib.sha256(json.dumps(changed, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(role=ROLES["D"], source=previous, target=selected, changes_sha256=proof)


def receipt_reader_update(pool, previous, target):
    """Admit only a release-bound pair to the full, original checkpoint verifier."""
    if previous == target:
        return False
    _, release, _ = active(pool)
    if target != release["stages"]["D"]["runtime"]:
        return False
    approvals = release.get("continuations", {}).get("D", {})
    record = approvals.get(previous["sha256"])
    if not record or record.get("source") != previous or record.get("target") != target:
        return False
    return record == _transition(pool, previous, target)


def active(pool, *, verify_library=False):
    pool = Path(pool).resolve(strict=True)
    pointer = pool/POINTER
    if pointer.is_symlink():
        raise ValueError('The production release pointer is a regular file')
    raw = pointer.read_bytes()
    selection = json.loads(raw)
    if (set(selection) != {'format','release'} or selection['format'] != 'dex-unified-production-pointer-v1'):
        raise ValueError('Invalid unified production release pointer')
    release, pair = read_release(pool, selection['release'], verify_library=verify_library)
    if pointer.read_bytes() != raw:
        raise ValueError('Production release changed while selecting an owner')
    return selection['release'], release, pair


def target(pool, stage):
    """The only selection; no predecessor lookup or fallback."""
    return active(pool)[1]['stages'][stage_key(stage)]['runtime']


def pair(pool):
    return active(pool)[2]


def require(pool, stage, runtime):
    expected = target(pool, stage)
    if runtime != expected:
        raise ValueError(f'Previously selected runtime is not the current {stage_key(stage)} production component')
    return Path(expected['path']).parent


def launcher(pool, role):
    item = active(pool)[1]['launchers'][role]
    return bound(item, Path(pool).resolve(strict=True)/'repairs')


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('pool',type=Path)
    parser.add_argument('command',choices=('verify','library','P','K','D'))
    args=parser.parse_args()
    ref,release,current_pair=active(args.pool,verify_library=args.command=='verify')
    if args.command=='library':print(current_pair['dynamics_library'])
    elif args.command in ROLES:print(json.dumps(release['stages'][args.command]['runtime']))
    else:print(json.dumps(dict(release=ref,manifest=release,pair=current_pair),indent=1))
