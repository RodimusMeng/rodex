"""Attach configured target hands to a signed objects-only Prelude scene."""
from pathlib import Path
import json
import xml.etree.ElementTree as ET

import numpy as np

from agent_retarget.common import dump, verified_digest

SCHEMA = 'dex-kinematic-target-hand-mount-v1'
SOURCE_FILES = ('model.mjb', 'scene.xml', 'INITIALIZATION.npz', 'INPUT_ADMISSION.json',
                'BINDINGS.json', 'SCENE_MEMBERSHIP.json', 'SUPPORTS.json')
MOUNT_FILES = (*SOURCE_FILES, 'EMBODIMENT_SWITCH.json', 'protocol.json')

def binding(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=verified_digest(path))

def source_artifacts(source, prepared):
    admission = prepared/'INPUT_ADMISSION.json'
    if not admission.is_file():
        return None
    declaration = json.loads(admission.read_bytes())
    if declaration.get('scene_model_scope') != 'objects_only':
        return None
    if (declaration.get('target_hand_ik_executed') is not False
            or declaration.get('target_hand_proposal_owner') != 'kinematics'
            or source.get('control_schedule') is not None
            or (prepared/'ROBOT_REFERENCE.npz').exists() or (prepared/'reference.npz').exists()):
        raise ValueError('The accepted Prelude scene cannot contain a target hand or IK')
    artifacts = {name:binding(prepared/name) for name in SOURCE_FILES}
    if any(source['input_sha256'].get(row['path']) != row['sha256'] for row in artifacts.values()):
        raise ValueError('Objects-only Prelude publication omits an immutable scene artifact')
    return artifacts

def _paths(config, active_hands):
    if not config:
        raise ValueError('Set the kinematic target hand template or explicit per-side templates')
    if isinstance(config, dict):
        if set(config)!=set(active_hands):
            raise ValueError('Configured hand templates must match the source hand sides')
        return {side:Path(config[side]).resolve(strict=True) for side in active_hands}, None
    config = Path(config).resolve(strict=True)
    includes = [config.parent/row.get('file','') for row in ET.parse(config).getroot().findall('include')]
    sides = {p.stem:p for p in includes if p.stem in ('left','right')}
    if len(includes)==len(sides) and set(active_hands)<=set(sides):
        return {side:sides[side].resolve(strict=True) for side in active_hands},config
    if len(active_hands)==1:
        return {active_hands[0]:config},None
    raise ValueError('Choose a configured bimanual template or provide both explicit side files')

def _template_inputs(templates, config):
    inputs = {}
    def collect(path, root, inherited=None):
        record = binding(path)
        if record['path'] in inputs:
            return
        inputs[record['path']] = record['sha256']
        tree = ET.parse(path).getroot()
        spec = tree.find('compiler')
        directories = dict(inherited or {})
        if spec is not None:
            directories.update(spec.attrib)
        for child in tree.iter():
            if not (name := child.get('file')):
                continue
            if child.tag == 'include':
                collect(path.parent/name, root, directories)
            else:
                directory = directories.get('texturedir' if child.tag=='texture' else 'meshdir',
                                            directories.get('assetdir',''))
                asset = binding(root/directory/name)
                inputs[asset['path']] = asset['sha256']
    if config:
        pair = binding(config)
        inputs[pair['path']] = pair['sha256']
    for path in templates.values():
        collect(path,path.parent)
    return inputs

def attach(original, artifacts, config, active_hands, output):
    from agent_retarget.retarget.hand_scene_swap import prepare

    templates, selection = _paths(config, active_hands)
    files = _template_inputs(templates, selection)
    output.mkdir(parents=True,exist_ok=True)
    mounted = output/'prepared'
    receipt = output/'MOUNT.json'
    if receipt.is_file():
        previous = read(binding(receipt),artifacts)
        if (previous['template_inputs'] != files
                or previous['templates'] != {side:binding(path) for side,path in templates.items()}):
            raise ValueError('Recovered target-hand mount uses a different template')
        return mounted,binding(receipt)
    prepare(original,templates,mounted,geometry_only=True)
    if _template_inputs(templates,selection)!=files:
        raise ValueError('Target-hand template changed during mount')
    stamp = dict(schema=SCHEMA, scene_scope='objects_only', inputs=artifacts,
                 templates={side:binding(path) for side,path in templates.items()}, template_inputs=files,
                 mounted_scene=str(mounted), artifacts={name:binding(mounted/name) for name in MOUNT_FILES},
                 physics_steps=0)
    dump(receipt,stamp)
    return mounted,binding(receipt)

def read(receipt, source):
    path = Path(receipt['path']).resolve(strict=True)
    if binding(path)!=receipt:
        raise ValueError('Kinematic hand mount receipt changed')
    retained = json.loads(path.read_bytes())
    if (retained['schema']!=SCHEMA or retained['scene_scope']!='objects_only'
            or retained['inputs']!=source or retained['physics_steps']!=0):
        raise ValueError('Target hand was mounted to a different accepted scene')
    mounted = path.parent/'prepared'
    if (Path(retained['mounted_scene'])!=mounted or set(retained['artifacts'])!=set(MOUNT_FILES)
            or any(binding(mounted/name)!=row for name,row in retained['artifacts'].items())
            or any(verified_digest(name)!=sha for name,sha in retained['template_inputs'].items())):
        raise ValueError('Kinematic hand mount inputs or output changed')
    if retained['artifacts']['SUPPORTS.json']['sha256']!=source['SUPPORTS.json']['sha256']:
        raise ValueError('Kinematic hand mount changed the accepted support map')
    return retained

def verify_prepared(mounted, prepared):
    """Only the new robot channels may change as downstream IK is applied."""
    import mujoco
    from agent_retarget.retarget.conditioning import _robot_channels
    from agent_retarget.retarget.execution import restore_integration_state
    from agent_retarget.retarget.hand_scene_swap import INITIAL_STATES

    origin = Path(mounted['mounted_scene'])
    for name in ('model.mjb','scene.xml','SUPPORTS.json','BINDINGS.json','SCENE_MEMBERSHIP.json'):
        if verified_digest(prepared/name)!=mounted['artifacts'][name]['sha256']:
            raise ValueError('Target-hand IK changed mounted scene '+name)
    model = mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    _, robot_q, robot_v = _robot_channels(model)
    passive_q = np.setdiff1d(np.arange(model.nq),robot_q)
    passive_v = np.setdiff1d(np.arange(model.nv),robot_v)
    with np.load(origin/'INITIALIZATION.npz',allow_pickle=False) as source, np.load(prepared/'INITIALIZATION.npz',allow_pickle=False) as final:
        for name in INITIAL_STATES:
            old = restore_integration_state(model,source[name])
            new = restore_integration_state(model,final[name])
            if not (np.array_equal(old.qpos[passive_q],new.qpos[passive_q]) and
                    np.array_equal(old.qvel[passive_v],new.qvel[passive_v]) and
                    np.array_equal(old.eq_active,new.eq_active)):
                raise ValueError('Target-hand IK changed a passive initialization channel')
