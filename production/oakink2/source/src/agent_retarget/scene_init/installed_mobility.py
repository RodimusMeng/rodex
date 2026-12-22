"""Bind DexAgent's passive component travel trial to the exact installed assembly."""
import json
from pathlib import Path

import mujoco
import numpy as np

from agent_retarget.common import verified_digest


def requested_parts(operation, uid):
    return [part for part in operation.card.get('parts', ()) if part['entity_id'] == uid
            and part['mobility'] in ('hinge','slider')
            and (part.get('observed_motion_or_fixed_relation') or {}).get('authority') in ('observed','inferred')]


def measure_travel(operation, uid, prepared, model, binding, folder):
    parts = requested_parts(operation, uid)
    if not parts or binding.get('kind') != 'native_component':
        return None
    prepared = Path(prepared)
    assets = json.loads((prepared/'ASSETS.json').read_bytes())
    assembly = assets[binding['asset_id']]
    mechanic = assembly.get('mechanism') or {}
    if mechanic.get('child_component_id') != uid or mechanic.get('kind') not in ('hinge','slider','slide'):
        return None
    body = model.body(binding['body_name']).id
    if model.body_jntnum[body] != 1:
        return None
    joint = int(model.body_jntadr[body])
    mobility = 'hinge' if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE else 'slider'
    if (not model.jnt_limited[joint] or model.jnt_stiffness[joint] != 0
            or any(part['mobility'] != mobility for part in parts)):
        return None
    from .dexagent import joint_travel as upstream
    registry = json.loads((prepared/'ASSET_INVENTORY.json').read_bytes())
    native = next((entry for entry in registry if entry['asset_id'] == binding['asset_id']), None)
    if not native or not native.get('model_path'):
        return None
    asset_path = Path(native['model_path'])
    claim = dict(verifier='articulated_joint_travel_test',part_ids=[part['id'] for part in parts],
                 body=model.body(body).name, joint=model.joint(joint).name,source_asset=str(asset_path),
                 scope='Fixed-base passive component mobility; pair fit, release, load and scene clearance are separate properties.')
    if verified_digest(asset_path) != native['model_sha256'] or native['model_sha256'] != assembly['source_model_sha256']:
        raise ValueError('The installed mechanism and its source asset have different identities')
    claim['source_asset_sha256'] = native['model_sha256']
    asset = mujoco.MjModel.from_xml_path(str(asset_path))
    root_name = assembly['component_bodies'][assembly['root_component_id']]
    # The assembly installer adds this exact root/child exclusion when
    # installing passive hinge/slide geometry. Preserve it in the actual trial.
    neighbor = claim['body'] if mechanic['kind'] in ('hinge','slide') else None
    try:
        _, bodies, joints = upstream._binding(asset, model, root_name, installed_neighbor=neighbor)
        names = upstream._supported_component(asset, model, bodies, joints)
        if names != [claim['joint']]:
            return dict(**claim,status='unsupported',detail='This task names a joint on a multiple-joint assembly.')
        xml = prepared/'scene.xml'
        current = mujoco.MjModel.from_xml_path(str(xml))
        _, xml_bodies, xml_joints = upstream._binding(asset, current, root_name, installed_neighbor=neighbor)
        if (upstream._supported_component(asset,current,xml_bodies,xml_joints) != names
                or {current.body(b).name for b in xml_bodies} != {model.body(b).name for b in bodies}):
            raise ValueError('XML and installed MJB have different component bindings')
        # The fixture comes from the XML. Confirm its solver and gravity match
        # the binary installed in the episode before attaching any result.
        for field in dir(model.opt):
            if field.startswith('_'):
                continue
            actual = getattr(model.opt,field)
            if isinstance(actual, (float,int,np.ndarray)) and not np.array_equal(actual,getattr(current.opt,field)):
                raise ValueError('XML and installed MJB differ on physics option '+field)
        folder = Path(folder)
        folder.mkdir(exist_ok=True)
        fixture = folder/'joint_travel_component.xml'
        upstream._extract(xml, current, xml_bodies, fixture)
        result = upstream.test_articulated_joint_travel(str(fixture),joints=names,hold_root=False)
    except ValueError as exc:
        return dict(**claim,status='unsupported',detail=str(exc))
    return dict(**claim,status='measured',ok=result['ok'],measurement=result,fixture_sha256=verified_digest(fixture),
                scene_xml_sha256=verified_digest(xml),steps=2*round(3./current.opt.timestep))



def declared_travel_only(operation, uid, trial):
    """Only an explicit sole mobility claim may be discharged by this fixture."""
    parts = [part for part in operation.card['parts'] if part['entity_id']==uid and part['mobility']!='fixed']
    if not parts or set(trial['part_ids']) != {part['id'] for part in parts}:
        return False
    if not all(part['check_on_compiled_asset'].strip() == trial['verifier'] for part in parts):
        return False
    setup = operation.card.get('scene_setup') or {}
    return not any(rel['reference']==uid and rel['kind'] in ('containment','opening','insertion','release_latch')
                   or rel['subject']==uid and rel['kind'] in ('containment','insertion','release_latch')
                   for rel in setup.get('relations',()))

