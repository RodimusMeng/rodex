"""Express a reconstructed passive assembly in its tracked, rigidly attached root frame."""
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from agent_retarget.common import atomic_text, verified_digest


def register_fixed_root(native, root_name, members, output):
    if root_name == native['root_link'] or root_name not in native['links']:
        return native
    source = Path(native['path'])
    if verified_digest(source) != native['sha256']:
        raise ValueError('Native model changed before root registration')
    xml = ET.parse(source).getroot()
    world = xml.find('worldbody')
    wrappers = world.findall('body')
    if len(wrappers) != 1 or wrappers[0].get('name') != native['root_link']:
        return native
    wrapper = wrappers[0]
    tracked = next((body for body in wrapper.findall('body') if body.get('name') == root_name), None)
    if tracked is None or wrapper.get('name') in members:
        return native
    if any(body.find(tag) is not None for body in (wrapper, tracked) for tag in ('joint', 'freejoint')):
        return native
    if xml.find('keyframe') is not None or any(node.get('file') and not Path(node.get('file')).is_absolute()
                                               for node in xml.findall('./asset/*')):
        return native
    if any(set(body.attrib) - {'name', 'pos', 'quat'} for body in (wrapper, tracked)):
        return native
    before = mujoco.MjModel.from_xml_path(str(source))
    idx = before.body(root_name).id
    inverse = Rotation.from_quat(before.body_quat[idx][[1, 2, 3, 0]]).inv()
    position = inverse.apply(-before.body_pos[idx])
    wrapper.remove(tracked)
    world.remove(wrapper)
    for attr in ('pos', 'quat'):
        tracked.attrib.pop(attr, None)
    wrapper.set('pos', ' '.join(map(str, position)))
    wrapper.set('quat', ' '.join(map(str, inverse.as_quat()[[3, 0, 1, 2]])))
    world.append(tracked)
    tracked.append(wrapper)
    text = ET.tostring(xml, encoding='unicode')
    after = mujoco.MjModel.from_xml_string(text)
    if (before.nbody, before.ngeom, before.njnt, before.nu) != (after.nbody, after.ngeom, after.njnt, after.nu):
        raise ValueError('Root registration changed the native assembly')
    old, new = mujoco.MjData(before), mujoco.MjData(after)
    mujoco.mj_kinematics(before, old)
    mujoco.mj_kinematics(after, new)
    origin = old.xpos[idx]
    axes = old.xmat[idx].reshape(3, 3)
    for i in range(1, before.nbody):
        body = before.body(i)
        j = after.body(body.name).id
        if (not np.allclose((old.xpos[i]-origin) @ axes, new.xpos[j], atol=1e-9, rtol=0)
                or not np.allclose(axes.T @ old.xmat[i].reshape(3, 3), new.xmat[j].reshape(3, 3), atol=1e-9, rtol=0)):
            raise ValueError('Root registration changed a relative pose: '+body.name)
    path = Path(output)/'source_root.xml'
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(path, text)
    return dict(native, root_link=root_name, path=str(path.resolve()), sha256=verified_digest(path),
                input_sha256={**native['input_sha256'], str(source):native['sha256']},
                root_registration=dict(original_root=native['root_link'], tracked_root=root_name,
                                       original_sha256=native['sha256']))
