"""Bind authored links to one source work order before assembling a scene."""
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from agent_retarget.common import atomic_text, dump, verified_digest


def owned_native(native, members, source_ids, output):
    owned=set(members)
    foreign=(set(source_ids)-owned).intersection(native['links'])
    if not foreign:
        return native
    if native['root_link'] in foreign:
        raise ValueError('Author rooted the work order at an externally bound source object')
    original=Path(native['path'])
    if verified_digest(original)!=native['sha256']:
        raise ValueError('Changed author artifact before ownership check')
    document=ET.parse(original)
    world=document.getroot().find('worldbody')
    if world is None:
        raise ValueError('Missing authored native world')
    parents={node:parent for parent in world.iter() for node in parent}
    cuts=[b for b in world.iter('body') if b.get('name') in foreign]
    if len(cuts)!=len(foreign):
        raise ValueError('Ambiguous reference-object link identity')
    removed=set()
    for body in cuts:
        subtree={b.get('name') for b in body.iter('body')}
        if subtree & (owned|{native['root_link']}):
            raise ValueError('An owned body depends on an externally owned reference; revise the author joint tree')
        removed.update(subtree)
    for node in cuts:
        parents[node].remove(node)
    folder=Path(output);folder.mkdir(parents=True,exist_ok=True)
    target=folder/'owned_native.xml'
    model=mujoco.MjModel.from_xml_path(str(original))
    # The native materializer seals absolute file references. Retain its asset
    # definitions and materials so every retained geometry resolves identically.
    for asset in document.findall('./asset/*'):
        if asset.get('file') and not Path(asset.get('file')).is_absolute():
            raise ValueError('Cannot relocate a relative native dependency')
    xml=ET.tostring(document.getroot(),encoding='unicode')
    scoped=mujoco.MjModel.from_xml_string(xml)
    kept={model.body(i).name for i in range(1,model.nbody)}-removed
    if {scoped.body(i).name for i in range(1,scoped.nbody)}!=kept:
        raise ValueError('Compiled scope does not match the retained author bodies')
    for name in kept:
        original_body=model.body(name);retained=scoped.body(name)
        for field in ('mass','inertia','ipos','iquat','pos','quat'):
            if not np.array_equal(getattr(original_body,field),getattr(retained,field)):
                raise ValueError('Retained body changed: '+name+'/'+field)
    retained_joints={scoped.joint(j).name for j in range(scoped.njnt)}
    expected_joints={model.joint(j).name for j in range(model.njnt)
                     if model.body(int(model.jnt_bodyid[j])).name in kept}
    if retained_joints!=expected_joints:
        raise ValueError('Retained native joints changed')
    names={model.geom(g).name for g in range(model.ngeom)
           if model.body(int(model.geom_bodyid[g])).name in kept}
    if {scoped.geom(g).name for g in range(scoped.ngeom)}!=names:
        raise ValueError('Retained native geometry changed')
    for name in names:
        a,b=model.geom(name),scoped.geom(name)
        for field in ('type','size','pos','quat','dataid','matid','contype','conaffinity','condim','friction','solref','solimp','rgba'):
            if not np.array_equal(getattr(a,field),getattr(b,field)):
                raise ValueError('Retained geometry changed: '+name+'/'+field)
    floating={key:parts for key,parts in native['floating_coordinates'].items() if set(parts)<=retained_joints}
    logical_joints={j for j in native['joints'] if j in retained_joints or j in floating}
    colliders=int(np.count_nonzero((scoped.geom_contype!=0)|(scoped.geom_conaffinity!=0)))
    atomic_text(target,xml)
    result=dict(native,path=str(target.resolve()),sha256=verified_digest(target),links=sorted(kept),
                joints=sorted(logical_joints),floating_coordinates=floating,visuals=scoped.ngeom-colliders,
                colliders=colliders,input_sha256={**native['input_sha256'],str(original):native['sha256']},
                ownership={'members':sorted(owned),'removed_external_source_ids':sorted(foreign),'omitted_subtree_links':sorted(removed)})
    dump(folder/'OWNED_NATIVE.json',result)
    return result
