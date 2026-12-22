"""Read the already compiled, flattened USDCraft Newton USD declarations.

Executed with the existing USDCraft Python, not model code. Caller verifies
the signed compiler report and the exact flattened layer before dispatch.
"""
from pathlib import Path
import json
import re
import sys
from xml.etree import ElementTree as ET
from pxr import Usd, UsdPhysics, UsdShade, Tf


def read(urdf_path, usd_path):
    root=ET.parse(urdf_path).getroot()
    stage=Usd.Stage.Open(str(usd_path),load=Usd.Stage.LoadNone)
    if not stage or stage.GetDefaultPrim().GetName()!='Asset':
        raise ValueError('USDCraft flattened Newton asset required')
    layers=[Path(x.realPath).resolve() for x in stage.GetUsedLayers() if not x.anonymous]
    if layers!=[Path(usd_path).resolve()]:
        raise ValueError('Newton artifact must be flattened and self-contained')
    base=stage.GetDefaultPrim()
    usd_parts={}
    for p in base.GetChild('Links').GetChildren():
        name=p.GetCustomDataByKey('usdcraft:partName')
        if name is None or name in usd_parts:
            raise ValueError('Missing or repeated authored part name')
        usd_parts[name]=p
    geom_fields={};joint_fields={};unsupported=[]
    for i,link in enumerate(root.findall('link')):
        name=link.get('name')
        entries=link.findall('collision')
        if not entries:
            continue
        if name not in usd_parts:
            raise ValueError('URDF link not in authored Newton asset: '+name)
        groups=usd_parts[name].GetChild('Collisions').GetChildren()
        # Exporter preserves the authored collision order, including unnamed
        # occurrences, and assigns a single named Xform per authored occurrence.
        # Validate count and the deterministic USD identifier for each.
        if len(groups)!=len(entries):
            raise ValueError('URDF and Newton collision membership differs: '+name)
        used=set()
        for j,(entry,group) in enumerate(zip(entries,groups)):
            raw=(entry.get('name') or f'collision_{j:03d}').strip()
            stem=Tf.MakeValidIdentifier(raw)
            expected=stem;k=2
            while expected in used:
                expected=f'{stem}_{k}';k+=1
            used.add(expected)
            if group.GetName()!=expected:
                raise ValueError('URDF and Newton collision identity differs: '+name+'/'+raw)
            mats=[]
            for p in Usd.PrimRange(group):
                if not p.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                m=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial('physics')[0]
                if m:
                    mp=m.GetPrim()
                    row={}
                    for key in ('staticFriction','dynamicFriction','restitution'):
                        attr=mp.GetAttribute('physics:'+key)
                        if attr and attr.HasAuthoredValueOpinion():
                            row[key]=float(attr.Get())
                    mats.append(row)
                else:
                    mats.append({})
            if not mats or not all(row==mats[0] for row in mats):
                if any(mats):unsupported.append(dict(kind='mixed_collision_material',part=name,collision=raw))
                continue
            row=mats[0];key=f'author_{i}_collision_{j}'
            if 'staticFriction' in row or 'dynamicFriction' in row:
                if 'staticFriction' in row and 'dynamicFriction' in row and abs(row['staticFriction']-row['dynamicFriction'])<=1e-7:
                    geom_fields[key]={'sliding':row['dynamicFriction']}
                else:
                    unsupported.append(dict(kind='distinct_static_dynamic_friction',part=name,collision=raw,values=row))
            if row.get('restitution',0):
                unsupported.append(dict(kind='no_direct_native_restitution',part=name,collision=raw,value=row['restitution']))
    urdf_joints={j.get('name'):j.get('type') for j in root.findall('joint')}
    joint_scope=base.GetChild('Joints')
    for p in joint_scope.GetChildren() if joint_scope else ():
        name=p.GetCustomDataByKey('usdcraft:jointName')
        values={}
        for k in ('stiffness','springref','solreffriction','solimpfriction','damping','frictionloss'):
            a=p.GetAttribute('mjc:'+k)
            if a and a.HasAuthoredValueOpinion():
                v=a.Get();values[k]=list(v) if k.startswith('sol') else float(v)
        if not values:continue
        if name not in urdf_joints or urdf_joints[name] not in ('revolute','continuous','prismatic'):
            unsupported.append(dict(kind='not_scalar_native_joint',joint=name,values=values));continue
        if name in joint_fields:raise ValueError('Repeated Newton joint declaration')
        joint_fields[name]=values
    return dict(geoms=geom_fields,joints=joint_fields,unsupported=unsupported)


if __name__=='__main__':
    print(json.dumps(read(sys.argv[1],sys.argv[2]),allow_nan=False))
