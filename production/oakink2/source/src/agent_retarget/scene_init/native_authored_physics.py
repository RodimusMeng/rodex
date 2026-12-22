"""Preserve explicit author physics from the same hash-bound Newton export."""
from agent_retarget.site_config import ROOT as _rodex_root
from pathlib import Path
import json, math, subprocess
import mujoco
import numpy as np
from agent_retarget.common import verified_digest

_USD_PYTHON=(_rodex_root / 'third_party/USDCraft/.venv/bin/python')


def declarations(urdf, hashes):
    report=urdf.with_name('compile_report.json')
    if str(report) not in hashes:
        return None
    if verified_digest(report)!=hashes[str(report)]:
        raise ValueError('Changed authored compiler receipt')
    value=json.loads(report.read_bytes())
    arts=value.get('artifacts',{})
    layer=urdf.parent/'isaac/model_newton.usdc'
    if 'isaac/model_newton.usdc' not in arts:
        return None
    if arts.get('model.urdf')!=hashes[str(urdf)] or verified_digest(layer)!=arts['isaac/model_newton.usdc']:
        raise ValueError('Newton physics belongs to another published compilation')
    reader=Path(__file__).with_name('usdcraft_physics_reader.py')
    try:
        proc=subprocess.run([str(_USD_PYTHON),str(reader),str(urdf),str(layer)],
                            capture_output=True,text=True,timeout=45,check=True)
    except subprocess.SubprocessError as exc:
        raise ValueError('Unable to read the signed Newton physical declarations: '+str(getattr(exc,'stderr','')).splitlines()[-1][:240] if getattr(exc,'stderr',None) else 'Unable to read the signed Newton physical declarations') from exc
    fields=json.loads(proc.stdout)
    return dict(fields,source_sha256={str(report):hashes[str(report)],str(layer):arts['isaac/model_newton.usdc']})


def apply(spec, physics, collisions):
    if not physics:return
    for name,fields in physics['geoms'].items():
        g=spec.geom(name)
        value=fields['sliding']
        if name not in collisions or g is None or not math.isfinite(value) or value<0:
            raise ValueError('Unbound authored collision sliding friction')
        g.friction[0]=value
    for name,fields in physics['joints'].items():
        j=spec.joint(name)
        if j is None or j.type not in (mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE):
            raise ValueError('Unbound authored scalar joint '+name)
        if 'stiffness' in fields:
            j.stiffness[0]=fields['stiffness']
        if 'springref' in fields:
            j.springref=math.degrees(fields['springref']) if (spec.compiler.degree and j.type==mujoco.mjtJoint.mjJNT_HINGE) else fields['springref']
        if 'damping' in fields:j.damping[0]=fields['damping']
        if 'frictionloss' in fields:j.frictionloss=fields['frictionloss']
        if 'solreffriction' in fields:j.solref_friction[:]=fields['solreffriction']
        if 'solimpfriction' in fields:j.solimp_friction[:]=fields['solimpfriction']


def verify(model,physics,prefix='',*,allow_scoped=False):
    if not physics:return
    def check(a,b,key):
        if not np.allclose(a,b,rtol=1e-6,atol=1e-9):
            raise ValueError('Authored native physical property changed: '+key)
    for name,fields in physics['geoms'].items():
        i=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,prefix+name)
        if i<0 and allow_scoped:continue
        if i<0:raise ValueError('Authored collider absent: '+name)
        check(model.geom_friction[i,0],fields['sliding'],name+'/friction')
    for name,fields in physics['joints'].items():
        i=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,prefix+name)
        if i<0 and allow_scoped:continue
        if i<0:raise ValueError('Authored joint absent: '+name)
        dof=model.jnt_dofadr[i]
        vals={'stiffness':model.jnt_stiffness[i],'springref':model.qpos_spring[model.jnt_qposadr[i]],
              'damping':model.dof_damping[dof],'frictionloss':model.dof_frictionloss[dof],
              'solreffriction':model.dof_solref[dof],'solimpfriction':model.dof_solimp[dof]}
        for key,value in fields.items():check(vals[key],value,name+'/'+key)


def explicit_xml(text, physics, model):
    """Do not let the MJCF writer's short decimal formatting lose declarations."""
    if not physics:return text
    from xml.etree import ElementTree as ET
    root=ET.fromstring(text)
    def vec(values):
        return ' '.join(repr(float(v)) for v in values)
    for name,fields in physics['joints'].items():
        item=next(x for x in root.iter('joint') if x.get('name')==name)
        for key,value in fields.items():
            item.set(key,vec(value) if isinstance(value,list) else repr(float(value)))
    for name,fields in physics['geoms'].items():
        item=next(x for x in root.iter('geom') if x.get('name')==name)
        geom=model.geom(name).id
        item.set('friction',vec(model.geom_friction[geom]))
    return ET.tostring(root,encoding='unicode')


def restrict(physics, scope):
    """A caller may carry a named original-owner field scope for a repair.

    Normal author publication transfers all supported declarations; limiting
    a historical scoped repair must be explicit and must address known fields.
    """
    if scope is None:return physics
    if not physics:raise ValueError('No authored physical declaration for selected fields')
    if set(scope)!={'geoms','joints'}:raise ValueError('Use explicit named authored physical fields')
    selected=dict(physics)
    for kind in ('geoms','joints'):
        chosen={}
        for name,fields in scope[kind].items():
            if name not in physics[kind] or not set(fields)<=set(physics[kind][name]):
                raise ValueError('Scoped physical field does not exist in the signed author declaration')
            chosen[name]={f:physics[kind][name][f] for f in fields}
        selected[kind]=chosen
    selected['owner_field_scope']=scope
    return selected


def retain_installed_physics(spec, original, previous_bindings, bindings, identities):
    """Retain the selected parent's physical fields on untouched native members."""
    before={r['object_id']:r for r in previous_bindings}
    after={r['object_id']:r for r in bindings}
    count=0
    for identity in identities:
        old=before[identity];new=after[identity];name=old['body_name']
        if new['body_name']!=name:
            raise ValueError('Unchanged native body identity differs: '+identity)
        body=original.body(name).id
        for i in np.flatnonzero(original.geom_bodyid==body):
            if not (original.geom_contype[i] or original.geom_conaffinity[i]):
                continue
            geom=spec.geom(original.geom(int(i)).name)
            if geom is None or geom.parent.name!=name or int(geom.type)!=int(original.geom_type[i]):
                raise ValueError('Unchanged native collider identity differs: '+identity)
            for field in ('friction','solref','solimp'):
                setattr(geom,field,getattr(original,'geom_'+field)[i].copy())
            for field in ('solmix','margin','gap','condim','priority'):
                setattr(geom,field,getattr(original,'geom_'+field)[i].item())
            count+=1
        for i in np.flatnonzero(original.jnt_bodyid==body):
            kind=original.jnt_type[i]
            if kind not in (mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE,mujoco.mjtJoint.mjJNT_BALL):
                continue
            joint=spec.joint(original.joint(int(i)).name)
            if joint is None or joint.parent.name!=name or int(joint.type)!=int(original.jnt_type[i]):
                raise ValueError('Unchanged native joint identity differs: '+identity)
            d=original.jnt_dofadr[i]
            joint.stiffness[0]=original.jnt_stiffness[i]
            if kind!=mujoco.mjtJoint.mjJNT_BALL:
                springref=float(original.qpos_spring[original.jnt_qposadr[i]])
                joint.springref=math.degrees(springref) if spec.compiler.degree and joint.type==mujoco.mjtJoint.mjJNT_HINGE else springref
            joint.damping[0]=original.dof_damping[d]
            joint.frictionloss=original.dof_frictionloss[d]
            joint.solref_friction[:]=original.dof_solref[d]
            joint.solimp_friction[:]=original.dof_solimp[d]
            joint.solref_limit[:]=original.jnt_solref[i]
            joint.solimp_limit[:]=original.jnt_solimp[i]
    return count
