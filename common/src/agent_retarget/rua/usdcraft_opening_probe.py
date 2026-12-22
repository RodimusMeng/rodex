"""Report MuJoCo collision clearance to the same USDCraft Generation author."""
from pathlib import Path
import math
import xml.etree.ElementTree as ET

from agent_retarget.common import digest, dump


def is_applicable(brief):
    """Keep the tool scoped to task work orders that call for an opening."""
    req = brief.get('operation_requirements') or {}
    entity = req.get('entity') or {}
    relations = req.get('scene_context', {}).get('relations', ())
    return ('receiver' in entity.get('roles', ())
            and any(row['kind'] in ('opening','containment') for row in relations)
            and bool(brief.get('measured_working_partners')))


def compiled_inputs(urdf):
    root = ET.parse(urdf).getroot()
    manifest = {str(urdf):digest(urdf)}
    for node in [*root.findall('.//mesh'),*root.findall('.//texture[@filename]')]:
        artifact=(urdf.parent/node.attrib['filename']).resolve(strict=True)
        if not artifact.is_relative_to(urdf.parent):
            raise ValueError('Compiled dependency is outside this build')
        manifest[str(artifact)]=digest(artifact)
    return manifest


def probe(urdf, output, mouth_m, inward_axis, depth_m, radius_m):
    """Evaluate a sphere against enabled compiled colliders along one entry path."""
    import mujoco
    import numpy as np
    from agent_retarget.scene_init.usdcraft_native import materialize

    urdf = Path(urdf).resolve(strict=True)
    output = Path(output)
    if (not math.isfinite(depth_m) or not math.isfinite(radius_m)
            or not 0 < depth_m <= 5 or not 0 < radius_m <= depth_m):
        raise ValueError('Use a finite measured depth and positive probe radius in metres')
    mouth = np.asarray(mouth_m,dtype=float)
    axis = np.asarray(inward_axis,dtype=float)
    if (mouth.shape!=(3,) or axis.shape!=(3,) or not np.isfinite(mouth).all()
            or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-9
            or np.max(np.abs(mouth))>10):
        raise ValueError('Use a local metre mouth point and a nonzero inward axis')
    axis /= np.linalg.norm(axis)
    manifest = compiled_inputs(urdf)
    native=materialize(urdf,manifest,output/'native')
    spec=mujoco.MjSpec.from_file(native['path'])
    body=spec.worldbody.add_body(name='opening_clearance_probe')
    body.add_freejoint(name='opening_clearance_probe_free')
    body.add_geom(name='opening_clearance_probe_ball',type=mujoco.mjtGeom.mjGEOM_SPHERE,
                  size=[radius_m,0,0],mass=.001,contype=1,conaffinity=1,group=5)
    model=spec.compile()
    data=mujoco.MjData(model)
    probe_id=model.geom('opening_clearance_probe_ball').id
    geom_ids=[g for g in range(model.ngeom) if g!=probe_id and model.geom_contype[g]!=0]
    if not geom_ids:
        raise ValueError('No installed collision geometry')
    qadr=int(model.jnt_qposadr[model.joint('opening_clearance_probe_free').id])
    rows=[]
    for depth in np.linspace(-radius_m,depth_m,33):
        data.qpos[qadr:qadr+3]=mouth+axis*depth
        mujoco.mj_forward(model,data)
        distance,member=min((float(mujoco.mj_geomDistance(model,data,probe_id,g,5,None)),g)
                            for g in geom_ids)
        rows.append(dict(depth_m=float(depth),clearance_m=distance,
                         collider=model.geom(member).name))
    below=[row for row in rows if row['depth_m']>=0]
    blocked=next((row for row in below if row['clearance_m']<0),None)
    return dict(scope='Author-local sphere sweep over compiled collision; the actual counterpart and scene reset are verified downstream in Prelude.',
                compiled_urdf=dict(path=str(urdf),sha256=manifest[str(urdf)]),enabled_colliders=len(geom_ids),
                mouth_m=mouth.tolist(),inward_axis=axis.tolist(),probe_radius_m=radius_m,
                inspected_depth_m=depth_m,first_overlap=blocked,samples=rows)


def attach(module, brief):
    """Add one typed project test to the installed native author loop."""
    original=module.GenerationToolExecutor
    original_schemas=module.build_generation_tool_schemas
    vec=dict(type='array',items={'type':'number'},minItems=3,maxItems=3)

    class CompiledOpeningAuthor(original):
        def execute(self,name,arguments):
            if name!='inspect_compiled_opening':
                return super().execute(name,arguments)
            from usdcraft.pipeline.tools import ProviderToolExecution
            if self.compile_success_revision!=self.revision:
                return ProviderToolExecution(self._error('Compile the current model before measuring its collision geometry.'))
            try:
                from hashlib import sha256
                import json

                source=self.workspace.build_dir/'model.urdf'
                key=sha256(json.dumps(dict(args=dict(arguments),revision=self.revision,inputs=compiled_inputs(source)),
                                     sort_keys=True).encode()).hexdigest()[:16]
                output=self.workspace.root/'author_feedback'/('opening_'+key)
                receipt=output/'RESULT.json'
                if receipt.is_file():
                    result=json.loads(receipt.read_bytes())
                else:
                    result=probe(source,output,**arguments)
                    dump(receipt,result)
                return ProviderToolExecution(dict(ok=True,revision=self.revision,measurement=result))
            except (ValueError,OSError,RuntimeError) as exc:
                return ProviderToolExecution(self._error(str(exc)))

    def schemas():
        shape=dict(mouth_m=vec,inward_axis=vec,depth_m={'type':'number'},radius_m={'type':'number'})
        return (*original_schemas(),dict(type='function',name='inspect_compiled_opening',strict=True,
            description='Measure signed clearance for a probe sphere along the opening in the latest MuJoCo-compiled collision model. Supply measured local metre coordinates and a counterpart-based radius. A visual hole may be blocked by a single convex mesh. Returns the first obstructing collider and sampled profile.',
            parameters=dict(type='object',properties=shape,required=list(shape),additionalProperties=False)))

    if not is_applicable(brief):
        raise ValueError('Opening verifier requires an identified receiving asset and counterpart')
    module.GenerationToolExecutor=CompiledOpeningAuthor
    module.build_generation_tool_schemas=schemas
