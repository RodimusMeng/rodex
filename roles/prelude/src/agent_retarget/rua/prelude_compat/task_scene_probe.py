"""Old source-bearing template ABI inside its own scene-bound sandbox only.

Always use the frozen package's scene model, clock, pose projection, collision
masks and passive integrator. No command, host job or verdict is added.
"""
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path

_ROOT=Path('/project/library/prelude_methods/asset-capability')
_FILES=tuple(str(Path('/inputs')/p)for p in ('model.mjb','INITIALIZATION.npz','BINDINGS.json',
                                              'ASSETS.json','prelude_source_motion.npz'))
def _native(name):
    spec=spec_from_file_location('_prelude_'+name,_ROOT/(name+'.py'))
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_probe=_native('task_scene_probe')
def __getattr__(key):
    return getattr(_probe,key)

def scene_geometry(*,window_s,pairs,context_objects=None):
    import source_node_pair as geometry
    if not context_objects:return geometry.measure_window(*_FILES,window_s,pairs=pairs)
    # The native API accepts tracked objects or all untracked geometry.
    # Give the exact named support a separate group only inside a private
    # copy of that API. Never assign all untracked geoms to one support.
    g=_native('source_node_pair')
    groups=g.geom_groups
    def with_support(model,ordered):
        existing={r['object_id']for r in ordered};extra=[]
        for key,body in context_objects.items():
            if key in existing or key=='__untracked_scene__'or model.body(body).id<=0:
                raise ValueError('Select an independent, named installed support body.')
            extra.append(dict(object_id=key,body_name=body))
        return groups(model,[*ordered,*extra])
    g.geom_groups=with_support
    return g.measure_window(*_FILES,window_s,pairs=pairs)

def scene_physics(*,objects,context_objects=None,trace_path=None,**options):
    context=dict(context_objects or {})
    req=dict(options,objects=[n for n in objects if n not in context])
    if context:
        req['watch_bodies']=list(dict.fromkeys([*req.get('watch_bodies',()),*context.values()]))
    result=_probe.experiment(*_FILES,req,trace_path=trace_path)
    if context:result['context_bodies']=context
    return result

