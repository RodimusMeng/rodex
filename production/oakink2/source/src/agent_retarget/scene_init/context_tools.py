"""Fixed host provider operations for RUA1 scene tools; no credentials or GPU."""
from pathlib import Path
import json,argparse
from agent_retarget.common import dump


def execute(request):
    request=Path(request);r=json.loads(request.read_text());operation=r['operation'];args=r['arguments']
    if operation=='registration':
        from .multiview_registration import register_from_manifest,RegistrationSettings
        register_from_manifest(args['manifest'],args['masks'],args['candidates'],args['output'],settings=RegistrationSettings(**args['settings']),support_plane=args.get('support_plane'),orientation_constraint=args.get('orientation_constraint'),template_shape=args.get('template_shape'))
    elif operation=='observed_surface':
        from .multiview_surfaces import reconstruct_support_surface
        reconstruct_support_surface(**args)
    elif operation=='rim':
        from .multiview_surfaces import fit_observed_circle
        fit_observed_circle(args['manifest'],args['observations'],args['output'])
    elif operation=='collisions':
        from .collision_audit import registered_asset
        record=json.loads(Path(args['registration']).read_text())['objects'][args['index']]
        if record.get('scene_geometry_role')=='observed_working_surface':
            from .multiview_surfaces import attach_support_volume
            value=attach_support_volume(record,args['output'])
        else:value=registered_asset(record,args['cache'],args['output'],read_only_caches=args.get('read_only_caches',[]))
        dump(Path(args['output'])/'REGISTERED.json',value)
    elif operation in ('audit_source_geometry','replace_source_collisions','source_collision_candidate'):
        from agent_retarget.retarget.stage_source import load
        from .context_revision import audit_geometry,replace_collisions
        source=load(args['source_bundle'])
        if operation=='audit_source_geometry':
            source_operation = None
            if args.get('source_task_card'):
                from agent_retarget.rua.prelude_semantic_handoff import SourceOperation
                source_operation = SourceOperation(args['source_task_card'], args['manifest'])
            prepared = Path(args.get('prepared', source.scene)).resolve(strict=True)
            if 'prepared' in args:
                from agent_retarget.common import digest

                expected = {str(prepared/name):digest(prepared/name)
                            for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json')}
                if expected != args['compiled_files']:
                    raise ValueError('Selected compiled geometry audit input changed before execution')
            audit_geometry(source, prepared, args['profile'], args['output'], operation=source_operation, checkpoint_key=args.get('checkpoint_key'))
        elif operation=='replace_source_collisions':replace_collisions(source,args['source_plan'],args['providers'],args['output'])
        else:
            from .collision_audit import registered_asset
            from agent_retarget.common import digest
            from agent_retarget.retarget.physics_scene import ScenePhysics
            uid=args['object_id'];mesh=source.meshes[uid]
            if args['profile']['maximum_surface_error_m']!=ScenePhysics().maximum_surface_error_m:raise ValueError('Source provider must keep the declared original metric profile')
            record=dict(asset_id=uid,object_id=uid,mesh_path=str(mesh),mesh_sha256=digest(mesh),registration_accepted=True,
                geometry_scale=1.,scope='Identity reuse of the original source asset/frame, not a new GT identity or pose estimate')
            value=registered_asset(record,args['cache'],args['output'],read_only_caches=args.get('read_only_caches',[]))
            dump(Path(args['output'])/'REGISTERED.json',value)
    else:raise ValueError('Unsupported fixed scene provider operation')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);a=p.parse_args();execute(a.request)
