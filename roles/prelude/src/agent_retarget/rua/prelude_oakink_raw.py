"""One strong-input Prelude, from released data through task-specific asset work to scene review."""
from agent_retarget.case_phase_timing import timed
from pathlib import Path
from types import SimpleNamespace
import json
import hashlib
import time

import numpy as np

from agent_retarget.common import dump, verified_digest as digest
from agent_retarget.scene_init.pipeline import transform_source
from agent_retarget.scene_init.assets import NativeInitialPoseMismatch, asset_inventory
from agent_retarget.retarget.physics_scene import ScenePhysics
from .prelude_delivery import bind
from .prelude_semantic_handoff import SourceOperation, asset_requirements
from .prelude_oakink_assets import dependency_paths


def seal_inputs(root, source, meshes, assets, topology):
    root = Path(root).resolve()
    dump(root/'ORIGINAL_ASSETS.json',assets)
    original = {name:str(root/name) for name in ('ORIGINAL_SOURCE.json','camera.npz','camera.json',
                'ORIGINAL_GT.json','body_context.npz','REMOTE_RGB_RECEIPT.json','ORIGINAL_ASSETS.json')}
    files = [root/name for name in ('motion.npz','hand_geometry.npz','CONTEXT.json','INPUT.json')]
    files.extend(Path(p) for p in original.values())
    files.extend(meshes.values())
    files.extend(dependency_paths(meshes,assets))
    for entry in topology.values():
        if entry.get('model_path'):
            files.append(Path(entry['model_path']))
    descriptor=root/'RAW_SOURCE.json'
    dump(descriptor,dict(schema='oakink2-prelude-raw-v1',source_id=source,motion=str(files[0]),
         geometry=str(files[1]),context=str(files[2]),meshes={k:str(v) for k,v in meshes.items()},
         topology=topology,original_inputs=original,input_sha256={str(p):digest(p) for p in files}))
    return descriptor


def _read(ref):
    if digest(ref['path']) != ref['sha256']:
        raise ValueError('Input changed: '+ref['path'])
    return json.loads(Path(ref['path']).read_bytes())


@timed("prelude.source_geometry")
def source_findings(source, operation):
    from .source_pair_material import solids, measure
    setup=operation.card['scene_setup']
    reqs={}
    for row in [*setup['relations'],*setup.get('attachment_sites',[])]:
        a,b=row['reference'],row['subject']
        if a==b or not {a,b} <= set(source.meshes):
            continue
        reqs.setdefault((a,b),[]).append(row)
    ids=list(map(str,source.motion['object_ids']))
    src_clock=source.motion['source_time_s']
    poses=source.motion['object_transforms']
    phases={p['id']:p for p in operation.overview()['phases']}
    findings=[]
    for (a,b),rows in reqs.items():
        frames={0,len(operation.clock)-1}
        for row in rows:
            for phase in row.get('phase_ids',[]):
                lo,hi=phases[phase]['frame_range']
                frames.update((lo,(lo+hi)//2,hi))
        surfaces=solids(source, dict(parent_component_id=a,child_component_id=b))
        for frame in sorted(frames):
            index=int(np.argmin(np.abs(src_clock-operation.clock[frame])))
            relative=np.linalg.solve(poses[index,ids.index(a)],poses[index,ids.index(b)])
            evidence=measure(surfaces,relative,ScenePhysics().maximum_surface_error_m)
            if evidence['status']=='common_source_material':
                findings.append(dict(subject=b,reference=a,frame=frame,source_time_s=float(src_clock[index]),
                                     relative=relative.tolist(),evidence=evidence,relations=rows))
                break
    return findings


@timed("prelude.asset_decision_and_authoring")
def author_groups(source,operation,topology,findings,plan,work,*,review_order=None,installed_conflict=None,
                  initial_order=None):
    from .prelude_author_recovery import reconstruct_with_recovery as reconstruct_object
    from .functional_pair_author import scene_pair_context,PROFILE
    from agent_retarget.scene_init.usdcraft_native import materialize
    from agent_retarget.scene_init.asset_ownership import owned_native
    from agent_retarget.rgbd.rgbd_contract import relative_file
    import trimesh
    manifest=Path(plan['manifest'])
    images=json.loads(manifest.read_bytes())['frames']
    ids=list(map(str,source.motion['object_ids']))
    poses=source.motion['object_transforms'][0]
    compiled=dict(topology)
    draft_groups = None
    if initial_order:
        from .prelude_parallel_orders import sourced_assembly_orders

        draft_groups = sourced_assembly_orders(initial_order, plan, source, topology)
    order_binding = initial_order if initial_order else operation.binding
    for group in asset_inventory(source.context,ids,topology):
        group_id=group['asset_id']
        parts=group['parts']
        if draft_groups is not None and group_id not in draft_groups:
            continue
        problems=[item for item in findings if item['subject'] in parts]
        if review_order and review_order['object_id'] not in parts:
            continue
        if installed_conflict is not None and installed_conflict['asset'] != group_id:
            continue
        if not review_order and installed_conflict is None and group['ready']:
            # Source scan intersections are registration evidence. The installed
            # collision, active interface and observed path decide construction.
            continue
        if not review_order and installed_conflict is None and not group['ready'] and len(parts)==2:
            from .released_hinge import register
            native=register(source,group,work/'registered_source_hinges',plan['scene_completion'],order_binding)
            if native is not None:
                compiled[group_id]=native
                continue
        uid=group.get('root_component_id') or parts[0]
        if draft_groups is not None:
            author_rows = draft_groups[group_id]
            frames_to_use = sorted({index for row in author_rows for index in row['frames']})
            root_frames = next(row['frames'] for row in author_rows if row['existing_source_id'] == uid)
            frame = next((index for index in root_frames if index > 0), root_frames[0])
            brief = {}
            finding = dict(parts=parts, asset_group=group_id, initial_scene_order=initial_order,
                           owner_observations=author_rows, source_frames=frames_to_use,
                           unresolved_mechanism=True)
        else:
            frame=problems[0]['frame'] if problems else next((phase['start'] for phase in operation.card['phases']
                        if set(phase['entity_ids']).intersection(parts)),0)
            brief={k:asset_requirements(operation.card,k) for k in parts}
            finding=dict(parts=parts,asset_group=group_id,requirements=brief,released_pair_conflicts=problems,
                         unresolved_mechanism=not group['ready'],source_card=operation.binding)
        folder=work/('author_'+hashlib.sha256(group_id.encode()).hexdigest()[:16]);folder.mkdir(exist_ok=True)
        if review_order:
            finding['independent_scene_finding']=review_order
        if installed_conflict:
            finding['installed_initial_frame_conflict'] = installed_conflict
            scope = hashlib.sha256(json.dumps(installed_conflict,sort_keys=True).encode()).hexdigest()[:16]
            folder=folder/f'installed_conflict_{scope}'
            folder.mkdir(exist_ok=True)
        evidence=folder/'SOURCE_ORDER.json'
        dump(evidence,finding)
        pair=scene_pair_context(operation,source,uid,finding) if operation else None
        if pair is None:
            pair=dict(order=order_binding,source=source.original_source_id,
                      target=uid,profile=PROFILE,files={},notes={})
        if initial_order:
            for index in frames_to_use:
                pair['files'][f'pair/source_{index:06d}.png']=bind(
                    relative_file(manifest.parent,images[index]['rgb']))
            pair['notes']['source_observations'] = (
                'Use the scene owner observations and supplied original views with the measured relative GT. '
                'Keep unevidenced implementation details as assumptions. Use the observed function, '
                'including the starting and engaged states, to test the compiled assembly.')
        pair['notes'].pop('finding',None)
        pair['notes']['owned_member_requirements'] = {k:dict(geometry=v.get('scene_member',{}).get('geometry'),
            assembly_check=v.get('scene_member',{}).get('assembly_check'),
            working_geometry=v.get('reconstruction_fidelity',{}).get('working_geometry'))
            for k,v in brief.items() if v}
        if len(parts)>1:
            from .usdcraft_assembly import SOURCE_FRAME_AUTHOR_GUIDANCE, frame_order, frame_order_at_times
            frames=folder/'ASSEMBLY_FRAMES.json'
            if initial_order:
                times = [images[index]['source_time_s'] for index in frames_to_use]
                assembly = frame_order_at_times(source.motion, uid, parts, group, times)
            else:
                assembly = frame_order(source.motion,operation,uid,parts,group)
            dump(frames,assembly)
            pair['files']['pair/assembly_frames.json']=bind(frames)
            pair['notes']['assembly_frames'] = SOURCE_FRAME_AUTHOR_GUIDANCE
        pair['files']['pair/source_order.json']=bind(evidence)
        if review_order and review_order.get('parent_author_code'):
            pair['files']['pair/parent_model.py'] = review_order['parent_author_code']
        if review_order and review_order.get('measurement'):
            m=review_order['measurement']
            name='pair/installed_measurement'+Path(m['path']).suffix.lower()
            pair['files'][name]=m
            pair['notes']['installed_measurement']=name
            pair['notes']['measurement_scope']='Existing actual installed scene measurement. Use the named physical witness and source context to select a scoped repair; not an automatic verdict.'
        if (review_order or {}).get('retained_inertials'):
            pair['notes']['collision_repair_scope'] = (
                'Only the evidenced collision surfaces are within scope. The installer retains '
                'the existing mass, centre of mass and inertia of the named assembly members. '
                'Preserve the source visual and working interfaces outside the affected region.')
        if review_order and review_order.get('repair_scope')=='physical_properties_only':
            _attach_physical_estimate_parent(source,parts,folder,pair)
        if initial_order or plan['scene_completion'].get('early_scene_overview_orders'):
            pair['files'].pop('pair/source_card.json',None)
        else:
            pair['files']['pair/source_card.json']=operation.binding
        src_mesh=source.meshes[uid]
        if len(parts)>1:
            # The author receives one metric assembly plus every original member and its ID.
            scene=[]
            for i,part in enumerate(parts):
                part_mesh=trimesh.load(source.meshes[part],force='mesh',process=False)
                matrix=np.linalg.solve(poses[ids.index(uid)],poses[ids.index(part)])
                part_mesh.apply_transform(matrix)
                scene.append(part_mesh)
                pair['files'][f'pair/member_{i:03d}.obj']=bind(source.meshes[part])
                pair['notes'].setdefault('member_source_frames',{})[part]=dict(member=i,T_root_member=matrix.tolist())
            src_mesh=folder/'assembled.obj'
            src_mesh.write_text(trimesh.exchange.obj.export_obj(trimesh.util.concatenate(scene),include_texture=False,digits=17))
        prompt=('Use the supplied metric object frame, dimensions and source-local geometry. Preserve the appearance, '
                + ('installed collision shapes, internal joints, working surfaces and evidenced clearances. '
                   'Revise only the physical estimate requested. Read pair/installed_physical_properties.json '
                   'and reuse each supplied closed collider directly through the SDK, separately from the original visual. '
                   'Keep total mass unless other evidence warrants changing it. Label the proposed mass distribution as an estimate. '
                   if review_order and review_order.get('repair_scope')=='physical_properties_only' else
                   'mass properties, internal joints, working surfaces and evidenced clearances. ')
                + 'At the source initial pose '
                'use the source-local axes and origins of identified bodies. The root link corresponds to '+uid+
                '. For a multi-member assembly name each corresponding link with its exact source id. '
                'Use the object phases and registered relative geometry in pair/source_order.json.')
        prompt += (' Deliver only the following owned source members: '+', '.join(parts)+'. '
                   'Other tracked objects shown in the joint work order are interaction references. '
                   'Leave each externally owned object to its own scene binding.')
        _,world=transform_source(source.motion)
        up=world[0,ids.index(uid),:3,:3].T@np.array([0.,0.,1.])
        ax=int(np.argmax(abs(up)))
        image=Path(review_order['image']['path']) if review_order else relative_file(manifest.parent,images[frame]['rgb'])
        up_axis=review_order['up_axis'] if review_order else ('+' if up[ax]>=0 else '-')+'XYZ'[ax]
        if review_order:
            pair['notes']['builder_observation'] = {
                'reported_defect_and_suggested_repair': review_order['reason'],
                'authority': 'Prior diagnosis and proposed edit. Choose the smallest repair that preserves or restores the demonstrated function.',
            }
            prompt += (
                ' Treat the builder observation as a repair hypothesis. Use the source work order, '
                'RGB and GT to identify the interface motion and intended contact. Keep the source identity, '
                'frame and unrelated parts. Choose the geometry and implementation. The compiled '
                'MuJoCo collision representation must permit the observed working motion, '
                'including usable openings and support where specified. Test that representation, '
                'including the actual counterpart, at the relevant examples in the work order. '
                'If geometry-level tests do not exercise the compiled representation, report that distinction. '
                'For a collision-only patch, keep the published visual mesh, UV, appearance and local origin. '
                'Export changed collision meshes only when supported. Name any intended visual change separately '
                'and supply its old-to-new local transform before asking the host to reuse a placement.'
            )
            if review_order.get('repair_scope')=='collision_only':
                from .functional_pair_author import COLLISION_AUTHORING
                prompt += ' ' + COLLISION_AUTHORING
        if installed_conflict:
            prompt += (
                ' Read the installed initial-frame conflict. Verify the source-to-link transforms first, '
                'then repair an axis, pivot or travel only if the source poses remain incompatible.'
            )
        if operation and plan['scene_completion'].get('normalized_functional_orders_v1'):
            from .prelude_order_contract import order
            req=asset_requirements(operation.card,uid)
            if req:
                functional=bool(plan['scene_completion'].get('functional_prelude_driver_v2'))
                extra=[item for member in parts if member != uid
                       if (item := asset_requirements(operation.card,member))]
                related_ids={row[key] for item in [req,*extra]
                             for row in item.get('scene_context',{}).get('relations',())
                             for key in ('subject','reference')}-set(parts)
                counterparts=[]
                if functional:
                    for counterpart in sorted(related_ids & source.meshes.keys()):
                        reference=bind(source.meshes[counterpart])
                        local=next((name for name, saved in pair['files'].items() if saved == reference), None)
                        if local is None:
                            local=f'pair/work_counterpart_{len(counterparts):02d}.obj'
                            pair['files'][local]=reference
                        counterparts.append(dict(object_id=counterpart,asset_filename=local,mesh=reference))
                reconciliation = plan['scene_completion'].get('initial_order_reconciliation')
                if reconciliation:
                    aligned = _read(reconciliation)
                    if aligned['source'] != operation.binding:
                        raise ValueError('Initial work order reconciliation belongs to another task card')
                    if uid in aligned['ready_hints']:
                        pair['notes']['initial_order_evidence'] = aligned['ready_hints'][uid]
                pair['notes']['functional_work_order']=order(operation.binding,req,
                    source_view={'rgb':bind(image),'up_axis':up_axis,'frame_index':frame},
                    preserved=sorted(set(ids)-set(parts)), parent=review_order.get('parent') if review_order else None,
                    functional=functional,additional_members=extra,counterparts=counterparts)
        result=reconstruct_object(src_mesh,image,object_id=uid,
              requirement=prompt,up_axis=up_axis,front_axis=review_order['front_axis'] if review_order else None,
              config=plan['scene_completion']['usdcraft_generation'],workspace=folder,functional_context=pair)
        if len(parts)>1:
            from .usdcraft_assembly import inspect
            from .program import ToolFeedbackError
            compiler_paths=[p for p in result['compiled_sha256'] if Path(p).name=='compile_report.json']
            compiler_receipt=None
            if compiler_paths:
                if len(compiler_paths)!=1 or digest(compiler_paths[0])!=result['compiled_sha256'][compiler_paths[0]]:
                    raise ValueError('Published assembly compiler receipt changed before frame inspection')
                compiler_receipt=compiler_paths[0]
            report=inspect(result['compiled_urdf'],_read(pair['files']['pair/assembly_frames.json']),
                           compiler_receipt=compiler_receipt)
            if not report['ok']:
                dest=folder/('ASSEMBLY_RETURN_'+result['candidate_handle']+'.json')
                dump(dest,dict(work_order=bind(evidence),asset=bind(result['compiled_urdf']),**report))
                raise ToolFeedbackError(f'Published assembly requires source-frame repair; see {dest}')
        native=materialize(result['compiled_urdf'],result['compiled_sha256'],folder/'promoted')
        if len(parts)==1:
            from agent_retarget.scene_init.authored_frame import bind_reconstruction_frame
            native=bind_reconstruction_frame(native,result,src_mesh)
        native=owned_native(native,parts,ids,folder/'promoted')
        if len(parts)>1 and native['root_link']!=uid:
            from agent_retarget.scene_init.source_root import register_fixed_root
            native=register_fixed_root(native,uid,parts,folder/'promoted')
        mapping={uid:native['root_link']} if len(parts)==1 else {k:k for k in parts}
        if native['root_link']!=mapping[uid] or not set(mapping.values())<=set(native['links']):
            raise ValueError('Author must preserve the named source member frames: '+str(mapping))
        compiled[group_id]=dict(kind='native_mechanism',component_ids=parts,root_component_id=uid,
              model_path=native['path'],model_sha256=native['sha256'],body_mapping=mapping,
              mechanism=dict(kind='native_passive',free_joints={uid:'root_free'}),
              evidence=dict(order=bind(evidence),native=native,source_card=order_binding))
        fixture = topology.get(group_id, {}).get('owner_source_fixture')
        if fixture is not None and parts == [uid] and fixture['object_id'] == uid:
            # This is the owner's existing scene placement, not part of the asset
            # geometry returned by an appearance or collision revision.
            compiled[group_id]['owner_source_fixture'] = fixture
        if initial_order:
            compiled[group_id]['evidence'].pop('source_card', None)
            compiled[group_id]['evidence']['initial_scene_order'] = initial_order
        if len(parts)>1 and report.get('initial_joint_positions'):
            compiled[group_id]['initial_joint_positions']=report['initial_joint_positions']
        if len(parts)>1:
            from agent_retarget.scene_init.source_frame_registration import authored_install_registration

            registration=authored_install_registration(
                result,native,mapping,{k:digest(source.meshes[k]) for k in parts})
            if registration is not None:
                compiled[group_id]['source_frame_registration']=registration
                compiled[group_id]['evidence']['source_frame_author_model_sha256']=registration['author_model_sha256']
                native['input_sha256']={**native['input_sha256'],**registration['author_artifact_sha256']}
        if retained := (review_order or {}).get('retained_inertials'):
            compiled[group_id]['retained_inertials'] = retained
            native['input_sha256'].update({retained[key]['path']: retained[key]['sha256']
                                          for key in ('model', 'bindings')})
    return compiled


def prepare_raw_plan(source_plan, output):
    from .prelude import run
    from .prelude_oakink_compile import finish_source
    from agent_retarget.retarget.annotated_source import AnnotatedPreparedSource
    plan=json.loads(Path(source_plan).read_bytes())
    if any(k in plan for k in ('provided_source','prelude_handoff','prepared_input','direct_source')):
        raise ValueError('Raw and already-prepared sources have different owners')
    from .raw_episode_binding import check
    checkpoint=Path(output).parent/(Path(output).name+'_raw')/'COMPILED_PLAN.json'
    boundary = check(plan,source_plan=source_plan,checkpoint=checkpoint)
    raw=_read(plan['oakink2_raw'])
    if raw['schema']!='oakink2-prelude-raw-v1':
        raise ValueError('Expected released source data')
    for path,sha in raw['input_sha256'].items():
        if digest(path)!=sha:raise ValueError('Changed raw source: '+path)
    work=Path(output).parent/(Path(output).name+'_raw')
    work.mkdir(exist_ok=True)
    config_binding=bind(source_plan)
    origin=work/'RAW_PLAN_ORIGIN.json'
    identity=dict(plan_sha256=config_binding['sha256'],source=plan['oakink2_raw'])
    if origin.is_file():
        if json.loads(origin.read_bytes())!=identity:
            raise ValueError('Raw Prelude resume uses a different plan or source')
    else:
        dump(origin,identity)
    checkpoint=work/'COMPILED_PLAN.json'
    if checkpoint.is_file():
        saved=json.loads(checkpoint.read_bytes())
        if saved['origin']!=config_binding:
            raise ValueError('Raw Prelude checkpoint belongs to a different input plan')
        derived=_read(saved['plan'])
        _read(dict(path=derived['provided_source']['annotated_preparation'],
                   sha256=derived['input_sha256'][derived['provided_source']['annotated_preparation']]))
        return Path(saved['plan']['path'])
    from .semantic_wire import runtime_release_sha256

    release = runtime_release_sha256()
    if ((release and plan.get('raw_execution_identity',{}).get('sha256') == release)
            or (boundary and boundary['kind'] in ('raw_sealed_semantics_author_transport','raw_semantics_transport'))):
        plan['scene_completion'] = dict(
            plan['scene_completion'], prelude_mainline_v1=True, functional_prelude_driver_v2=True,
            early_scene_overview_orders=True, normalized_functional_orders_v1=True,
            usdcraft_geometry_only=True, usdcraft_compiled_opening_feedback_v1=True)
    if boundary and boundary['kind'] in ('raw_sealed_semantics_author_transport','raw_semantics_transport'):
        settings = dict(plan['scene_completion'])
        author = dict(settings['usdcraft_generation'])
        launcher = Path(__file__).resolve().parents[3]/'usdcraft_pair_provider'
        from agent_retarget.astra_client import load_config

        author['command'] = [str(launcher)]
        author['model'] = load_config().target()['model']
        settings['usdcraft_generation'] = author
        settings['input_sha256'] = {**settings['input_sha256'], str(launcher): digest(launcher)}
        plan = dict(plan, scene_completion=settings)
    if boundary and boundary['kind'] == 'shadow_sealed_semantics_collision_cache_recovery':
        settings = dict(plan['scene_completion'])
        shared_cache = settings['cache']
        settings['cache'] = boundary['collision_cache']
        settings['read_only_caches'] = list(dict.fromkeys([shared_cache, *settings['read_only_caches']]))
        plan = dict(plan, scene_completion=settings)
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    from agent_retarget.astra_client import AstraError
    from .prelude_early_scene_orders import EarlyOrders
    from .prelude_parallel_orders import draft, reconcile, reconcile_installed
    from .prelude_parallel_scene import author_first_assembly, inputs, prepare, promotable

    # This is the original source's earlier unfinished episode, not an
    # independent semantic or physics acceptance. Reuse its actual author
    # geometry when all source-local component frames still match.
    history = None
    if plan.get('historical_same_source'):
        history = _read(plan['historical_same_source'])
        if history['source'] != raw['source_id']:
            raise ValueError('Historical checkpoint belongs to a different source')
        if history.get('source_card'):
            packet = _read(history['source_card'])
            if isinstance(packet.get('card'),dict):
                plan['same_source_prior_card'] = packet['card']
        from agent_retarget.scene_init.assets import component_groups
        from .prelude_delivery import read as read_bound
        groups_context=json.loads(Path(raw['context']).read_bytes())
        import numpy as np
        with np.load(raw['motion'], allow_pickle=False) as motion_file:
            groups=component_groups(groups_context,motion_file['object_ids'])
        topology=dict(raw['topology']); installed=[]
        old_raw=None
        if history.get('original_raw_source'):
            old_raw=_read(history['original_raw_source'])
            if old_raw.get('source_id')!=raw['source_id']:old_raw=None
        for ref in history.get('native_topologies',[]):
            try: rows=read_bound(ref)
            except (OSError,ValueError,KeyError):continue
            for key,candidate in rows.items():
                try:
                    parts=groups[key]
                    if key in topology or candidate['kind']!='native_mechanism' or set(candidate['body_mapping'])!=set(parts) or set(candidate['component_ids'])!=set(parts):continue
                    frames=(candidate.get('source_frame_registration') or {}).get('components')
                    if frames:
                        if set(parts)!=set(frames) or any(raw['input_sha256'][raw['meshes'][part]]!=frames[part]['source_mesh_sha256'] for part in parts):continue
                    elif old_raw:
                        # Older same-source author exports predate the explicit
                        # link-frame registration. Preserve the actual model as
                        # an unsigned local candidate; the ordinary compiler
                        # checks the destination's source pose and mechanics.
                        if any(raw['input_sha256'][raw['meshes'][part]]!=old_raw['input_sha256'][old_raw['meshes'][part]] for part in parts):continue
                    else:continue
                    assets={**candidate['evidence']['native']['input_sha256'],candidate['model_path']:candidate['model_sha256']}
                    if not all(digest(path)==wanted for path,wanted in assets.items()):continue
                except (OSError,ValueError,KeyError,TypeError):continue
                topology[key]=candidate;installed.append(dict(group=key,original_topology=ref,model=candidate['model_path']))
        if installed:
            raw=dict(raw,topology=topology)
            dump(work/'HISTORICAL_NATIVE_REUSE.json',dict(source=raw['source_id'],candidates=installed,target_scene_signoff=False))
    settings = plan['scene_completion']
    loaded_scene = inputs(raw, settings)
    motion, geometry, context, meshes, topology, reuse = loaded_scene
    if reuse.get('installed_inputs') or reuse.get('unavailable'):
        dump(work/'RETAINED_NATIVE_COMPONENTS.json', reuse)

    def build_first_order(overview=None):
        proposal = draft(plan, raw, work/'parallel_initial_orders', overview=overview)
        authored = author_first_assembly(plan, raw, work, loaded_scene, proposal) if proposal else None
        return proposal, authored

    schedule = settings.get('comparison_scene_schedule', 'parallel')
    if schedule not in ('parallel', 'serial'):
        raise ValueError('Expected parallel or serial scene scheduling')
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix='prelude-geometry') as pool:
        early = EarlyOrders(pool, plan, raw, work/'early_scene_orders')
        callback = early.accept_overview if settings.get('early_scene_overview_orders') else None
        delayed_scan = []
        work_order = None

        def submit_order(overview=None):
            nonlocal work_order
            if work_order is None:
                work_order = pool.submit(copy_context().run, build_first_order, overview)

        def start_preview():
            return pool.submit(copy_context().run, prepare, raw, plan['oakink2_raw'],
                               dict(settings), work/'parallel_released_scene', loaded_scene)

        def shared_scan(scan, binding, evidence):
            if _read(binding)['value'] != scan:
                raise ValueError('Initial scene work order must use this exact overview')
            submit_order(binding)
            callback(scan, binding, evidence)

        if schedule == 'parallel':
            preview = start_preview()
            if callback:
                early.resume()
            else:
                submit_order()
        card = run(plan, work/'semantics', resume=(work/'semantics').is_dir(), semantics_only=True,
                   on_scene_scan=(shared_scan if callback else None) if schedule == 'parallel' else
                   (lambda *args: delayed_scan.append(args)) if callback else None)
        if schedule == 'serial':
            preview = start_preview()
            if callback:
                early.resume()
                for scan in delayed_scan:
                    callback(*scan)
        # A completed semantic checkpoint may not invoke the scan callback.
        if work_order is None:
            retained = work/'early_scene_orders'/'ORDERS.json'
            submit_order(_read(bind(retained))['overview'] if callback and retained.is_file() else None)
        plan.pop('same_source_prior_card',None)
        operation = SourceOperation(card, plan['manifest'])
        try:
            proposal, early_topology = work_order.result()
        except AstraError as exc:
            dump(work/'PARALLEL_ORDER_INTERRUPTION.json', dict(
                error_type=type(exc).__name__, scope='initial work order',
                checkpoint=str(work/'parallel_initial_orders/session/SESSION.json')))
            proposal, early_topology = None, None
        order_reconciliation = reconcile(proposal, operation, work/'INITIAL_ORDER_RECONCILIATION.json')
        settings['initial_order_reconciliation'] = order_reconciliation
        if early_topology is not None:
            topology = early_topology

        source=SimpleNamespace(meshes=meshes,context=context,motion=motion,original_source_id=raw['source_id'],sample=lambda:motion)
        findings_path=work/'SOURCE_GEOMETRY.json'
        evidence_key=dict(card=card,raw=plan['oakink2_raw'])
        if findings_path.is_file():
            stored=json.loads(findings_path.read_bytes())
            if stored['inputs']!=evidence_key:raise ValueError('Stale source assembly evidence')
            findings=stored['findings']
        else:
            findings=source_findings(source,operation)
            dump(findings_path,dict(inputs=evidence_key,findings=findings))
        topology=author_groups(source,operation,topology,findings,plan,work)
        settings=plan['scene_completion']
        args=SimpleNamespace(robot=None,cache=Path(settings['cache']),
            read_only_caches=settings['read_only_caches'],registry=None,topology=None,collision_proxy=None)
        assets=json.loads(Path(raw['original_inputs']['ORIGINAL_ASSETS.json']).read_bytes())
        ids=list(map(str,motion['object_ids']))
        def compile_scene(current_topology):
            return finish_source(work,raw['source_id'],args,motion,context,geometry,ids,
                                 meshes,assets,current_topology,input_root=Path(raw['motion']).parent,
                                 operation=operation,scene_only=True)
        descriptor = None
        try:
            draft_scene = preview.result()
        except (OSError, ValueError, RuntimeError) as error:
            dump(work/'PARALLEL_SCENE_RETURN.json',dict(error=type(error).__name__, detail=str(error),
                                                       source=plan['oakink2_raw']))
        else:
            descriptor = promotable(draft_scene, topology, operation, meshes, args.cache)
        try:
            if descriptor is None:
                descriptor = compile_scene(topology)
        except NativeInitialPoseMismatch as failure:
            dump(work/'INSTALLED_NATIVE_CONFLICT.json', failure.diagnostic)
            repaired=author_groups(source,operation,topology,findings,plan,work,
                                   installed_conflict=failure.diagnostic)
            if repaired == topology:
                raise
            assets=json.loads(Path(raw['original_inputs']['ORIGINAL_ASSETS.json']).read_bytes())
            descriptor=compile_scene(repaired)
        built = json.loads(Path(descriptor).read_bytes())
        settings['initial_order_installed_comparison'] = reconcile_installed(
            order_reconciliation, operation, built['scene'], work/'INITIAL_ORDER_INSTALLED_COMPARISON.json')
        AnnotatedPreparedSource(descriptor)
        completion = dict(settings)
        if robot := completion.pop('robot_template',None):
            completion['input_sha256'] = {p:h for p,h in completion['input_sha256'].items()
                                          if Path(p) != Path(robot)}
        if orders := early.completed():
            completion['early_orders'] = orders
        derived=dict(plan,prelude_raw_origin=plan['oakink2_raw'],source_task_card=card,
                     provided_source=dict(annotated_preparation=str(descriptor),active_hands=context['active_hands']),
                     scene_completion=completion,
                     input_sha256={**plan['input_sha256'],str(descriptor):digest(descriptor)})
    del derived['oakink2_raw']
    target=work/'SCENE_PLAN.json'
    dump(target,derived)
    dump(checkpoint,dict(origin=config_binding,plan=bind(target),card=card))
    return target


def _attach_physical_estimate_parent(source,parts,folder,pair):
    """Hand back the existing compiled surfaces in each source member's metric frame."""
    import mujoco
    import trimesh
    from agent_retarget.scene_init.source_frame_registration import source_body_transform

    scene=Path(source.scene)
    binary=scene/'model.mjb'
    model=mujoco.MjModel.from_binary_path(str(binary))
    binding_path=scene/'BINDINGS.json'
    bindings={row['object_id']:row for row in json.loads(binding_path.read_bytes())}
    data=mujoco.MjData(model)
    mujoco.mj_fwdPosition(model,data)
    installed=folder/'installed_physical_properties'
    installed.mkdir(exist_ok=True)
    members=[]
    for member_index,oid in enumerate(parts):
        binding=bindings[oid]
        body=int(binding['body_id'])
        source_pose=source_body_transform(data,binding)
        R=source_pose[:3,:3]
        xyz=source_pose[:3,3]
        records=[]
        for index in np.flatnonzero(model.geom_bodyid==body):
            geom=model.geom(int(index))
            if not (geom.contype[0] or geom.conaffinity[0]):
                continue
            kind=mujoco.mjtGeom(int(geom.type[0]))
            T=np.eye(4)
            T[:3,:3]=R.T@data.geom_xmat[index].reshape(3,3)
            T[:3,3]=R.T@(data.geom_xpos[index]-xyz)
            item=dict(geometry=geom.name,type=kind.name,friction=geom.friction.tolist(),
                      geometry_size_m=geom.size.tolist(),geometry_to_source=T.tolist())
            if kind==mujoco.mjtGeom.mjGEOM_MESH:
                mid=int(geom.dataid[0])
                v,n=int(model.mesh_vertadr[mid]),int(model.mesh_vertnum[mid])
                f,k=int(model.mesh_faceadr[mid]),int(model.mesh_facenum[mid])
                mesh=trimesh.Trimesh(vertices=model.mesh_vert[v:v+n].copy(),
                    faces=model.mesh_face[f:f+k].copy(),process=False)
                mesh.apply_transform(T)
                out=installed/f'member_{member_index}_collision_{len(records)}.obj'
                payload=trimesh.exchange.obj.export_obj(mesh,include_texture=False,digits=17)
                if not out.is_file() or out.read_text()!=payload:
                    from agent_retarget.common import atomic_text

                    atomic_text(out,payload)
                local='pair/'+out.name
                pair['files'][local]=bind(out)
                item.update(compiled_surface_obj=local,mesh_frame='source member; apply identity at placement')
            records.append(item)
        members.append(dict(object_id=oid,body_name=binding['body_name'],
                            original_mass_kg=float(model.body_mass[body]),
                            original_com_source_m=(R.T@(data.xipos[body]-xyz)).tolist(),
                            original_inertia_diagonal_kg_m2=model.body_inertia[body].tolist(),
                            colliders=records))
    path=installed/'installed_physical_properties.json'
    dump(path,dict(model=bind(binary),bindings=bind(binding_path),members=members,
        authority='Exact currently installed collision surfaces and previous physical estimate. The mesh files are transformed into the named source-member frames. Keep them separate from the source visual.'))
    pair['files']['pair/installed_physical_properties.json']=bind(path)
    pair['notes']['installed_physical_properties']='Use the bound surface files and mass/COM values in pair/installed_physical_properties.json. The original estimate is conditional evidence, not a measured ground truth.'


def repair_reviewed_asset(work,operation,object_id,finding,image,up_axis,front_axis,reason, *, scene_handle=None, repair_scope=None, retained_component=None, measurement=None):
    """Install the owner's next localized USDCraft asset on the selected scene."""
    from .prelude_oakink_compile import finish_source
    from agent_retarget.retarget.upstream import prepare_provided
    from agent_retarget.scene_init.background import verify_preserved_members
    import mujoco
    from .program import ToolFeedbackError
    raw=_read(work.plan['prelude_raw_origin'])
    inputs=Path(raw['motion']).parent
    request_fields = dict(object_id=object_id, finding=finding, image=bind(image) if image is not None else None, up_axis=up_axis,
                          front_axis=front_axis, reason=reason, selected_scene=scene_handle)
    if repair_scope is not None:
        request_fields['repair_scope'] = repair_scope
    if retained_component is not None:
        request_fields['retained_component'] = retained_component['reuse_asset_id']
    if measurement is not None:
        if bind(measurement['path'])!=measurement:raise ValueError('Repair measurement changed.')
        request_fields['measurement']=measurement
    request_identity = hashlib.sha256(json.dumps(request_fields,sort_keys=True).encode()).hexdigest()
    if work.cfg.get('prelude_mainline_v1'):
        for saved, row in work.scenes.items():
            if row.get('author_request') == request_identity:
                _read(dict(path=row['revision'],sha256=row['sha256']))
                return dict(scene_handle=saved,reused=True,next_tool='review_completed_scene')

    source=work.source
    if scene_handle is None and work.cfg.get('prelude_mainline_v1') and work.scenes:
        scene_handle = next(reversed(work.scenes))
    if scene_handle is not None:
        from agent_retarget.retarget.stage_source import load

        if scene_handle not in work.scenes:
            raise ToolFeedbackError('Select an installed scene from this Prelude case.')
        row = work.scenes[scene_handle]
        previous = _read(dict(path=row['revision'],sha256=row['sha256']))
        if not previous.get('handoff'):
            raise ToolFeedbackError('This scene has no installed model to use as a parent.')
        handoff = json.loads(Path(previous['handoff']).read_bytes())
        if handoff['source_task_card'] != operation.binding:
            raise ValueError('The selected parent belongs to a different source card.')
        source = load(handoff['bundle'])
        source.verify_inputs()
        if source.original_source_id != work.source.original_source_id:
            raise ValueError('The selected parent belongs to a different case.')
        for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json'):
            artifact = bind(Path(source.scene)/name)
            if handoff['input_sha256'].get(artifact['path']) != artifact['sha256']:
                raise ValueError('The selected parent differs from the installed scene receipt.')
    from .sealed_workbench import snapshot_before_validation, share_scene_source
    old=Path(source.scene)
    origin_before=snapshot_before_validation(old/'CANONICAL_SOURCE.npz') if scene_handle is not None else None
    current=json.loads(Path(source.manifest).read_bytes())
    bindings=json.loads((old/'BINDINGS.json').read_bytes())
    old_assets=json.loads((old/'ASSETS.json').read_bytes())
    background=old/'RECONSTRUCTED_BACKGROUND.json'
    previous=json.loads(background.read_bytes())['objects'] if background.exists() else []
    old_names={row['object_id']:row['body_name'] for row in bindings
               if row.get('reference_scope')=='estimated_initial_environment_pose'}
    context_indices={}
    for record in previous:
        identity=record['object_id']
        name=old_names.get(identity,'')
        native=record.get('usdcraft_native')
        serial=(name.removeprefix('context_').removesuffix('_'+native['root_link'])
                if native else name.removeprefix('object_'))
        if serial.isdecimal():
            index=int(serial)
            expected=f"context_{index}_{native['root_link']}" if native else f'object_{index}'
            if name==expected:
                context_indices[identity]=index
                continue
        raise ValueError(f'{identity}: prior registered-context body is not bound to its native index')
    key_inputs=dict(raw=work.plan['prelude_raw_origin'],source_card=operation.binding,
                    parent=bind(old/'model.mjb'),object_id=object_id,finding=finding,
                    image=bind(image) if image is not None else None,up_axis=up_axis,front_axis=front_axis,reason=reason)
    if measurement is not None:key_inputs['measurement']=measurement
    if retained_component is not None:
        key_inputs["retained_component"] = retained_component
    if repair_scope is not None:
        key_inputs['repair_scope'] = repair_scope
        key_inputs['parent_bindings'] = bind(old/'BINDINGS.json')
    key=hashlib.sha256(json.dumps(key_inputs,sort_keys=True).encode()).hexdigest()
    folder=work.root/('native_revision_'+key[:20])
    revision=folder/'REVISION.json'
    handle='native_scene_'+key[:20]
    if handle in work.scenes:
        row=work.scenes[handle]
        if digest(row['revision'])!=row['sha256']:raise ValueError('Changed author revision receipt')
        return dict(scene_handle=handle,reused=True,next_tool='review_completed_scene')
    geometry_signature = json.dumps(dict(parent=key_inputs['parent']['sha256'], object_id=object_id,
        finding=finding, image=(key_inputs['image'] or {}).get('sha256'), up_axis=up_axis, front_axis=front_axis), sort_keys=True)
    if work.cfg.get('prelude_mainline_v1'):
        # A work order may revise the same relation using a new physical parent
        # or diagnosis. Exact retries use the key above and the author receipt.
        geometry_signature = key
    serial = work.next_slot('scene_candidates',geometry_signature=geometry_signature)
    if getattr(work,'functional_continuation',False):
        from .prelude_order_contract import FUNCTIONAL_SCHEMA
        # The owned collision/visual distinction is delivered in the same author
        # input. File-level admission still verifies unmodified neighbor bindings.
        key_inputs['work_order_schema']=FUNCTIONAL_SCHEMA
    folder.mkdir(exist_ok=True)
    if not revision.is_file():
        topology=raw['topology']
        prior=current.get('original_inputs',{}).get('physical_topology_registered.json')
        if prior:
            if current['input_sha256'].get(prior)!=digest(prior):
                raise ValueError('Prior installed topology changed')
            topology=json.loads(Path(prior).read_bytes())
        ids=list(map(str,source.motion['object_ids']))
        group,=[row for row in asset_inventory(source.context,ids,topology) if object_id in row['parts']]
        if repair_scope == 'collision_only':
            key_inputs['retained_inertials'] = dict(
                model=key_inputs['parent'], bindings=key_inputs['parent_bindings'],
                source_members=group['parts'])
        prior_asset = old_assets.get(group.get('asset_id')) or old_assets.get(group.get('root_component_id'))
        if prior_asset and scene_handle is not None:
            from .scene_asset_patch import installed_author_source

            code = installed_author_source(prior_asset.get('asset_provenance', {}))
            if code is not None:
                key_inputs['parent_author_code'] = code
        if retained_component is not None:
            from .prelude_component_library import native_candidate
            topology=dict(topology)
            topology[group['asset_id']]=native_candidate(retained_component,source,group['asset_id'],retained_inertials=key_inputs.get('retained_inertials'))
        elif repair_scope == 'fixed_fixture_installation':
            entity=next((e for e in operation.card['entities'] if e['id']==object_id),None)
            parts=[p for p in operation.card.get('parts',()) if p['entity_id']==object_id]
            registered=topology.get(group['asset_id'])
            if (entity is None or 'fixture' not in entity['roles'] or not parts
                    or any(part['mobility']!='fixed' for part in parts)
                    or group['parts']!=[object_id] or not registered or not registered.get('model_path')
                    or registered.get('root_component_id')!=object_id
                    or registered.get('mechanism',{}).get('kind') not in (None,'native_passive')):
                raise ToolFeedbackError('Select an existing authored single rigid source fixture with a declared fixed working part.')
            fixture=dict(object_id=object_id,source_card=operation.binding,source_image=bind(image),
                         selected_parent=key_inputs['parent'],source_pose='registered_source_initial_pose',
                         owner_reason=reason,additional_author_calls=0)
            topology=dict(topology)
            topology[group['asset_id']]=dict(registered,owner_source_fixture=fixture)
            key_inputs['fixture_installation']=fixture
        else:
            topology=author_groups(source,operation,topology,[],work.plan,folder,review_order=key_inputs)
        cfg=work.cfg
        scene_only=source.admission.get('scene_model_scope')=='objects_only'
        args=SimpleNamespace(robot=None if scene_only else Path(cfg['robot_template']),cache=Path(cfg['cache']),
            read_only_caches=cfg['read_only_caches'],registry=None,topology=None,collision_proxy=None)
        assets=json.loads(Path(raw['original_inputs']['ORIGINAL_ASSETS.json']).read_bytes())
        original=mujoco.MjModel.from_binary_path(str(old/'model.mjb'))
        kept=[b['object_id'] for b in bindings if b['object_id'] not in group['parts']]
        descriptor=finish_source(folder,raw['source_id'],args,source.motion,source.context,source.geometry,ids,
            source.meshes,assets,topology,input_root=inputs,registered_background=previous,
            prior_native_prefixes={k:v['prefix'] for k,v in old_assets.items() if v.get('component_bodies')},
            prior_context_indices=context_indices,scene_only=scene_only,operation=operation,
            retained_physics=dict(model=original,bindings=bindings,identities=kept,
                                  supports=json.loads((old/'SUPPORTS.json').read_bytes()) if scene_only else None))
        scene=folder/'scene'
        revision_before=snapshot_before_validation(scene/'CANONICAL_SOURCE.npz') if origin_before else None
        model=mujoco.MjModel.from_binary_path(str(scene/'model.mjb'))
        verify_preserved_members(model,json.loads((scene/'BINDINGS.json').read_bytes()),original,bindings,kept,
            old_assets=old_assets,assets=json.loads((scene/'ASSETS.json').read_bytes()),preserve_xml_roundoff=True)
        derived={k:v for k,v in work.plan.items() if k not in ('scene_review','scene_completion','observation','source_scene_quality')}
        derived.update(provided_source=dict(annotated_preparation=str(descriptor),active_hands=source.active_hands),
                       input_sha256={**derived['input_sha256'],str(descriptor):digest(descriptor)})
        plan_file=folder/'SCENE_PLAN.json';dump(plan_file,derived)
        from agent_retarget.retarget.prepared_trajectory import prepared_parent
        with prepared_parent(handoff if scene_handle is not None else None):
            published=prepare_provided(plan_file,folder/'provided_reference')
        dump(revision,dict(status='prepared',reference_plan=str(plan_file),handoff=str(published),
             source_scope_unchanged=True,source_clock_unchanged=True,full_task_physics_executed=False,
             admission_is_not_geometry_acceptance=True,unchanged_objects=kept,author_order=key_inputs))
        if revision_before:
            share_scene_source(work.root,old,scene,getattr(source,'record',{}),(origin_before,revision_before))
    work.counts['scene_candidates'] = serial + 1
    work.scenes[handle]=dict(revision=str(revision),sha256=digest(revision),review=None,
                            geometry_signature=geometry_signature,author_request=request_identity)
    work.save()
    return dict(scene_handle=handle,reused=False,asset_reused=retained_component is not None,
                 reuse_asset_id=retained_component['reuse_asset_id'] if retained_component else None,
                 next_tool='review_completed_scene')
