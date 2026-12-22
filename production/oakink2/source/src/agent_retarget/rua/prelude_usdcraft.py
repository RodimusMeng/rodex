"""Host adapter for USDCraft Generation's compiled result."""
from agent_retarget.case_phase_timing import timed
import json
import hashlib
from pathlib import Path
import subprocess
from xml.etree import ElementTree

import numpy as np

from agent_retarget.common import digest, dump
from .prelude_semantic_handoff import ATTACHMENT_LINK
from .program import InfrastructureToolError, record_dispatch


def _compiled_geometry(urdf, role):
    """Read the named geometry elements in the compiled root frame."""
    from scipy.spatial.transform import Rotation
    import trimesh

    def transform(origin):
        matrix = np.eye(4)
        if origin is not None:
            matrix[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            matrix[:3, :3] = Rotation.from_euler(
                'xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        return matrix

    root = ElementTree.parse(urdf).getroot()
    links = {link.get('name'): link for link in root.findall('link')}
    joints = root.findall('joint')
    children = [joint.find('child').get('link') for joint in joints]
    bodies = links.keys() - set(children)
    if len(bodies) != 1 or len(children) != len(set(children)):
        raise ValueError('Compiled asset requires one rooted link tree')
    transforms = {next(iter(bodies)): np.eye(4)}
    while joints:
        pending = []
        for joint in joints:
            parent = joint.find('parent').get('link')
            child = joint.find('child').get('link')
            if parent in transforms and child in links:
                transforms[child] = transforms[parent] @ transform(joint.find('origin'))
            else:
                pending.append(joint)
        if len(pending) == len(joints):
            raise ValueError('Compiled asset has disconnected child links')
        joints = pending
    meshes = []
    dependencies = [urdf]
    for name, link in links.items():
        for member in link.findall(role):
            geometry = member.find('geometry')
            if geometry is None or len(geometry) != 1:
                raise ValueError(f'Each compiled {role} requires one geometry element')
            shape = geometry[0]
            if shape.tag == 'mesh':
                mesh_path = (urdf.parent/shape.get('filename')).resolve(strict=True)
                if not mesh_path.is_relative_to(urdf.parent):
                    raise ValueError(f'Compiled {role} mesh leaves the asset directory')
                mesh = trimesh.load(mesh_path, force='mesh', process=False)
                mesh.apply_scale(np.fromstring(shape.get('scale', '1 1 1'), sep=' '))
                dependencies.append(mesh_path)
            elif shape.tag == 'box':
                extents = np.fromstring(shape.get('size', ''), sep=' ')
                if extents.shape != (3,) or not np.isfinite(extents).all() or np.any(extents<=0):
                    raise ValueError('Compiled box dimensions must be positive')
                mesh = trimesh.creation.box(extents=extents)
            elif shape.tag in ('cylinder','sphere'):
                radius = float(shape.get('radius', 'nan'))
                if not np.isfinite(radius) or radius<=0:
                    raise ValueError('Compiled primitive radius must be positive')
                if shape.tag == 'cylinder':
                    height = float(shape.get('length', 'nan'))
                    if not np.isfinite(height) or height<=0:
                        raise ValueError('Compiled cylinder length must be positive')
                    mesh = trimesh.creation.cylinder(radius=radius,height=height,sections=48)
                else:
                    mesh = trimesh.creation.icosphere(subdivisions=3,radius=radius)
            else:
                raise ValueError(f'Unsupported compiled {role} shape: {shape.tag}')
            mesh.apply_transform(transforms[name] @ transform(member.find('origin')))
            meshes.append(mesh)
    if not meshes:
        raise ValueError(f'No compiled {role} geometry')
    return meshes, sorted(set(dependencies))


def export_tracking_mesh(urdf, destination):
    """Preserve the compiled root frame and default articulation for pose tracking."""
    import trimesh

    meshes, dependencies = _compiled_geometry(urdf, 'visual')
    trimesh.util.concatenate(meshes).export(destination)
    return dependencies


def export_rigid_collisions(urdf, visual, output):
    """Reuse authored convex collision pieces from a rigid-only USDCraft asset."""
    urdf, visual, output = (Path(path).resolve() for path in (urdf, visual, output))
    if ElementTree.parse(urdf).getroot().findall('joint'):
        raise ValueError('Articulated assets need native joint-aware collision binding')
    meshes, dependencies = _compiled_geometry(urdf, 'collision')
    for mesh in meshes:
        mesh.process(validate=True)
        if (not np.isfinite(mesh.vertices).all() or not mesh.is_watertight
                or not mesh.is_convex or not np.isfinite(mesh.volume) or mesh.volume <= 1e-12):
            raise ValueError('The authored collision pieces must each be a finite convex solid')
    output.mkdir(exist_ok=False)
    pieces = []
    for number, mesh in enumerate(meshes):
        path = output / f'part_{number:02d}.obj'
        mesh.export(path)
        pieces.append(str(path))
    receipt = output / 'COMPILED_RIGID_COLLISION.json'
    files = [visual, *dependencies, *map(Path, pieces)]
    dump(receipt, dict(schema='dex-usdcraft-compiled-rigid-collision-v1',
        visual=str(visual), native_urdf=str(urdf), collision_paths=pieces,
        input_sha256={str(path): digest(path) for path in files},
        physical_acceptance=False))
    return receipt


def read_generation_result(result, checkout, workspace, render):
    """Consume the official already-compiled workspace, retaining the native graph."""
    if result.get('status') != 'generation_ready' or result.get('pipeline') != 'generation':
        raise InfrastructureToolError('USDCraft did not return a compiled Generation result')
    from .scene_reconstruction_artifacts import compiled_asset

    publication = compiled_asset(result, checkout, 'generation')
    compiled = Path(publication['compiled_urdf'])
    return bind_compiled_generation(compiled, workspace, render, result['run_id'], publication=publication)


def bind_compiled_generation(compiled, workspace, render, run_id, *, publication=None):
    """Bind the compiler's selected output and the preview of that exact output."""
    workspace = Path(workspace).resolve(strict=True)
    mesh = workspace/'tracking_zero_joint.obj'
    dependencies = export_tracking_mesh(compiled, mesh)
    if publication:
        dependencies = sorted(set(dependencies) | {Path(p) for p in publication['compiled_sha256']})
    images = render(compiled.parent, workspace/'preview')
    if images.get('model_urdf_sha256') != digest(compiled) or len(images.get('images', [])) != 1:
        raise InfrastructureToolError('Render does not bind the compiled Generation revision')
    preview = Path(images['images'][0]).resolve(strict=True)
    if not preview.is_relative_to(workspace):
        raise InfrastructureToolError('Compiled render leaves this candidate workspace')
    joints = []
    for joint in ElementTree.parse(compiled).getroot().findall('joint'):
        axis, limits = joint.find('axis'), joint.find('limit')
        joints.append(dict(name=joint.get('name'), type=joint.get('type'),
                           axis=axis.get('xyz') if axis is not None else None,
                           limits=limits.attrib if limits is not None else None))
    binding = workspace/'COMPILED_BINDING.json'
    dump(binding, dict(urdf=str(compiled), generation_run_id=run_id, pose='default zero joint',
                       joints=joints, compiler_publication=publication,
                       mesh_sha256=digest(mesh), preview_sha256=digest(preview),
                       input_sha256={str(path): digest(path) for path in dependencies}))
    return dict(mesh=mesh, preview=preview, compiled=compiled, binding=binding,
                dependencies=dependencies, joints=joints)



def _is_overview_relation(brief):
    # The overview is an observation, not a completed semantic work order.
    op=brief.get('operation_requirements') or {}
    return (bool(brief.get('source_scene_overview')) and not brief.get('source_task_card')
            and set(op)=={'entity','scene_context'} and op['entity']=={'roles':['receiver']}
            and set(op['scene_context'])=={'relations'} and len(op['scene_context']['relations'])==1
            and set(op['scene_context']['relations'][0])=={'kind','subject','reference'}
            and op['scene_context']['relations'][0]['kind'] in ('opening','containment'))


def _overview_relation(brief):
    from .prelude_delivery import bind,read
    scan=read(brief['source_scene_overview'])['value']
    link=brief['operation_requirements']['scene_context']['relations'][0]
    rows=[x for x in scan['construction_candidates'] if x['id']==link['subject']]
    if len(rows)!=1:
        raise ValueError('The proposed member is not unique in the source overview')
    row=rows[0]
    partner,=brief['measured_working_partners']
    basis=row['source_basis']
    if (row['name']!=brief['entity']['entity'] or row['kind']!=link['kind']
            or not row['counterpart_id']==link['reference']==partner['object_id']
            or basis['authority']!='observed' or row['frame'] not in basis['frames']
            or row['frame']!=brief['reference_view']['frame_index']
            or row['target_box']!=brief['reference_view']['raw_box_xyxy']
            or row['function'] not in brief['entity']['requirements']
            or basis['statement'] not in brief['entity']['requirements']
            or bind(partner['mesh']['path'])!=partner['mesh']):
        raise ValueError('Early asset relationship disagrees with the observed pair')
    return row

def generation_prompt(brief):
    """Project the reviewed task onto the single subject accepted by Generation."""
    entity=brief['entity']
    operation=brief.get('operation_requirements') or {}
    scope=(operation.get('scene_context') or {}).get('entity_scope') or {}
    omission=scope.get('removal_consequence','').strip()
    # Earlier retained findings could repeat the signed omission consequence
    # verbatim as a positive construction requirement.
    sections={
        'Required geometry and function': [item for item in entity['requirements'] if item.strip()!=omission],
        'Compiled asset checks': list(entity['validation']),
    }
    if _is_overview_relation(brief):
        row=_overview_relation(brief)
        sections['Task use']=[row['function']]
        sections['Source pair before final assembly']=[
            f"F{row['frame']}: {row['id']} / {row['counterpart_id']} ({row['kind']}). "
            "Build only the selected subject. Keep its counterpart separate. "
            "Containment can describe the payload or its container. Follow the observed role."]
        operation={}
    if operation:
        asset=operation['entity']
        sections['Task use']=[asset['participation']['statement']]
        if fidelity := operation.get('reconstruction_fidelity'):
            sections['Source-grounded reconstruction checks']=[
                f"{key.replace('_',' ')} ({value['authority']}, frames {value['frames']}): "
                f"{value['statement']}. Basis: {value['basis']}"
                for key,value in fidelity.items() if isinstance(value,dict)]
        shape=sections['Required geometry and function']
        checks=sections['Compiled asset checks']
        unknowns=[]
        for item in operation['briefs']:
            shape.extend(item['visual_requirements'])
            shape.extend(item['functional_requirements'])
            checks.extend(item['compiled_checks'])
            unknowns.extend(item['unknowns'])
        for part in operation['parts']:
            shape.append(f"{part['name']} [{part['mobility']}] — {part['required_geometry']} "
                         f"{part['required_movement_and_clearance']}")
            checks.append(f"{part['name']} — {part['check_on_compiled_asset']}")
            unknowns.extend(f"{part['name']} — {item}" for item in part['unresolved_parameters'])
        if sites := operation.get('attachment_sites'):
            sections['Per-connection compiled verification'] = [
                'Check every site separately in the actual assembled surface, including both layer '
                'representations where required. Supply a local comparison at each site. Keep modeled openings and articulated clearance.',
                *[f"{row['id']} — {row['subject']} / {row['subject_region']} to "
                  f"{row['reference']} / {row['reference_region']}. {row['location']['statement']}. "
                  f"{row['check']}. Collision continuity required: {row['collision_required']}."
                  for row in sites],
            ]
        sections['Focused visual corrections']=[row['correction'] for row in operation.get('review_notes',())]
        sections['Unresolved source details'] = unknowns
        if placement := operation.get('scene_member'):
            sections['Interfaces for scene assembly'] = [
                f'This asset is registered as {placement["mode"]}. Retain the local attachment or seating '
                'features needed for later assembly. The host sets its world pose and assembles other entities.',
                *placement['geometry'],
            ]
    from .prelude_asset_context import POLICY
    if brief.get('image_policy') == POLICY:
        context=brief['scale_context']
        relevant=operation.get('scene_context', {})
        if relevant:
            if scope := relevant.get('entity_scope'):
                sections['Physical scene role (not a motion prescription)'] = [
                    f"Role: {scope['relevance']}; removal consequence: {scope['removal_consequence']}. "
                    "A passive physical member can move under physics without becoming a trajectory target.",
                    *[f"Related separate entity {r['entity_id']} {r['name']}: "
                      f"{(r.get('placement') or {}).get('statement','')}"
                      for r in relevant.get('related_members',[])],
                    'These surrounding members are separate assemblies or fitted supports, not geometry to merge into this asset. '
                    'Preserve compatibility, dimensional ratios, free regions and relevant contact interfaces.',
                ]
            sections['Task-relevant assembly relations (context only)'] = [
                f"{r['subject']} / {r['reference']}: {r['requirement']['statement']}; check: {r['check']}"
                for r in relevant.get('relations', [])]
            if relevant.get('entity_scope'):
                sections['Related scene layout (context only)']=[
                    f"{r['subject']} / {r['reference']}: {r['requirement']['statement']}; check: {r['check']}"
                    for r in relevant.get('layout_constraints', []) if r not in relevant.get('relations', [])]
        sections['Supplemental source scale evidence'] = [
            f"Original raw image size: {context['original_size_px']} px. Display rotated clockwise "
            f"{context['display_clockwise_degrees']} degrees. Use raw normalized pixel coordinates before this rotation.",
            'Full source panel placement: '+json.dumps(context['primary_panel'],separators=(',',':')),
            context['metric_scale_status'], context['limitations'],
            *[f"F{row['frame_index']} at {row['source_time_s']:.6f}s; raw target box "
              f"{row['box_xyxy']}; selection: {row['reason']}" for row in brief['selections']],
        ]
        evidence = sections['Supplemental source scale evidence']
        if camera_map := context.get('calibrated_camera_map'):
            evidence.append('Calibrated moving-camera / lens model: '+json.dumps(
                {k:v for k,v in camera_map.items() if k!='receipt'},ensure_ascii=False,separators=(',',':')))
            evidence.append('For a bound fisheye model use original K and D with fisheye projection into the raw '
                            'source image, or use rectified K with the explicitly rectified view. '
                            'Never use rectified K on raw fisheye pixels.')
        for row in context['frames']:
            measurement = dict(frame=row['frame_index'], time_s=row['source_time_s'],
                K_raw_px=row['intrinsics'], intrinsics_authority=row['calibration_source'],
                T_world_camera=row['T_world_camera'], extrinsic_authority=row['extrinsic_source'])
            if 'mapped_T_world_camera' in row:
                measurement.update(mapped_T_world_camera=row['mapped_T_world_camera'],
                    mapped_camera_pose_authority=row['mapped_camera_pose_authority'])
            if 'registered_depth' in row:
                measurement['registered_depth']={k:v for k,v in row['registered_depth'].items() if k!='file'}
            evidence.append(json.dumps(measurement,ensure_ascii=False,separators=(',',':')))
        for index,row in enumerate(context['reference_outlines'],1):
            evidence.append(json.dumps(dict(outline=index,**{k:v for k,v in row.items() if k!='rgb'}),
                                       ensure_ascii=False,separators=(',',':')))
        for row in context['known_mesh_extents']:
            evidence.append(json.dumps({k:v for k,v in row.items() if k!='mesh'},
                                       ensure_ascii=False,separators=(',',':')))
    if structured := brief.get('functional_work_order'):
        from .prelude_order_contract import author_text
        sections['Source-bound functional work order'] = [author_text(structured)]
    name=(operation.get('entity') or {}).get('name',entity['entity'])
    lines = [f'Build a standalone, simulator-ready {name}.',
             'The reference crop shows the target instance. Keep the model limited to that assembly. '
             'Exclude hands, support surfaces, nearby objects and camera perspective from its geometry.',
             'Preserve task-critical openings, gripping surfaces and directional features. Use a plausible rest pose. '
             'A named moving part should move relative to its fixed parent as required. For unmeasured quantities, '
             'record any necessary assumption and keep it adjustable.']
    if brief.get('image_policy') == POLICY:
        lines = [f'Use your normal USDCraft Generation pipeline to build one standalone {name}.',
                 'This is a supplementary application work order, not your authoring instructions or a replacement '
                 'for your native analysis, reference interpretation, tools, compilation, rendering, validation '
                 'or revision loop. Keep the complete native workflow. Decide the geometry, authoring method and '
                 'verification actions yourself.',
                 'The main image panel retains the complete unmarked original scene. Companion panels mark the target '
                 'and numbered actual source contours; enlarged detail panels have independent display scales. '
                 'Use the full scene for identity, scale and relevant spatial context; do not model the neighboring '
                 'objects, hand or support as part of this standalone assembly. The host assembles them separately.',
                 'Use the supplementary task requirements to preserve usable parts, topology, appearance, functional '
                 'direction, articulation, mating surfaces, openings and free space. Distinguish observed requirements '
                 'from estimates and unresolved assumptions; keep dimensions editable in metres.',
                 'As part of your normal self-review, inspect the ACTUAL compiled mesh, not a dimension declaration '
                 'or a schematic. Fit its pose and permitted dimensions to the original-view target and part contours '
                 'using the supplied raw-pixel camera calibration and any valid metric anchors. Project the compiled '
                 'silhouette and relevant part boundaries into the original source view; account for the main panel '
                 'resize/rotation rather than projecting into a cropped or independently rescaled panel. '
                 'Compare visible body/part proportions and the target-to-reference size ratios, including support or '
                 'tool silhouettes when relevant. Compare metric extents where anchored metric evidence supports it.',
                 'Use multiple supplied views where possible; distinguish wrong pose, shape, scale and occlusion. '
                 'Do not treat intrinsics alone, apparent pixel ratios between different depths, or estimated RGB-D '
                 'as exact metric truth. If reprojection/ratio discrepancy is supported by evidence, revise the '
                 'authoring parameters, recompile and inspect again. Keep the review tied to the final compiled '
                 'revision; report measured extents, evidence and remaining uncertainty through your native output. '
                 'Where a numeric projection is not supported by the provided camera/pose, state what is missing '
                 'and still check the observed proportions. Do not invent pose or scale evidence.']
    elif brief.get('image_policy') == 'crop_with_scale_context_v2':
        lines.extend([
            'The supplied image has a full original source scene with the target outlined in yellow and enlarged local views. '
            'The panels use independent display scales. Compare physical proportions using the full source scene and the '
            'visible neighboring objects, support and hand, and use enlarged views for shape and material features.',
            'Before finalizing, inspect the actual compiled geometry across the observed views. Measure the body, '
            'functional part extents and their ratios; compare with source silhouettes and stated metric anchors. '
            'Correct the authoring parameters and recompile if the proportions or plausible absolute scale disagree. '
            'Keep absolute dimensions parameterized in metres. Cite the available reference and state unresolved size '
            'uncertainty when no calibrated metric anchor is available.',
        ])
    if partners:=brief.get('measured_working_partners'):
        sections['Released interacting assets in their own metric frames']=[
            'Use these parts as fit references. Their bounds describe the entire known part. The missing subject has no measured local clearance or relative GT here.',
            *[json.dumps(row,ensure_ascii=False,separators=(',',':')) for row in partners]]
    for heading, rows in sections.items():
        values=list(dict.fromkeys(clean for row in rows if (clean:=ATTACHMENT_LINK.sub('',row).strip())))
        if values:
            lines.extend(['', heading, *(f'- {row}' for row in values)])
    return '\n'.join(lines)



def generation_response(path, checkout, expected_provider="gateway"):
    """Read the CLI result, including legacy runs whose child printed before publication."""
    text = path.read_text()
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        # Older author subprocesses inherited stdout. Accept the final CLI line only
        # after matching it against the recorded request and the independent publication.
        lines = text.rstrip().rsplit('\n', 1)
        try:
            if len(lines) != 2:
                raise ValueError('missing terminal result')
            result = json.loads(lines[1])
            if (result['pipeline'], result['status'], result['provider']) != ('generation','generation_ready',expected_provider):
                raise ValueError('not a completed formal Generation')
            base = (checkout/'data/local/generation_runs').resolve(strict=True)
            records = (checkout/'data/records').resolve(strict=True)
            workspace = Path(result['workspace_dir']).resolve(strict=True)
            record = Path(result['record_dir']).resolve(strict=True)
            model = Path(result['model_path']).resolve(strict=True)
            if (workspace.parent != base or workspace.name != result['run_id']
                    or record.parent != records or record.name != result['record_id']
                    or model.parent.parent != record/'revisions' or model.name != 'model.py'):
                raise ValueError('result is outside its published run or revision')
            read = lambda p: json.loads(p.read_bytes())
            submitted = read(path.with_name('GENERATION_INPUT.json'))
            request = read(workspace/'request.json')
            revision = read(model.parent/'revision.json')
            original = submitted['image']
            if (request['pipeline'] != 'generation' or request['run_id'] != workspace.name
                    or request['prompt'] != submitted['prompt']
                    or Path(request['input']['image_path']).resolve() != Path(original['path']).resolve()
                    or digest(original['path']) != original['sha256']
                    or digest(workspace/'inputs/reference.png') != original['sha256']
                    or revision['source']['run_id'] != workspace.name
                    or revision['record_id'] != record.name or revision['status'] != 'generation_ready'
                    or revision['pipeline'] != 'generation' or revision['revision_id'] != model.parent.name
                    or digest(model) != revision['hashes']['model_py_sha256']
                    or digest(workspace/'model.py') != revision['hashes']['model_py_sha256']):
                raise ValueError('source image, author request or published revision changed')
        except (KeyError, TypeError, OSError, ValueError) as exc:
            raise InfrastructureToolError(f'Unverified Generation result at {path}: {exc}') from exc
    if not isinstance(result, dict):
        raise InfrastructureToolError(f'Missing Generation result object at {path}')
    if result.get('provider')!=expected_provider:
        raise InfrastructureToolError('Generation provider differs from the assigned route')
    return result


def retained_generation(checkpoint, ref, plan):
    """Restore a completed tool output only within its original builder and source card."""
    root=Path(checkpoint['path']).resolve(strict=True).parent/'usdcraft'
    receipt=Path(ref['path']).resolve(strict=True)
    if not receipt.is_relative_to(root) or receipt.name!='REUSE.json' or digest(receipt)!=ref['sha256']:
        raise ValueError('Generated result is outside the original builder or its receipt changed')
    attempt=receipt.parent.parent
    brief=attempt.parent/'BRIEF.json'
    if attempt.name!='generation' or attempt.parent.parent!=root or digest(brief)!=ref['brief_sha256']:
        raise ValueError('Generated result does not match its prior work order')
    order=json.loads(brief.read_bytes())
    spec=order.get('specification') or {k:v for k,v in order.items() if k not in ('image','status')}
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:20]
    if key!=attempt.parent.name or spec['source_task_card']!=plan['source_task_card']:
        raise ValueError('Generated asset belongs to another order or source task card')
    saved=json.loads(receipt.read_bytes())
    if digest(attempt/'author.json')!=saved['original_author_sha256']:
        raise ValueError('Changed original author result')
    files=saved['outputs']
    dependencies=saved['dependencies']
    if set(files)!=set(('mesh','preview','compiled','binding')) or set(saved['input_sha256'])!=set([*files.values(),*dependencies]):
        raise ValueError('Recovered Generation result omits a compiled dependency')
    for path,signature in saved['input_sha256'].items():
        if digest(path)!=signature:
            raise ValueError(f'Changed generated artifact: {path}')
    info={**{k:Path(v) for k,v in files.items()},'dependencies':[Path(p) for p in dependencies],'joints':saved['joints']}
    view=spec['reference_view']
    return 'usdcraft_'+key,spec['entity']['entity'],view['frame_index'],view['source_time_s'],info


class USDCraftGeneration:
    def __init__(self, *, checkout, command, model, attempt, timeout_s=1800):
        self.checkout = Path(checkout).resolve(strict=True)
        self.command = [str(item) for item in command]
        if not self.command or not Path(self.command[0]).is_absolute():
            raise ValueError('Use a host-pinned USDCraft executable or provider launcher')
        self.model = model
        self.attempt = attempt
        self.timeout_s = timeout_s
        self.environment = None
        self.route = None
        import os
        if os.environ.get('RODEX_PROFILE_DIR'):
            from agent_retarget.astra_client import load_config,formal_responses
            route=load_config().target()
            if formal_responses(route):
                if route['model']!=model:raise ValueError('USDCraft model differs from its assigned route')
                self.route=route
        self.provider=self.route['provider'] if self.route else 'gateway' 

    def for_background_job(self):
        from copy import copy
        import os

        job = copy(self)
        job.environment = dict(os.environ)
        return job

    @timed("prelude.usdcraft")
    def _invoke(self, arguments, output, stage):
        import os
        import time

        env = dict(os.environ if self.environment is None else self.environment,
                   DEX_ACCOUNTING_ATTEMPT_ID=f'{self.attempt}/{output.name}',
                   DEX_ACCOUNTING_COMPONENT='usdcraft', DEX_USDCRAFT_TIMING_OUT=str(output.resolve()/'transport'))
        stdout = output/f'{stage}.json'
        stderr = output/f'{stage}.log'
        started = time.monotonic()
        progress_extensions = 0
        timed_out = False
        try:
            with stdout.open('xb') as out, stderr.open('xb') as log:
                command = [*self.command, *arguments]
                if stage == 'author':
                    with subprocess.Popen(command, cwd=self.checkout, env=env, stdout=out, stderr=log) as child:
                        checked = 0
                        pending = ''
                        while True:
                            try:
                                returncode = child.wait(timeout=self.timeout_s)
                                break
                            except subprocess.TimeoutExpired:
                                with stderr.open(encoding='utf-8', errors='replace') as activity:
                                    activity.seek(checked)
                                    received = pending + activity.read()
                                    checked = activity.tell()
                                lines = received.split('\n')
                                pending = lines.pop()
                                progressed = any(
                                    ('Provider Reconstruction | turn=' in line or 'Provider Generation | turn=' in line)
                                    and 'activity="turn completed"' in line for line in lines)
                                if not progressed:
                                    child.kill()
                                    child.wait()
                                    raise
                                progress_extensions += 1
                else:
                    returncode = subprocess.run(command, cwd=self.checkout, env=env, stdout=out, stderr=log,
                                                timeout=self.timeout_s, check=False).returncode
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            raise InfrastructureToolError(f'USDCraft {stage} timed out; consult the retained attempt') from exc
        finally:
            dump(output/f'{stage.upper()}_TIMING.json', dict(worker_wall_s=time.monotonic()-started,
                 timed_out=timed_out,author_progress_extensions=progress_extensions))
        if returncode:
            if stage == 'author' and arguments[0] == 'reconstruction':
                from .scene_reconstruction_artifacts import retained_reconstruction
                if (retained := retained_reconstruction(stdout, self.checkout, self.provider)) is not None:
                    return retained
            raise InfrastructureToolError(f'USDCraft {stage} exited {returncode}. See {stdout} and {stderr}')
        if stage == 'author' and arguments[0] == 'reconstruction':
            from .scene_reconstruction_artifacts import reconstruction_response
            return reconstruction_response(stdout, self.checkout, self.provider)
        if stage == 'author' and arguments[0] == 'generation':
            return generation_response(stdout,self.checkout,self.provider)
        try:
            return json.loads(stdout.read_text())
        except json.JSONDecodeError as exc:
            raise InfrastructureToolError(f'USDCraft {stage} did not return its JSON result') from exc

    def _inputs(self, brief_path, *, legacy=False, detail_policy=None):
        brief = json.loads(brief_path.read_text())
        specification = brief.get('specification', brief)
        from .author_detail import author_prompt
        from .usdcraft_opening_probe import is_applicable
        prompt = author_prompt(generation_prompt(specification), detail_policy)
        opening_probe = specification.get('author_opening_probe_v1') is True and is_applicable(specification)
        if opening_probe and _is_overview_relation(specification):
            prompt += ('\nIf the subject supplies the opening, use run_tests and inspect_compiled_opening '
                       'on the compiled asset with the named counterpart. Verify usable depth, clearance '
                       'and support. For an insert or payload preserve its own shape, mobility and fit, '
                       'and leave containment in the partner to scene verification.')
        elif opening_probe:
            prompt += ('\nUse your native run_tests to check the named working opening, support and useful posed clearance. '
                       'A silhouette or whole-asset bounding box cannot establish an open cavity. Next, '
                       'use inspect_compiled_opening after your first compile. Test a radius and entry '
                       'depth supported by the working counterpart. Inspect the measured obstructing surface, then '
                       'locally revise the wall/floor collision pieces if they close the required opening. '
                       'Recheck the final compiled revision and state any unknowns. Keep the collision representation economical.')
        if digest(brief['image']['path'])!=brief['image']['sha256']:
            raise InfrastructureToolError('USDCraft reference image no longer matches the prepared brief')
        label=specification['entity']['entity']
        source=specification.get('source_task_card') or {}
        effective=dict(prompt=prompt,image_sha256=brief['image']['sha256'],model=self.model,label=label,
                       checkout=str(self.checkout),command=self.command,source_task_card_sha256=source.get('sha256'),
                       launcher_sha256=digest(self.command[0]))
        if opening_probe:
            effective['compiled_opening_probe'] = digest(Path(__file__).with_name('usdcraft_opening_probe.py'))
        if overview := specification.get('source_scene_overview'):
            from .prelude_delivery import read
            read(overview)
            effective['source_scene_overview_sha256'] = overview['sha256']
        from .functional_pair_author import EFFORT
        if not legacy:
            effective['reasoning_effort'] = EFFORT
        if self.route:effective['account_route']=self.route
        from .generation_continuation import semantic_key
        order=dict(**({} if legacy else {'reasoning_effort':EFFORT}),prompt=prompt,image=brief['image'],label=label,reference_view=specification.get('reference_view'),
                    **({'detail_policy':detail_policy} if detail_policy else {}),
                    source_task_card=specification.get('source_task_card'),
                    dispatch_key=hashlib.sha256(json.dumps(effective,sort_keys=True).encode()).hexdigest(),
                    execution_identity=effective)
        order['semantic_key']=semantic_key(order)
        return order

    def _compiled(self, result, workspace):
        def render(asset, destination):
            return self._invoke(['generation-render', str(asset), '--output', str(destination)],
                                workspace, 'render')
        return read_generation_result(result, self.checkout, workspace, render)

    def recover_compiled(self, brief_path, workspace):
        """Recover a completed exact order, or continue a proven interrupted author."""
        from .generation_continuation import qualify_interruption, terminal_author, verify_request
        from .prelude_delivery import bind, read

        prior=workspace/'GENERATION_INPUT.json'
        if not prior.is_file() or not (workspace/'author.json').is_file():
            raise InfrastructureToolError('Prior Generation attempt has no terminal author evidence')
        recorded=json.loads(prior.read_text())
        current=self._inputs(brief_path,legacy='reasoning_effort' not in recorded,
                             detail_policy=recorded.get('detail_policy'))
        verify_request(brief_path,workspace,current)
        attempt=workspace
        inherited=None
        chain=workspace/'author_continuations'
        # One explicit monotonic successor of each accepted terminal boundary.
        # A missing/unknown successor result is not permission to dispatch again.
        for expected, child in enumerate(sorted(chain.glob('attempt_*')),1):
            if child.name!=f'attempt_{expected:03d}' or not (child/'CONTINUATION.json').is_file() or not (child/'author.json').is_file():
                raise InfrastructureToolError('Generation continuation has unresolved or missing terminal evidence')
            packet_ref=bind(child/'CONTINUATION.json')
            packet=read(packet_ref)
            proof=qualify_interruption(brief_path,workspace,attempt,current,self.checkout,self.provider,inherited=inherited)
            if packet!=proof:
                raise InfrastructureToolError('Retained Generation continuation chain changed')
            attempt=child
            verify_request(brief_path,attempt,current)
            child_result,_=terminal_author(child/'author.json',self.checkout,self.provider)
            if child_result.get('run_id')!=packet['successor_run']:
                raise InfrastructureToolError('Generation continuation child is not its original dispatched run')
            inherited=dict(packet,receipt=packet_ref)
        author=attempt/'author.json'
        result,_=terminal_author(author,self.checkout,self.provider)
        if result.get('status')=='generation_ready':
            return self._recover_completed_result(result,attempt,author)
        try:
            packet=qualify_interruption(brief_path,workspace,attempt,current,self.checkout,self.provider,inherited=inherited)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            raise InfrastructureToolError('Retained Generation is not eligible for automatic continuation: '+str(exc)) from exc
        chain.mkdir(exist_ok=True)
        successor=chain/f'attempt_{len(list(chain.glob("attempt_*")))+1:03d}'
        successor.mkdir()
        dump(successor/'CONTINUATION.json',packet)
        dump(successor/'GENERATION_INPUT.json',current)
        env=self.environment
        import os
        try:
            self.environment=dict(os.environ if env is None else env,
                DEX_USDCRAFT_GENERATION_CONTINUATION=str((successor/'CONTINUATION.json').resolve()),
                DEX_USDCRAFT_GENERATION_CONTINUATION_SHA256=digest(successor/'CONTINUATION.json'))
            # Preserve the exact original opening capability rather than
            # changing author tools when upgrading the execution launcher.
            if 'compiled_opening_probe' in current['execution_identity']:
                self.environment.update(DEX_USDCRAFT_GENERATION_OPENING_BRIEF=str(brief_path.resolve()),
                    DEX_USDCRAFT_GENERATION_OPENING_BRIEF_SHA256=digest(brief_path))
            record_dispatch('usdcraft_generation_continuation',digest(successor/'CONTINUATION.json'))
            result=self._invoke(['generation',current['prompt'],'--image',current['image']['path'],'--model',self.model,
                        '--reasoning',current['reasoning_effort'],'--api-style','responses','--label',current['label'],
                        '--repo-root',str(self.checkout),'--timeout',str(self.timeout_s),'--keep-workspace','--json'],successor,'author')
        finally:
            self.environment=env
        if result.get('run_id')!=packet['successor_run']:
            raise InfrastructureToolError('Generation continuation returned a different vendor run')
        info=self._compiled(result,successor)
        self._remember(successor/'LOCAL_COMPILED.json',successor/'author.json',info)
        return info

    def _recover_completed_result(self,result,workspace,author):
        if result.get('status')!='generation_ready':
            raise InfrastructureToolError('Prior Generation has no completed asset to recover')
        for receipt in (workspace/'LOCAL_COMPILED.json', *sorted(workspace.glob('compile_recovery_*/REUSE.json'))):
            if not receipt.is_file():
                continue
            saved=json.loads(receipt.read_bytes())
            if 'outputs' not in saved or saved['original_author_sha256']!=digest(author):
                continue
            if any(digest(p)!=signature for p,signature in saved['input_sha256'].items()):
                raise InfrastructureToolError(f'Recovered Generation artifact changed at {receipt}')
            binding = json.loads(Path(saved['outputs']['binding']).read_bytes())
            if not binding.get('compiler_publication'):
                continue  # Resolve an old preview from the original completed author response.
            return {**{k:Path(v) for k,v in saved['outputs'].items()},
                    'dependencies':[Path(p) for p in saved['dependencies']], 'joints':saved['joints']}
        recovery=workspace/('compile_recovery_'+str(len(list(workspace.glob('compile_recovery_*')))))
        recovery.mkdir()
        info=self._compiled(result,recovery)
        self._remember(recovery/'REUSE.json', author, info)
        return info

    @staticmethod
    def _remember(receipt, author, info):
        files={k:str(info[k]) for k in ('mesh','preview','compiled','binding')}
        dependencies=[str(p) for p in info['dependencies']]
        dump(receipt,dict(original_author_sha256=digest(author),**({'new_model_requests':0} if receipt.name=='REUSE.json' else {}),
             outputs=files,dependencies=dependencies,joints=info['joints'],
             input_sha256={p:digest(p) for p in [*files.values(),*dependencies]}))

    def _reuse(self, inputs, workspace):
        from .generation_continuation import semantic_request, verify_request, terminal_author
        for path in sorted(workspace.parent.glob('*/GENERATION_INPUT.json')):
            if path.parent==workspace or semantic_request(json.loads(path.read_text()))!=semantic_request(inputs):
                continue
            verify_request(workspace.parent/'BRIEF.json',path.parent,inputs)
            publication=path.parent/'GENERATION.json'
            if not publication.is_file():
                if (path.parent/'author.json').is_file():
                    # Use its own claim and exact original terminal proof,
                    # never open a second author for the same semantic order.
                    return self(workspace.parent/'BRIEF.json',path.parent)
                raise InfrastructureToolError('An equivalent Generation attempt already exists; recover its result or revise the brief')
            record=json.loads(publication.read_text())
            files=dict(record['model_files'],binding=record['compiled_binding'])
            dependencies=record['compiled_dependencies']
            for entry in [*files.values(),*dependencies]:
                if digest(entry['path'])!=entry['sha256']:
                    raise InfrastructureToolError('Equivalent Generation result changed; original evidence retained')
            if not json.loads(Path(files['binding']['path']).read_bytes()).get('compiler_publication'):
                return self._compiled(generation_response(path.parent/'author.json',self.checkout,self.provider), workspace)
            dump(workspace/'GENERATION_REUSE.json',dict(input_sha256=digest(path),
                publication=dict(path=str(publication),sha256=digest(publication)),new_model_requests=0))
            return {**{key:Path(entry['path']) for key,entry in files.items()},
                    'dependencies':[Path(entry['path']) for entry in dependencies],'joints':record['joints']}
        return None

    def __call__(self, brief_path, workspace):
        import fcntl
        workspace.mkdir(parents=True,exist_ok=True)
        with (workspace/'claim.lock').open('a') as claim:
            fcntl.flock(claim,fcntl.LOCK_EX)
            if (workspace/'author.json').exists():
                return self.recover_compiled(brief_path,workspace)
            return self._generate(brief_path,workspace)

    def _generate(self, brief_path, workspace):
        from .author_detail import DETAIL_POLICY
        request_file=workspace/'GENERATION_INPUT.json'
        policy=json.loads(request_file.read_text()).get('detail_policy') if request_file.is_file() else DETAIL_POLICY
        inputs=self._inputs(brief_path,detail_policy=policy)
        # Check the shared stage before committing a new author request.
        retained=self._reuse(inputs,workspace)
        if request_file.is_file():
            from .generation_continuation import verify_request
            prior=verify_request(brief_path,workspace,inputs)
            if prior['dispatch_key']!=inputs['dispatch_key']:
                raise InfrastructureToolError('An original Generation dispatch has no terminal evidence; preserve its exact identity rather than redispatch')
        else:
            dump(request_file,inputs)
        if retained is not None:
            return retained
        record_dispatch('usdcraft', inputs['dispatch_key'])
        from .usdcraft_opening_probe import is_applicable
        brief=json.loads(brief_path.read_bytes())
        specification=brief.get('specification',brief)
        env=self.environment
        try:
            if specification.get('author_opening_probe_v1') is True and is_applicable(specification):
                import os
                self.environment=dict(os.environ if env is None else env,
                                      DEX_USDCRAFT_GENERATION_OPENING_BRIEF=str(brief_path.resolve()),
                                      DEX_USDCRAFT_GENERATION_OPENING_BRIEF_SHA256=digest(brief_path))
            result=self._invoke(['generation', inputs['prompt'], '--image', inputs['image']['path'], '--model', self.model,
                                 '--reasoning', inputs['reasoning_effort'], '--api-style', 'responses', '--label', inputs['label'], '--repo-root', str(self.checkout),
                                 '--timeout', str(self.timeout_s), '--keep-workspace', '--json'],workspace,'author')
        finally:
            self.environment=env
        info=self._compiled(result,workspace)
        self._remember(workspace/'LOCAL_COMPILED.json',workspace/'author.json',info)
        return info

    def render_asset(self, asset, output, azimuth, elevation):
        output.mkdir(parents=True, exist_ok=False)
        return self._invoke(['generation-render', str(asset), '--output', str(output/'views'),
                             '--azimuth', str(azimuth), '--elevation', str(elevation)], output, 'render')
