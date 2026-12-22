"""Verified mating parts and counterexamples supplied to a Reconstruction author."""
from agent_retarget.site_config import ROOT as _rodex_root
import json
from pathlib import Path

from agent_retarget.common import digest
from .prelude_delivery import bind, read

EFFORT = 'low'
PROFILE = ['--reasoning',EFFORT,'--max-turns','200','--image-observation','--api-style','responses']


COLLISION_AUTHORING = (
    'When the SDK derives collision geometry from visual declarations, keep the released visible mesh as '
    'a named visual with collidable=False, and add separate, minimally decomposed collidable proxy visuals '
    'with transparent material for the revised working surfaces. Prefer native boxes where they fit. '
    'Keep explicit local poses and distinct names, then read the exported URDF links and collision shapes '
    'and run the available MuJoCo check. This route uses Part.visual with its published collidable flag. '
    'Measure and report export limits if the installed SDK behaves differently.'
)


def supported_order_profile(arguments):
    return arguments in (PROFILE, ['--reasoning','xhigh',*PROFILE[2:]])


def context(binding, source_id, object_id, source_mesh, *, parent_scene_review=None):
    record = read(binding)
    jobs = [row for row in record['jobs'] if row['case']==source_id]
    if len(jobs)!=1 or not supported_order_profile(record['gateway_provider_arguments']):
        raise ValueError('Functional reconstruction must bind one source and the declared author profile')
    job = jobs[0]
    target = job['meshes'][object_id]
    if len(job['meshes'])<2 or target['sha256']!=digest(source_mesh):
        raise ValueError('Select the released target mesh and the actual mating parts')
    for row in [*job['meshes'].values(), *(v for v in job.values() if isinstance(v,dict) and 'path' in v and 'sha256' in v)]:
        if digest(row['path']) != row['sha256']:
            raise ValueError('Functional work order input changed: '+Path(row['path']).name)
    semantics = read(job['released_program'])
    if semantics['source_sequence'] != source_id:
        raise ValueError('The released program belongs to another demonstration')
    assets = {f'pair/{uid}.obj': ref for uid,ref in job['meshes'].items()}
    notes = dict(operation=job['operation'], released_description=job['official_description'],
                 scope=job['author_scope'], acceptance=job['acceptance'])
    if 'retained_author_work_order' in job:
        old = read(job['retained_author_work_order'])
        if old['target_object'] != object_id:
            raise ValueError('Functional feedback is addressed to a different part')
        notes['prior_work_order'] = old['scope']
    evidence_keys = ['measured_counterexample','source_geometry_and_grip','prior_replay','baseline_short_window','control_comparison']
    for key in evidence_keys:
        if key in job:
            assets[f'pair/{key}.json'] = job[key]
    if 'measured_counterexample' in job:
        recap = read(job['measured_counterexample'])
        notes['scene_measurement'] = {key:recap[key] for key in ('measured_contacts','reason','next_required_geometry_rule') if key in recap}
        if parent := recap.get('USDCraft_primary_candidate'):
            candidate = read(parent)
            if candidate['source_object_id']!=object_id or candidate['source_mesh_sha256']!=target['sha256']:
                raise ValueError('Parent reconstruction is for a different released part')
            header = Path(candidate['compile_record'])/'record.json'
            if digest(header) != candidate['compiled_sha256'].get(str(header)):
                raise ValueError('Parent reconstruction header changed')
            row = json.loads(header.read_bytes())
            path = (header.parent/row['artifacts']['model_py']).resolve(strict=True)
            ref = bind(path)
            if not path.is_relative_to(header.parent.resolve()) or ref['sha256'] != row['hashes']['model_py_sha256']:
                raise ValueError('Parent author code differs from its signed reconstruction')
            assets['pair/parent_model.py'] = ref
            notes['changed_parent'] = parent
    if parent_scene_review:
        failure=read(parent_scene_review)
        if failure.get('passed') is not False or not failure.get('reconstruction_requests'):
            raise ValueError('Continuation needs concrete findings on the installed last candidate')
        notes['next_installed_scene_findings'] = failure['reconstruction_requests']
        assets['pair/installed_scene_review.json'] = parent_scene_review
    return dict(order=binding,source=source_id,target=object_id,profile=PROFILE,notes=notes,files=assets)


def scene_pair_context(operation, source, object_id, finding):
    """Give the author the exact co-operating meshes and the observed relative motion."""
    import numpy as np

    setup = operation.card.get('scene_setup') or {}
    relationships = []
    partners = set()
    for row in [*setup.get('relations', []), *setup.get('attachment_sites', [])]:
        members = {row['subject'], row['reference']}
        if object_id in members and len(members) == 2 and members <= set(source.meshes):
            relationships.append(row)
            partners.update(members)
    if not relationships:
        return None
    files = {'pair/source_card.json': operation.binding}
    mesh_keys = {}
    for i, uid in enumerate(sorted(partners)):
        path = Path(source.meshes[uid])
        key = f'pair/part_{i:02d}{path.suffix.lower()}'
        mesh_keys[uid] = key
        files[key] = bind(path)
    sample = source.sample()
    ids = list(map(str, sample['object_ids']))
    poses = np.asarray(sample['object_transforms'])
    clock = np.asarray(sample['source_time_s'])
    from .source_interface_brief import measured_interfaces
    interfaces = measured_interfaces(operation,source,object_id,relationships,ids,clock,poses)
    phase_ids = {key for row in relationships for key in row.get('phase_ids', [])}
    phase_rows = [phase for phase in operation.overview()['phases'] if phase['id'] in phase_ids]
    frames = {0}
    for phase in phase_rows:
        frames.update(phase['frame_range'])
    intervals = []
    for frame in sorted(frames):
        source_t = float(operation.clock[frame])
        hi = min(int(np.searchsorted(clock, source_t)),len(clock)-1)
        lo = max(hi-1,0)
        i = min((lo,hi), key=lambda j:abs(float(clock[j])-source_t))
        for uid in sorted(partners-{object_id}):
            relative = np.linalg.solve(poses[i,ids.index(uid)],poses[i,ids.index(object_id)])
            intervals.append(dict(source_frame=frame,source_time_s=source_t,pose_sample_time_s=float(clock[i]),
                                  subject=object_id,reference=uid,T_reference_subject=relative.tolist()))
    return dict(order=operation.binding, source=source.original_source_id, target=object_id,
                profile=PROFILE, files=files, notes=dict(relationships=relationships,
                released_mesh_by_member=mesh_keys, source_pose_samples_m=intervals, finding=finding,
                local_interface_measurements=interfaces,
                interpretation='Triangle sections are local to the sample. Enclosing boxes and a sampled vertex pair bound the minimum surface distance. A zero lower bound is inconclusive. Use measure_mesh or compare_part for the working surface. An absent mesh or track supplies no measured clearance.',
                scope='Keep the released mating parts together. Revise the evidenced defective member and verify the complete installed pair at the source phases.'))

def stage_pair_inputs(workspace, files, signatures):
    """Expose the same sealed work order to the actual author execution."""
    import os, shutil
    from tempfile import NamedTemporaryFile
    root=workspace.root.resolve(strict=True)
    dest=root/'pair'
    if dest.is_symlink():
        raise ValueError('Unexpected author pair directory')
    dest.mkdir(exist_ok=True)
    staged={}
    for name,source in files.items():
        if not name.startswith('pair/') or Path(name).name!=name[5:]:
            raise ValueError('Invalid work-order local name')
        target=dest/Path(name).name
        expected=signatures[name]['sha256']
        if source.is_symlink() or digest(source)!=expected:
            raise ValueError('Work-order evidence changed: '+name)
        if not target.exists():
            with NamedTemporaryFile(dir=dest,delete=False) as tmp:
                pending=Path(tmp.name)
                try:
                    with source.open('rb') as original:shutil.copyfileobj(original,tmp,1024*1024)
                    tmp.flush()
                    if digest(pending)!=expected:raise ValueError('Work-order copy changed')
                    os.replace(pending,target)
                finally:pending.unlink(missing_ok=True)
        if target.is_symlink() or digest(target)!=expected:
            raise ValueError('Unexpected staged work-order evidence: '+name)
        staged[name]=target
    return staged


def stage_pair_meshes(workspace, files, signatures):
    """Materialize the same work-order meshes for SDK code as for read_file."""
    import os
    import shutil
    from tempfile import NamedTemporaryFile
    from .prelude_delivery import dump

    assets = workspace.root / 'assets' / 'meshes'
    manifest = {}
    for name, source in files.items():
        if source.suffix.lower() != '.obj' or not name.lower().endswith('.obj'):
            continue
        mesh_name = f'work_order_{Path(name).name}'
        assets.mkdir(parents=True, exist_ok=True)
        target = assets / mesh_name
        expected = signatures[name]['sha256']
        if not target.exists():
            with NamedTemporaryFile(dir=assets, delete=False) as tmp:
                pending = Path(tmp.name)
                try:
                    with source.open('rb') as original:
                        shutil.copyfileobj(original,tmp,1024*1024)
                    tmp.flush()
                    if digest(pending) != expected:
                        raise ValueError(f'Work-order mesh changed before staging: {name}')
                    os.replace(pending,target)
                finally:
                    pending.unlink(missing_ok=True)
        if target.is_symlink() or digest(target) != expected:
            raise ValueError(f'Unexpected SDK dependency for {name}')
        manifest[name] = dict(mesh_filename=target.relative_to(workspace.root).as_posix(),sha256=expected)
    if not manifest:
        return None
    index = workspace.root / 'PAIR_SDK_ASSETS.json'
    dump(index,dict(meshes=manifest,usage='Use Mesh(filename=mesh_filename) in an ArticulatedObject with AssetContext.from_script(__file__). Keep the relative path.'))
    return index


def validate_native_assembly(urdf, output):
    """Use the downstream native importer during the existing author compile."""
    from xml.etree import ElementTree
    from agent_retarget.scene_init.usdcraft_native import materialize

    urdf = Path(urdf).resolve(strict=True)
    root = ElementTree.parse(urdf).getroot()
    paths = {urdf}
    for element in root.findall('.//mesh') + root.findall('.//texture[@filename]'):
        path = (urdf.parent/element.attrib['filename']).resolve(strict=True)
        if not path.is_relative_to(urdf.parent):
            raise ValueError(f'Authored dependency leaves the compiled asset: {path}')
        paths.add(path)
        if element.tag == 'mesh' and path.suffix.lower() == '.obj':
            from .scene_appearance import released_texture

            texture = released_texture(path)
            if texture:
                for name in texture['input_sha256']:
                    dependency = Path(name).resolve(strict=True)
                    if not dependency.is_relative_to(urdf.parent):
                        raise ValueError(f'Authored texture leaves the compiled asset: {dependency}')
                    paths.add(dependency)
    compiler_receipt=urdf.with_name('compile_report.json')
    if compiler_receipt.is_file():
        paths.add(compiler_receipt)
    return materialize(urdf, {str(path): digest(path) for path in paths}, output)


def attach_provider_evidence(module, packet):
    """Extend the existing read_file catalogue only for host-sealed work-order files."""
    original = module.ReconstructionToolExecutor
    files = {}
    for name,ref in packet['files'].items():
        path=Path(ref['path']).resolve(strict=True)
        if (not name.startswith('pair/') or Path(name).name!=name[5:] or
                not path.is_relative_to(_rodex_root) or digest(path)!=ref['sha256']):
            raise ValueError('Invalid work-order evidence '+name)
        files[name]=path
    class PairExecutor(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            staged=stage_pair_inputs(self.workspace,files,packet['files'])
            self.extra_readable_files.update(staged)
            if asset_index := stage_pair_meshes(self.workspace, files, packet['files']):
                self.extra_readable_files['pair/sdk_asset_paths.json']=asset_index
            if packet.get('resume_assets'):
                from .author_continuation import restore_assets
                restore_assets(self.workspace,packet)
            if 'pair/parent_model.py' in files:
                self.workspace.model_path.write_bytes(files['pair/parent_model.py'].read_bytes())

        def assembly_result(self):
            from .usdcraft_assembly import inspect
            path=self.workspace.build_dir/'model.urdf'
            registration_receipt=self.workspace.build_dir/'source_frame_metadata.json'
            compiler_receipt=self.workspace.build_dir/'compile_report.json'
            receipt=next((p for p in (registration_receipt,compiler_receipt) if p.is_file()),None)
            frame_order=files['pair/assembly_frames.json']
            key=(self.revision,digest(path),digest(receipt) if receipt is not None else None,digest(frame_order))
            if getattr(self,'_assembly_key',None)!=key:
                try:
                    self._assembly_result = inspect(
                        path, json.loads(frame_order.read_bytes()), compiler_receipt=receipt
                    )
                    if self._assembly_result['ok']:
                        try:
                            validate_native_assembly(
                                path, self.workspace.root/'.native_compile'/str(self.revision))
                        except (OSError, ValueError) as error:
                            self._assembly_result.update(ok=False, native_install_compile_ok=False,
                                native_install_compile_error=str(error),
                                author_action='Correct the named export in the current author model. '
                                              'Preserve the verified assembly and working collision geometry.')
                        else:
                            self._assembly_result['native_install_compile_ok'] = True
                except ValueError as error:
                    from .usdcraft_assembly import SOURCE_FRAME_AUTHOR_GUIDANCE

                    self._assembly_result = dict(
                        ok=False, source_frame_error=str(error),
                        author_action=SOURCE_FRAME_AUTHOR_GUIDANCE,
                    )
                self._assembly_key=key
            return self._assembly_result

        def _compile_model(self,arguments):
            result=super()._compile_model(arguments)
            if not result.get('ok') or 'pair/assembly_frames.json' not in files:
                return result
            registration=self.assembly_result()
            # The native validate_model stops here before AXIAL or rendering a known-bad structure.
            return {**result,'ok':registration['ok'],'native_compile_ok':True,'source_frame_assembly':registration}

        def execute(self,name,arguments):
            if ('pair/assembly_frames.json' in files and name==self.finish_tool_name
                    and arguments.get('status')=='complete' and self.compile_success_revision==self.revision):
                from usdcraft.pipeline.tools import ProviderToolExecution
                result=self.assembly_result()
                if not result['ok']:
                    return ProviderToolExecution(dict(ok=False,revision=self.revision,assembly=result,
                        error='Resolve the source-frame tool feedback in this revision before completing.'))
            return super().execute(name,arguments)
    module.ReconstructionToolExecutor = PairExecutor

