"""Start evidence-ready USDCraft Generation from a scene overview."""
import hashlib
import json
from pathlib import Path

from agent_retarget.case_phase_timing import timed
from agent_retarget.common import digest, dump


@timed("prelude.early_order_preparation")
def prepare_orders(scan, scan_binding, evidence, manifest, descriptor, rotation, root, *, functional=False):
    import trimesh

    from agent_retarget.rgbd import observations
    from agent_retarget.rgbd.rgbd_contract import relative_file
    from .prelude_asset_context import POLICY, bind, reference_image, scale_context

    # Both boxes must refer to the raw pixel grid. Leave rotated cases to the
    # normal calibrated crop tool.
    if rotation or not scan.get('construction_candidates'):
        return []
    seen = {sample['frame']: page['sha256'] for page in evidence
            for sample in page['samples'] if not sample['box']}
    source = observations.load(manifest)
    admitted = descriptor['meshes']
    jobs = []
    ids = [row['id'] for row in scan['construction_candidates']]
    for row in scan['construction_candidates']:
        uid, anchor, index = row['id'], row['counterpart_id'], row['frame']
        boxes = row['target_box'], row['counterpart_box']
        if (ids.count(uid) != 1 or uid in admitted or anchor not in admitted or
                index not in seen or not row['name'].strip() or not row['function'].strip() or
                row['source_basis']['authority'] != 'observed' or index not in row['source_basis']['frames'] or
                not all(len(b) == 4 and 0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1 for b in boxes)):
            continue
        mesh = Path(admitted[anchor])
        mesh_binding = bind(mesh)
        if mesh_binding['sha256'] != descriptor['input_sha256'][str(mesh)]:
            raise ValueError('Scene overview counterpart mesh changed')
        extents = trimesh.load(mesh, force='mesh', process=False, skip_materials=True).extents
        if not all(0 < extent < float('inf') for extent in extents):
            continue
        frame = source['frames'][index]
        selection = dict(frame_index=index, box_xyxy=boxes[0], source_time_s=frame['source_time_s'],
                         rgb=bind(relative_file(manifest.parent, frame['rgb'])),
                         received_image_sha256=seen[index], reason='Observed rigid task member')
        x0,y0,x1,y1 = boxes[1]
        outline = dict(frame_index=index,label=anchor,role='reference_object',
                       polygon=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
        scale = scale_context(manifest,manifest,[selection],[outline],
            'The counterpart box is a visual scale reference. Fit in calibrated source views before installation.',rotation)
        scale['known_mesh_extents'] = [dict(object_id=anchor,extents_m=extents.tolist(),mesh=mesh_binding,
                                           authority='Identity-bound provided metric mesh')]
        scale['metric_scale_status'] = 'requires anchored fit'
        view = dict(frame_index=index,source_time_s=selection['source_time_s'],
                    raw_box_xyxy=boxes[0],display_clockwise_degrees=0,reason=selection['reason'])
        identity = dict(overview=scan_binding,manifest=bind(manifest),proposal=row,counterpart=mesh_binding)
        if functional:
            identity['author_contract']='functional_prelude_driver_v2'
        key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
        folder = root/key
        brief = folder/'BRIEF.json'
        if not brief.is_file():
            folder.mkdir(parents=True,exist_ok=True)
            image = folder/'FULL_CONTEXT.png'
            reference_image([selection],scale).save(image)
            specification=dict(
                entity=dict(entity=row['name'], requirements=[row['function'],row['source_basis']['statement']],
                            validation=['Exercise the stated interface on the compiled geometry before installation.']),
                source_scene_overview=scan_binding,operation_requirements={},selections=[selection],
                scale_context=scale,image_policy=POLICY,reference_view=view)
            if functional:
                from .prelude_order_contract import method_hints
                specification['entity']['requirements'].extend([
                    f'Working counterpart {anchor}. Metric bounds in metres: {extents.tolist()}. '
                    'The crop and source pose guide orientation. Preserve the counterpart as a separate asset.',
                    *[guide['application'] for guide in method_hints([
                        dict(kind=row['kind'],task_effect=row['function'])], subjects=(row['name'],))]])
                from .usdcraft_opening_probe import is_applicable
                if row['kind'] in ('opening','containment'):
                    specification['operation_requirements'] = dict(entity=dict(roles=['receiver']),
                        scene_context=dict(relations=[dict(kind=row['kind'],subject=uid,reference=anchor)]))
                    specification['measured_working_partners'] = [
                        dict(object_id=anchor,mesh=mesh_binding,extents_m=extents.tolist())]
                    if is_applicable(specification):
                        specification['author_opening_probe_v1'] = True
            dump(brief,dict(image=bind(image),status='prepared',specification=specification))
        jobs.append(dict(key=key,entity_id=uid,name=row['name'],kind=row['kind'],
                         counterpart_id=anchor,source=identity['manifest'],overview=scan_binding,
                         brief=bind(brief),reference_view=view))
    return jobs


def run_job(job, generation):
    """Use the native author and existing receipts; hold the asset out of the scene until verified."""
    from .prelude_delivery import read

    brief = Path(job['brief']['path'])
    read(job['brief'])
    read(job['overview'])
    return generation(brief, brief.parent/'generation')


def matches_scene_order(job, requirements, source):
    entity = requirements['entity']
    if job['source'] != source or job['entity_id'] != entity['id']:
        return False
    # A compiled candidate for a supported payload can be offered to the
    # scene owner when the same pair is described as a receiver or opening.
    # Installation still verifies all required functions on the actual MJB.
    receiver_kinds = {'support', 'containment', 'opening'}
    kinds = receiver_kinds if job['kind'] in receiver_kinds else {job['kind']}
    pair = {job['entity_id'], job['counterpart_id']}
    return any(row['kind'] in kinds and {row['subject'],row['reference']} == pair
               for row in requirements.get('scene_context',{}).get('relations',()))


class EarlyOrders:
    def __init__(self, pool, plan, raw, root):
        self.pool = pool
        self.plan = plan
        self.raw = raw
        self.root = root
        self.jobs = []

    def accept_overview(self, scan, binding, evidence):
        retained = self.root/'ORDERS.json'
        if retained.is_file():
            candidate = json.loads(retained.read_bytes())
            if candidate['overview'] != binding:
                # Resume keeps the exact first overview and its original source images.
                # A reserialized transport receipt in a retry is not new geometry evidence.
                from .prelude_delivery import read

                if read(candidate['overview'])['value'] != scan:
                    raise ValueError('Retained scene overview changed before authoring')
            self.resume()
            return
        jobs = prepare_orders(scan,binding,evidence,Path(self.plan['manifest']),self.raw,
                              self.plan.get('source_rgb_rotation_clockwise',0),self.root,
                              functional=bool(self.plan['scene_completion'].get('functional_prelude_driver_v2')))
        dump(retained,dict(overview=binding,jobs=jobs))
        self._start(jobs)

    def resume(self):
        retained = self.root/'ORDERS.json'
        if not self.jobs and retained.is_file():
            from .prelude_delivery import read

            record = json.loads(retained.read_bytes())
            read(record['overview'])
            self._start(record['jobs'])

    def _start(self, jobs):
        from contextvars import copy_context

        from .prelude_usdcraft import USDCraftGeneration

        if not jobs:
            return
        author = USDCraftGeneration(**self.plan['scene_completion']['usdcraft_generation']).for_background_job()
        self.jobs = [(job,self.pool.submit(copy_context().run,run_job,job,author)) for job in jobs]

    def completed(self):
        from .prelude_delivery import bind

        rows = []
        for job, future in self.jobs:
            folder = Path(job['brief']['path']).parent
            try:
                future.result()
            except Exception as error:
                dump(folder/'EARLY_ORDER_RETURN.json',dict(job=job,status='author_unavailable',
                     error=f'{type(error).__name__}: {error}'))
                continue
            workspace = folder/'generation'
            candidates = [workspace/'LOCAL_COMPILED.json',*sorted(workspace.glob('compile_recovery_*/REUSE.json'))]
            receipt = next((path for path in candidates if path.is_file()), None)
            if receipt is not None and (workspace/'author.json').is_file():
                rows.append(dict(job,compiled=bind(receipt)))
        return rows


def load_compiled(job):
    from .prelude_delivery import read

    brief = Path(job['brief']['path'])
    read(job['brief'])
    read(job['overview'])
    receipt = read(job['compiled'])
    workspace = brief.parent/'generation'
    if (Path(job['compiled']['path']).resolve().is_relative_to(workspace)
            and digest(workspace/'author.json') == receipt['original_author_sha256']
            and set(receipt['outputs']) == {'mesh','preview','compiled','binding'}
            and set(receipt['input_sha256']) == set([*receipt['outputs'].values(),*receipt['dependencies']])
            and all(digest(path) == sha for path,sha in receipt['input_sha256'].items())
            and json.loads(Path(receipt['outputs']['binding']).read_bytes()).get('compiler_publication')):
        return {**{key:Path(value) for key,value in receipt['outputs'].items()},
                'dependencies':[Path(path) for path in receipt['dependencies']], 'joints':receipt['joints']}
    raise ValueError('Scene overview asset differs from its retained compiled publication')
