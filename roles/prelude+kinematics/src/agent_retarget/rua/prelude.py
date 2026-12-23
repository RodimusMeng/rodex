"""Opt-in Prelude role. Existing providers fit data; the agent selects evidence and calls."""
from pathlib import Path
from dataclasses import replace
from functools import wraps
from concurrent.futures import ThreadPoolExecutor, TimeoutError as WorkerTimeout
import json
import os
import shutil
import time
from uuid import uuid4

import numpy as np

from agent_retarget.case_phase_timing import timed
from agent_retarget.common import digest, dump
from agent_retarget.rgbd import observations
from agent_retarget.rgbd.monocular_geometry import assert_same_rgb
from agent_retarget.rgbd.observation_tools import ObservationTools
from agent_retarget.rgbd.rgbd_contract import relative_file

from .observe import obj, observe
from .program import InfrastructureToolError, Tool, ToolFeedbackError, current_tool_call, record_tool_time
from .session import run as run_session

SCHEMA = 'dex-rua1-prelude-v1'
TEXT = dict(type='string', minLength=1)
OBJECT = dict(type='object')
ROLES = ['tracked_body', 'passive_prop', 'functional_part', 'support', 'fixed_fixture', 'obstacle', 'background']
DISPOSITIONS = ['reuse', 'proxy', 'generate', 'exclude', 'unresolved']
PLAN_ROW = obj(dict(entity=TEXT, role=dict(enum=ROLES), disposition=dict(enum=DISPOSITIONS),
                    reason=TEXT, frame_indices=dict(type='array', items=dict(type='integer'), minItems=1),
                    requirements=dict(type='array', items=TEXT), validation=dict(type='array', items=TEXT),
                    support_component_ids=dict(type='array',items=TEXT,uniqueItems=True)))
CROP = obj(dict(frame_index=dict(type='integer'),
                box_xyxy=dict(type='array', items=dict(type='number', minimum=0, maximum=1), minItems=4, maxItems=4),
                reason=TEXT))
POINT = dict(type='array', items=dict(type='number', minimum=0, maximum=1), minItems=2, maxItems=2)
REGION = obj(dict(frame_index=dict(type='integer'), polygon=dict(type='array', items=POINT, minItems=3, maxItems=12)))
SURFACE = obj(dict(regions=dict(type='array', items=REGION, minItems=1, maxItems=8), evidence=TEXT))
ASSET_OUTLINE = obj(dict(frame_index=dict(type='integer',minimum=0), label=TEXT,
                         role=dict(enum=['target_part','reference_object','support']),
                         polygon=dict(type='array', items=POINT,minItems=3,maxItems=48), reason=TEXT))
EDGE = obj(dict(frame_index=dict(type='integer'),
                endpoints=dict(type='array', items=POINT, minItems=2, maxItems=2)))
CONTRACT = obj(dict(state=dict(enum=['working', 'ready', 'blocked']), summary=TEXT,
                    remaining=dict(type='array', items=TEXT)))


def _read(path):
    return json.loads(Path(path).read_text())


def _bind(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=digest(path))


def _verified(record):
    path = Path(record['path'])
    if digest(path) != record['sha256']:
        raise ValueError('Prelude artifact changed after review')
    return path


def _asset_reference_crop(path, box, rotation):
    from math import ceil
    from PIL import Image

    with Image.open(path) as original:
        w, h = original.size
        x0, y0, x1, y1 = box
        reference = original.convert('RGB').crop((int(x0*w), int(y0*h), ceil(x1*w), ceil(y1*h)))
    reference = reference.rotate(-rotation, expand=True)
    reference.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    return reference


def _asset_reference_sheet(selections, rotation):
    """One image with original scene context and object-detail views for scale review."""
    from PIL import Image, ImageDraw

    primary = selections[0]
    with Image.open(_verified(primary['rgb'])) as original:
        context = original.convert('RGB')
    w, h = context.size
    x0, y0, x1, y1 = primary['box_xyxy']
    ImageDraw.Draw(context).rectangle((x0*w, y0*h, x1*w, y1*h),
        outline=(255, 220, 20), width=max(2, round(min(w, h)/300)))
    context = context.rotate(-rotation, expand=True)
    context.thumbnail((630, 790), Image.Resampling.LANCZOS)
    details = [_asset_reference_crop(_verified(row['rgb']), row['box_xyxy'], rotation)
               for row in selections[:3]]
    sheet = Image.new('RGB', (1280, 850), (25, 29, 35))
    pen = ImageDraw.Draw(sheet)
    pen.text((15, 12), 'SOURCE SCENE - yellow box is the target', fill='white')
    sheet.paste(context, (10 + (630-context.width)//2, 38 + (790-context.height)//2))
    cell_height = 810 // len(details)
    for i, (row, image) in enumerate(zip(selections, details)):
        image.thumbnail((610, cell_height-28), Image.Resampling.LANCZOS)
        y = 20 + i*cell_height
        pen.text((660, y), f'F{row["frame_index"]} - enlarged detail, independent display scale', fill='white')
        sheet.paste(image, (660+(610-image.width)//2, y+22+(cell_height-26-image.height)//2))
    return sheet


def _preflight_asset_brief(brief, specification, scene, source, manifest, task_card):
    """Confirm the worker is about to get the exact attributed source crop and scene request."""
    from PIL import Image, ImageChops

    if brief.get('source_task_card') != task_card:
        raise ToolFeedbackError('Prepare an asset brief for the current source task card')
    if (brief.get('source') != source or scene.get('source') != source
            or _verified(source).resolve() != Path(manifest).resolve()):
        raise ToolFeedbackError('Asset brief or scene plan belongs to another source')
    entity = brief['entity']
    if entity not in scene['entities'] or entity['disposition'] != 'generate':
        raise ToolFeedbackError('Prepare a new brief for an entity marked generate in the current scene plan')
    if {key: value for key, value in brief.items() if key not in ('image', 'status', 'method')} != specification:
        raise ToolFeedbackError('Asset brief differs from the recorded request; prepare it again for the current scene')
    if task_card:
        _verified(task_card)
        if brief['operation_requirements']['entity']['id'] != entity['entity']:
            raise ToolFeedbackError('Asset brief requirements identify a different reviewed entity')
    data = observations.load(manifest)
    for selection in brief['selections']:
        index = selection['frame_index']
        if type(index) is not int or not 0 <= index < len(data['frames']):
            raise ToolFeedbackError('Asset crop must address a source frame')
        frame = data['frames'][index]
        path = relative_file(Path(manifest).parent, frame['rgb'])
        if (_verified(selection['rgb']).resolve() != path
                or selection['source_time_s'] != frame['source_time_s']):
            raise ToolFeedbackError('Asset crop is bound to a different source frame or time')
    primary = brief['selections'][0]
    view = brief['reference_view']
    if (view['frame_index'], view['source_time_s'], view['raw_box_xyxy']) != (
            primary['frame_index'], primary['source_time_s'], primary['box_xyxy']):
        raise ToolFeedbackError('Asset worker reference view disagrees with the primary source crop')
    x0, y0, x1, y1 = primary['box_xyxy']
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ToolFeedbackError('Choose a nonempty crop of the requested geometry')
    from .prelude_asset_context import POLICY, reference_image, scale_context
    if brief.get('image_policy') == POLICY:
        context = brief['scale_context']
        measured = scale_context(manifest, _verified(context['metric_manifest']),
            brief['selections'], brief['reference_outlines'], context['limitations'],
            view['display_clockwise_degrees'], (context.get('calibrated_camera_map') or {}).get('receipt'))
        if measured != context:
            raise ToolFeedbackError('Source outlines, camera or metric anchors changed; prepare a new asset brief')
        expected = reference_image(brief['selections'], context)
    elif brief.get('image_policy') == 'crop_with_scale_context_v2':
        expected = _asset_reference_sheet(brief['selections'], view['display_clockwise_degrees'])
    else:
        expected = _asset_reference_crop(primary['rgb']['path'], primary['box_xyxy'],
                                         view['display_clockwise_degrees'])
    with Image.open(_verified(brief['image'])) as saved:
        if saved.size != expected.size or ImageChops.difference(saved.convert('RGB'), expected).getbbox():
            raise ToolFeedbackError('Asset worker image does not match the source crop; prepare the correct brief')


def summarize_inputs(manifest):
    """Derived capabilities only. The agent gets no evaluation files or solver state."""
    source = observations.load(manifest)
    camera = source['camera']
    depth = [observations.depth_info(source, i) for i in range(len(source['frames']))]
    return dict(
        frame_count=len(source['frames']),
        source_interval_s=source.get('source_interval_s', [0, source['frames'][-1]['source_time_s']]),
        depth_sources={kind: sum(x is not None and x['source'] == kind for x in depth)
                       for kind in ('measured', 'estimated')},
        frames_without_depth=depth.count(None),
        intrinsics_authority=camera.get('calibration_source'),
        world_transform_declared='T_world_camera' in camera,
        declared_assets=[row['object_id'] for row in source.get('object_assets', [])])


def _runs(flags, clock, first=0):
    edges = np.diff(np.r_[False, flags, False].astype(int))
    return [dict(first_frame=int(a + first), last_frame=int(b - 1 + first),
                 start_s=float(clock[a]), stop_s=float(clock[b - 1]))
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def track_coverage(metric, hands, objects, first=0, last=None):
    """Locate gaps and ambiguity without filling frames or mistaking a gap for drift."""
    data = observations.load(metric)
    clock = np.asarray([f['source_time_s'] for f in data['frames']])
    if last is None:
        last = len(clock) - 1
    if not 0 <= first <= last < len(clock):
        raise ValueError('Select a valid original frame interval')
    ids = [asset['object_id'] for asset in data.get('object_assets', [])]
    for reference in (hands, objects):
        times = [row['source_time_s'] for row in reference['frames']]
        if len(times) != len(clock) or not np.allclose(times, clock, rtol=0, atol=1e-9):
            raise ValueError('Selected estimates do not cover the original RGB-D clock')
    stop = last + 1
    t = clock[first:stop]
    hands = hands['frames'][first:stop]
    objects = objects['frames'][first:stop]
    hand_issues = {}
    for side in ('left', 'right'):
        rows = [[x for x in row['hands'] if x['side_estimate'] == side] for row in hands]
        hand_issues[side] = dict(
            missing=_runs([not x for x in rows], t, first),
            ambiguous=_runs([len(x) > 1 for x in rows], t, first),
            invalid=_runs([len(x) == 1 and (not x[0].get('wrist_valid')
                             or x[0].get('quality', {}).get('state') == 'optimizer_unconverged') for x in rows], t, first))
    return dict(interval=[first, last], hand_issues=hand_issues,
                object_issues={oid: _runs([sum(x['object_id'] == oid
                               for x in row['object_estimates']) != 1 for row in objects], t, first)
                               for oid in ids})


def depth_window(metric, first, last):
    """Measure local temporal depth departures on the registered pixel grid."""
    metric = Path(metric)
    source = observations.load(metric)
    if not 0 <= first <= last < len(source['frames']) or last-first > 127:
        raise ValueError('Select up to 128 original frames')
    values = []
    previous = None
    camera = source['camera']
    for index in range(first, last+1):
        _, depth = observations.read_frame(metric, source, index)
        row = dict(frame_index=index, time_s=source['frames'][index]['source_time_s'])
        if depth is None:
            values.append(dict(row, depth_source=None, valid_fraction=None))
            previous = None
            continue
        sampled = depth[::8, ::8]
        valid = np.isfinite(sampled) & (sampled > 0)
        row.update(depth_source=observations.depth_info(source, index)['source'],
                   valid_fraction=float(valid.mean()),
                   median_valid_depth_m=float(np.median(sampled[valid])) if valid.any() else None)
        if previous is not None and 'T_world_camera' in camera:
            shared = valid & np.isfinite(previous) & (previous > 0)
            if shared.any():
                row['adjacent_grid_p95_change_m'] = float(np.quantile(abs(sampled[shared]-previous[shared]), .95))
                row['adjacent_comparable_fraction'] = float(shared.mean())
        previous = sampled
        values.append(row)
    return dict(rows=values, authority='Screening only. Pixel changes can be real motion, occlusion, camera motion or depth error.')


class Prelude:
    def __init__(self, manifest, output, perception, reviewed_scene, generation=None, depth_repeats=None,
                 task_card=None):
        self.manifest = Path(manifest).resolve()
        self.root = Path(output)
        self.root.mkdir(parents=True, exist_ok=True)
        self.perception = perception
        self.reviewed_scene = reviewed_scene
        self.generation = generation
        self.generation_worker = None
        self.generation_jobs = {}
        self.task_card = task_card
        self.source_operation = getattr(perception,'source_operation',None)
        if task_card and self.source_operation is None:
            from .prelude_semantic_handoff import SourceOperation
            self.source_operation = SourceOperation(task_card,self.manifest)
        self.depth_repeats = {}
        for name, record in (depth_repeats or {}).items():
            path = _verified(record)
            data = observations.load(path)
            self.depth_repeats[name] = dict(manifest=record, leaves=[
                _bind(relative_file(path.parent, observations.depth_info(data, i)['file']))
                for i in range(len(data['frames']))])
        self.seen = {}
        self.received_handles = set()
        self.receipt_proofs = {}
        self.session_root = None
        self.quality_checkpoint_enabled = False
        self.source = _bind(self.manifest)

    def receive(self, records):
        # Only the session calls this after a successful model response.
        self.received_handles.update(row['image_handle'] for row in records)
        self.seen.update({row['image_handle']: row for row in records
                          if 'frame_index' in row and row['image_handle'].startswith('image_')})

    def scene_assembly(self):
        selected = self.root/'CURRENT_CONTEXT_ASSEMBLY.json'
        if selected.is_file():
            binding = _read(selected)
            from agent_retarget.rgbd.scene_appearance import geometry_ancestor
            if geometry_ancestor(self.scene_path(),_read(_verified(binding))['scene']):
                return binding
        return self.perception.plan.get('prelude_scene_assembly')

    def receive_proof(self, records, receipt_path):
        from .image_delivery import verify_received_images

        if verify_received_images(receipt_path) != records or not receipt_path.is_relative_to(self.session_root):
            raise ValueError('Prelude evidence requires a receipt from its own successful session request')
        proof = _bind(receipt_path)
        for row in records:
            self.receipt_proofs.setdefault(row['image_handle'], proof)

    def seed_image_request(self, index, signature, delivery, reader):
        """Reuse a successful source receipt or queue exactly the missing seed frame."""
        from .image_delivery import verify_received_images
        from agent_retarget.rgbd.segmentation import observed_seed_indices

        original = {index:signature}
        for row in delivery.accepted_evidence():
            if not observed_seed_indices([row],original):
                continue
            proof = self.receipt_proofs.get(row['image_handle'])
            if proof is not None:
                receipt = _verified(proof)
                if row in verify_received_images(receipt):
                    return receipt.with_name('input.json')
        rows = [row for row in delivery.records().values() if observed_seed_indices([row],original)]
        if not rows:
            rows = reader.inspect_frames([index], 'Source evidence for the proposed SAM seed')['frames']
        queued = delivery.request([rows[0]['image_handle']])
        raise ToolFeedbackError(f'Source frame F{index} is queued as {queued["queued"][0]}. '
                                'Repeat the seed only after its successful image receipt.')

    def _publish_image(self, path, row):
        if row['image_handle'] not in {entry['record']['image_handle'] for entry in self.perception.images}:
            self.perception.images.append(dict(record=row, path=str(path)))
            if hasattr(self.perception, '_save'):
                self.perception._save()

    def inventory(self):
        _verified(self.source)
        return dict(source=summarize_inputs(self.manifest), providers=self.perception.inventory(),
                    current_metric=summarize_inputs(self.perception.metric_manifest()),
                    moving_camera_pose_bound=bool(self.perception.plan.get('camera_trajectory')),
                    scene_plan_available=(self.root/'SCENE_PLAN.json').is_file(),
                    observed_frames=sorted({row['frame_index'] for row in self.seen.values()}),
                    asset_generation_available=self.generation is not None,
                    same_observation_depth_repeats=list(self.depth_repeats),
                    support_candidates=[p.parent.name for p in (self.root/'supports').glob('*/SCENE.json')],
                    assembly_scene_available=self.reviewed_scene is not None or (self.root/'CURRENT_SCENE.json').is_file())

    def record_scene_plan(self, entities):
        if self.source_operation is not None:
            from .prelude_semantic_handoff import asset_requirements

            rows = []
            for row in entities:
                required = asset_requirements(self.source_operation.card, row['entity'])
                if required is None and row['disposition'] == 'generate':
                    choices = [item['id'] for item in self.source_operation.card['entities']]
                    raise ToolFeedbackError('Select a reviewed entity ID for generation: '+', '.join(choices))
                rows.append(dict(row, entity=required['entity']['id']) if required else row)
            entities = rows
            from .prelude_scene_scope import scope_by_id
            scope=scope_by_id(self.source_operation.card)
            required={i:r for i,r in scope.items() if r['relevance'] in
                      ('tracked_target','passive_dynamic','fixed_physical')}
            actual={r['entity']:r for r in entities}
            acceptable={'tracked_target':{'tracked_body'},'passive_dynamic':{'passive_prop'},
                        'fixed_physical':{'support','fixed_fixture','obstacle'}}
            for ident,row in required.items():
                if (ident not in actual or actual[ident]['role'] not in acceptable[row['relevance']]
                        or actual[ident]['disposition']=='exclude'):
                    raise ToolFeedbackError(f'{ident}: retain the {row["relevance"]} entity from the '
                        'reviewed scene scope. Passive props are independent physics bodies, not tracking targets.')
            for ident,row in scope.items():
                if (row['relevance'] in ('visual_reference','irrelevant','embodiment')
                        and ident in actual and actual[ident]['role']!='background'):
                    raise ToolFeedbackError(f'{ident}: this entity is {row["relevance"]}, not a generated physical object')
        if not entities or len({e['entity'] for e in entities}) != len(entities):
            raise ToolFeedbackError('List unique entities with explicit scene roles')
        by_frame = {}
        for row in self.seen.values():
            by_frame.setdefault(row['frame_index'], row['image_sha256'])
        for entity in entities:
            if not set(entity['frame_indices']) <= set(by_frame):
                raise ToolFeedbackError('Cite source frames received successfully by this role')
            if entity['role'] != 'background' and entity['disposition'] == 'exclude':
                raise ToolFeedbackError('An entity needed for tracking, support, function or clearance requires a disposition')
            if entity['disposition'] in ('generate', 'proxy') and not (entity['requirements'] and entity['validation']):
                raise ToolFeedbackError('Describe the functional geometry to produce and how it will be validated')
        body = dict(source=self.source, entities=entities,
                    evidence=[dict(frame_index=i, image_sha256=by_frame[i])
                              for i in sorted({i for e in entities for i in e['frame_indices']})])
        key = self._record('scene', body)
        dump(self.root/'SCENE_PLAN.json', dict(revision=key, **body))
        return dict(scene_plan_revision=key, pending=[e['entity'] for e in entities if e['disposition']=='unresolved'],
                    generation_entities=[e['entity'] for e in entities if e['disposition']=='generate'])

    def prepare_asset_brief(self, entity, crops, reference_outlines=None, scale_limitations=None):
        """Prepare real, source-bound inputs for an approved asset generation backend."""
        current = self.root/'SCENE_PLAN.json'
        if not current.is_file():
            raise ToolFeedbackError('First classify the needed geometry in a scene plan')
        plan = _read(current)
        allowed = [row['entity'] for row in plan['entities'] if row['disposition']=='generate']
        matching = {entity}
        if self.source_operation is not None:
            from .prelude_semantic_handoff import asset_requirements
            required = asset_requirements(self.source_operation.card, entity)
            if required:
                item = required['entity']
                matching.update((item['id'], item['name']))
        rows = [row for row in plan['entities'] if row['entity'] in matching and row['disposition']=='generate']
        if len(rows) != 1:
            raise ToolFeedbackError('Choose one entity marked generate in the current scene plan: '+', '.join(allowed))
        source = observations.load(self.manifest)
        observed = {row['frame_index']: row['image_sha256'] for row in self.seen.values()}
        selections = []
        for crop in crops:
            index = crop['frame_index']
            x0, y0, x1, y1 = crop['box_xyxy']
            if index not in observed or not (0<=x0<x1<=1 and 0<=y0<y1<=1):
                raise ToolFeedbackError('Choose a valid crop on an actually received original frame')
            frame = source['frames'][index]
            rgb = relative_file(self.manifest.parent, frame['rgb'])
            selections.append(dict(**crop, rgb=_bind(rgb), received_image_sha256=observed[index],
                                   source_time_s=frame['source_time_s']))
        if len({(c['frame_index'], tuple(c['box_xyxy'])) for c in crops}) != len(crops):
            raise ToolFeedbackError('Remove identical crops')
        if not selections:
            raise ToolFeedbackError('Supply a clear crop of the complete target before optional detail crops')
        from .prelude_asset_context import POLICY, reference_image, scale_context
        outlines = list(reference_outlines or [])
        if any(row['frame_index'] not in observed for row in outlines):
            raise ToolFeedbackError('Scale outlines must address actually received original source frames')
        rotation=0
        specification = dict(entity=rows[0], source=self.source, selections=selections,
                             image_policy=POLICY, reference_outlines=outlines)
        if self.task_card:
            from .prelude_semantic_handoff import asset_requirements
            from .prelude_semantics import verify_task_card

            packet = verify_task_card(_verified(self.task_card), self.manifest)
            requirements = asset_requirements(packet['card'], entity)
            if requirements is None:
                raise ToolFeedbackError('Use the entity ID or name from the reviewed source task card')
            reviewed_ids={requirements['entity']['id'],*(part['id'] for part in requirements['parts'])}
            import re
            requirements['review_notes'] = [row for row in packet['review']['findings']
                if reviewed_ids.intersection(re.findall(r'\b\w+\b',row['section'])) and
                any(word in row['section'].lower() for word in ('asset','compiled','geometry'))]
            rotation=packet['source']['rotation']
            specification.update(source_task_card=self.task_card, operation_requirements=requirements)
        limitations = scale_limitations or 'No explicit scale outline was submitted; inspect full scene and retain unknown scale.'
        try:
            specification['scale_context'] = scale_context(self.manifest, self.perception.metric_manifest(),
                selections, outlines, limitations, rotation, self.perception.plan.get('rgb_support_map')
                or self.perception.plan.get('rgb_support_fallback'))
        except (ValueError, OSError) as exc:
            raise ToolFeedbackError(f'Asset scale context is invalid: {exc}') from exc
        primary=selections[0]
        specification['reference_view']=dict(frame_index=primary['frame_index'],source_time_s=primary['source_time_s'],
            raw_box_xyxy=primary['box_xyxy'],display_clockwise_degrees=rotation,reason=primary['reason'])
        key = self._record('asset_brief', specification)
        directory = self.root/'asset_briefs'/key
        receipt = directory/'BRIEF.json'
        if not receipt.is_file():
            directory.mkdir(parents=True, exist_ok=False)
            reference = reference_image(selections, specification['scale_context'])
            image = directory/'REFERENCE.png'
            reference.save(image)
            dump(receipt, dict(**specification, image=_bind(image), status='prepared',
                               method='Native USDCraft Generation with supplemental task semantics and source scale evidence'))
        _verified(_read(receipt)['image'])
        return dict(asset_brief=key, image_prepared=True, requirements=rows[0]['requirements'],
                    reference_view=specification['reference_view'],
                    scale_status=specification['scale_context']['metric_scale_status'],
                    next_action='Dispatch through the approved asset backend when registered')

    def _generation_input(self, asset_brief):
        started = time.monotonic()
        brief_path = self.root/'asset_briefs'/asset_brief/'BRIEF.json'
        specification_path = self.root/f'asset_brief_{asset_brief}.json'
        if not brief_path.is_file() or not specification_path.is_file():
            raise ToolFeedbackError('Use a prepared asset brief handle')
        brief = _read(brief_path)
        try:
            _preflight_asset_brief(brief, _read(specification_path), _read(self.root/'SCENE_PLAN.json'),
                                   self.source, self.manifest, self.task_card)
        except (ValueError, OSError) as exc:
            raise ToolFeedbackError(f'Asset generation input is invalid: {exc}') from exc
        workspace = self.root/'generated_assets'/asset_brief
        record_tool_time('input_preparation', time.monotonic()-started)
        return brief_path, workspace

    @staticmethod
    def _finish_generation(brief_path, workspace, generation, *, reserved=False):
        """Run or recover the worker and seal its artifacts without touching live stage state."""
        receipt = workspace/'GENERATION.json'
        if receipt.is_file():
            record = _read(receipt)
        else:
            import trimesh
            worker_started = time.monotonic()
            if reserved:
                result = generation(brief_path, workspace)
            elif workspace.exists():
                recover=getattr(generation,'recover_compiled',None)
                request=workspace/'REQUEST.json'
                if (recover is None or not request.is_file() or _read(request).get('brief')!=_bind(brief_path)):
                    raise InfrastructureToolError('Generation was already dispatched. Inspect the retained worker attempt before retrying.')
                result=recover(brief_path,workspace)
            else:
                workspace.mkdir(parents=True)
                dump(workspace/'REQUEST.json', dict(brief=_bind(brief_path), component='usdcraft'))
                result = generation(brief_path, workspace)
            worker_elapsed = time.monotonic()-worker_started
            record_tool_time('provider_execution', worker_elapsed)
            started = time.monotonic()
            files = {key: _bind(result[key]) for key in ('mesh', 'preview', 'compiled')}
            mesh = trimesh.load_mesh(files['mesh']['path'], process=False)
            if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
                raise ToolFeedbackError('Generation returned no usable compiled tracking mesh')
            if np.any(mesh.extents <= 0):
                raise ToolFeedbackError('Compiled tracking mesh has degenerate dimensions')
            record = dict(brief=_bind(brief_path), model_files=files, extents_m=mesh.extents.tolist(),
                          joints=result.get('joints', []),
                          compiled_dependencies=[_bind(path) for path in result.get('dependencies', [])],
                          watertight=bool(mesh.is_watertight), physical_acceptance=False)
            if result.get('binding'):
                record['compiled_binding'] = _bind(result['binding'])
            dump(receipt, record)
            publication_s = time.monotonic()-started
            record_tool_time('publication', publication_s)
            dump(workspace/'GENERATION_TIMING.json',
                 dict(worker_wall_s=worker_elapsed, artifact_publication_s=publication_s))
        return record

    def _publish_generation(self, asset_brief, brief_path, record):
        started = time.monotonic()
        _verified(record['brief'])
        if record['brief'] != _bind(brief_path):
            raise InfrastructureToolError('Generation result belongs to another brief')
        preview = _verified(record['model_files']['preview'])
        row = dict(image_handle=f'asset_{asset_brief}_preview',
                   image_sha256=record['model_files']['preview']['sha256'], kind='generated_asset_preview')
        self._publish_image(preview, row)
        record_tool_time('publication', time.monotonic()-started)
        return dict(asset_candidate=asset_brief, extents_m=record['extents_m'], watertight=record['watertight'],
                    joints=record.get('joints', []),
                    review_image=row, physical_acceptance=False)

    def generate_asset(self, asset_brief):
        """Dispatch one exact brief using the configured Generation worker."""
        brief_path, workspace = self._generation_input(asset_brief)
        future = self.generation_jobs.get(asset_brief)
        if future is not None and not future.done():
            raise ToolFeedbackError('This brief already has a running job. Use poll_prelude_asset_generation with its handle.')
        record = future.result() if future is not None else self._finish_generation(
            brief_path, workspace, self.generation)
        return self._publish_generation(asset_brief, brief_path, record)

    def start_asset_generation(self, asset_brief):
        """Reserve an exact brief once, then release the stage to do independent work."""
        brief_path, workspace = self._generation_input(asset_brief)
        if workspace.exists():
            if (workspace/'ASYNC_JOB.json').is_file():
                return self.poll_asset_generation(asset_brief)
            return self.generate_asset(asset_brief)
        if any(not job.done() for job in self.generation_jobs.values()):
            raise ToolFeedbackError('One generation job is running. Poll it or continue independent source checks.')
        job_generation = getattr(self.generation, 'for_background_job', lambda: self.generation)()
        call = current_tool_call.get()
        job = dict(job_handle=asset_brief, call_id=call['call_id'] if call else uuid4().hex,
                   brief=_bind(brief_path), queued_unix_s=time.time())
        workspace.mkdir(parents=True, exist_ok=False)
        dump(workspace/'REQUEST.json', dict(brief=job['brief'], component='usdcraft'))
        dump(workspace/'ASYNC_JOB.json', job)
        if self.generation_worker is None:
            self.generation_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='prelude-generation')
        self.generation_jobs[asset_brief] = self.generation_worker.submit(
            self._run_asset_job, brief_path, workspace, job_generation)
        return dict(job_handle=asset_brief, call_id=job['call_id'], status='queued')

    @staticmethod
    def _run_asset_job(brief_path, workspace, generation):
        job = _read(workspace/'ASYNC_JOB.json')
        queue_wait = max(0., time.time()-job['queued_unix_s'])
        worker = dict(call_id=job['call_id'], timing_s=dict(queue_wait=queue_wait))
        token = current_tool_call.set(worker)
        status = 'failed'
        try:
            if job['brief'] != _bind(brief_path):
                raise InfrastructureToolError('The reserved asset brief changed before the worker started.')
            result = Prelude._finish_generation(brief_path, workspace, generation, reserved=True)
            status = 'complete'
            return result
        finally:
            current_tool_call.reset(token)
            dump(workspace/'ASYNC_STATUS.json', dict(status=status, **worker))

    def poll_asset_generation(self, job_handle, wait_s=0):
        brief_path, workspace = self._generation_input(job_handle)
        path = workspace/'ASYNC_JOB.json'
        if not path.is_file():
            raise ToolFeedbackError('Use the generation job handle returned by start_prelude_asset_generation.')
        job = _read(path)
        if job['job_handle'] != job_handle or job['brief'] != _bind(brief_path):
            raise ToolFeedbackError('This generation job belongs to an earlier brief. Prepare the current asset brief.')
        identity = dict(job_handle=job_handle, call_id=job['call_id'])
        future = self.generation_jobs.get(job_handle)
        try:
            if future is not None:
                try:
                    record = future.result(timeout=wait_s)
                except WorkerTimeout:
                    if future.done():
                        raise
                    return dict(**identity, status='running')
            elif (workspace/'GENERATION.json').is_file():
                record = _read(workspace/'GENERATION.json')
            else:
                # A retained author result can be compiled without a new request.
                return dict(**identity, status='interrupted',
                            recovery='Use generate_prelude_asset to recover a retained author result for this brief.')
        finally:
            status_file = workspace/'ASYNC_STATUS.json'
            call = current_tool_call.get()
            if call is not None and status_file.is_file():
                completed = _read(status_file)
                if completed['call_id'] != identity['call_id']:
                    raise InfrastructureToolError('The background result does not match its initiating call.')
                call['completed_job'] = completed
        return dict(**identity, status='complete',
                    result=self._publish_generation(job_handle, brief_path, record))

    def inspect_generated_asset(self, asset_candidate, azimuth, elevation, question):
        path = self.root/'generated_assets'/asset_candidate/'GENERATION.json'
        if not path.is_file():
            raise ToolFeedbackError('Select a completed Generation candidate')
        compiled = _verified(_read(path)['model_files']['compiled'])
        key = self._record('asset_view', dict(generation=_bind(path), azimuth=azimuth,
                                              elevation=elevation, question=question))
        folder = self.root/'asset_views'/key
        if folder.exists():
            raise ToolFeedbackError('Reuse the existing view or request a different direction')
        payload = self.generation.render_asset(compiled.parent, folder, azimuth, elevation)
        if payload.get('model_urdf_sha256') != digest(compiled) or len(payload.get('images', [])) != 1:
            raise InfrastructureToolError('Asset render returned an inconsistent compiled revision')
        image = _bind(payload['images'][0])
        row = dict(image_handle=f'generated_view_{key}', image_sha256=image['sha256'],
                   kind='prelude_compiled_asset_view')
        self._publish_image(image['path'], row)
        return dict(image=row, question=question)

    def use_generated_asset(self, candidate, object_id, review):
        """Release an inspected mesh to the concrete metric provider input."""
        from agent_retarget.rgbd.rgbd_contract import load_manifest
        directory = self.root/'generated_assets'/candidate
        if not (directory/'GENERATION.json').is_file():
            raise ToolFeedbackError('Select a completed generation candidate')
        if f'asset_{candidate}_preview' not in self.received_handles:
            raise ToolFeedbackError('Inspect the compiled preview against original source geometry before registering')
        record = _read(directory/'GENERATION.json')
        brief = _read(_verified(record['brief']))
        if brief['entity'] not in _read(self.root/'SCENE_PLAN.json')['entities']:
            raise ToolFeedbackError('This asset no longer matches the current scene requirements')
        if brief['entity']['role'] != 'tracked_body':
            raise ToolFeedbackError('Use the scene component interface for support or parts; do not add a separate tracked body')
        metric = self.perception.metric_manifest()
        try:
            data = load_manifest(metric)
        except ValueError as exc:
            raise ToolFeedbackError('Finish registered metric RGB-D before installing a tracking mesh') from exc
        if any(asset['object_id'] == object_id for asset in data['object_assets']):
            raise ToolFeedbackError('The declared object identity already has geometry. Keep it or use a host-authorized replacement.')
        mesh = _verified(record['model_files']['mesh'])
        compiled = _verified(record['model_files']['compiled'])
        review_record = dict(candidate=candidate, object_id=object_id, review=review,
                             generation=_bind(directory/'GENERATION.json'), metric=_bind(metric))
        key = self._record('asset_registration', review_record)
        folder = self.root/'metric_assets'/key
        folder.mkdir(parents=True)
        target = self.perception._metric_inputs(folder)
        leaf = f'prelude_assets/{candidate}{mesh.suffix}'
        destination = target/leaf
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(mesh, destination)
        data['object_assets'].append(dict(object_id=object_id, mesh=leaf, source='reconstructed'))
        derived = target/'INPUT.json'
        dump(derived, data)
        load_manifest(derived)
        assert_same_rgb(self.manifest, derived)
        if digest(destination) != record['model_files']['mesh']['sha256']:
            raise InfrastructureToolError('Registered geometry differed from the compiled mesh')
        files = {str(path): digest(path) for path in target.rglob('*') if path.is_file()}
        files[str(compiled)] = record['model_files']['compiled']['sha256']
        files[str(directory/'GENERATION.json')] = digest(directory/'GENERATION.json')
        dependencies = list(record.get('compiled_dependencies', []))
        if record.get('compiled_binding'):
            dependencies.append(record['compiled_binding'])
        files.update({str(_verified(entry)): entry['sha256'] for entry in dependencies})
        self.perception.geometry = dict(self.perception.geometry or {},manifest=str(derived), hashes=files)
        self.perception._save()
        dump(folder/'REGISTRATION.json', dict(**review_record, derived=_bind(derived)))
        return dict(metric_revision=key, object_id=object_id, physical_acceptance=False,
                    note='Use the updated metric input for scene/gravity and estimate bindings. Retain all prior results.')

    def _record(self, kind, body):
        import hashlib
        key = hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()
        target = self.root/f'{kind}_{key}.json'
        if not target.exists():
            dump(target, body)
        return key

    def inspect_depth_window(self, first, last):
        metric = self.perception.metric_manifest()
        try:
            result = depth_window(metric, first, last)
        except ValueError as exc:
            raise ToolFeedbackError(str(exc)) from exc
        revision = self._record('depth_screen', dict(metric=_bind(metric), **result))
        return dict(screen_revision=revision, **result)

    def admit_supplied_rgbd(self):
        from agent_retarget.rgbd.monocular_geometry import estimate
        metric = self.perception.metric_manifest()
        data = observations.load(metric)
        if data['schema_version'] == 'dex-rgbd-input-v1':
            return dict(available=True, reused=True, model_called=False)
        folder = self.root/'supplied_metric'
        if folder.exists():
            raise InfrastructureToolError('Inspect the retained metric export before retrying')
        try:
            receipt = estimate(metric, folder)
        except ValueError as exc:
            raise ToolFeedbackError(str(exc)) from exc
        self.perception.geometry = dict(manifest=str(folder/'METRIC_INPUT.json'),
                                        hashes={str(path): digest(path) for path in folder.rglob('*') if path.is_file()})
        self.perception._save()
        return dict(available=True, frame_count=receipt['source_frames'], model_called=False,
                    original_depth_preserved=receipt['original_depth_preserved'])

    def inspect_metric_frames(self, indices, question):
        from agent_retarget.rgbd.visual_evidence import prepare
        metric = self.perception.metric_manifest()
        if len(set(indices)) != len(indices) or not indices or min(indices)<0 or max(indices)>=summarize_inputs(metric)['frame_count']:
            raise ToolFeedbackError('Select distinct original frame indices')
        key = self._record('metric_observation', dict(metric=_bind(metric), indices=indices, question=question))
        output = self.root/'metric_views'/key
        output.parent.mkdir(exist_ok=True)
        if output.exists():
            raise ToolFeedbackError('This exact image request was already prepared; use its receipts or request a different view')
        result = prepare(metric, output, indices=indices)
        rows = []
        for sample in result['samples']:
            row = dict(image_handle=f'metric_{key[:16]}_{sample["index"]}', frame_index=sample['index'],
                       source_time_s=sample['source_time_s'], image_sha256=sample['image_sha256'],
                       kind='prelude_registered_depth', depth_source=sample['depth_source'],
                       depth_valid_fraction=sample['depth_valid_fraction'], metric_sha256=digest(metric))
            self._publish_image(output/sample['image'], row)
            rows.append(row)
        return dict(images=rows, received=False)

    def screen_depth(self):
        from agent_retarget.rgbd.single_stream_depth_review import prepare

        metric = self.perception.metric_manifest()
        folder = self.root/'depth_screen'/digest(metric)
        receipt = folder/'DEPTH_REVIEW_PACKET.json'
        if not receipt.is_file():
            try:
                prepare(metric, folder)
            except ValueError as exc:
                raise ToolFeedbackError(f'Prepare complete registered depth first. {exc}') from exc
        report = _read(receipt)
        priority = sorted(report['frames'], key=lambda row: max(row['invalid_fraction'],
                          row.get('stable_depth_step_p95_m') or 0), reverse=True)[:8]
        return dict(frame_count=len(report['frames']), priority=priority,
                    next='Use inspect_prelude_metric_frames at the action events and around suspected depth errors.')

    def inspect_depth_regions(self, requests, question):
        from agent_retarget.rgbd.depth_regions import inspect
        metric=self.perception.metric_manifest()
        before=_bind(metric)
        key=self._record('depth_regions',dict(metric=before,requests=requests,question=question))
        folder=self.root/'depth_regions'/key
        folder.parent.mkdir(exist_ok=True)
        try:
            rows=_read(folder/'REGIONS.json')['rows'] if (folder/'REGIONS.json').is_file() else inspect(metric,requests,folder)
        except ValueError as exc:
            raise ToolFeedbackError(str(exc)) from exc
        public=[]
        for i,row in enumerate(rows):
            item=row['image']
            path=_verified(item)
            image=dict(image_handle=f'depth_regions_{key}_{i}',kind='prelude_local_registered_depth',
                image_sha256=item['sha256'],metric_sha256=before['sha256'],frame_index=row['frame_index'])
            self._publish_image(path,image)
            public.append(dict(row,image=image))
        return dict(rows=public,confidence='Compare visible surfaces only. An anchor crossing an occlusion is not a motion witness.')

    def approve_depth(self, frame_indices, assessment):
        metric = self.perception.metric_manifest()
        signature = digest(metric)
        versions = self.root/'depth_screen'/signature
        report = versions/'DEPTH_REVIEW_PACKET.json'
        if not report.is_file():
            raise ToolFeedbackError('Run screen_prelude_depth on the current version first')
        audit = _read(report)
        entries = {entry['record']['frame_index']: entry
                   for entry in self.perception.images
                   if entry['record'].get('metric_sha256') == signature
                   and entry['record']['image_handle'] in self.received_handles}
        if len(set(frame_indices)) < min(3, len(audit['frames'])) or not set(frame_indices) <= entries.keys():
            raise ToolFeedbackError('Cite received current RGB-D images around at least three source times')
        for name, sha in audit['input_sha256'].items():
            _verified(dict(path=name, sha256=sha))
        images = [dict(path=entries[i]['path'], sha256=entries[i]['record']['image_sha256'])
                  for i in sorted(set(frame_indices))]
        for image in images:
            _verified(image)
        selected = versions/'APPROVED.json'
        if not selected.is_file():
            dump(selected, dict(metric=_bind(metric), screen=_bind(report), frames=frame_indices,
                                images=images, assessment=assessment))
        return dict(approved=True, metric_sha256=signature, reviewed_frames=_read(selected)['frames'])

    def require_reviewed_depth(self):
        metric = self.perception.metric_manifest()
        approved = self.root/'depth_screen'/digest(metric)/'APPROVED.json'
        if not approved.is_file():
            data=observations.load(metric)
            if data['schema_version']!='dex-rgbd-input-v1' or any(
                row['depth_source']!='measured' for row in data['frames']):
                raise ToolFeedbackError('Screen, inspect and approve the current source depth before using it for estimation or assembly')
            self.screen_depth()
            dump(approved,dict(metric=_bind(metric),screen=_bind(approved.parent/'DEPTH_REVIEW_PACKET.json'),
                 frames=[],images=[],assessment='Reused registered sensor depth from the declared input',
                 admission='supplied_measured',depth_model_called=False))
        receipt = _read(approved)
        if _verified(receipt['metric']) != metric.resolve():
            raise ToolFeedbackError('Approve depth for the current registered source')
        for name, sha in _read(_verified(receipt['screen']))['input_sha256'].items():
            _verified(dict(path=name, sha256=sha))
        return approved

    def depth_consumers(self, tools):
        required = {'estimate_hands', 'track_object', 'fit_prelude_support',
                    'fit_prelude_support_solid', 'assemble_prelude_handoff'}

        def guarded(tool):
            @wraps(tool.function)
            def use(*args, **kwargs):
                rgb_scene = False
                if tool.name=='assemble_prelude_handoff' and self.perception.plan.get('rgb_support_map'):
                    from agent_retarget.rgbd.visual_support import SCHEMA as RGB_SCENE
                    rgb_scene=_read(self.scene_path()).get('schema')==RGB_SCENE
                rgb_track = (tool.name=='track_object' and self.perception.plan.get('prelude_orientation_check')
                    and kwargs.get('depth_reliable',args[5] if len(args)>5 else None) is False)
                if not (rgb_scene or rgb_track):
                    self.require_reviewed_depth()
                return tool.function(*args, **kwargs)
            return replace(tool, function=use)

        return [guarded(tool) if tool.name in required else tool for tool in tools]

    def observed_depth_for_edit(self, frame_index):
        metric = self.perception.metric_manifest()
        before = _bind(metric)
        if self.perception.multiview_rgbd_seal():
            raise ToolFeedbackError('Use the calibrated multiview repair route for this bound geometry')
        if not any(entry['record'].get('metric_sha256') == before['sha256']
                   and entry['record'].get('frame_index') == frame_index
                   and entry['record']['image_handle'] in self.received_handles for entry in self.perception.images):
            raise ToolFeedbackError('Inspect the current registered RGB-D frame before proposing a local correction')
        return metric,before

    def _depth_phase(self, phase_id, frame_index):
        if phase_id is None:
            return {}
        if self.source_operation is None:
            raise ToolFeedbackError('This input has no reviewed source operation card')
        return dict(source_operation=self.source_operation.request(phase_id,'depth',frames=[frame_index]))

    def refine_depth(self, frame_index, box_xyxy, repeats, reason, phase_id=None):
        from .prelude_depth import revise

        operation=self._depth_phase(phase_id,frame_index)
        metric,before=self.observed_depth_for_edit(frame_index)
        if not all(name in self.depth_repeats for name in repeats):
            raise ToolFeedbackError('Select available same-observation repeats from the inventory')
        alternatives = [self.depth_repeats[name] for name in repeats]
        paths = [_verified(entry['manifest']) for entry in alternatives]
        for entry in alternatives:
            _verified(entry['leaves'][frame_index])
        configuration = dict(before=before, frame_index=frame_index, box_xyxy=box_xyxy,
                             repeats=[entry['manifest'] for entry in alternatives], reason=reason,**operation)
        return self._depth_candidate(metric,configuration,lambda folder:
            revise(metric,paths,frame_index,box_xyxy,folder,self.perception._metric_inputs))

    def probe_depth(self, frame_index, box_xyxy, reason, phase_id=None):
        from agent_retarget.rgbd.moge_depth_probe import verify
        from .prelude_depth import revise_from_same_observation

        operation=self._depth_phase(phase_id,frame_index)
        metric,before=self.observed_depth_for_edit(frame_index)
        source=observations.load(metric)
        geometry=self.perception.geometry or {}
        if not str(geometry.get('depth_provider','')).startswith('MoGe-3'):
            raise ToolFeedbackError('Use the MoGe-3 probe on a bound MoGe-3 depth version')
        if observations.depth_info(source,frame_index)['source']!='estimated':
            raise ToolFeedbackError('Retain registered measurements')
        cfg=self.perception.providers['moge']
        key=self._record('moge_depth_probe',dict(before=before,frame_index=frame_index))
        folder=self.root/'depth_probes'/key
        output=folder/'prediction'
        if not (output/'REPEAT.json').is_file():
            if folder.exists():
                raise InfrastructureToolError('Inspect the retained MoGe-3 probe attempt before repeating')
            folder.mkdir(parents=True)
            self.perception._run('moge',folder,'agent_retarget.rgbd.moge_depth_probe',
                ['--manifest',metric,'--output',output,'--index',frame_index,
                 '--source',cfg['source'],'--checkpoint',cfg['checkpoint'],'--device',cfg['device'],
                 '--dependencies',cfg['dependencies']])
        arrays=verify(metric,frame_index,output)
        configuration=dict(before=before,frame_index=frame_index,box_xyxy=box_xyxy,
                           repeat_receipt=_bind(output/'REPEAT.json'),reason=reason,**operation)
        try:
            return self._depth_candidate(metric,configuration,lambda destination:
                revise_from_same_observation(metric,frame_index,box_xyxy,destination,self.perception._metric_inputs,arrays))
        except ToolFeedbackError as exc:
            if str(exc)!='No bounded, supported depth correction in this region':
                raise
        from agent_retarget.rgbd.depth_regions import bounds,render
        rgb,current=observations.read_frame(metric,source,frame_index)
        x0,y0,x1,y1=bounds(box_xyxy,current.shape)
        area=np.s_[y0:y1,x0:x1]
        images=[]
        crop_key=self._record('moge_probe_roi',configuration)
        for i,array in enumerate(arrays):
            result=render(folder/f'{crop_key}_{i}.jpg',rgb[area],array[area],
                          f'Frame {frame_index}, MoGe-3 probe {i+1}',before=current[area])
            image=dict(image_handle=f'depth_probe_{crop_key}_{i}',kind='prelude_depth_probe_disagreement',
                       frame_index=frame_index,image_sha256=result['sha256'])
            self._publish_image(Path(result['path']),image)
            images.append(image)
        return dict(candidate=None,reason='The repeats do not support a bounded interior edit',
                    unchanged=before['sha256'],images=images,**operation)

    def _depth_candidate(self, metric, configuration, generate):
        from agent_retarget.rgbd.depth_regions import bounds,render
        from agent_retarget.rgbd.rgbd_contract import load_manifest,read_frame

        frame_index=configuration['frame_index']
        key = self._record('depth_revision', configuration)
        folder = self.root/'depth_revisions'/key
        if folder.exists():
            raise ToolFeedbackError('Review the retained depth candidate or revise the requested region')
        try:
            new, stats = generate(folder)
        except ValueError as exc:
            raise ToolFeedbackError(str(exc)) from exc
        rgb,prior=read_frame(metric,load_manifest(metric),frame_index)
        _,after=read_frame(new,load_manifest(new),frame_index)
        x0,y0,x1,y1=bounds(configuration['box_xyxy'],prior.shape)
        area=np.s_[max(0,y0-16):y1+16,max(0,x0-16):x1+16]
        path=folder/'COMPARISON.jpg'
        image=render(path,rgb[area],after[area],f'Frame {frame_index}',before=prior[area])
        row=dict(image_handle=f'depth_{key}_comparison',kind='prelude_depth_revision',
                 frame_index=frame_index,image_sha256=image['sha256'])
        self._publish_image(path,row)
        images=[row]
        dump(folder/'REVIEW.json', dict(**configuration, metric=_bind(new), images=images,
                                       files={str(path): digest(path) for path in folder.rglob('*') if path.is_file()}))
        result=dict(candidate=key, stats=stats, images=images)
        if 'source_operation' in configuration:
            result['source_operation']=configuration['source_operation']
        return result

    def use_depth(self, candidate, explanation, relation_comparison=None):
        folder = self.root/'depth_revisions'/candidate
        if not (folder/'REVIEW.json').is_file():
            raise ToolFeedbackError('Select a completed depth revision candidate')
        review = _read(folder/'REVIEW.json')
        if review['before'] != _bind(self.perception.metric_manifest()):
            raise ToolFeedbackError('The before depth version changed; inspect and prepare again')
        if not {row['image_handle'] for row in review['images']} <= self.received_handles:
            raise ToolFeedbackError('Inspect the received before and after RGB-D and check the task region')
        for path, signature in review['files'].items():
            _verified(dict(path=path, sha256=signature))
        selected=dict(reason=explanation,review=_bind(folder/'REVIEW.json'))
        if 'source_operation' in review:
            selected['source_operation']=review['source_operation']
        if relation_comparison is not None:
            from .prelude_depth_relations import compare_reports, verified_report
            path=self.root/f'depth_relation_comparison_{relation_comparison}.json'
            if not path.is_file():
                raise ToolFeedbackError('Select a received before/after hand–object depth comparison')
            comparison=_read(path)
            try:
                before=verified_report(self,comparison['before'])
                after=verified_report(self,comparison['after'])
                if (self._record('depth_relation_comparison',comparison)!=relation_comparison
                        or comparison['rows']!=compare_reports(before,after)
                        or before['config']['inputs']['metric']!=review['before']
                        or after['config']['inputs'].get('depth_candidate')!=selected['review']
                        or comparison.get('source_operation')!=review.get('source_operation')):
                    raise ValueError('Depth comparison belongs to another candidate, original version or source node')
            except ValueError as exc:
                raise ToolFeedbackError(str(exc)) from exc
            selected['relation_comparison']=_bind(path)
        dump(folder/'SELECTED.json',selected)
        files = {**review['files'], str(folder/'SELECTED.json'): digest(folder/'SELECTED.json')}
        files.update((getattr(self.perception, 'geometry', None) or {}).get('hashes', {}))
        self.perception.geometry = dict(manifest=review['metric']['path'], hashes=files,
            depth_provider=(self.perception.geometry or {}).get('depth_provider'))
        self.perception._save()
        return dict(active_depth_candidate=candidate, next='Revalidate only estimates calibrated to the prior depth version')

    def restore_depth(self, candidate, reason):
        folder=self.root/'depth_revisions'/candidate
        selected=folder/'SELECTED.json'
        if not selected.is_file():
            raise ToolFeedbackError('Restore only the parent of the currently selected revision')
        review=_read(_verified(_read(selected)['review']))
        if review['metric']!=_bind(self.perception.metric_manifest()):
            raise ToolFeedbackError('That revision is not the current registered depth')
        parent=_verified(review['before'])
        result=dict(restored=review['before'],rejected=review['metric'],reason=reason)
        self._record('restored_depth',result)
        self.perception.geometry=dict(self.perception.geometry,manifest=str(parent))
        self.perception._save()
        return result

    def fit_support(self, patches, reason):
        from agent_retarget.rgbd.scene_surfaces import fit_surfaces
        frames = {r['frame_index'] for patch in patches for r in patch['regions']}
        arguments=dict(patches=patches)
        if mapping:=self.perception.plan.get('rgb_support_fallback'):
            from agent_retarget.rgbd.visual_support import RGBMap, fit

            def fit_rgb_tracks(metric, gravity, patches, rgb_map, output):
                source_map = RGBMap(self.manifest, _verified(rgb_map))
                if source_map.record.get('pixel_grid') != 'original_rgb_pixels':
                    raise ValueError('Fit support on the same source pixel coordinates seen by the agent')
                return fit(source_map, metric, gravity, patches, output)

            return self._fit_support(fit_rgb_tracks, dict(arguments, rgb_map=mapping), frames, reason)
        if track:=self.perception.plan.get('camera_trajectory'):
            arguments.update(camera_trajectory=track,source_manifest=str(self.manifest))
        return self._fit_support(fit_surfaces, arguments, frames, reason)

    def fit_solid_support(self, regions, top_edges, hidden_depth_ratio, reason):
        from agent_retarget.rgbd.scene_geometry import fit_cuboid
        if self.perception.plan.get('camera_trajectory'):
            raise ToolFeedbackError('Use fit_prelude_support for observed patches on a moving-camera clock')
        frames = {r['frame_index'] for r in [*regions, *top_edges]}
        return self._fit_support(fit_cuboid, dict(regions=regions, top_edges=top_edges,
                                                  hidden_depth_ratio=hidden_depth_ratio), frames, reason)

    def _fit_support(self, fit, arguments, frames, reason):
        if not frames <= {r['frame_index'] for r in self.seen.values()}:
            raise ToolFeedbackError('Cite actually received original regions for the support fit')
        metric = self.perception.metric_manifest()
        if (not self.perception.gravity and not self.perception.plan.get('gravity')
                and not self.perception.plan.get('calibration_frame_convention')
                and 'geocalib' in self.perception.providers):
            self.perception.estimate_gravity('Resolve gravity for the observed support regions')
        gravity = self.perception.gravity_path()
        key = self._record('support_fit', dict(metric=_bind(metric), gravity=_bind(gravity),
                                              method=fit.__name__, arguments=arguments, reason=reason))
        folder = self.root/'supports'/key
        folder.parent.mkdir(exist_ok=True)
        report = folder/'PRELUDE_RESULT.json'
        if report.is_file():
            result = _read(report)
        elif folder.exists():
            raise InfrastructureToolError('A previous support fit stopped before publication')
        else:
            try:
                result = fit(metric, gravity, **arguments, output=folder)
            except ValueError as exc:
                raise ToolFeedbackError(str(exc)) from exc
            dump(report, result)
        overlays = []
        for item in _read(folder/'OVERLAYS.json'):
            image = folder/item['path']
            if digest(image) != item['sha256']:
                raise InfrastructureToolError('Support projection artifact changed')
            row = dict(image_handle=f'support_{key[:16]}_{item["frame_index"]}', image_sha256=item['sha256'],
                       frame_index=item['frame_index'], kind='prelude_support_fit')
            self._publish_image(image, row)
            overlays.append(row)
        return dict(scene_candidate=key, review_images=overlays, **result)

    def select_support(self, candidate, reason):
        from agent_retarget.rgbd.scene_geometry import validate_scene
        if not 12 <= len(candidate) <= 64 or any(ch not in '0123456789abcdef' for ch in candidate):
            raise ToolFeedbackError('Use a full support candidate ID or the unique hexadecimal prefix printed on its projections')
        folders = [path.parent for path in (self.root/'supports').glob(f'{candidate}*/SCENE.json')]
        if len(folders) != 1:
            raise ToolFeedbackError('No unique measured support candidate matches this ID; read the support candidate inventory')
        folder = folders[0]
        candidate = folder.name
        if not (folder/'OVERLAYS.json').is_file():
            raise ToolFeedbackError('Select a support handle returned by a completed fit')
        path = folder/'SCENE.json'
        try:
            scene = validate_scene(path)
            metric = self.perception.metric_manifest()
            if scene['input_sha256'].get(str(metric.resolve()))!=digest(metric):
                raise ValueError('Support was fit on another camera/depth version')
        except ValueError as exc:
            raise ToolFeedbackError(str(exc)) from exc
        overlays = _read(folder/'OVERLAYS.json')
        required = {f'support_{candidate[:16]}_{item["frame_index"]}' for item in overlays}
        if not required:
            raise ToolFeedbackError('The measured support has no review projections')
        if missing := sorted(required - self.received_handles):
            raise ToolFeedbackError('Receive and inspect the retained support projections before selection. '
                                    'Use request_stage_images with these handles: '+', '.join(missing))
        dump(self.root/'CURRENT_SCENE.json', dict(scene=_bind(path), reason=reason))
        return dict(selected_scene=candidate, support_count=len(scene['supports']))

    def scene_path(self):
        selected = self.root/'CURRENT_SCENE.json'
        if selected.is_file():
            return _verified(_read(selected)['scene'])
        if self.reviewed_scene is not None:
            return Path(self.reviewed_scene())
        raise ToolFeedbackError('Fit and review a support scene or use a host-bound reviewed scene')

    def check_scene_assets(self, review, metric):
        bodies = [entry for entry in review['entities'] if entry['role'] == 'tracked_body']
        if not bodies:
            raise ToolFeedbackError('Identify the body or bodies that the source trajectory must track')
        outstanding = {entry['entity'] for entry in bodies if entry['disposition'] == 'generate'}
        if not outstanding:
            return
        specification = observations.load(metric)
        assets = {row['object_id']: relative_file(metric.parent, row['mesh']) for row in specification['object_assets']}
        partition = self.perception.plan.get('physical_asset_partition')
        children = {}
        if partition:
            revision = _read(_verified(partition))
            if revision['new_metric'] != _bind(metric):
                raise ToolFeedbackError('The declared asset partition belongs to another metric version')
            for group, parts in revision['partitions'].items():
                if group in assets or len(set(parts)) < 2 or set(parts)-assets.keys():
                    raise ToolFeedbackError('Retain one registered asset per independently observed body')
                children[group] = set(parts)
        for path in (self.root/'metric_assets').glob('*/REGISTRATION.json'):
            registration = _read(path)
            asset = assets.get(registration['object_id'])
            generation = _read(_verified(registration['generation']))
            entity = _read(_verified(generation['brief']))['entity']
            if asset is not None and digest(asset) == generation['model_files']['mesh']['sha256']:
                group = entity['entity']
                if group in children:
                    children[group].discard(registration['object_id'])
                elif entity in bodies:
                    outstanding.discard(group)
        outstanding.difference_update(group for group, pending in children.items() if not pending)
        if outstanding:
            raise ToolFeedbackError('Register the reviewed generated tracking geometry for: ' + ', '.join(sorted(outstanding)))

    def inspect_track_coverage(self, hand_handle, object_handle, first, last):
        paths = self.perception.resolve(hand_handle, object_handle)
        try:
            return track_coverage(self.perception.metric_manifest(), _read(paths['hands']),
                                  _read(paths['objects']), first, last)
        except ValueError as exc:
            raise ToolFeedbackError(str(exc)) from exc

    def measure_event_motion(self, hand_handle, object_handle, object_id, side, frames, question):
        """Measure source-clock approach/carry landmarks in the object's moving frame."""
        from agent_retarget.rgbd.rgbd_contract import rigid_transform
        from scipy.spatial.transform import Rotation

        paths = self.perception.resolve(hand_handle, object_handle)
        hands, objects = _read(paths['hands']), _read(paths['objects'])
        metric = self.perception.metric_manifest()
        clock = observations.load(metric)['frames']
        if any(not 0 <= i < len(clock) for i in frames) or frames != sorted(set(frames)):
            raise ToolFeedbackError('Use increasing original source frame indices')
        if object_id not in {item['object_id'] for row in objects['frames'] for item in row['object_estimates']}:
            raise ToolFeedbackError('Select an object identity returned by perception inventory')
        try:
            track_coverage(metric, hands, objects, frames[0], frames[-1])
        except ValueError as exc:
            raise ToolFeedbackError(str(exc)) from exc
        rows = []
        for index in frames:
            t = clock[index]['source_time_s']
            matches = [estimate for estimate in objects['frames'][index]['object_estimates']
                       if estimate['object_id'] == object_id]
            hand = [estimate for estimate in hands['frames'][index]['hands']
                    if estimate['side_estimate'] == side]
            row = dict(frame_index=index, source_time_s=t, object_position_camera_m=None,
                       wrist_position_object_m=None, object_orientation_camera_xyzw=None)
            if len(matches) == 1:
                pose = rigid_transform(matches[0]['T_camera_object'])
                row.update(object_position_camera_m=pose[:3, 3].tolist(),
                           object_orientation_camera_xyzw=Rotation.from_matrix(pose[:3, :3]).as_quat().tolist())
                if (len(hand) == 1 and hand[0]['wrist_valid']
                        and hand[0].get('quality', {}).get('state') != 'optimizer_unconverged'):
                    p = np.asarray(hand[0]['joints_camera_m'][0])
                    if np.isfinite(p).all():
                        row['wrist_position_object_m'] = (pose[:3, :3].T @ (p-pose[:3, 3])).tolist()
            if rows and row['wrist_position_object_m'] is not None and rows[-1]['wrist_position_object_m'] is not None:
                previous = rows[-1]
                dt = t-previous['source_time_s']
                change = np.subtract(row['wrist_position_object_m'], previous['wrist_position_object_m'])
                row['mean_relative_wrist_speed_from_previous_sample_m_s'] = float(np.linalg.norm(change)/dt)
            rows.append(row)
        result = dict(question=question, object_id=object_id, side=side, samples=rows,
                      authority='Observed-estimate pose data. Contact, support and function need corroboration.')
        key = self._record('event_motion', dict(metric=_bind(metric), hands=_bind(paths['hands']),
                                                objects=_bind(paths['objects']), **result))
        return dict(measurement=key, **result)

    def inspect_estimates(self, hand_handle, object_handle, indices, question):
        from agent_retarget.rgbd.estimate_inspection import inspect
        paths = self.perception.resolve(hand_handle, object_handle)
        metric = self.perception.metric_manifest()
        configuration = dict(metric=_bind(metric), hands=_bind(paths['hands']), objects=_bind(paths['objects']),
                             indices=indices, question=question)
        mapping=None
        if attachment:=self.perception.plan.get('rgb_support_map'):
            from agent_retarget.rgbd.visual_support import RGBMap
            mapping=RGBMap(self.manifest,_verified(attachment))
            configuration['visual_map']=attachment
        key = self._record('pose_review', configuration)
        folder = self.root/'estimate_reviews'/key
        if (folder/'IMAGES.json').is_file() and (folder/'PROVENANCE.json').is_file():
            images = _read(folder/'IMAGES.json')
        elif folder.exists():
            raise InfrastructureToolError('The prior source projection did not finish')
        else:
            try:
                _, images = inspect(metric, paths['hands'], paths['objects'], indices, folder,**(
                    {'visual_map':mapping} if mapping is not None else {}))
            except ValueError as exc:
                raise ToolFeedbackError(str(exc)) from exc
        returned = []
        for image in images:
            path = folder/image['path']
            if digest(path) != image['sha256']:
                raise InfrastructureToolError('Source projection changed after generation')
            row = dict(image_handle=f'pose_{key}_{image["frame_index"]}', kind='prelude_source_projection',
                       frame_index=image['frame_index'], source_time_s=image['source_time_s'],
                       image_sha256=image['sha256'])
            self._publish_image(path, row)
            returned.append(row)
        return dict(review_handle=key, images=returned, roles='Green: estimated hand. Orange: object bounding box.',
                    note='Inspect received original and projected views before accepting or correcting.')

    def prepare_handoff(self, hand_handle, object_handle, active_hands, remaining, projection_reviews=(),
                        hand_completion=None, object_completion=()):
        scene_plan = self.root/'SCENE_PLAN.json'
        if not scene_plan.is_file():
            raise ToolFeedbackError('Record the scene objects, functional parts and needed support first')
        review = _read(scene_plan)
        if any(e['disposition']=='unresolved' for e in review['entities']):
            raise ToolFeedbackError('Resolve necessary scene entities before publishing a full trajectory')
        if not active_hands or len(active_hands) != len(set(active_hands)):
            raise ToolFeedbackError('Choose the acting hands from source evidence')
        metric = self.perception.metric_manifest()
        assert_same_rgb(self.manifest, metric)
        self.check_scene_assets(review, metric)
        references = self.perception.resolve(hand_handle, object_handle)
        data = {key: _bind(path) for key, path in references.items()}
        observation = Path(self.perception.plan['observation'])
        scene = self.scene_path()
        from agent_retarget.rgbd.scene_geometry import check_path
        evidence=check_path(scene)
        inputs = dict(source=self.source, metric=_bind(metric), scene=_bind(scene),
                      observation=_bind(observation), scene_plan=_bind(self.root/f'scene_{review["revision"]}.json'), **{
                          k: v for k, v in data.items() if k != 'metric_manifest'})
        inputs['scene_depth_check' if evidence.name=='DEPTH_CHECK.json' else 'scene_rgb_check']=_bind(evidence)
        assembly = self.scene_assembly()
        if self.task_card:
            inputs['source_task_card'] = _bind(_verified(self.task_card))
            from .prelude_delivery import scene_scope_coverage
            try:
                scene_scope_coverage(inputs,assembly)
            except ValueError as exc:
                raise ToolFeedbackError(str(exc)) from exc
        approval = self.root/'depth_screen'/digest(metric)/'APPROVED.json'
        if approval.is_file():
            inputs['depth_review'] = _bind(self.require_reviewed_depth())
        projection_records = []
        projection_receipts = {}
        reviewed_frames = set()
        for key in projection_reviews:
            request = self.root/f'pose_review_{key}.json'
            folder = self.root/'estimate_reviews'/key
            if not request.is_file() or not (folder/'IMAGES.json').is_file():
                raise ToolFeedbackError(f'Review {key} is unavailable. Call inspect_prelude_estimates with current hand and object handles.')
            check = _read(request)
            changed = [field for field in ('metric', 'hands', 'objects') if check[field] != inputs[field]]
            if changed:
                versions = ', '.join(f'{field} {check[field]["sha256"][:12]} → {inputs[field]["sha256"][:12]}'
                                     for field in changed)
                raise ToolFeedbackError(f'Review {key} belongs to a previous estimate ({versions}). '
                    f'Call inspect_prelude_estimates with {hand_handle} and {object_handle} at the same source frames. '
                    'Reuse already received original RGB and other reviews whose bindings still match.')
            images = _read(folder/'IMAGES.json')
            missing = sorted({f'pose_{key}_{image["frame_index"]}' for image in images} - self.received_handles)
            if missing:
                raise ToolFeedbackError(f'Review {key} is awaiting {", ".join(missing)}. '
                    'Use stage_image_catalogue and request_stage_images if needed. Reuse the existing projection and retry after receipt.')
            reviewed_frames.update(image['frame_index'] for image in images)
            projection_records.extend(_bind(path) for path in (request, folder/'IMAGES.json', folder/'RESULT.json'))
            for image in images:
                projection_records.append(_bind(_verified(dict(path=folder/image['path'], sha256=image['sha256']))))
                if self.session_root:
                    handle = f'pose_{key}_{image["frame_index"]}'
                    if handle not in self.receipt_proofs:
                        raise ToolFeedbackError(f'Image {handle} needs a successful receipt in this Prelude session. '
                                                'Request the retained image using request_stage_images.')
                    projection_receipts[handle] = dict(receipt=self.receipt_proofs[handle], image_sha256=image['sha256'])
        from .prelude_delivery import (coarse_revision_projections, hand_anchor_frames, retained_object_windows,
                                       required_projections, same_projected_frame, verify_projection_reuse)

        inherited_windows = retained_object_windows(inputs['objects'])
        # A provisional interior has no observable pose to certify. Keep its
        # actual boundary projections and the separately witnessed occlusion.
        windows = [*inherited_windows,*object_completion]
        review_baseline = self.perception.plan.get('prelude_review_baseline')
        required = (coarse_revision_projections(inputs,active_hands,windows,review_baseline,self.source_operation)
                    if review_baseline else required_projections(inputs['objects'],windows))
        if self.task_card and hand_completion is not None:
            required.update(hand_anchor_frames(inputs['hands'],active_hands))
        tail = ()
        if self.source_operation:
            from .terminal_evidence import terminal_frames

            tail = terminal_frames(self.source_operation.overview()['phases'], len(self.source_operation.clock))
        reuse = []
        current_projection = {key:inputs[key] for key in ('metric','hands','objects')}
        if camera := self.perception.plan.get('rgb_support_map'):
            current_projection['visual_map'] = camera
        if self.session_root and ((required | set(tail))-reviewed_frames):
            cache = {}
            for path in sorted(self.root.glob('pose_review_*.json')):
                request = _read(path)
                key = path.stem.removeprefix('pose_review_')
                images = self.root/'estimate_reviews'/key/'IMAGES.json'
                if not images.is_file():
                    continue
                for row in _read(images):
                    frame = row['frame_index']
                    if frame in reviewed_frames or frame not in (required | set(tail)):
                        continue
                    handle = f'pose_{key}_{frame}'
                    proof = self.receipt_proofs.get(handle)
                    provisional = sorted({window['object_id'] for window in windows
                                          if window['first_frame'] <= frame <= window['last_frame']})
                    if proof is None or not same_projected_frame(request,current_projection,frame,cache,provisional):
                        continue
                    image = dict(image_handle=handle,kind='prelude_source_projection',frame_index=frame,
                                 source_time_s=row['source_time_s'],image_sha256=row['sha256'])
                    item = dict(image=image,request=_bind(path),images=_bind(images),
                                pixels=_bind(images.parent/row['path']),receipt=proof,
                                pending_object_ids=provisional)
                    reviewed_frames.add(verify_projection_reuse(item,current_projection,self.session_root,cache,windows))
                    reuse.append(item)
        missing_repair_frames = sorted(required-reviewed_frames)
        if missing_repair_frames:
            raise ToolFeedbackError(f'Review current repaired frames or observed seams at {missing_repair_frames}. '
                                    'Earlier receipts are reusable when the actual inputs at that frame agree.')
        missing_terminal = sorted(set(tail)-reviewed_frames)
        if missing_terminal:
            raise ToolFeedbackError(f'Review the final phase at original frames {missing_terminal} with inspect_prelude_estimates. '
                                    'Use the current hand and object handles. Record any occluded or inferred relationships in remaining.')
        configuration = dict(inputs=inputs, active_hands=active_hands, remaining=remaining,
                             projection_reviews=projection_records)
        if review_baseline:
            configuration['coarse_review_baseline'] = review_baseline
        if assembly:
            configuration['fixture_assembly'] = assembly
        if object_completion:
            from .prelude_delivery import gap_evidence
            evidence_by_frame = {row['frame_index']:dict(image=row,receipt=self.receipt_proofs[handle])
                                 for handle,row in self.seen.items() if handle in self.receipt_proofs}
            try:
                gap_evidence(object_completion,evidence_by_frame)
            except ValueError as exc:
                raise ToolFeedbackError(str(exc)) from exc
            configuration['object_completion'] = list(object_completion)
            configuration['object_completion_evidence'] = {
                str(i):evidence_by_frame[i] for row in object_completion for i in row['evidence_frames']}
        if tail:
            configuration['terminal_projection_frames'] = list(tail)
        if reuse:
            configuration['projection_reuse'] = reuse
            configuration['projection_snapshot'] = current_projection
        if self.session_root:
            configuration['projection_receipts'] = projection_receipts
        if hand_completion is not None:
            if not (projection_records or reuse):
                raise ToolFeedbackError('Review source projections around the observed anchors before proposing hand completion')
            configuration['hand_completion']=hand_completion
        if self.quality_checkpoint_enabled:
            from .prelude_checkpoint import selection, verify

            quality=self.root/'CURRENT_QUALITY_CHECKPOINT.json'
            if not quality.is_file():
                raise ToolFeedbackError('Inspect and record the current Prelude quality checkpoint before assembly.')
            checkpoint=_read(quality)
            try:
                quality_record=verify(checkpoint,selection(inputs,active_hands,assembly,hand_completion,object_completion),
                                      self.session_root)
            except ValueError as exc:
                raise ToolFeedbackError(str(exc)) from exc
            configuration['quality_checkpoint']=checkpoint
        key = self._record('assembly', configuration)
        target = self.root/'tracks'/key
        receipt = target/'PRELUDE_HANDOFF.json'
        if receipt.is_file():
            verify_handoff(receipt, self.manifest)
        elif target.exists():
            raise InfrastructureToolError('A prior assembly stopped before publication; inspect the retained attempt before retrying')
        else:
            from agent_retarget.rgbd.estimated_motion import convert
            try:
                if self.quality_checkpoint_enabled:
                    target.mkdir(parents=True)
                    for name,artifact in quality_record['canonical'].items():
                        shutil.copy2(_verified(artifact),target/name)
                else:
                    convert(self.manifest, references['hands'], references['objects'], target,
                            observation, scene, seeds_path=references.get('seeds'),
                            masks_path=references.get('masks'), active_hands=active_hands,
                            metric_manifest=metric, diagnostic=False, hand_completion=hand_completion,
                            object_completion=object_completion)
            except FileNotFoundError as exc:
                dump(self.root/'ASSEMBLY_FAILURE.json', dict(attempt=key, error=str(exc)))
                raise InfrastructureToolError('A converter dependency is missing') from exc
            except ValueError as exc:
                dump(self.root/'ASSEMBLY_FAILURE.json', dict(attempt=key, error=str(exc)))
                raise ToolFeedbackError(str(exc)) from exc
            files = {name: _bind(target/name) for name in ('BUNDLE.json', 'MOTION.npz', 'GEOMETRY.npz',
                                                           'CONTEXT.json', 'WORLD_ALIGNMENT.json')}
            clock = target/'ESTIMATED_CLOCK_COMPLETION.json'
            if clock.is_file():
                files[clock.name] = _bind(clock)
            completion = target/'HAND_TARGET_COMPLETION.json'
            if completion.is_file():
                files[completion.name] = _bind(completion)
            metric_data = observations.load(metric)
            sensors = {relative_file(metric.parent, f[key]) for f in metric_data['frames'] for key in ('rgb', 'depth')}
            assets = {relative_file(metric.parent, a['mesh']) for a in metric_data['object_assets']}
            geometry = getattr(self.perception, 'geometry', None)
            if geometry:
                assets.update(Path(path) for path in geometry['hashes'])
            inputs['metric_files'] = [_bind(path) for path in sorted(sensors | assets)]
            if self.task_card:
                from .prelude_delivery import write as write_deliveries

                registrations = [_bind(path) for path in self.root.glob('metric_assets/*/REGISTRATION.json')]
                configuration['deliveries'] = write_deliveries(target,inputs,files,configuration,registrations)
            dump(receipt, dict(schema=SCHEMA, **configuration, outputs=files,
                               scope='source_estimates', physical_acceptance=False))
        dump(self.root/'CURRENT_HANDOFF.json', _bind(receipt))
        return dict(handoff=key, scope='source_estimates', remaining=remaining)

    def tools(self):
        from .prelude_depth_relations import tools as depth_relation_tools
        from .prelude_scene_scope import scope_by_id

        plan_row=PLAN_ROW if self.source_operation is not None and scope_by_id(self.source_operation.card) else obj(
            {key:value for key,value in PLAN_ROW['properties'].items() if key!='support_component_ids'})

        digest_input = dict(type='string', pattern='^[a-f0-9]{64}$')
        tools = [
            Tool('prelude_inventory', 'Read the live capabilities, provider state and evidence already received.',
                 self.inventory, obj({}), OBJECT),
            Tool('admit_prelude_supplied_rgbd', 'Export already registered complete supplied RGB-D to the metric frontend contract without running a provider.',
                 self.admit_supplied_rgbd, obj({}), OBJECT),
            Tool('inspect_prelude_depth_window', 'Measure per-frame valid coverage and adjacent-grid changes. Inspect ambiguous windows before deciding what to repair.',
                 self.inspect_depth_window, obj(dict(first=dict(type='integer'), last=dict(type='integer'))), OBJECT),
            Tool('inspect_prelude_metric_frames', 'Request current registered RGB-D evidence for a precise source-time question.',
                 self.inspect_metric_frames, obj(dict(indices=dict(type='array', minItems=1, maxItems=8, items=dict(type='integer')), question=TEXT)), OBJECT),
            Tool('inspect_prelude_depth_regions',
                 'Compare enlarged RGB, local metric depth and depth edges. Measure relative depths between labelled visible surface patches at specified source frames.',
                 self.inspect_depth_regions, obj(dict(requests=dict(type='array',minItems=1,maxItems=8,items=obj(dict(
                     frame_index=dict(type='integer',minimum=0),box_xyxy=CROP['properties']['box_xyxy'],
                     patches=dict(type='array',maxItems=5,items=obj(dict(label=TEXT,box_xyxy=CROP['properties']['box_xyxy'])))))),
                     question=TEXT)), OBJECT),
            Tool('screen_prelude_depth', 'Audit the full clock of the current registered depth and rank frames that may need actual observation.',
                 self.screen_depth, obj({}), OBJECT),
            Tool('approve_prelude_depth', 'Approve the current RGB-D version after inspecting evidence at three or more source times. Explain the action windows, time continuity and suitability for the next tools.',
                 self.approve_depth, obj(dict(frame_indices=dict(type='array', minItems=2, maxItems=24,
                    uniqueItems=True, items=dict(type='integer', minimum=0)), assessment=TEXT)), OBJECT),
            Tool('record_prelude_scene', 'Record the reviewed physical scene scope: tracked targets, independent passive props (no trajectory), fixed supports/fixtures/obstacles, and relevant parts. Cite received source frames. For a support, supply its actual selected scene component IDs after fitting; use an empty list before fitting or for non-support assets. Update the plan with the selected IDs before handoff.',
                 self.record_scene_plan, obj(dict(entities=dict(type='array', items=plan_row, minItems=1))), OBJECT),
            Tool('prepare_prelude_asset_brief', 'Supplement native USDCraft Generation for one entity. First select a full-subject region; full source context is always supplied. Trace meaningful reference-object/support outlines and target part outlines on received original frames; give missing/uncertain references explicitly. Host attaches current attributed calibration and visible depth samples. Native USDCraft decides authoring, iteration and checks.', 
                 self.prepare_asset_brief, obj(dict(entity=TEXT, crops=dict(type='array', items=CROP, minItems=1, maxItems=6),
                     reference_outlines=dict(type='array',items=ASSET_OUTLINE,maxItems=12),scale_limitations=TEXT)), OBJECT),
            Tool('fit_prelude_support', 'Fit task-relevant finite measured support patches and prepare projections for review.',
                 self.fit_support, obj(dict(patches=dict(type='array', items=SURFACE, minItems=1, maxItems=4), reason=TEXT)), OBJECT),
            Tool('fit_prelude_support_solid', 'Fit a bounded support solid from an observed face and edge. Hidden thickness remains an explicit prior.',
                 self.fit_solid_support, obj(dict(regions=dict(type='array', items=REGION, minItems=1, maxItems=8),
                    top_edges=dict(type='array', items=EDGE, minItems=1, maxItems=8),
                    hidden_depth_ratio=dict(type='number', minimum=.1, maximum=4), reason=TEXT)), OBJECT),
            Tool('select_prelude_support', 'Select the measured support candidate after receiving its projections and checking visible boundaries.',
                 self.select_support, obj(dict(candidate=dict(type='string',pattern='^[a-f0-9]{64}$'), reason=TEXT)), OBJECT),
            Tool('inspect_prelude_track_coverage', 'Locate missing/ambiguous hands and missing object tracks on a source interval.',
                 self.inspect_track_coverage, obj(dict(hand_handle=TEXT, object_handle=TEXT, first=dict(type='integer'),
                      last=dict(type='integer'))), OBJECT),
            Tool('measure_prelude_event_motion', 'Measure approach and co-motion samples using the source clock and object frame.',
                 self.measure_event_motion, obj(dict(hand_handle=TEXT, object_handle=TEXT, object_id=TEXT,
                    side=dict(enum=['left','right']), frames=dict(type='array', items=dict(type='integer', minimum=0),
                        minItems=2, maxItems=12, uniqueItems=True), question=TEXT)), OBJECT),
            Tool('inspect_prelude_estimates', 'Compare actual projected hand landmarks and object bounds with original RGB at specific event frames.',
                 self.inspect_estimates, obj(dict(hand_handle=TEXT, object_handle=TEXT, question=TEXT,
                     indices=dict(type='array', items=dict(type='integer', minimum=0), minItems=1, maxItems=8,
                                  uniqueItems=True))), OBJECT),
            Tool('assemble_prelude_handoff', 'Assemble the reviewed full-clock source trajectory. For named hand coverage gaps with reviewed observed anchors, optionally propose attributed interpolation by supplying hand_completion. Preserve the missing intervals in remaining so the native reference work can review the constructed targets.',
                 self.prepare_handoff, obj(dict(hand_handle=TEXT, object_handle=TEXT,
                      active_hands=dict(type='array', items=dict(enum=['left','right']), minItems=1),
                      remaining=dict(type='array', items=TEXT),
                      projection_reviews=dict(type='array', items=digest_input, uniqueItems=True,
                                              minItems=1, maxItems=8))), OBJECT)]
        assembly=next(tool for tool in tools if tool.name=='assemble_prelude_handoff')
        assembly.arguments['properties']['hand_completion']=dict(anyOf=[dict(type='null'), obj(dict(
            interpolation=dict(enum=['linear','pchip']),outside_observed_span=dict(const='hold_nearest_observed'),reason=TEXT))])
        index = dict(type='integer',minimum=0)
        assembly.arguments['properties']['object_completion'] = dict(type='array',items=obj(dict(
            object_id=TEXT,first_frame=index,last_frame=index,confidence=dict(const='low'),reason=TEXT,
            anchors=dict(type='array',items=index,minItems=1,maxItems=2,uniqueItems=True),
            evidence_frames=dict(type='array',items=index,minItems=2,uniqueItems=True))))
        if self.generation is not None:
            tools.extend([
                Tool('generate_prelude_asset', 'Run the configured USDCraft Generation and compile worker for an observed brief.',
                     self.generate_asset, obj(dict(asset_brief=digest_input)), OBJECT),
                Tool('use_prelude_generated_asset', 'Bind the reviewed compiled tracking mesh to a new, same-RGB-D version.',
                     self.use_generated_asset, obj(dict(candidate=digest_input, object_id=TEXT, review=TEXT)), OBJECT),
                Tool('start_prelude_asset_generation', 'Start generation for a checked asset brief and return a job handle. Continue independent source or depth checks while it runs.',
                     self.start_asset_generation, obj(dict(asset_brief=digest_input)), OBJECT),
                Tool('poll_prelude_asset_generation', 'Read this job by handle. A complete result makes its preview available for the usual receipt and review checks. Use wait_s only when all remaining work depends on this result.',
                     self.poll_asset_generation, obj(dict(job_handle=digest_input)), OBJECT),
            ])
            tools[-1].arguments['properties']['wait_s'] = dict(type='number', minimum=0, maximum=30)
        if callable(getattr(self.generation, 'render_asset', None)):
            tools.append(Tool('inspect_prelude_asset_view', 'Request a different angle on the exact compiled Generation candidate.',
                self.inspect_generated_asset, obj(dict(asset_candidate=digest_input, question=TEXT,
                    azimuth=dict(type='number', minimum=-360, maximum=360),
                    elevation=dict(type='number', minimum=-90, maximum=90))), OBJECT))
        tools.extend(depth_relation_tools(self))
        predeclared_repeats=len(self.depth_repeats)>=2
        moge3=self.perception.providers.get('moge',{}).get('model_version')==3
        def depth_edit_schema(**extra):
            schema=obj(dict(frame_index=dict(type='integer',minimum=0),box_xyxy=CROP['properties']['box_xyxy'],
                            reason=TEXT,**extra))
            schema['properties']['phase_id']=dict(type=['string','null'],minLength=1)
            return schema
        if predeclared_repeats:
            tools.append(Tool('refine_prelude_depth', 'Propose a local correction using two repeats of the same RGB. '
                     'Use phase_id to bind the patch to a reviewed operation node.',self.refine_depth,
                     depth_edit_schema(repeats=dict(type='array',items=dict(enum=list(self.depth_repeats)),
                                                    minItems=2,maxItems=2,uniqueItems=True)),OBJECT))
        if moge3:
            tools.append(Tool('probe_prelude_moge_depth',
                'Compute two MoGe-3 re-estimates on one previously received RGB-D frame. Create a bounded local candidate only where both agree and preserve geometry boundaries.',
                self.probe_depth,depth_edit_schema(),OBJECT))
        if predeclared_repeats or moge3:
            use_schema=obj(dict(candidate=digest_input,explanation=TEXT))
            use_schema['properties']['relation_comparison']=dict(digest_input,type=['string','null'])
            tools.extend([
                Tool('use_prelude_depth', 'Adopt a depth revision after reviewing received before/after views. '
                     'Pass the exact relation_comparison receipt when using joint hand–object depth evidence.',
                     self.use_depth,use_schema,OBJECT),
                Tool('restore_prelude_depth', 'Restore the immediately previous registered depth if the selected revision regresses source or downstream evidence.',
                     self.restore_depth,obj(dict(candidate=digest_input,reason=TEXT)),OBJECT),
            ])
        return tools


def verify_handoff(path, manifest):
    result = _read(path)
    if result.get('schema') != SCHEMA or result.get('scope') != 'source_estimates':
        raise ValueError('Use a declared Prelude source estimate handoff')
    for key, record in result['inputs'].items():
        if key == 'metric_files':
            for item in record:
                _verified(item)
        else:
            _verified(record)
    for record in result['outputs'].values():
        _verified(record)
    for record in result['projection_reviews']:
        _verified(record)
    if 'projection_receipts' in result:
        from .image_delivery import verify_received_images

        scope = (Path(path).resolve().parents[3]/'session').resolve()
        projection_receipts = result['projection_receipts']
        images = {f'pose_{Path(record["path"]).parent.name}_{image["frame_index"]}': image['sha256']
                  for record in result['projection_reviews'] if Path(record['path']).name == 'IMAGES.json'
                  for image in _read(record['path'])}
        if set(images) != set(projection_receipts):
            raise ValueError('Projection receipts do not cover the reviewed images. Reassemble the current Prelude handoff.')
        verified_requests = {}
        for handle, proof in projection_receipts.items():
            receipt = _verified(proof['receipt']).resolve()
            if not receipt.is_relative_to(scope):
                raise ValueError(f'Projection {handle} was received by another stage. Request it in the current Prelude session.')
            if receipt not in verified_requests:
                verified_requests[receipt] = {row['image_handle']: row['image_sha256']
                                              for row in verify_received_images(receipt)}
            if images[handle] != proof['image_sha256'] or verified_requests[receipt].get(handle) != images[handle]:
                raise ValueError(f'Projection {handle} differs from the received pixels. Recheck the current estimates.')
    if result['inputs']['source'] != _bind(manifest):
        raise ValueError('Prelude handoff belongs to another source')
    reused_frames = set()
    if keep := result.get('projection_reuse'):
        from .prelude_delivery import retained_object_windows, verify_projection_reuse

        current = result['projection_snapshot']
        if any(result['inputs'][key]!=current[key] for key in ('metric','hands','objects')):
            raise ValueError('Reused image snapshot differs from the delivered trajectories')
        if current.get('visual_map'):
            _verified(current['visual_map'])
        cache = {}
        windows = [*retained_object_windows(result['inputs']['objects']),*result.get('object_completion',[])]
        reused_frames = {verify_projection_reuse(entry,current,(Path(path).resolve().parents[3]/'session').resolve(),cache,windows)
                         for entry in keep}
    if windows := result.get('object_completion'):
        from .image_delivery import verify_received_images
        from .prelude_delivery import gap_evidence

        evidence = {}
        for index, proof in result['object_completion_evidence'].items():
            row = proof['image']
            receipt = _verified(proof['receipt']).resolve()
            if (row.get('frame_index') != int(index) or not row['image_handle'].startswith('image_')
                    or not receipt.is_relative_to((Path(path).resolve().parents[3]/'session').resolve())
                    or row not in verify_received_images(receipt)):
                raise ValueError('Occlusion evidence needs the same Prelude source and actual image receipt')
            evidence[int(index)] = row
        gap_evidence(windows,evidence)
    if result['inputs'].get('source_task_card'):
        from .prelude_semantics import verify_task_card

        verify_task_card(_verified(result['inputs']['source_task_card']), manifest)
        if 'terminal_projection_frames' in result:
            from .prelude_semantic_handoff import SourceOperation
            from .terminal_evidence import terminal_frames

            operation = SourceOperation(result['inputs']['source_task_card'],manifest)
            anchors = terminal_frames(operation.overview()['phases'],len(operation.clock))
            covered = {image['frame_index'] for entry in result['projection_reviews']
                       if Path(entry['path']).name == 'IMAGES.json'
                       for image in _read(entry['path'])}
            if result['terminal_projection_frames'] != list(anchors) or not set(anchors) <= covered|reused_frames:
                raise ValueError('The Prelude terminal phase needs its current received projections.')
    if checkpoint:=result.get('quality_checkpoint'):
        from .prelude_checkpoint import selection, verify

        current=selection(result['inputs'],result['active_hands'],result.get('fixture_assembly'),
                          result.get('hand_completion'),result.get('object_completion',[]))
        quality=verify(checkpoint,current,Path(path).resolve().parents[3]/'session')
        if any(result['outputs'].get(name,{}).get('sha256')!=value['sha256']
               for name,value in quality['canonical'].items()):
            raise ValueError('Published Prelude outputs differ from the exact coarse arrays reviewed at the checkpoint')
    assert_same_rgb(manifest, result['inputs']['metric']['path'])
    bundle = _read(result['outputs']['BUNDLE.json']['path'])
    for path, signature in bundle['input_sha256'].items():
        _verified(dict(path=path, sha256=signature))
    for field, key in (
        ('source_manifest', 'source'), ('metric_manifest', 'metric'),
        ('observed_scene', 'scene'), ('observation', 'observation'),
        ('hand_reference', 'hands'), ('object_reference', 'objects'),
    ):
        if Path(bundle[field]).resolve() != Path(result['inputs'][key]['path']):
            raise ValueError('Prelude bundle and handoff inputs differ')
    if bundle['active_hands'] != result['active_hands'] or bundle.get('diagnostic_candidate') is not False:
        raise ValueError('Prelude handoff changed the acting hands or admitted a diagnostic bundle')
    if bundle.get('provisional_object_windows', []) != result.get('object_completion', []):
        raise ValueError('Handoff changed the object occlusion windows used by the coarse bundle')
    if 'deliveries' in result:
        from .prelude_delivery import (coarse_revision_projections, hand_anchor_frames, required_projections, retained_object_windows,
                                       verify as verify_deliveries)

        objects = result['inputs']['objects']
        windows = [*retained_object_windows(objects),*result.get('object_completion',[])]
        if baseline := result.get('coarse_review_baseline'):
            from .prelude_semantic_handoff import SourceOperation

            if 'projection_receipts' not in result:
                raise ValueError('A retained coarse revision requires received same-frame projections')
            operation = SourceOperation(result['inputs']['source_task_card'],manifest)
            required = coarse_revision_projections(result['inputs'],result['active_hands'],windows,baseline,operation)
        else:
            required = required_projections(objects,windows)
        if result.get('hand_completion'):
            required.update(hand_anchor_frames(result['inputs']['hands'],result['active_hands']))
        directly_reviewed = {image['frame_index'] for entry in result['projection_reviews']
                             if Path(entry['path']).name == 'IMAGES.json' for image in _read(entry['path'])}
        if not required <= directly_reviewed | reused_frames:
            raise ValueError('Published trajectory is missing retained evidence for observable repair seams')
        verify_deliveries(result)
    return result


def load_reference_handoff(plan):
    """Import one exact Prelude handoff into the existing estimated route."""
    entry = plan['prelude_handoff']
    if set(entry) != {'path', 'sha256'}:
        raise ValueError('Bind the Prelude handoff path and hash')
    if any(plan.get(key) for key in ('provided_source', 'direct_source', 'given_initialized_bundle',
                                      'prepared_input', 'perception')):
        raise ValueError('Choose one source authority for the reference plan')
    result = verify_handoff(_verified(entry), plan['manifest'])
    if not (result['projection_reviews'] or result.get('projection_reuse')):
        raise ValueError('A reference handoff requires the current source projection review')
    aliases = {'observation': 'observation', 'metric': 'metric_manifest', 'hands': 'hands',
               'objects': 'objects', 'seeds': 'seeds', 'masks': 'masks'}
    derived = dict(plan, input_sha256=dict(plan['input_sha256']))
    records = result['inputs']
    if card:=records.get('source_task_card'):
        if plan.get('source_task_card') and plan['source_task_card']!=card:
            raise ValueError('Reference plan pins a different source operation than the Prelude handoff')
        derived['source_task_card']=card
        if not derived.get('prompt'):
            derived['prompt']=_read(_verified(card))['card']['activity']['statement']
    for key, field in aliases.items():
        expected = records.get(key)
        if plan.get(field) and (not expected or Path(plan[field]).resolve() != Path(expected['path'])):
            raise ValueError(f'Prelude handoff conflicts with the reference plan {field}')
        if expected:
            derived[field] = expected['path']
    scene = records['scene']['path']
    derived['scenes'] = list(dict.fromkeys([scene, *plan.get('scenes', [])]))
    if assembly := result.get('fixture_assembly'):
        if plan.get('prelude_scene_assembly',assembly) != assembly:
            raise ValueError('Reference plan pins another fixture assembly')
        derived['prelude_scene_assembly'] = assembly
    files = [entry, *result['outputs'].values(), *records['metric_files'], *result['projection_reviews'],
             *(record for key, record in records.items() if key != 'metric_files')]
    if checkpoint:=result.get('quality_checkpoint'):
        derived['prelude_quality_checkpoint']=checkpoint
        files.append(checkpoint)
    for record in [*files,*result.get('deliveries',{}).values()]:
        path = str(Path(record['path']).resolve())
        current = derived['input_sha256'].setdefault(path, record['sha256'])
        if current != record['sha256']:
            raise ValueError('Prelude and reference plan pin different versions of a shared artifact')
    if revision := plan.get('prelude_scene_operation_revision'):
        from .prelude_semantics import verify_task_card
        from agent_retarget.rgbd.scene_geometry import validate_scene

        path = _verified(revision)
        change = _read(path)
        if (change.get('supersedes') != {key: records[key] for key in ('source_task_card', 'scene')}
                or change.get('source') != records['source']):
            raise ValueError('Scene and operation revision must bind their exact Prelude parents')
        task_card = _verified(change['source_task_card'])
        revised_scene = _verified(change['scene'])
        verify_task_card(task_card, plan['manifest'])
        old_scene = validate_scene(scene)
        new_scene = validate_scene(revised_scene)
        if any(old_scene.get(key) != new_scene.get(key) for key in (
                'camera_trajectory', 'camera_source_manifest', 'source_frames', 'T_world_camera_estimated')):
            raise ValueError('A retained coarse trajectory requires the unchanged source clock and world frame')
        derived['source_task_card'] = change['source_task_card']
        derived['scenes'] = [str(revised_scene), *[p for p in derived['scenes'] if p != scene]]
        derived['prompt'] = _read(task_card)['card']['activity']['statement']
        for binding in (revision, change['source_task_card'], change['scene']):
            derived['input_sha256'][str(Path(binding['path']).resolve())] = binding['sha256']
    return derived, result


def _reuse_provided_source(plan, output):
    from agent_retarget.retarget.stage_source import bind_provided, read_intent

    if any(plan.get(key) for key in ('hands', 'objects', 'given_initialized_bundle', 'prelude_handoff')):
        raise ValueError('Select one explicit provided-source authority. Mixed field inputs require their existing adapter.')
    manifest = plan['manifest']
    source = bind_provided(plan['provided_source'], output/'source', manifest,
                           camera_handoff=plan.get('calibrated_camera_handoff'), publish_camera=True)
    intent = plan.get('observation')
    if intent and source.record.get('calibrated_camera_handoff'):
        from agent_retarget.retarget.stage_source import INTENT, load as load_stage_source
        retained = _read(intent)
        if retained.get('schema') == INTENT and retained['source_receipt_sha256'] != digest(source.bundle/'SOURCE.json'):
            original = load_stage_source(retained['source_receipt'])
            read_intent(manifest, intent, provided_source=original.bundle)
            camera = _read(source.record['calibrated_camera_handoff']['path'])
            allowed = {*camera['input_sha256'], source.record['calibrated_camera_handoff']['path']}
            before, after = original.record, source.record
            def canonical_inputs(record):
                result = {}
                for name, expected in record['input_sha256'].items():
                    path = str(Path(name).resolve(strict=True))
                    if path in result and result[path] != expected:
                        raise ValueError('Alias has inconsistent content in the received source')
                    result[path] = expected
                return result
            prior_inputs, new_inputs = canonical_inputs(before), canonical_inputs(after)
            allowed = {str(Path(name).resolve(strict=True)) for name in allowed}
            if (before['provider'] != after['provider'] or before['active_hands'] != after['active_hands']
                    or Path(before['scene']).resolve(strict=True) != Path(after['scene']).resolve(strict=True) or before['object_ids'] != after['object_ids']
                    or any(new_inputs.get(path) != sha for path, sha in prior_inputs.items())
                    or not set(new_inputs).difference(prior_inputs) <= allowed):
                raise ValueError('Prior provided intent names different data outside the new calibrated camera interface')
            previous = intent
            intent = source.bind_intent(output/'SOURCE_INTENT.json')
            if _read(intent)['value'] != retained['value']:
                raise ValueError('Camera descriptor changed the prior source semantics')
            dump(output/'CAMERA_INTENT_REBIND.json', dict(prior_intent=_bind(previous), intent=_bind(intent),
                calibrated_camera=source.record['calibrated_camera_handoff']))
    if not intent:
        intent = source.bind_intent(output/'SOURCE_INTENT.json')
    semantics = read_intent(manifest, intent, provided_source=source.bundle)
    reference_plan = dict(plan, observation=str(intent),
                          input_sha256={**plan.get('input_sha256', {}), **semantics['evidence_input_sha256']})
    if camera := source.record.get('calibrated_camera_handoff'):
        reference_plan['calibrated_camera_handoff'] = camera
    if plan.get('source_task_card') and str(source.dataset).lower() == 'oakink2':
        from .provided_scene_quality import publish
        order = publish(plan, source, source.record.get('calibrated_camera_handoff'), output)
        if reference_plan.get('scene_completion', {}).get('usdcraft_generation'):
            reference_plan['scene_completion'] = dict(reference_plan['scene_completion'], scene_work_orders_v1=True)
        reference_plan['source_scene_quality'] = order
        reference_plan['input_sha256'][order['path']] = order['sha256']
        reference_plan.setdefault('scene_review', {'max_rounds': 4})
    reference = output/'REFERENCE_PLAN.json'
    dump(reference, reference_plan)
    result = dict(status='prelude_provided_ready', source=_bind(source.bundle/'SOURCE.json'),
                  reference_plan=_bind(reference), semantics=semantics['intent_kind'],
                  notes='Preserve provided fields and task scope. Observe missing visual aspects only where needed.',
                  physical_acceptance=False, model_calls=0)
    if task_card:=plan.get('source_task_card'):
        result['source_task_card']=task_card
        attempts=sorted(output.glob('source_semantics*/transport/*/RESPONSE.json'))
        result['semantic_responses']=[_bind(path) for path in attempts]
        result['model_calls']=len(attempts)
    dump(output/'RESULT.json', result)
    return result


def configure_default_depth(plan, config_path):
    """Select MoGe-3 for new single-stream estimates, including old DA3 templates."""
    from .perception import bind_provider
    perception=plan['perception']
    providers=perception['providers']
    estimator=plan.get('prelude_depth_estimator')
    if estimator not in (None,'moge3','da3'):
        raise ValueError('Select moge3 or da3 as the Prelude depth estimator')
    if plan.get('metric_manifest') or plan.get('calibrated_observation_binding'):
        return
    source=observations.load(plan['manifest'])
    camera=source['camera']
    if all(observations.depth_info(source,i) is not None and
           ('intrinsics' in f or 'intrinsics' in camera) for i,f in enumerate(source['frames'])):
        return
    if estimator=='da3':
        if 'da3' not in providers or 'moge' in providers:
            raise ValueError('Explicit DA3 requires a single bound DA3 provider')
        return
    moge=providers.get('moge')
    if not moge or moge.get('model_version')!=3:
        if not config_path:
            if estimator=='moge3':
                raise ValueError('Bind MoGe-3 or set DEX_PRELUDE_MOGE3_CONFIG before estimating depth')
            return
        config=_read(config_path)
        if config.get('model_version')!=3:
            raise ValueError('The Prelude default requires a bound MoGe-3 checkpoint')
        moge=bind_provider('moge',**config)
    max_calls=perception['max_calls']
    plan['perception']=dict(
        providers={**{name: provider for name,provider in providers.items() if name!='da3'},'moge':moge},
        max_calls={**{name: limit for name,limit in max_calls.items() if name!='da3'},
                   'moge':max_calls.get('moge',1)})


def run(plan, output, *, scene_provider=None, generation=None, additional_tools=(), max_rounds=16,
        observation_rounds=8, program_wall_s=60, resume=False, field_providers=None, field_review=None, semantics_only=False, on_scene_scan=None):
    """Create an independent role using the host's authorized provider plan."""
    from agent_retarget.retarget.stage_source import read_intent
    from .perception import PerceptionTools

    root = Path(output).resolve()
    if 'field_preparation' in plan:
        from .prelude_fields import prepare_fields
        if field_providers is None:
            raise ValueError('Field preparation requires explicit host providers')
        fields = plan['field_preparation']
        if set(fields) != {'inputs', 'agent_decision', 'requirements'}:
            raise ValueError('Expected a bound Prelude decision and explicit input field requirements')
        for path, signature in plan.get('input_sha256', {}).items():
            _verified(dict(path=path, sha256=signature))
        inputs = dict(fields['inputs'])
        if plan.get('source_task_card'):
            from .prelude_semantics import verify_task_card

            path = _verified(plan['source_task_card'])
            verify_task_card(path, plan['manifest'])
            inputs['source_task_card'] = path
        return prepare_fields(output=root, source=plan['manifest'], fields=inputs,
            providers=field_providers, plan=_read(_verified(fields['agent_decision'])),
            required=fields['requirements'], review=field_review, resume=resume)
    root.mkdir(parents=True, exist_ok=resume)
    plan = dict(plan)
    for path, signature in plan.get('input_sha256', {}).items():
        _verified(dict(path=path, sha256=signature))
    manifest = Path(plan['manifest']).resolve()
    task_binding = plan.get('source_task_card')
    live = os.environ.get('DEX_RUA_LIVE_RUNTIME') == '1'
    responses = live and os.environ.get('DEX_RUA_MODEL_TRANSPORT') == 'responses'
    reusable_descriptions = {}
    descriptor=None
    preparation = plan.get('provided_source',{}).get('annotated_preparation')
    if plan.get('oakink2_raw'):
        preparation = _verified(plan['oakink2_raw'])
    if (live or semantics_only) and preparation:
        descriptor=_read(preparation)
        preview=descriptor.get('original_inputs',{}).get('REMOTE_RGB_RECEIPT.json')
        if preview and _read(preview).get('visual_preview_only') is True:
            diagnostic_manifest=Path(preview).resolve().parent/'INPUT.json'
            if diagnostic_manifest.is_file() and digest(diagnostic_manifest)==digest(manifest):
                raise ValueError('The smoke preview omits original action windows. Bind source-clock RGB for full Prelude semantics.')
        meshes = descriptor.get('meshes', {})
        for asset_path in meshes.values():
            _verified(dict(path=asset_path, sha256=descriptor['input_sha256'][asset_path]))
        plan['prelude_reusable_entity_ids'] = sorted(set(plan.get('prelude_reusable_entity_ids', ())) | meshes.keys())
        context_path = descriptor['context']
        source_objects = _read(_verified(dict(path=context_path,sha256=descriptor['input_sha256'][context_path]))).get('objects', {})
        reusable_descriptions = {uid: source_objects[uid]['description']['obj_name'] for uid in meshes
                                 if isinstance(source_objects.get(uid, {}).get('description', {}).get('obj_name'), str)}
    profile = plan.get('prelude_semantic_profile') or os.environ.get('DEX_RUA_CODEX_PROFILE')
    revision = plan.get('prelude_semantic_verification_revision')
    if revision and (not task_binding or not (profile or responses) or 'frames' not in _read(manifest)):
        raise ValueError('Verification revision needs the reviewed source card, source RGB, and an author/reviewer route')
    if (revision or not task_binding) and (profile or responses) and 'frames' in _read(manifest):
        from functools import partial
        from .prelude_semantics import run as run_semantics

        if responses:
            if profile:
                raise ValueError('Prelude semantics must use the configured live Responses transport')
            from agent_retarget.astra_client import infer as semantic_infer
        else:
            from agent_retarget.codex_prelude_transport import infer
            semantic_infer=partial(infer,profile)
        attempts = [root/'source_semantics', *sorted(root.glob('source_semantics_retry_*'))]
        stage = attempts[-1]
        prior_stage = stage if stage.is_dir() and plan.get('oakink2_raw') else None
        path = stage/'TASK_CARD.json'
        if not (resume and path.is_file()):
            if resume and stage.exists():
                stage = root/f'source_semantics_retry_{len(attempts):02d}'
                path = stage/'TASK_CARD.json'
            run_semantics(manifest,stage,infer=semantic_infer,responses_transport=responses,
                          rotation=plan.get('source_rgb_rotation_clockwise',0),
                          reviewed_source=_verified(task_binding) if revision else None,
                          revise_reviewed=bool(revision),verification_revision=revision,
                          task_request=_read(_verified(revision))['reason'] if revision else _read(manifest).get('prompt',''),
                          reusable_entities=plan.get('prelude_reusable_entity_ids',()),
                          reusable_descriptions=reusable_descriptions,source_object_descriptor=descriptor,
                          same_source_prior_card=plan.get('same_source_prior_card'),
                          continuation=plan.get('prelude_semantic_continuation'),
                          prior_drafts=(prior_stage if resume and prior_stage is not None and ((prior_stage/'NEEDS_EVIDENCE.json').is_file()
                                        or (prior_stage/'01_scan.json').is_file())
                                        else plan.get('prelude_semantic_prior_drafts')),
                          adaptive_revisions=bool(plan.get('oakink2_raw')),on_scene_scan=on_scene_scan,
                          durable_transport=True,
                          transport_timeout_s=plan.get('prelude_semantic_timeout_s'),
                          review_rounds=plan.get('prelude_semantic_review_rounds',4))
        if revision:
            sealed = _read(path)
            author = _read(_verified(sealed['receipts'][-2]))
            if (author.get('verification_scope',{}).get('request') != revision
                    or author['verification_scope']['parent']['sha256'] != task_binding['sha256']):
                raise ValueError('The retained verification revision belongs to another request or parent')
            plan.pop('prelude_semantic_verification_revision')
        task_binding = _bind(path)
    if task_binding:
        from .prelude_semantics import verify_task_card

        packet = verify_task_card(_verified(task_binding), manifest)
        plan['source_task_card'] = task_binding
    if semantics_only:
        if not task_binding:
            raise ValueError('Raw scene preparation requires the reviewed source overview and phase nodes')
        return task_binding
    if plan.get('provided_source'):
        if live and not task_binding:
            raise ValueError('Live strong inputs require reviewed source semantics before publication')
        if live and not (plan.get('scene_review') or plan.get('scene_completion')):
            plan['scene_review']={'max_rounds':4}
        if resume:
            raise ValueError('Provided-source preparation is an immutable input binding')
        return _reuse_provided_source(plan, root)
    plan.setdefault('perception', dict(providers={}, max_calls={}))
    plan['prelude_orientation_check']=True
    if 'foundationpose' in plan['perception']['providers']:
        # The numerical recovery worker may include multiple inference
        # providers while the generated program is waiting on its RPC.
        program_wall_s=max(program_wall_s,900)
    policy_snapshot=root/'perception/POLICY.json'
    if resume and policy_snapshot.is_file():
        # Preserve the exact default selected for an existing run across deployment changes.
        prior=_read(policy_snapshot)
        configured=dict(plan['perception'])
        depth=('moge','da3')
        for key in ('providers','max_calls'):
            configured[key]={**{name:value for name,value in configured[key].items() if name not in depth},
                             **{name:prior[key][name] for name in depth if name in prior[key]}}
        if 'sam3d' in prior['providers'] and 'sam3d' not in configured['providers']:
            configured['providers']['sam3d']=prior['providers']['sam3d']
            configured['max_calls']['sam3d']=prior['max_calls']['sam3d']
        plan['perception']=configured
    else:
        installed=Path(__file__).resolve().parents[3]/'configs/prelude_moge3.json'
        configure_default_depth(plan,os.environ.get('DEX_PRELUDE_MOGE3_CONFIG') or
                                (installed if installed.is_file() else None))
        settings=Path(__file__).resolve().parents[3]/'configs/prelude_sam3d.json'
        sam3d=os.environ.get('DEX_PRELUDE_SAM3D_CONFIG') or (settings if settings.is_file() else None)
        configured=plan['perception']
        if sam3d and 'foundationpose' in configured['providers'] and 'sam3d' not in configured['providers']:
            from .perception import bind_provider
            plan['perception']=dict(providers={**configured['providers'],'sam3d':bind_provider('sam3d',**_read(sam3d))},
                                    max_calls={**configured['max_calls'],'sam3d':3})
    if plan.get('usdcraft_generation'):
        if generation is not None:
            raise ValueError('Configure one USDCraft Generation worker')
        from .prelude_usdcraft import USDCraftGeneration
        generation = USDCraftGeneration(**plan.pop('usdcraft_generation'))
        program_wall_s = max(program_wall_s, 2*generation.timeout_s+60)
    policy_path = Path(__file__).resolve().parents[3]/'library/rua1/prelude/AGENT.md'
    policy = policy_path.read_text()
    method_path = policy_path.parents[2]/'skills/prepare-rua1-source/SKILL.md'
    method = method_path.read_text()
    prompt=_read(manifest).get('prompt') or (packet['card']['activity']['statement'] if task_binding else None)
    if not plan.get('observation'):
        semantic = root/'semantic/session/SESSION.json'
        if not (resume and semantic.is_file() and _read(semantic)['status'] == 'stage_complete'):
            initial = observe(manifest, root/'semantic', prompt=prompt, max_rounds=observation_rounds,
                              **({'reviewed_operation':task_binding} if task_binding else {}),
                              additional_context=dict(prelude_policy=policy, prelude_method=method),
                              resume=resume and semantic.is_file())
            if initial['status'] != 'stage_complete':
                return initial
        plan['observation'] = str(semantic)
    observation = read_intent(manifest, plan['observation'])
    session_root = root/'session'
    _current = None

    def model_request():
        if _current is None:
            raise ToolFeedbackError('A successful model response must receive the source image first')
        return _current

    continuing = resume and (session_root/'SESSION.json').is_file()
    perception = PerceptionTools(plan, root/'perception', model_request, resume=continuing)
    reader = ObservationTools(manifest, root/'observation', prompt=prompt,max_queries=16,max_frames=96,resume=continuing)
    if extension := plan.get('source_observation_budget_extension'):
        reader.extend_budget(**extension)
    state = Prelude(manifest, root/'journal', perception, scene_provider, generation=generation,
                    depth_repeats=plan.get('prelude_depth_repeats'), task_card=task_binding)
    state.session_root = session_root.resolve()
    state.quality_checkpoint_enabled=bool(task_binding and (not continuing or any(
        row['name']=='record_prelude_checkpoint' for row in _read(session_root/'TOOLS.json'))))
    if not continuing and perception.geometry is None:
        data=perception.data
        if all((d:=observations.depth_info(data,i)) is not None and d['source']=='measured'
               and ('intrinsics' in f or 'intrinsics' in data['camera'])
               for i,f in enumerate(data['frames'])):
            state.admit_supplied_rgbd()

    def received(records):
        nonlocal _current
        calls = sorted(session_root.glob('round_*/model/input.json'),
                       key=lambda path: int(path.parents[1].name.split('_')[1]))
        _current = calls[-1]
        state.receive(records)
        dump(_current.parent/'PRELUDE_IMAGE_RECEIPT.json', dict(model_input=_bind(_current), records=records))

    if continuing:
        for receipt in sorted(session_root.glob('round_*/model/PRELUDE_IMAGE_RECEIPT.json')):
            evidence = _read(receipt)
            _current = _verified(evidence['model_input'])
            state.receive(evidence['records'])
            host_receipt = receipt.with_name('RECEIVED_IMAGES.json')
            if host_receipt.is_file():
                state.receive_proof(evidence['records'], host_receipt.resolve())

    def image_records():
        return reader.image_records() + [entry['record'] for entry in perception.images]

    def image_paths(handles):
        original = {row['image_handle'] for row in reader.image_records()}
        provider = {row['record']['image_handle']: row['path'] for row in perception.images}
        return [reader.broker_images([key])[0] if key in original else provider[key] for key in handles]

    def bind_seed_delivery(delivery):
        perception.seed_evidence = lambda index,signature: state.seed_image_request(index,signature,delivery,reader)

    def accept(value, _seen):
        if value['state']=='blocked':
            return bool(value['remaining']), 'Name the earliest unavailable dependency and retain the evidence.'
        current = state.root/'CURRENT_HANDOFF.json'
        if value['state']!='ready' or not current.is_file():
            return False, 'Continue preparation. Ready requires a verified complete trajectory handoff.'
        record = verify_handoff(_verified(_read(current)), manifest)
        if 'depth_review' not in record['inputs'] and 'scene_rgb_check' not in record['inputs']:
            return False, 'Approve the current source depth and assemble a new handoff.'
        if state.quality_checkpoint_enabled and not record.get('quality_checkpoint'):
            return False, 'Record the selected Prelude quality checkpoint and assemble its exact inputs.'
        if not record['projection_reviews']:
            return False, 'Receive and review projections of current estimates at the key source events.'
        selected_scene = _read(state.root/'SCENE_PLAN.json')['revision']
        if (record['inputs']['scene_plan']['path'] != str((state.root/f'scene_{selected_scene}.json').resolve())
                or record['inputs']['metric'] != _bind(perception.metric_manifest())
                or record['inputs']['scene'] != _bind(state.scene_path())):
            return False, 'The current geometry or scene plan changed. Recheck and assemble a new handoff.'
        return True, 'Sealed source preparation is ready for native retargeting.'

    extra = additional_tools(state) if callable(additional_tools) else additional_tools
    if plan.get('rgb_support_map'):
        from .prelude_rgb_support import tools as rgb_support_tools
        extra=[*extra,*rgb_support_tools(state)]
    elif 'foundationpose' in perception.providers:
        from .prelude_rgb_object import tools as rgb_object_tools
        extra=[*extra,*rgb_object_tools(state)]
    tools = [Tool('inspect_frames', 'Inspect source RGB and supplied depth at named evidence windows.',
                  reader.inspect_frames, obj(dict(indices=dict(type='array', items=dict(type='integer'),
                                  minItems=1, maxItems=8), reason=TEXT)), OBJECT)]
    task_context = {}
    context_versioned = not continuing or any(
        tool['name']=='read_operation_method' for tool in _read(session_root/'TOOLS.json'))
    def source_stage(phase_id=None):
        metric = digest(perception.metric_manifest())
        plan_path = state.root/'SCENE_PLAN.json'
        scene = _read(plan_path) if plan_path.is_file() else None
        approval = state.root/'depth_screen'/metric/'APPROVED.json'
        phase = state.source_operation.phases.get(phase_id) if state.source_operation else None
        frames = sorted({row['frame_index'] for row in state.seen.values()
                         if not phase or phase['start'] <= row['frame_index'] <= phase['end']})
        result = dict(metric_manifest_sha256=metric,
                      depth_review_sha256=digest(approval) if approval.is_file() else None,
                      gravity_provider=perception.gravity_provider_status(),
                      scene_plan_revision=scene['revision'] if scene else None,
                      selected_tracks=dict(perception.selected), source_frames_received_in_role=frames,
                      generation_entities=[r['entity'] for r in scene['entities'] if r['disposition']=='generate'] if scene else [],
                      unresolved=[r['entity'] for r in scene['entities'] if r['disposition']=='unresolved'] if scene else [])
        return result

    if state.source_operation:
        tools.extend(state.source_operation.tools(('depth','tracking'),inspect=reader.inspect_frames,
                                                   registered_depth=state.inspect_metric_frames,
                                                   current=source_stage if context_versioned else None))
        task_context=dict(source_operation=state.source_operation.overview())
    if state.quality_checkpoint_enabled:
        from .prelude_checkpoint import tools as quality_tools
        extra = [*extra,*quality_tools(state)]
    tools = state.depth_consumers([*tools, *perception.tools(), *state.tools(), *extra])
    method_context = dict(prelude_method=dict(text=method, sha256=digest(method_path)))
    instructions = 'Follow context.prelude_policy. Select the next tool from actual input and evidence.'
    if context_versioned:
        from .operation_skill_library import prelude_catalog
        tools.append(prelude_catalog((tool.name for tool in tools), policy, method))
        gravity_at_start=(_read(session_root/'CONTEXT.json')['gravity_provider'] if continuing
                          else perception.gravity_provider_status())
        method_context = dict(prelude_method=dict(sha256=digest(method_path), reader='read_operation_method'),
                              gravity_provider=gravity_at_start)
        instructions += ' Discover the methods appropriate to the current source node with read_operation_method.'
    def case_inputs():
        inputs={'source.json':manifest,'metric.json':perception.metric_manifest(),
                'scene_plan.json':state.root/'SCENE_PLAN.json'}
        if state.task_card:
            inputs['task_card.json']=state.task_card['path']
        try:
            inputs['scene.json']=state.scene_path()
        except ToolFeedbackError:
            pass
        if (current:=state.root/'CURRENT_QUALITY_CHECKPOINT.json').is_file():
            receipt=_read(current)
            inputs['checkpoint.json']=_verified(receipt)
            selected=_read(receipt['path'])
            inputs.update({name:_verified(ref) for name,ref in selected.get('canonical',{}).items()})
        try:
            resources=perception.inspectable()
        except ToolFeedbackError:
            resources={}
        inputs.update({f'{name}.json':path for name,path in resources.items() if name!='metric_manifest'})
        metric=Path(inputs['metric.json'])
        for index,asset in enumerate(_read(metric).get('object_assets', [])):
            mesh=(metric.parent/asset['mesh']).resolve()
            inputs[f'object_{index:03d}{mesh.suffix}']=mesh
        return inputs

    result = run_session(stage='reference.prelude', context=dict(task=prompt,
                       prelude_policy=dict(text=policy, sha256=digest(policy_path)),
                       input_inventory=summarize_inputs(manifest), source_intent=observation['value'],
                       **method_context, **task_context),
                       tools=tools, output_schema=CONTRACT, instructions=instructions, output=session_root, accept=accept,
                       image_records=image_records, image_paths=image_paths,
                       on_images_received=received, on_image_receipt=state.receive_proof,
                       max_rounds=max_rounds, program_wall_s=program_wall_s,
                       resume=continuing, recovery_state=source_stage, bind_image_delivery=bind_seed_delivery,
                       case_inputs=case_inputs)
    current = state.root/'CURRENT_HANDOFF.json'
    if result['status']=='stage_complete':
        if result['value']['state'] == 'blocked':
            result['status'] = 'prelude_blocked'
        else:
            result['prelude_handoff'] = _read(current)
    dump(root/'RESULT.json', result)
    return result


def review_compiled_estimate(plan, source, prepared, workspace):
    """Read a signed candidate or route it to the one compiled-scene owner."""
    from .compiled_owner_session import run_owner
    from .prelude_scene_owner import compiled_files

    prepared=Path(prepared).resolve()
    compiled=compiled_files(prepared)
    manifest=_bind(plan['manifest'])
    task_card=plan.get('source_task_card')
    scope=[manifest,*compiled.values(),*([task_card] if task_card else [])]
    # Bind the exact source tracks too. A matching scene alone cannot witness
    # a different trajectory, reset, visual model or task.
    source_files = [source.motion_path,source.geometry_path,source.manifest]
    source_files += [prepared/name for name in ('ASSETS.json','SUPPORTS.json','BACKGROUND_BINDINGS.json','INITIALIZATION.json')
                     if (prepared/name).is_file()]
    import hashlib
    original_key=hashlib.sha256(json.dumps(scope,sort_keys=True).encode()).hexdigest()
    scope.extend(_bind(path) for path in source_files)
    key=hashlib.sha256(json.dumps(scope,sort_keys=True).encode()).hexdigest()
    root=Path(workspace)/'compiled_scene'/key
    if not root.exists():
        # A signed packet is reopened by read_compiled_estimate. A directory or
        # a review file on its own never authorizes a new model or a handoff.
        previous=Path(workspace)/'compiled_scene'/original_key
        if previous.exists() and any(previous.iterdir()):
            return dict(status='scene_review_checkpoint_pending',path=str(previous),passed=False,
                        reconstruction_requests=[],reason='Restore the original bound compiled owner session.')
        paths=[source.motion_path,source.geometry_path,source.manifest,Path(plan['manifest']),
               *(prepared/name for name in ('model.mjb','BINDINGS.json','INITIALIZATION.npz','protocol.json'))]
        paths.extend(prepared/name for name in
                      ('reference.npz','ASSETS.json','SUPPORTS.json','BACKGROUND_BINDINGS.json','INITIALIZATION.json')
                      if (prepared/name).is_file())
        if task_card:
            paths.append(_verified(task_card))
        prior_key=hashlib.sha256(json.dumps({str(Path(p).resolve()):digest(p) for p in paths},
                                             sort_keys=True).encode()).hexdigest()
        folder=Path(workspace)/'compiled_scene'/prior_key
        prior=folder/'SCENE_REVIEW.json'
        if prior.is_file():
            # A failed decision is still useful evidence. Never promote a verdict
            # by hashing the very file that would need to be authenticated.
            previous=_read(prior)
            if previous.get('passed') is False:
                from .scene_review_checkpoint import verify_retained_findings
                return verify_retained_findings(folder,previous,compiled)
            return dict(status='scene_review_checkpoint_pending',path=str(folder),passed=False,
                        reconstruction_requests=[],reason='Recover the original sealed publication and its scene digest.')
        if (folder/'session/SESSION.json').is_file():
            return dict(status='scene_review_checkpoint_pending',path=str(folder),passed=False,
                        reconstruction_requests=[],reason='The existing scene has an uncommitted model or program receipt.')
    result=run_owner(dict(prepared=str(prepared),bundle=str(source.bundle),manifest=manifest['path'],source_task_card=task_card,
                           input_sha256={ref['path']:ref['sha256'] for ref in scope}),source,root)
    if result.get('passed') is True:
        return dict(**result['receipt'],passed=True,
                    prepared_model_sha256=compiled['model.mjb']['sha256'],reconstruction_requests=[])
    return dict(status='scene_owner_pending',path=str(root),passed=False,
                reconstruction_requests=[],reason=result.get('reason') or 'The installed scene awaits its Prelude owner.')

def read_compiled_estimate(config):
    from agent_retarget.common import verified_digest
    record = _read(_verified(config['prelude_compiled_geometry']))
    review = _read(_verified(dict(path=record['review']['path'],sha256=record['review']['sha256'])))
    prepared = Path(record['prepared']).resolve()
    if (record['review']['passed'] is not True or review.get('passed') is not True
            or review.get('initialization_passed') is not True or review.get('geometry_coverage_passed') is not True):
        raise ValueError('The estimate has no bound Prelude scene decision')
    for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json'):
        file = prepared/name
        # Older reviews sometimes use the resolved target of a prepared symlink.
        frozen = review.get('input_sha256',{})
        identity = frozen.get(str(file),frozen.get(str(file.resolve())))
        if identity != verified_digest(file):
            raise ValueError(f'The estimate decision does not bind the accepted {name}')
    from .prelude_scene_owner import KIND, verify_decision
    if review.get('scene_acceptance_kind') == KIND:
        verify_decision(review,prepared=prepared,manifest=config['manifest'])
    if record['manifest'] != _bind(config['manifest']) or record.get('semantic_handoff') != config.get('prelude_handoff'):
        raise ValueError('Estimated scene was approved for a different source or Prelude')
    for path, expected in record['inputs'].items():
        if verified_digest(path) != expected:
            raise ValueError(f'The accepted estimated scene changed: {path}')
    return record


def retained_estimate_findings(config, accepted, workspace):
    from .prelude_provided_scene import published_pair_findings
    card = config.get('source_task_card')
    if not card and config.get('prelude_handoff'):
        card = load_reference_handoff(config)[0].get('source_task_card')
    return published_pair_findings(dict(scene_review=accepted['review']['path'],
        bundle=accepted['bundle'],prepared=accepted['prepared'],source_task_card=card,
        manifest=config['manifest']),workspace)


def compile_estimated_input(source_plan, output, *, experience=None, development=False):
    from .reference import reference
    from agent_retarget.common import verified_digest
    config = _read(source_plan)
    identity = _bind(source_plan)
    version = Path(output)/'estimated_assembly'/identity['sha256']
    version.mkdir(parents=True,exist_ok=True)
    work = version/'assembly'
    checkpoint = version/'COMPILED_INPUT.json'
    destination = version/'KINEMATIC_PLAN.json'
    path = version/'COMPILED_ESTIMATE.json'

    def deliver(derived, already_published=False):
        accepted = read_compiled_estimate(derived)
        if accepted['plan'] != identity:
            raise ValueError('Restore the current source revision before reusing this scene')
        findings = retained_estimate_findings(derived,accepted,version)
        if findings:
            return dict(intake=dict(status='scene_revision_required',reconstruction_requests=findings,
                                    scene_review=accepted['review']['path']),checkpoint=str(checkpoint))
        if not already_published:
            dump(destination,derived)
        return dict(plan=_bind(destination),source_scene=derived['prelude_compiled_geometry'])

    def deliver_compiled():
        binding = _bind(path)
        return deliver(dict(config,prelude_compiled_geometry=binding,
                            input_sha256={**config['input_sha256'],binding['path']:binding['sha256']}))

    if destination.is_file():
        derived = _read(destination)
        if derived.get('prelude_compiled_geometry'):
            return deliver(derived,already_published=True)
    if path.is_file():
        return deliver_compiled()
    def review_scene(plan,adapter,prepared):
        prepared = Path(prepared).resolve()
        scene = dict(plan=identity,bundle=str(adapter.bundle),prepared=str(prepared),
                     inputs={str(p.resolve()):verified_digest(p) for p in
                             (prepared/'model.mjb',prepared/'INITIALIZATION.npz',prepared/'BINDINGS.json',
                              adapter.bundle/'BUNDLE.json',adapter.motion_path,adapter.geometry_path)})
        if checkpoint.is_file():
            if _read(checkpoint) != scene:
                raise ValueError('The compiled scene checkpoint or its source has changed')
        else:
            dump(checkpoint,scene)
        return review_compiled_estimate(plan,adapter,prepared,output)
    if checkpoint.is_file():
        from agent_retarget.retarget.stage_source import load as load_source
        saved = _read(checkpoint)
        if saved['plan'] != identity:
            raise ValueError('Compiled checkpoint belongs to a different plan')
        plan = load_reference_handoff(config)[0] if config.get('prelude_handoff') else config
        verdict = review_scene(plan,load_source(saved['bundle']),saved['prepared'])
        result = dict(status='scene_ready' if verdict['passed'] else verdict.get('status','scene_revision_required'),
                      physical_reference_complete=False,bundle=saved['bundle'],prepared=saved['prepared'],
                      review=verdict,reconstruction_requests=verdict['reconstruction_requests'])
    elif work.exists():
        return dict(intake=dict(status='prelude_checkpoint_pending',checkpoint_owner='prelude.scene_preparation',
                                reason='The original scene workspace exists without a complete compiled-scene checkpoint',
                                retained_sessions=sorted(str(p) for p in work.glob('**/SESSION.json'))),checkpoint=str(work))
    else:
        result = reference(source_plan,work,experience=experience,development=development,
                           prelude_scene_owner=review_scene,scene_only=True)
    if result['status'] != 'scene_ready':
        if result['status'] in ('scene_review_checkpoint_pending','scene_owner_pending'):
            review=result.get('review') or {}
            checkpoint=Path(review.get('path') or result['scene_review'])
            session=checkpoint/'session'/'SESSION.json'
            result.update(reason=review.get('reason') or result.get('reason'),
                          retained_sessions=[str(session)] if session.is_file() else [])
            return dict(intake=result,checkpoint=str(checkpoint))
        return dict(intake=result,checkpoint=str(work))
    bundle, prepared = Path(result['bundle']),Path(result['prepared'])
    paths = [bundle/name for name in ('BUNDLE.json','MOTION.npz','GEOMETRY.npz','CONTEXT.json')]
    paths.extend(p for p in prepared.iterdir() if p.is_file())
    request = bundle.parent/'REQUEST.json'
    request_binding = _bind(request) if request.is_file() else None
    dump(path,dict(preparation_request=request_binding,plan=_bind(source_plan),manifest=_bind(config['manifest']),semantic_handoff=config.get('prelude_handoff'),
                   inputs={str(p):verified_digest(p) for p in paths},**result))
    return deliver_compiled()


def prepare_pipeline_input(source_plan, output, scene_workspace, *, experience=None, development=False):
    """Finish source and scene work before the target-hand stage can start."""
    import fcntl
    output = Path(output).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    with (output.parent/('.'+output.name+'.intake.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        launch = output.parent.parent
        if (launch.parent/'RAW_INPUTS.json').is_file():
            from agent_retarget.case_phase_timing import case_scope
            with case_scope(launch):
                return _prepare_pipeline_input(source_plan,output,scene_workspace,experience,development)
        return _prepare_pipeline_input(source_plan,output,scene_workspace,experience,development)


@timed('prelude.intake')
def _prepare_pipeline_input(source_plan,output,scene_workspace,experience,development):
    config = _read(source_plan)
    if config.get('oakink2_raw'):
        from .prelude_oakink_raw import prepare_raw_plan
        source_plan = prepare_raw_plan(source_plan, output)
        config = _read(source_plan)
    if config.get('prelude_handoff'):
        # A sealed weak-input Prelude already owns its scene, clock and coarse tracks.
        load_reference_handoff(config)
        Path(output).mkdir(parents=True,exist_ok=True)
        return compile_estimated_input(source_plan,output,experience=experience,development=development)
    if config.get('provided_source'):
        if any(config.get(key) for key in ('direct_source','solver','scenes','gravity','arena_ground',
                                           'arena_ground_policy','prepared_input')):
            raise ValueError('Conflicting given-scene or archive-only input authority')
        from .prelude_provided_scene import prepare_scene

        result_path = Path(output)/'RESULT.json'
        if result_path.is_file() and _read(result_path).get('reference_plan'):
            intake = _read(result_path)
            saved = _read(_verified(intake['reference_plan']))
            source_record = _read(_verified(intake['source']))
            if (saved.get('provided_source') != config['provided_source'] or
                    Path(saved['manifest']).resolve() != Path(config['manifest']).resolve() or
                    Path(source_record['source_manifest']).resolve() != Path(config['manifest']).resolve() or
                    (config.get('source_task_card') and saved.get('source_task_card') != config['source_task_card'])):
                raise ValueError('Retained Prelude belongs to another source, manifest or task card')
            derived_fields = {'source_task_card','observation','calibrated_camera_handoff','input_sha256',
                              'source_scene_quality','scene_completion','scene_review'}
            if any(saved.get(k) != v for k,v in config.items() if k not in derived_fields):
                raise ValueError('Retained Prelude has different stage configuration')
            for name, expected in config.get('input_sha256',{}).items():
                _verified(dict(path=name,sha256=expected))
            completion = dict(saved.get('scene_completion') or {})
            if completion.get('scene_work_orders_v1') and 'scene_work_orders_v1' not in (config.get('scene_completion') or {}):
                completion.pop('scene_work_orders_v1')
            if completion != (config.get('scene_completion') or {}):
                raise ValueError('Retained Prelude has different scene completion inputs')
        else:
            intake = run(config, output, resume=Path(output).exists())
        if not intake.get('reference_plan'):
            return dict(intake=intake)
        plan = intake['reference_plan']
        saved_delivery = Path(scene_workspace)/'REFERENCE_DELIVERY.json'
        if saved_delivery.is_file():
            from .pipeline import provided_handoff
            delivery = _read(saved_delivery)
            provider_plan = _read(saved_delivery.parent/'PROVIDER_PLAN.json')
            if provider_plan != _read(_verified(plan)):
                raise ValueError('Retained scene review belongs to another source plan')
            if delivery['status'] == 'stage_complete':
                provided_handoff(delivery,scene_workspace)
            else:
                _verified(dict(path=delivery['handoff'],sha256=delivery['handoff_sha256']))
                from .retained_scene_delivery import resume_delivery
                delivery = resume_delivery(_verified(plan), scene_workspace) or delivery
        elif (Path(scene_workspace)/'INPUT.json').is_file():
            work = Path(scene_workspace)
            from .scene_review_checkpoint import Pending
            builder = work/'scene_completion'
            if builder.exists():
                from .retained_scene_delivery import resume_delivery
                finished = resume_delivery(_verified(plan), work)
                if finished:
                    return dict(plan=plan, source_scene=intake['source'], delivery=finished)
                sessions = sorted(builder.glob('**/SESSION.json'))
                return dict(intake=dict(status='prelude_checkpoint_pending',checkpoint_owner='prelude.scene_completion',
                                        retained_sessions=list(map(str,sessions)),
                                        reason='The original scene author owns this compiled candidate',
                                        scene_input=_bind(work/'INPUT.json')),checkpoint=str(builder))
            try:
                delivery = prepare_scene(_verified(plan),work,experience=experience,development=development,
                                         prepared_handoff=_bind(work/'INPUT.json'))
            except Pending as exc:
                scene = work/'scene_review'
                sessions = [str(scene/'session/SESSION.json')] if (scene/'session/SESSION.json').is_file() else []
                return dict(intake=dict(status='scene_review_checkpoint_pending',retained_sessions=sessions,
                                        reason=str(exc),scene_input=_bind(work/'INPUT.json')),checkpoint=str(scene))
        else:
            delivery = prepare_scene(_verified(plan), scene_workspace, experience=experience,
                                     development=development, source_binding=intake['source'])
        return dict(plan=plan, source_scene=intake['source'], delivery=delivery)
    if config.get('given_initialized_bundle') or config.get('prepared_input'):
        # Supplied initialized weak-input adapters carry their own scene and checksums.
        # Their reference workbench retains the original admission and repair contract.
        Path(output).mkdir(parents=True,exist_ok=True)
        return compile_estimated_input(source_plan,output,experience=experience,development=development)
    retained = Path(output)/'RESULT.json'
    intake = _read(retained) if retained.is_file() and _read(retained).get('prelude_handoff') else run(config, output, resume=Path(output).exists())
    if not intake.get('prelude_handoff'):
        return dict(intake=intake)
    handoff = intake['prelude_handoff']
    derived = {k:v for k,v in config.items() if k not in ('perception','field_preparation')}
    derived['prelude_handoff'] = handoff
    derived['input_sha256'] = dict(config.get('input_sha256', {}), **{str(source_plan):digest(source_plan)})
    load_reference_handoff(derived)
    path = output/'REFERENCE_PLAN.json'
    dump(path, derived)
    return compile_estimated_input(path,output,experience=experience,development=development)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Prepare a video source with the independent RUA1 Prelude role')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if os.environ.get('DEX_RUA_LIVE_RUNTIME') == '1':
        if args.output.exists() and not args.resume:
            parser.error('Existing Prelude workspace requires --resume')
        result = prepare_pipeline_input(args.plan.resolve(), args.output, args.output/'scene_preparation')
        print(json.dumps(result,ensure_ascii=False))
    else:
        plan = _read(args.plan)
        reviewed = plan.pop('prelude_reviewed_scene', None)
        scene_provider = (lambda: _verified(reviewed)) if reviewed else None
        result = run(plan, args.output, scene_provider=scene_provider, resume=args.resume)
        print(json.dumps({key: result[key] for key in ('status', 'prelude_handoff', 'reference_plan')
                          if key in result}, ensure_ascii=False))
