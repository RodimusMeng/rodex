"""Carry the reviewed physical members from Prelude to the actual compiled-scene review."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from agent_retarget.common import digest, dump
from agent_retarget.retarget.oakink2_local_views import local_frame
from agent_retarget.retarget.source_pose_view import render_source_grid
from agent_retarget.scene_init.source import world_from_source
from .observe import obj
from .prelude_checkpoint import fidelity_work_items
from .prelude_delivery import bind, read
from .prelude_scene_scope import AUXILIARY_REFINEMENT, FIDELITY_FIELDS, validate_fidelity_findings


def publish(plan, source, camera, output):
    binding = plan['source_task_card']
    setup = read(binding)['card']['scene_setup']
    items = fidelity_work_items({'source_task_card': binding})
    if not items or not camera:
        raise ValueError('Strong scene handoff needs the reviewed physical-member orders and calibrated source views')
    order = dict(schema='dex-provided-scene-quality-v1', task_card=binding, camera=camera,
                 manifest=bind(plan['manifest']), source_id=source.original_source_id,
                 members={row['entity_id']: row for row in setup['members'] if row['entity_id'] in items},
                 requirements=items, auxiliary_refinement=AUXILIARY_REFINEMENT, attachment_sites=setup.get('attachment_sites', []),
                 support_footprints=setup.get('support_footprints', []))
    path = output/'SOURCE_SCENE_QUALITY.json'
    dump(path, order)
    return bind(path)


class ReviewViews:
    def __init__(self, binding, source, manifest):
        self.order = read(binding)
        calibration = read(self.order['camera'])
        if (self.order['source_id'] != source.original_source_id or calibration['source'] != source.original_source_id
                or self.order['manifest'] != bind(manifest) or calibration['manifest'] != str(manifest)
                or self.order['requirements'] != fidelity_work_items({'source_task_card': self.order['task_card']})):
            raise ValueError('Scene-quality order belongs to another source, card, or RGB clock')
        self.frozen = {binding['path']: binding['sha256'], **calibration['input_sha256']}
        for item in ('camera','task_card','manifest'):
            ref = self.order[item]
            self.frozen[ref['path']] = ref['sha256']
        if any(digest(path) != expected for path,expected in self.frozen.items()):
            raise ValueError('Scene-quality input changed')
        import json
        self.clock = json.loads(Path(calibration['clock']).read_bytes())
        self.metadata = calibration['camera_metadata']
        with np.load(calibration['camera'], allow_pickle=False) as cam:
            names = list(map(str, cam['camera_names']))
            self.ids, self.times = cam['image_frame_ids'], cam['source_time_s']
            self.K, self.camera_from_source = cam['intrinsics'], cam['extrinsics']
        self.world = world_from_source(source.motion)
        primary = names.index(self.clock['view'])
        directions = self.camera_from_source[0,:,2,:3]
        alternatives = [i for i in range(len(names)) if i != primary]
        self.views = [(primary,names[primary])]
        if alternatives:
            side = min(alternatives, key=lambda i: np.dot(directions[i],directions[primary]))
            self.views.append((side,names[side]))

    def render(self, frame, renderer, data, camera, rgb_path):
        pairs, evidence = [], []
        row = self.clock['frames'][frame]
        if int(self.ids[frame]) != row['source_frame_id'] or self.times[frame] != row['source_time_s']:
            raise ValueError('Scene-quality camera and source clock differ')
        for view_id,name in self.views:
            info, encoded = local_frame(self.order['source_id'], name, frame, row['source_frame_id'],
                                        self.clock, camera_metadata=self.metadata)
            signature = sha256(encoded).hexdigest()
            if name == self.clock['view'] and (signature != row['original_sha256'] or digest(rgb_path) != row['sha256']):
                raise ValueError('Compiled preview is paired to the wrong primary RGB')
            with Image.open(BytesIO(encoded)) as image:
                rgb = image.convert('RGB')
            pose = self.world @ np.linalg.inv(self.camera_from_source[frame,view_id])
            size = (640, round(640 * rgb.height/rgb.width))
            projected = render_source_grid(renderer,data,camera,pose,self.K[frame,view_id],rgb.size,size)
            pairs.append((rgb.resize(size,Image.Resampling.LANCZOS),projected))
            evidence.append(dict(camera=name, source_frame_id=row['source_frame_id'], original_sha256=signature,
                                 archive_member=info['archive_member'], world_from_camera=pose.tolist(),
                                 intrinsics=self.K[frame,view_id].tolist()))
        return pairs, evidence


def check_schema(order, frame):
    text = dict(type='string',minLength=1)
    cited = dict(type='array',minItems=1,uniqueItems=True,items=frame)
    result = obj(dict(status=dict(enum=['ready','revise','bounded_uncertainty']), observation=text, frames=cited))
    fields = {key: result for key in FIDELITY_FIELDS}
    return dict(type='array',items=obj(dict(entity_id=dict(enum=list(order['requirements'])),
        frames=cited, results=obj(fields), finding=text, next_action=dict(type='string'),
        model_bodies=dict(type='array',uniqueItems=True,items=text))))


def issues(order, rows, seen, known_bodies, *, task_scoped=False):
    received = {r['frame_index'] for r in seen if r.get('quality_cameras') and r.get('kind')=='source_scene_comparison'}
    validate_fidelity_findings(order['requirements'],rows,received,require_ready=False)
    gaps = []
    for row in rows:
        entity = row['entity_id']
        bodies = row['model_bodies']
        fields = set(FIDELITY_FIELDS) - {'visible_finish'}
        # An outline-only discrepancy is a quality note once the actual compiled
        # working surfaces and placement passed independent, witnessed checks.
        if task_scoped and all(row['results'][key]['status'] == 'ready'
                               for key in ('working_geometry', 'placement')):
            fields.discard('outline_and_proportions')
        wrong = [k for k, v in row['results'].items() if k in fields and v['status'] == 'revise']
        uncertain = [k for k, v in row['results'].items()
                     if k in fields and v['status'] == 'bounded_uncertainty'
                     and order['requirements'][entity][k].get('authority') == 'observed']
        if not set(bodies) <= known_bodies or (not bodies and not wrong and not uncertain):
            raise ValueError(f'{entity}: bind a real compiled member, or report the missing member')
        if wrong or uncertain:
            evidence_frames = sorted(set(row['frames']).union(*(row['results'][key]['frames']
                                                                for key in wrong + uncertain)))
            gaps.append(dict(entity=entity, role=order['members'][entity]['mode'], task_relevant=True,
                assessment_domain='scene_geometry',status='incorrect' if wrong else 'uncertain',
                model_bodies=bodies, evidence_frames=evidence_frames, explanation=row['finding'],
                geometry_function=', '.join(wrong+uncertain), required_change=row['next_action'],
                scene_quality_fields=wrong+uncertain))
    return gaps

