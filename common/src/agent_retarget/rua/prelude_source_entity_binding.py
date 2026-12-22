"""Consume a narrowly witnessed association between authored entity and original GT."""
from pathlib import Path
import re

import numpy as np

from agent_retarget.common import digest
from . import prelude_semantics as semantics

SCHEMA = 'dex-prelude-source-entity-reprojection-v1'
FIELD = 'verified_source_entity_binding'

def checked(binding):
    path = Path(binding['path']).resolve(strict=True)
    if digest(path) != binding['sha256']:
        raise ValueError('Source entity binding evidence changed: '+str(path))
    return path


def bound_packet(record, manifest):
    if record['schema'] != SCHEMA:
        raise ValueError('Unrecognized source entity binding schema')
    parent_path = checked(record['parent_card'])
    if FIELD in semantics.load(parent_path):
        raise ValueError('Use the original sealed author card for an entity binding')
    original = semantics.verify_task_card(parent_path, manifest)
    if original['schema'] != semantics.SCHEMA or not original.get('semantic_admission'):
        raise ValueError('Entity binding requires the original source-bound author card')
    card = original['card']
    alias, uid = record['alias'], record['object_id']
    lexicon = {row['id']: row for row in card['entities']}
    authored = lexicon.get(alias)
    if (not authored or alias == uid or uid in lexicon
            or authored['disposition'] != 'generate'
            or not re.search(r'(?<![\w@])'+re.escape(uid)+r'(?![\w@])', authored['representation_reason'])
            or uid not in original['source']['reusable_entities']):
        raise ValueError('Binding must preserve a single author-proposed and admitted object identity')

    inputs_path = checked(record['raw_source'])
    inputs = semantics.load(inputs_path)
    witness = semantics.load(checked(record['reprojection']))
    if (inputs['schema'] != 'oakink2-prelude-raw-v1' or inputs['source_id'] != witness['source']
            or witness['object_id'] != uid or manifest.resolve() != checked(witness['manifest'])):
        raise ValueError('Reprojection belongs to another source or entity')
    original_motion = original['source']['object_motion_gt']
    required = {'motion': inputs['motion'], 'context': inputs['context'],
                'camera': inputs['original_inputs']['camera.npz'], 'mesh': inputs['meshes'][uid]}
    for key, name in required.items():
        if name != str(checked(witness[key])) or inputs['input_sha256'].get(name) != witness[key]['sha256']:
            raise ValueError('Reprojection is not bound to the original '+key)
    if (original_motion['path'] != required['motion']
            or original_motion['sha256'] != witness['motion']['sha256']):
        raise ValueError('Binding changed the original object GT')
    context = semantics.load(required['context'])
    if (context['source_id'] != inputs['source_id']
            or context['objects'][uid]['description']['obj_id'] != uid
            or not any(uid in row['annotation']['obj_list'] for row in context['segments'])):
        raise ValueError('Original annotations do not identify the supplied trajectory')
    with np.load(required['motion'], allow_pickle=False) as motion:
        if list(motion['object_ids']).count(uid) != 1:
            raise ValueError('Expected one original object trajectory channel')

    frames = semantics.source_frames(manifest)
    witnessed = witness['samples']
    indexes = [row['author_frame_index'] for row in witnessed]
    if (len(indexes) < 3 or indexes != sorted(set(indexes))
            or set(indexes) - set(original['source']['reviewed_frames'])):
        raise ValueError('Use distinct original RGB evidence from the sealed author clock')
    with np.load(required['camera'], allow_pickle=False) as camera:
        for row in witnessed:
            index = row['author_frame_index']
            frame = frames[index]
            if (Path(frame['path']).resolve(strict=True) != checked(row['evidence'])
                    or row['time_s'] != frame['time_s']
                    or camera['image_frame_ids'][index] != row['raw_frame_id']
                    or camera['source_time_s'][index] != row['time_s']
                    or row['camera'] not in camera['camera_names']
                    or row['covered_pixels'] <= 0):
                raise ValueError('Reprojection frame differs from the original RGB and camera clock')
    checked(witness['contact_sheet'])
    revised = semantics.rebind_typed_entity_ids(card, {alias:uid})
    semantics.validate_card(revised, original['source']['frame_count'],
                            set(original['source']['reviewed_frames']),
                            original['source']['reusable_entities'],schema=original['schema'])
    return dict(original, card=revised)


def verify_published(packet, manifest):
    binding = packet[FIELD]
    expected = bound_packet(semantics.load(checked(binding)), Path(manifest))
    if packet != dict(expected, **{FIELD:binding}):
        raise ValueError('Derived source card changes more than the verified physical identity')
    return packet
