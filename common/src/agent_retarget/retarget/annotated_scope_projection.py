"""Validate an explicit physical-scene projection of an immutable annotated recording."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from agent_retarget.scene_init.assets import sha

SCHEMA = 'dex-annotated-physical-scope-projection-v1'
INPUT = 'PHYSICAL_SOURCE_SCOPE.json'
ANNOTATION_FIELDS = {'obj_list', 'obj_list_lh', 'obj_list_rh'}


def bound_ref(item, inputs=None):
    path = Path(item['path']).resolve(strict=True)
    if sha(path) != item['sha256'] or (inputs is not None and inputs.get(str(path)) != item['sha256']):
        raise ValueError('Physical scope projection input identity changed: ' + path.name)
    return path


def check_scope_projection(receipt, source, inputs):
    """Prove the retained signal is an exact axis projection, with its original labels archived."""
    path = Path(receipt).resolve(strict=True)
    signature = sha(path)
    if inputs.get(str(path)) != signature:
        raise ValueError('Physical scope projection is missing from immutable source inputs')
    decision = json.loads(path.read_bytes())
    if decision['schema'] != SCHEMA or decision['source_sequence'] != source.original_source_id:
        raise ValueError('Physical scope projection belongs to a different recording')
    raw = bound_ref(decision['full_original_motion'], inputs)
    context = bound_ref(decision['original_context'], inputs)
    card = bound_ref(decision['signed_source_card'], inputs)
    if (context != source.context_path or bound_ref(decision['projected_motion'], inputs) != source.motion_path
            or raw == source.motion_path):
        raise ValueError('Physical scope projection changed the original annotation or resolved motion binding')
    evidence = decision['same_source_conflict_evidence']
    evidence_names = {'registered_visual_mismatch', 'actual_physical_conflict', 'original_annotation_attribution'}
    if set(evidence) != evidence_names:
        raise ValueError('A physical exclusion needs registered optical, physical and annotation evidence')
    for row in evidence.values():
        report = json.loads(bound_ref(row, inputs).read_bytes())
        if report.get('source_card', report.get('card')) != decision['signed_source_card']:
            raise ValueError('Physical scope exclusion evidence belongs to a different signed task card')
    owner = bound_ref(decision['scene_owner'], inputs)
    if owner.name != 'SESSION.json':
        raise ValueError('Physical scope exclusion requires the owning Prelude session')
    ignored = decision['excluded_official_object_ids']
    if not ignored or len(set(ignored)) != len(ignored):
        raise ValueError('An explicit physical projection must identify its omitted physical channels')
    required_semantics = json.loads(card.read_bytes())['card']
    # The source packet's reusable inventory is outside the signed task card.
    # A task entity, functional relation, or prose node cannot refer to a removed ID.
    sem_text = json.dumps(required_semantics, ensure_ascii=False)
    if any(oid in sem_text for oid in ignored):
        raise ValueError('Cannot omit an object needed by the signed source operation')
    projected = source.motion
    with np.load(raw, allow_pickle=False) as original:
        all_ids = list(map(str, original['object_ids']))
        kept = [oid for oid in all_ids if oid not in ignored]
        if (len(set(all_ids)) != len(all_ids) or not set(ignored) <= set(all_ids)
                or not kept or kept != list(map(str, projected['object_ids']))
                or all_ids != decision['original_official_object_ids']
                or kept != decision['retained_physical_object_ids']
                or set(original.files) != set(projected)):
            raise ValueError('Physical scene channels are not a strict subset of the original')
        active = [i for i, oid in enumerate(all_ids) if oid in kept]
        for name in original.files:
            if name == 'object_ids':
                reference = original[name][active]
            elif name == 'object_transforms':
                reference = original[name][:, active]
            else:
                reference = original[name]
            actual = projected[name]
            equal = np.array_equal(reference, actual, equal_nan=True) if reference.dtype.kind in 'fc' else np.array_equal(reference, actual)
            if reference.dtype != actual.dtype or not equal:
                raise ValueError('Physical scope changed retained original signal: ' + name)
    stages = deepcopy(source.context['stages'])
    references = []
    for stage in stages:
        annotation = stage['annotation']
        for field in sorted(ANNOTATION_FIELDS):
            original_ids = annotation.get(field)
            if original_ids is None:
                continue
            found = [oid for oid in original_ids if oid in ignored]
            if found:
                references.append(dict(segment_id=stage['segment_id'], field=field, disputed_official_ids=found))
                annotation[field] = [oid for oid in original_ids if oid not in ignored]
    if references != decision['disputed_official_annotation_entries']:
        raise ValueError('An original annotation differs from the explicit disputed attribution')
    return stages, dict(path=str(path),sha256=signature,
            source_sequence=source.original_source_id,original_official_object_ids=all_ids,
            retained_physical_object_ids=kept,excluded_official_object_ids=ignored)


def verify_replay_scope(scope, protocol):
    """For backend replay, require the same admitted projected identities in the actual protocol."""
    row = scope.get('physical_scope_projection')
    if not isinstance(row, dict):
        return False
    receipt = bound_ref(row)
    decision = json.loads(receipt.read_bytes())
    names = [b['object_id'] for b in protocol['object_bindings']]
    if (decision['schema'] != SCHEMA or decision['source_sequence'] != row['source_sequence']
            or protocol.get('source_sequence') != row['source_sequence']
            or names != decision['retained_physical_object_ids']
            or any(row[key] != decision[key] for key in ('original_official_object_ids',
                       'retained_physical_object_ids','excluded_official_object_ids'))):
        return False
    for name in ('full_original_motion','original_context','projected_motion','signed_source_card','scene_owner'):
        bound_ref(decision[name])
    for item in decision['same_source_conflict_evidence'].values():
        bound_ref(item)
    return True
