"""Prelude inputs selected through the existing run_case_skill and current owner workbench."""
import re
from .program import ToolFeedbackError
from .library_prelude_proofs import REPAIRED, SOURCE, INSTALLED, TYPED


def require(condition, message):
    if not condition:
        raise ToolFeedbackError(message)


def restore(spec, slots):
    """Restore roles of proven historical inputs, not their bytes or credentials."""
    if not slots:
        return slots
    rq = (spec.get('receipt') or {}).get('request_sha256')
    for handle, meta in slots.items():
        key = (rq, handle)
        if key in REPAIRED:
            digest, job, request, result, path, via = REPAIRED[key]
            origin = dict(sha256=digest, origin_job=job, origin_artifact=path,
                          origin_request_sha256=request, origin_result_sha256=result)
            require(meta.get('sha256') == digest and
                    all(meta[k] == v for k, v in origin.items() if k in meta),
                    'The original predecessor no longer matches the retained input.')
            slots[handle] = dict(meta, **origin, _producer=via)
        elif key in SOURCE:
            digest, role = SOURCE[key]
            require(meta.get('sha256') == digest, 'The retained source role conflicts with its original digest.')
            slots[handle] = dict(meta, _scene_source=role)
        elif key in INSTALLED:
            digest, request, result, via = INSTALLED[key]
            require((meta.get('sha256'), meta.get('origin_request_sha256'), meta.get('origin_result_sha256'))
                    == (digest, request, result), 'The archived input does not match its source measurement.')
            slots[handle] = dict(meta, _producer=via)
        elif key in TYPED:
            digest, purpose = TYPED[key]
            require(meta.get('sha256') == digest, 'The archived data differs from its retained role.')
            slots[handle] = dict(meta, _purpose=purpose)
    return slots


def card(offer, slots, needed):
    args = offer['arguments']
    inputs = args.get('request', {}).get('inputs', {})
    for n, key in enumerate(needed):
        slot, meta = str(n), slots[key]
        if slot not in inputs:
            continue
        if meta.get('_purpose'):
            artifact = meta.get('origin_artifact')
            inputs[slot] = '<'+meta['_purpose']+(' · '+artifact if artifact else '')+'>'
        if meta.get('_producer'):
            offer['binding'].setdefault('producer', {})[slot] = meta['_producer']
        if meta.get('_scene_source') and args.get('scene_handle'):
            offer['binding'].setdefault('bound_by_scene', {})[slot] = meta['_scene_source']
            inputs.pop(slot)
        if meta.get('evidence_handle'):
            vision = meta.get('observation') or {}
            kind = vision.get('kind')
            label = {'estimated_scene_segmentation_not_GT': 'estimated mask',
                     'original_calibrated_scene_view': 'RGB'}.get(kind, 'image')
            hint = [label, vision.get('view_id')]
            if vision.get('frame_index') is not None:
                hint.append('old frame '+str(vision['frame_index']))
            inputs[slot] = '<current image_handle · '+' · '.join(x for x in hint if x)+'>'
    if 'bound_by_scene' in offer['binding'] and 'input_example' in offer:
        if inputs:
            offer['input_example']='request.inputs=previous_job_or_result' if len(inputs)==1 else 'Use numbered slots in request.inputs.'
        else:
            del offer['input_example']
    if not inputs and 'inputs' in args.get('request', {}):
        del args['request']['inputs']
        if not args['request']:
            del args['request']


def compact(value, slots, needed):
    # Keep numbered input dictionaries and full ordered lists untouched.
    remaining = [str(n) for n,key in enumerate(needed) if not slots[key].get('_scene_source')]
    if len(remaining)==1:
        if isinstance(value,(tuple,list)) and len(value)==1:
            return {remaining[0]:value[0]}
        if isinstance(value,str) or isinstance(value,dict) and any(k in value for k in ('job','origin_job','handle')):
            return {remaining[0]:value}
    return value


def prepare(slots, needed, normalized, overrides, scene):
    """Keep all original slot numbers; process image references before generic Job resolution."""
    images = {}
    values = dict(normalized)
    for n, key in enumerate(needed):
        meta = slots[key]
        if not (meta.get('_scene_source') or meta.get('evidence_handle')):
            continue
        selected = [x for x in (str(n), key) if x in values]
        require(len(selected) + (key in overrides) <= 1, 'Use a displayed input slot only once.')
        if meta.get('_scene_source'):
            if not selected and key not in overrides and scene:
                overrides[key] = meta['_scene_source']
            continue
        raw = values.get(selected[0]) if selected else overrides.get(key)
        # Keep an explicitly chosen Job output on the original Job path. It never
        # acquires the image observation record of the old task.
        if isinstance(raw, dict) and raw.get('job') and not raw.get('image_handle') and not raw.get('evidence_handle'):
            continue
        if isinstance(raw, str) and raw.removeprefix('/inputs/').startswith('job_artifact_'):
            continue
        if not selected and key not in overrides:
            # An unqualified matching name in a different case is insufficient.
            raw = dict(evidence_handle=meta['evidence_handle'], sha256=meta['sha256'],
                       observation=meta.get('observation', {}))
        images[key] = (raw, (meta.get('observation') or {}).get('kind'), str(n))
        if selected:
            del values[selected[0]]
        overrides[key] = key
    return values, images


def bind_images(available, images):
    """Resolve only this workbench's accepted images, on its normal single launch snapshot."""
    selected = dict(available)
    for name, (value, expected_kind, slot) in images.items():
        msg = 'Choose a current image_handle or accepted image receipt for request.inputs['+slot+'].'
        req = {'image_handle': value} if isinstance(value, str) else value
        require(isinstance(req, dict), msg)
        labels = [req[key] for key in ('image_handle', 'evidence_handle', 'handle') if key in req]
        require(labels and all(isinstance(v, str) and v and v == labels[0] for v in labels), msg)
        label = labels[0].removeprefix('/inputs/')
        candidates = [(alias, path, meta) for alias, (path, meta) in available.items()
                      if meta and meta.get('evidence_handle') and label in (alias, meta['evidence_handle'])]
        require(len(candidates) == 1, msg)
        alias, path, meta = candidates[0]
        require(meta.get('sha256') and all(req[k] == meta['sha256'] for k in ('image_sha256','sha256') if k in req),
                'Selected image digest differs. '+msg)
        observed = meta.get('observation') or {}
        require(not expected_kind or observed.get('kind') == expected_kind,
                'The requested image role is '+str(expected_kind)+'. '+msg)
        requested = req.get('observation', {})
        require(isinstance(requested, dict) and all(observed.get(k) == v for k,v in requested.items()), msg)
        from .case_workbench import IMAGE_INPUT_FIELDS
        for field in IMAGE_INPUT_FIELDS:
            require(field not in req or req[field] == observed.get(field), msg)
        # Preserve the script's exact filename, and retain the selected current
        # observation handle and metadata in the immutable request.
        selected[name] = (path, dict(meta, image_selected_handle=alias))
    return selected



def image_updates(retained, changes):
    """A successor may refer to the observed handle, its current mount or the retained filename."""
    choices = {}
    for slot, (_path, meta) in retained.items():
        if not meta.get('evidence_handle'):
            continue
        for key in (meta['evidence_handle'], meta.get('image_selected_handle')):
            if key:
                choices.setdefault(key, set()).add(slot)
    mapped = {}
    for name, target in changes.items():
        key = name
        if name not in retained and name in choices:
            matches = choices[name]
            require(len(matches) == 1, 'The same image was selected more than once. Choose its exact input filename.')
            key = next(iter(matches))
        require(key not in mapped, 'Replace a retained image only once.')
        mapped[key] = target
    return mapped



_FIXED_RATE = re.compile(r'(?<![A-Za-z0-9_.])(?:[0-9]{2,5}|(?:f|frame|idx))\s*/\s*(?:30|120)(?![0-9])')
_EXTRA = ('dynamics_scene_', 'kinematics_scene_', 'prior_owner_', 'initial_order_',
          'revision_qpos', 'BACKGROUND_BINDINGS.json')


def context_inputs(names):
    """Only current, role-provided files. Do not infer a recovery or attach old evidence."""
    return sorted(name for name in names if name.startswith(_EXTRA))


def context_hint(offer, direct, text):
    binding = offer['binding']
    inputs = context_inputs(direct)
    if inputs:
        binding['needs_current_evidence'] = inputs
    if _FIXED_RATE.search(text):
        focus = binding['check_on_change']
        if 'fixed source timing' not in focus:
            focus.append('fixed source timing')
        if 'rgb_frame_to_motion' not in text:
            binding['rgb_clock'] = ("For RGB frames only: from agent_retarget.rua.scene_source_clock import rgb_frame_to_motion; "
                                    "seconds, rows = rgb_frame_to_motion('/inputs/task_card.json', frames, motion_times_s)")
