"""The same current-reference event certificate at publication and consumption."""
from pathlib import Path
import json
from agent_retarget.common import digest
from .reference_checkpoints import version,validate_judgements


def validate(path,source):
    value=json.loads(Path(path).read_text())
    initial_only=bool(getattr(source,'record',{}).get('given_initial_state'))
    if initial_only:
        if (value.get('initial_GT_only') is not True or value.get('post_initial_hand_GT_loaded') is not False
                or value.get('given_initial_state_sha256')!=source.record['given_initial_state_sha256']):
            raise ValueError('Given-initial condition must expose its exact initial-only authority')
    if (value.get('schema')!='dex-reference-event-grounding-v1' or value.get('stage_complete') is not True
            or value.get('physics_steps')!=0 or value.get('ground_truth_hand_loaded') is not initial_only
            or value['reference_motion_sha256']!=digest(source.motion_path)
            or value['reference_geometry_sha256']!=digest(source.geometry_path)):
        raise ValueError('Grounding must describe this exact estimated reference without dynamics or original hand GT')
    for p,h in value['input_sha256'].items():
        if digest(p)!=h:raise ValueError('Reference grounding evidence changed')
    for key in ('checkpoint','session'):
        if digest(value[key+'_path'])!=value[key+'_sha256']:raise ValueError('Reference grounding record changed')
    checkpoints=json.loads(Path(value['checkpoint_path']).read_text())
    session=json.loads(Path(value['session_path']).read_text())
    plan=checkpoints.get('interaction_plan')
    if not plan or set(plan['interactions'])!=set(checkpoints['events']):
        raise ValueError('Incomplete planned interaction coverage')
    if session.get('status')!='stage_complete' or session['value']['state']!='ready':
        raise ValueError('A numerical check or exhausted stage is not event approval')
    valid,reason=validate_judgements(checkpoints['events'],session['value']['findings'],
        checkpoints['witnessed_image_handles'],version(source))
    if not valid:raise ValueError(reason)
    from .reference_acceptance import blocking_kinematic_flags
    for event in checkpoints['events'].values():
        if blocking_kinematic_flags(event['full_source_kinematic_quality']):
            raise ValueError('Full target-hand reference still needs correction')
    return value
