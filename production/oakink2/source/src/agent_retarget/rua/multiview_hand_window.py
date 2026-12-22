"""Recompute a chosen hand window from cached image estimates, not hand GT."""
from pathlib import Path
import json
import numpy as np
from agent_retarget.common import digest
from .program import ToolFeedbackError
from .visual_hand_reference import measured_hand


def reconstruct(source,observations,indices,hand,camera_ids):
    root=Path(observations);binding=root/'INPUT_BINDING.json';record=json.loads(binding.read_text())
    if record['source_id']!=source.original_source_id or hand not in source.active_hands:
        raise ToolFeedbackError('Use this reference\'s full-camera hand estimates and actual hand identity')
    if (not 1<=len(indices)<=8 or len(set(indices))!=len(indices) or not 2<=len(camera_ids)<=4
            or len(set(camera_ids))!=len(camera_ids)):
        raise ToolFeedbackError('Choose up to eight original image instants and two to four distinct measured camera IDs')
    relation=np.asarray(source.record.get('observation_source_from_reference_source',np.eye(4)),float)
    rows=[]
    for index in indices:
        if type(index)is not int or not 0<=index<record['source_frames']:
            raise ToolFeedbackError('Use original image indices, not 100Hz robot/motion indices')
        path=root/f'frame_{index:06d}/LANDMARKS.json';frame=json.loads(path.read_text())
        if frame['source_binding_sha256']!=digest(binding):raise ValueError('Cached image estimate input identity changed')
        available={v['view_id']:v for v in frame['views']}
        if not set(camera_ids)<=set(available):raise ToolFeedbackError('Unknown original camera ID')
        hits=[]
        for camera in camera_ids:
            view=available[camera]
            if digest(view['image'])!=view['image_sha256']:raise ValueError('Cached original camera bytes changed')
            hands=[h for h in view['hands'] if h['side']==hand]
            if len(hands)==1:
                # Raw estimator cameras use the original calibration frame;
                # current reference may use the primary camera as its gauge.
                transformed=dict(view,camera_from_source=(np.asarray(view['original_camera_from_calibration_source'])@relation).tolist())
                hits.append((transformed,hands[0]))
        row=dict(original_frame_index=index,source_time_s=frame['source_time_s'])
        try:
            points,rotation,report=measured_hand(hits,hand)
            row.update(valid=True,joints_reference_source_m=points.tolist(),mano_root_reference_source=rotation.tolist(),
                image_reconstruction_report=report,camera_ids=[v['view_id'] for v,h in hits])
        except ValueError as exc:row.update(valid=False,reason=str(exc))
        rows.append(row)
    return dict(hand=hand,anchors=rows,coordinates='Current reference-source frame, metres',
        calibration_source_from_reference_source=relation.tolist(),
        original_WiLoR_rerun=False,original_hand_or_object_GT_loaded=False,reference_modified=False,
        next_step='Compare actual original views and residuals; derive bounded wrist/articulation edits and interpolate on the unchanged motion clock. Missing or ambiguous estimates stay unknown. Reinspect the committed reference.')
