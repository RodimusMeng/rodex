"""Turn witnessed original multiview landmark measurements into pose proposals."""
from pathlib import Path
import json
import numpy as np
from agent_retarget.common import digest,dump
from .program import Tool,ToolFeedbackError
from .observe import obj
from .calibrated_geometry import rigid_pose_proposal


def tools(prepared,given_adapter,video,output):
    def propose(candidate_handle,object_id,initial_measurement_index,current_measurement_index,feature_ids,reason):
        adapter=(prepared[candidate_handle]['adapter'] if candidate_handle in prepared else
                 given_adapter if candidate_handle=='given_reference' else None)
        if adapter is None or video is None or not reason.strip():raise ToolFeedbackError('Choose the current reference and witnessed original feature measurements')
        state_path=adapter.record.get('given_initial_state')
        if not state_path:raise ToolFeedbackError('Initial material-feature mapping requires the explicitly supplied initial object pose')
        from .initial_conditions import load
        state=load(state_path,source_id=adapter.original_source_id)
        if object_id not in state['object_ids']:raise ToolFeedbackError('Use a supplied object identity')
        packets=[];paths=[]
        for index in [initial_measurement_index,current_measurement_index]:
            if type(index)is not int or index<0:raise ToolFeedbackError('Use an issued original feature measurement index')
            path=video.output/f'features_{index:03d}.json'
            if not path.is_file():raise ToolFeedbackError('Measure actually received original pixels before fitting their pose')
            packet=json.loads(path.read_text())
            if packet['input_binding_sha256']!=digest(video.binding):raise ValueError('Measurement calibration changed')
            packets.append(packet);paths.append(path)
        if packets[0]['frame_index']!=0:raise ToolFeedbackError('Map the same named material features from the first original RGB; explain observed stationarity between given t0 and this image')
        initial_pose=np.asarray(state['object_transforms_calibration'][state['object_ids'].index(object_id)])
        from .calibrated_geometry import points
        first,sigma=points(packets[0],feature_ids)
        local=(first-initial_pose[:3,3])@initial_pose[:3,:3]
        fit=rigid_pose_proposal(packets[1],feature_ids,local)
        world=np.asarray(adapter.motion['world_from_source'])@np.linalg.inv(np.asarray(adapter.record['observation_source_from_reference_source']))
        result=dict(fit,object_id=object_id,source_time_s=packets[1]['source_time_s'],
            T_world_object=(world@np.asarray(fit['T_calibration_source_asset'])).tolist(),
            initial_feature_pixel_sensitivity_m=sigma.tolist(),
            assumption='Agent must witness stationary initial object until the first RGB; same material-point identities across views/times remain an observation claim',
            initial_RGB_time_s=packets[0]['source_time_s'],given_initial_time_s=0.,
            reason=reason,post_initial_GT_loaded=False,
            input_sha256={str(p):digest(p) for p in [*paths,Path(state_path)]})
        folder=Path(output)/'measured_object_poses';folder.mkdir(exist_ok=True)
        target=folder/f'pose_{len(list(folder.glob("pose_*.json"))):03d}.json';dump(target,result)
        return dict(result,pose_measurement_handle=target.stem,pose_measurement_sha256=digest(target),
            use='Use the world pose as an absolute reconstruction anchor. Keep the exact supplied t0 pose; reconstruct observed static/carry intervals, then recheck current Sharpa and source events.')
    args=obj(dict(candidate_handle=dict(type='string'),object_id=dict(type='string'),
        initial_measurement_index=dict(type='integer',minimum=0),current_measurement_index=dict(type='integer',minimum=0),
        feature_ids=dict(type='array',minItems=3,maxItems=8,uniqueItems=True,items=dict(type='string')),
        reason=dict(type='string',minLength=1)))
    return [Tool('fit_reference_object_pose','Fit a no-scale rigid object pose from corresponding named material features measured in original calibrated views. Initial features are mapped into the supplied asset frame using only given t0; current features are independently triangulated. Returns residuals, pixel sensitivity and a world pose, not acceptance. Use candidate_handle=given_reference before preparing hand work, or the current same reference handle. No FP/depth/GT future or camera edits.',propose,args,dict(type='object'))]
