"""Third-party estimated wrist -> an additive Astra packet input.

This module prepares input, not agent decisions or physical controls. It never
loads motion annotations or infers a robot-world transform from task truth.
The original packet is copied unchanged, with an explicit input-condition tag.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from .rgbd_contract import rigid_transform,InputError


def build(hand_path,sample_count=32):
    hand_path=Path(hand_path)
    if any((folder/'INVALID_FOR_REFERENCE_USE.json').exists() for folder in hand_path.resolve().parents):
        raise InputError('This backend output is invalid for reference use')
    report=json.loads(hand_path.read_text())
    if report.get('source')!='estimated' or report.get('mano_or_mocap_truth_loaded') is not False or report.get('object_truth_loaded') is not False:
        raise InputError('Wrist assistance requires explicit estimated-input provenance')
    frames=report['frames'];indices=np.unique(np.linspace(0,len(frames)-1,min(sample_count,len(frames)),dtype=int))
    if len(frames)<2 or sample_count<2:raise InputError('Complete source coverage requires at least two sample positions')
    camera_world=np.linalg.inv(rigid_transform(report['camera']['T_world_camera']));samples=[]
    for i in indices:
        frame=frames[int(i)];hands=[]
        for hand in frame['hands']:
            unique=sum(h['side_estimate']==hand['side_estimate'] for h in frame['hands'])==1
            converged=hand.get('quality',{}).get('state')!='optimizer_unconverged'
            valid=bool(unique and hand['wrist_valid'] and converged)
            camera_wrist=camera_world@rigid_transform(hand['T_world_anatomical_wrist']) if hand['wrist_valid'] else None
            hands.append(dict(side_estimate=hand['side_estimate'],side_unambiguous=unique,
                T_camera_anatomical_wrist=camera_wrist.tolist() if camera_wrist is not None else None,
                usable_as_geometric_anchor=valid,detector_score=hand['detector_score'],
                joints_camera_m=hand['joints_camera_m'],mano_parameters=hand.get('mano_parameters'),
                quality=hand['quality'],visibility_probability=None))
        samples.append(dict(source_frame_index=int(i),native_frame_index=frame.get('native_frame_index'),
            source_time_s=frame['source_time_s'],hands=hands))
    def state(frame):
        if not frame['hands']:return 'no_detection'
        if not frame['side_assignment_valid']:return 'ambiguous_identity'
        if any(h.get('quality',{}).get('state')=='optimizer_unconverged' for h in frame['hands']):return 'unconverged_fit'
        return 'estimated_geometry'
    runs=[]
    for i,frame in enumerate(frames):
        label=state(frame)
        if runs and runs[-1]['state']==label:runs[-1].update(last_frame_index=i,end_source_time_s=frame['source_time_s'])
        else:runs.append(dict(state=label,first_frame_index=i,last_frame_index=i,start_source_time_s=frame['source_time_s'],end_source_time_s=frame['source_time_s']))
    return dict(schema_version='dex-estimated-wrist-auxiliary-v1',source='third_party_estimated',backend=report['hand_backend'],
        sequence_id=report['sequence_id'],source_frames=len(frames),summary_selection='Uniform indices over the entire fixed source; first/last and missing samples retained',
        camera=report['camera'],clock_provenance=report.get('clock_provenance'),source_state_runs=runs,samples=samples,
        units='meters / OpenCV camera optical axes',wrist_frame='Anatomical axes from wrist and index/middle/pinky MCP geometry, not robot palm',
        mano_parameters_convention='Canonical right-hand WiLoR; camera geometry mirrors x for left hand',
        intended_use='Auxiliary geometric anchors for Astra interaction-reference proposals',
        forbidden_inference='Not motion truth, measured contact, calibrated visibility, robot palm pose or proof of task success',
        missing_policy='Retain unknown/ambiguous estimates; no GT fallback or automatic trajectory overwrite',
        robot_world_alignment_applied=bool(report.get('robot_world_alignment_applied',False)),
        robot_palm_calibration_applied=bool(report.get('robot_palm_calibration_applied',False)),
        detailed_source=dict(file=hand_path.name,sha256=hashlib.sha256(hand_path.read_bytes()).hexdigest(),mesh_file='MANO_MESHES_CAMERA.npz'),
        astra_call_performed=False,retargeting_performed=False)


def attach(packet,auxiliary,input_condition):
    if input_condition not in ['estimated_only','GT_plus_estimated_wrist']:
        raise InputError('Declare whether other packet fields still contain GT')
    if 'estimated_wrist_auxiliary' in packet:raise InputError('Do not silently overwrite an existing auxiliary')
    result=copy.deepcopy(packet)
    result['estimated_wrist_auxiliary']=auxiliary
    result['declared_generation_input_condition']=input_condition
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hand',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--base-packet',type=Path);p.add_argument('--condition',required=True,choices=['estimated_only','GT_plus_estimated_wrist'])
    a=p.parse_args();packet=json.loads(a.base_packet.read_text()) if a.base_packet else {}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(attach(packet,build(a.hand),a.condition),indent=2,allow_nan=False))
