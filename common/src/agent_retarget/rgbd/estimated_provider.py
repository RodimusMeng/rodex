"""Estimated-reference adapter proposal; no imports from the main runtime.

Generation references never become independent evaluation truth. Missing hands,
objects and clock/calibration readiness remain explicit, not filled from GT.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from .rgbd_contract import rigid_transform,validate_object_estimate,InputError


class EstimatedReferenceProvider:
    def __init__(self,hand_path,object_path=None):
        self.hand_path=Path(hand_path);self.report=json.loads(self.hand_path.read_text())
        if self.report.get('source')!='estimated' or self.report.get('mano_or_mocap_truth_loaded') is not False or self.report.get('object_truth_loaded') is not False:
            raise InputError('Estimated generation input must explicitly separate motion truth')
        self.objects=json.loads(Path(object_path).read_text()) if object_path else None
        if self.objects and self.objects.get('source')!='estimated':raise InputError('Object references must be estimated')

    def sample(self):
        frames=self.report['frames'];time=np.asarray([f['source_time_s'] for f in frames])
        if len(time)<2 or time[0]!=0 or not np.all(np.diff(time)>0):raise InputError('Invalid complete reference clock')
        joints=np.full((len(frames),2,21,3),np.nan);valid=np.zeros((len(frames),2,21),bool)
        wrists=np.full((len(frames),2,4,4),np.nan);wrist_valid=np.zeros((len(frames),2),bool)
        for i,frame in enumerate(frames):
            for j,side in enumerate(['left','right']):
                choices=[h for h in frame['hands'] if h['side_estimate']==side]
                if len(choices)!=1:continue  # Identity ambiguity is not resolved by oracle or per-case rules.
                hand=choices[0];array=np.asarray(hand['joints_world_m'],dtype=float)
                if array.shape!=(21,3):raise InputError('Expected 21 estimated hand joints')
                converged=hand.get('quality',{}).get('state')!='optimizer_unconverged'
                joints[i,j]=array;valid[i,j]=np.isfinite(array).all(1)&converged
                if hand['wrist_valid'] and converged:
                    wrists[i,j]=rigid_transform(hand['T_world_anatomical_wrist']);wrist_valid[i,j]=True
        ids=self.objects['object_ids'] if self.objects else []
        poses=np.full((len(frames),len(ids),4,4),np.nan);object_valid=np.zeros((len(frames),len(ids)),bool)
        if self.objects:
            rows=self.objects['frames']
            if len(rows)!=len(frames) or not np.allclose([r['source_time_s'] for r in rows],time,atol=1e-9,rtol=0):
                raise InputError('Object and hand estimates must share the full clock, including missing frames')
            T_world_camera=rigid_transform(self.report['camera']['T_world_camera'])
            for i,row in enumerate(rows):
                seen=set()
                for estimate in row['object_estimates']:
                    oid=estimate['object_id']
                    if oid in seen:raise InputError('Duplicate object identity in a frame')
                    seen.add(oid);pose=validate_object_estimate(estimate,ids);j=ids.index(oid)
                    poses[i,j]=T_world_camera@pose;object_valid[i,j]=True
        return dict(source_identity='estimated:'+self.report['sequence_id'],source_time_s=time,
            object_ids=ids,object_transforms=poses,object_valid=object_valid,
            hand_joints_world_m=joints,hand_valid=valid,hand_wrist_world=wrists,wrist_valid=wrist_valid,
            source_interaction_labels=[],label_provenance='No official semantic/contact labels consumed',official_semantics=False)

    def write(self,output):
        output=Path(output);output.mkdir(parents=True,exist_ok=True);sample=self.sample()
        atomic_npz(np.savez_compressed, output/'GENERATION_REFERENCE.npz',**{k:v for k,v in sample.items() if isinstance(v,np.ndarray)})
        blockers=[]
        if not self.objects:blockers.append('Object pose branch not supplied')
        elif not sample['object_valid'].all():blockers.append('Some object poses remain missing; main dense-reference path cannot silently consume them')
        if not self.report.get('robot_palm_calibration_applied'):blockers.append('Anatomical wrist to robot palm calibration is not applied')
        if not self.report.get('robot_world_alignment_applied'):blockers.append('Camera optical coordinates have not been calibrated into the robot execution world')
        if not self.report.get('clock_provenance',{}).get('metric_time_verified',False):blockers.append('Capture cadence / physical clock not independently established')
        if not sample['wrist_valid'].any(1).all():blockers.append('Some frames have no unambiguous estimated wrist; explicit validity consumption required')
        receipt=dict(schema_version='dex-estimated-provider-v1',source_identity=sample['source_identity'],
            frames=len(sample['source_time_s']),object_ids=sample['object_ids'],
            frames_with_wrist=int(sample['wrist_valid'].any(1).sum()),
            validity_semantics='Finite estimated geometry and converged fitting; not observed-joint visibility or calibrated accuracy',
            field_provenance=dict(hand_joints_world_m='estimated_RGBD',object_transforms='estimated_RGBD' if self.objects else 'unavailable',
                reference_clock=self.report.get('clock_provenance'),robot_model='known_system_external',evaluation_truth='not_loaded',
                world_frame=self.report['camera'].get('calibration_source')),
            generation_reference_is_evaluation_truth=False,ready_for_physical_retarget=not blockers,blockers=blockers,
            detailed_hand_estimate=dict(path=str(self.hand_path.resolve()),
                sha256=hashlib.sha256(self.hand_path.read_bytes()).hexdigest(),
                contains='Predicted MANO parameters, joints, detection and RGB-D quality; no motion truth',
                mesh_path=str((self.hand_path.parent/'MANO_MESHES_CAMERA.npz').resolve())
                    if (self.hand_path.parent/'MANO_MESHES_CAMERA.npz').exists() else None),
            retargeting_performed=False,main_runtime_modified=False)
        (output/'PROVIDER_RECEIPT.json').write_text(json.dumps(receipt,indent=2));return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hand',required=True,type=Path);p.add_argument('--objects',type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();print(json.dumps(EstimatedReferenceProvider(a.hand,a.objects).write(a.output),indent=2))
