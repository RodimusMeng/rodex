"""Full WiLoR + calibrated RGB-D hand-reference experiment.

Uses the official full backbone/refinement and detector. No block dropping,
truth hand boxes, MANO labels or object motion is read. Output remains an
estimated reference, separate from fixed evaluation targets and physics.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
from .rgbd_contract import intrinsics_at
import argparse
import hashlib
import json
import os
import sys
import time
import numpy as np
from .rgbd_contract import load_manifest,read_frame,wrist_frame,InputError
from .depth_alignment import align_translation


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_json(value):
    if isinstance(value,np.ndarray):return safe_json(value.tolist())
    if isinstance(value,np.generic):return safe_json(value.item())
    if isinstance(value,list):return [safe_json(x) for x in value]
    if isinstance(value,dict):return {k:safe_json(v) for k,v in value.items()}
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def run(source,weights,data,out,device='cpu',wait_input_s=0,resume=False,*,detector_confidence=.3):
    if not 0 < detector_confidence < 1:
        raise InputError('Detector confidence must lie strictly between zero and one')
    if device == 'mps':
        raise InputError('MPS projection failed CPU parity; use the full CPU backend. No MPS results may be used as references.')
    source=source.resolve();weights=weights.resolve();data=data.resolve();out=out.resolve();out.mkdir(parents=True,exist_ok=True)
    receipt_path=out/'FRONTEND_RECEIPT.json'
    prior_receipt=json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    os.environ['MPLCONFIGDIR']=str(out/'.cache/matplotlib');os.environ['YOLO_CONFIG_DIR']=str(out/'.cache/ultralytics')
    os.environ['YOLO_AUTOINSTALL']='False'
    if sys.platform=='darwin':os.environ['PYOPENGL_PLATFORM']='darwin'
    sys.path.insert(0,str(source))
    initialized=time.time()
    (out/'STATUS.json').write_text(json.dumps(dict(state='loading_full_model',device=device)))
    import torch
    import cv2
    from ultralytics import YOLO
    from wilor.configs import get_config
    from wilor.models import WiLoR
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    from wilor.utils import recursive_to
    from wilor.utils.renderer import cam_crop_to_full
    torch.set_num_threads(min(8,os.cpu_count() or 1))
    cfg=get_config(str(weights/'model_config.yaml'),update_cachedir=False);cfg.defrost()
    cfg.MODEL.BBOX_SHAPE=[192,256];cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS',None)
    cfg.MANO.MODEL_PATH=str(source/'mano_data/mano');cfg.MANO.DATA_DIR=str(source/'mano_data')
    cfg.MANO.MEAN_PARAMS=str(source/'mano_data/mano_mean_params.npz');cfg.freeze()
    model=WiLoR(cfg,init_renderer=False)
    checkpoint=torch.load(weights/'wilor_final.ckpt',map_location='cpu',weights_only=False)
    loaded=model.load_state_dict(checkpoint['state_dict'],strict=False)
    # A missing perception tensor is not an acceptable "working" fallback.
    missing=[k for k in loaded.missing_keys if k.startswith(('backbone.','refine_net.'))]
    if missing:raise ValueError('Full-model perception weights missing: '+str(missing[:8]))
    del checkpoint
    model=model.to(device).eval()
    # The pinned WiLoR detector is an Ultralytics model checkpoint rather
    # than a tensor-only state dict. Scope legacy loading to this constructor.
    legacy_key='TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'
    previous_legacy=os.environ.get(legacy_key)
    os.environ[legacy_key]='1'
    try:
        detector=YOLO(str(weights/'detector.pt'))
    finally:
        if previous_legacy is None:
            os.environ.pop(legacy_key,None)
        else:
            os.environ[legacy_key]=previous_legacy
    detector.to(device)
    while json.loads((data/'DOWNLOAD_STATUS.json').read_text())['state']!='complete':
        if time.time()-initialized>wait_input_s:raise TimeoutError('Frozen input cohort is not yet complete')
        (out/'STATUS.json').write_text(json.dumps(dict(state='awaiting_complete_frozen_input',device=device,elapsed_s=time.time()-initialized)))
        time.sleep(5)
    cohort=json.loads((data/'COHORT.json').read_text());summaries=[];started=time.time();processed=0
    def progress(state,**extra):
        p=out/'STATUS.json';temp=p.with_suffix('.new')
        temp.write_text(json.dumps(dict(state=state,processed_frames=processed,
            total_frames=sum(r['selected_frames'] for r in cohort['rows']),device=device,
            elapsed_s=time.time()-started,completed_sequences=len(summaries),**extra),indent=2));temp.replace(p)
    progress('running')
    def summarize(sequence,records,split):
        return dict(sequence=sequence,frames=len(records),frames_with_hand=sum(bool(r['hands']) for r in records),
            depth_fused_hands=sum(h['quality']['depth_fused'] for r in records for h in r['hands']),
            detected_hands=sum(len(r['hands']) for r in records),split=split)
    for selection in cohort['rows']:
        sequence=selection['sequence'];manifest_path=data/'sensors'/sequence/'INPUT.json';m=load_manifest(manifest_path)
        world=np.asarray(m['camera']['T_world_camera']);records=[];meshes=[]
        target=out/sequence;target.mkdir(parents=True,exist_ok=True)
        if resume and (target/'ESTIMATED_HAND_REFERENCE.json').exists() and (target/'MANO_MESHES_CAMERA.npz').exists():
            previous=json.loads((target/'ESTIMATED_HAND_REFERENCE.json').read_text())
            previous_device=previous.get('inference_device')
            # The first complete CPU export recorded device/checkpoint at batch
            # level. Validate that receipt instead of rewriting frozen outputs.
            if previous_device is None:
                assert sequence in {r['sequence'] for r in prior_receipt.get('sequences',[])}, 'Missing prior sequence receipt'
                assert prior_receipt.get('checkpoint_sha256')==digest(weights/'wilor_final.ckpt'), 'Prior weights differ'
                assert prior_receipt.get('detector_sha256')==digest(weights/'detector.pt'), 'Prior detector differs'
                previous_device=prior_receipt.get('device')
            if (previous['input_manifest_sha256']!=digest(manifest_path) or
                    previous_device!=device or previous.get('detector_confidence', .3)!=detector_confidence or
                previous['hand_backend']!='full_WiLoR_fcb9113_RGBD_translation_fusion' or
                not previous['full_backbone_and_refinement'] or previous['block_dropping'] or
                previous['mano_or_mocap_truth_loaded'] or previous['object_truth_loaded'] or
                len(previous['frames'])!=len(m['frames'])):
                raise ValueError('Cannot resume a different input or estimator condition')
            processed+=len(previous['frames']);summaries.append(summarize(sequence,previous['frames'],selection['split']))
            progress('running');continue
        for i,frame in enumerate(m['frames']):
            K=intrinsics_at(m,i)
            rgb,depth=read_frame(manifest_path,m,i);bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            detected=detector(bgr,conf=detector_confidence,verbose=False)[0]
            boxes=[];right=[];scores=[]
            for det in detected:
                values=det.boxes.data.detach().cpu().numpy().reshape(-1)
                boxes.append(values[:4]);scores.append(float(values[4]));right.append(float(values[5]))
            hands=[]
            if boxes:
                dataset=ViTDetDataset(cfg,bgr,np.asarray(boxes),np.asarray(right),rescale_factor=2.0,fp16=False)
                loader=torch.utils.data.DataLoader(dataset,batch_size=4,shuffle=False,num_workers=0)
                cursor=0
                for batch in loader:
                    batch=recursive_to(batch,torch.device(device))
                    with torch.inference_mode():prediction=model(batch)
                    cam=prediction['pred_cam'].clone();multiplier=2*batch['right']-1;cam[:,1]*=multiplier
                    # For 2D prediction use the official model projection. Metric
                    # translation is independently re-estimated using real K/depth.
                    focal=cfg.EXTRA.FOCAL_LENGTH/cfg.MODEL.IMAGE_SIZE*batch['img_size'].max()
                    monocular_t=cam_crop_to_full(cam,batch['box_center'].float(),batch['box_size'].float(),batch['img_size'].float(),focal).cpu().numpy()
                    for j in range(len(cam)):
                        side='right' if float(batch['right'][j]) else 'left';sign=1. if side=='right' else -1.
                        local=prediction['pred_keypoints_3d'][j].cpu().numpy().copy();local[:,0]*=sign
                        verts=prediction['pred_vertices'][j].cpu().numpy().copy();verts[:,0]*=sign
                        mono=local+monocular_t[j];uv=mono[:,:2]/mono[:,2:3]*float(focal)+np.array([rgb.shape[1]/2,rgb.shape[0]/2])
                        initial=monocular_t[j].copy();initial[2]*=K[0,0]/float(focal)
                        translation,quality=align_translation(local,uv,depth,K,initial);camera_joints=local+translation
                        camera_vertices=verts+translation;world_joints=camera_joints@world[:3,:3].T+world[:3,3]
                        try:pose=wrist_frame(camera_joints,world);valid=True;reason=None
                        except InputError as e:pose=None;valid=False;reason=str(e)
                        params={k:v[j].cpu().numpy() for k,v in prediction['pred_mano_params'].items()}
                        hands.append(dict(side_estimate=side,detector_score=scores[cursor],bbox_pixels=boxes[cursor],
                            uv_pixels=uv,joints_camera_m=camera_joints,joints_world_m=world_joints,
                            T_world_anatomical_wrist=pose,wrist_valid=valid,invalid_reason=reason,
                            mano_parameters=params,mano_vertex_record=len(meshes),quality=quality,source='estimated'))
                        meshes.append(dict(frame=i,side=side,vertices=camera_vertices));cursor+=1
            duplicates={h['side_estimate'] for h in hands if sum(k['side_estimate']==h['side_estimate'] for k in hands)>1}
            native_indices=m.get('clock_provenance',{}).get('native_frame_indices')
            records.append(dict(source_time_s=frame['source_time_s'],native_frame_index=native_indices[i] if native_indices is not None else None,
                hands=hands,side_assignment_valid=not duplicates,
                object_estimates=[],object_pose_state='Not estimated; object branch remains separate'))
            processed+=1
            if processed%10==0:progress('running',current_sequence=sequence)
        atomic_npz(np.savez_compressed, target/'MANO_MESHES_CAMERA.npz',
            vertices_camera_m=np.asarray([v['vertices'] for v in meshes],dtype=np.float32).reshape(-1,778,3),
            frame_index=np.asarray([v['frame'] for v in meshes]),hand_side=np.asarray([v['side'] for v in meshes]),faces=model.mano.faces)
        report=dict(schema_version='dex-estimated-reference-v1',sequence_id=m['sequence_id'],frames=records,camera=m['camera'],
            clock_provenance=m.get('clock_provenance'),input_manifest_sha256=digest(manifest_path),
            source='estimated',hand_backend='full_WiLoR_fcb9113_RGBD_translation_fusion',inference_device=device,
            detector_confidence=detector_confidence,
            mano_or_mocap_truth_loaded=False,object_truth_loaded=False,truth_boxes_used=False,
            model_prior='Existing licensed MANO_RIGHT tensor prior converted in research only',
            full_backbone_and_refinement=True,block_dropping=False,robot_palm_calibration_applied=False,
            robot_world_alignment_applied=False,
            retargeting_performed=False,object_pose_estimation_performed=False)
        (target/'ESTIMATED_HAND_REFERENCE.json').write_text(json.dumps(safe_json(report),indent=2,allow_nan=False))
        summary=summarize(sequence,records,selection['split'])
        summaries.append(summary);progress('running')
    result=dict(state='complete',sequences=summaries,device=device,elapsed_s=time.time()-started,
        checkpoint_sha256=digest(weights/'wilor_final.ckpt'),detector_sha256=digest(weights/'detector.pt'),
        model_load_missing_keys=list(loaded.missing_keys),model_load_unexpected_keys=list(loaded.unexpected_keys),
        frozen_cohort_sha256=digest(data/'COHORT.json'),no_truth_motion_or_boxes=True,
        note='Detection/fusion coverage only; no task success or pose accuracy inferred.')
    (out/'FRONTEND_RECEIPT.json').write_text(json.dumps(result,indent=2));progress('complete');print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--wait-input-s',type=int,default=0);p.add_argument('--resume',action='store_true')
    a=p.parse_args();run(a.source,a.weights,a.data,a.output,a.device,a.wait_input_s,a.resume)
