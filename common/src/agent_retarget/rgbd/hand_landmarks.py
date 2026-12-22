"""Full WiLoR image landmark inference for calibrated multi-camera reconstruction.

Same backbone, refinement, detector and projection as wilor_frontend. This
interface needs only RGB and exposes no original hand/object annotation loader.
Metric translation is subsequently reconstructed from the original cameras.
"""
from pathlib import Path
import os
import sys
import numpy as np


class HandLandmarks:
    def __init__(self,source,weights,device='cuda:0'):
        import torch
        from agent_retarget.common import digest
        source,weights=Path(source).resolve(),Path(weights).resolve()
        sys.path.insert(0,str(source))
        from ultralytics import YOLO
        from wilor.configs import get_config
        from wilor.models import WiLoR
        torch.set_num_threads(min(8,os.cpu_count() or 1))
        cfg=get_config(str(weights/'model_config.yaml'),update_cachedir=False);cfg.defrost()
        cfg.MODEL.BBOX_SHAPE=[192,256];cfg.MODEL.BACKBONE.pop('PRETRAINED_WEIGHTS',None)
        cfg.MANO.MODEL_PATH=str(source/'mano_data/mano');cfg.MANO.DATA_DIR=str(source/'mano_data')
        cfg.MANO.MEAN_PARAMS=str(source/'mano_data/mano_mean_params.npz');cfg.freeze()
        self.model=WiLoR(cfg,init_renderer=False)
        checkpoint=torch.load(weights/'wilor_final.ckpt',map_location='cpu',weights_only=False)
        loaded=self.model.load_state_dict(checkpoint['state_dict'],strict=False)
        missing=[k for k in loaded.missing_keys if k.startswith(('backbone.','refine_net.'))]
        if missing:raise ValueError('Full hand-model perception weights missing: '+str(missing[:8]))
        del checkpoint
        self.model=self.model.to(device).eval()
        # The pinned official detector predates PyTorch's weights_only default
        # change. Scope full loading to that one caller-bound local checkpoint;
        # do not alter global defaults or installed ultralytics/torch packages.
        from unittest.mock import patch
        detector=(weights/'detector.pt').resolve();load=torch.load
        def detector_load(file,*args,**kwargs):
            if isinstance(file,(str,Path)) and Path(file).resolve()==detector:
                kwargs.setdefault('weights_only',False)
            return load(file,*args,**kwargs)
        with patch('torch.load',detector_load):self.detector=YOLO(str(detector))
        self.detector.to(device)
        self.cfg,self.device=cfg,device
        self.provenance=dict(backend='full_WiLoR_fcb9113',checkpoint_sha256=digest(weights/'wilor_final.ckpt'),
            detector_sha256=digest(weights/'detector.pt'),original_hand_GT_loaded=False,object_GT_loaded=False,
            full_backbone_and_refinement=True,block_dropping=False,metric_depth_inferred=False)

    def predict(self,rgb):
        import torch
        from wilor.datasets.vitdet_dataset import ViTDetDataset
        from wilor.utils import recursive_to
        from wilor.utils.renderer import cam_crop_to_full
        rgb=np.asarray(rgb)
        if rgb.ndim!=3 or rgb.shape[2]!=3:raise ValueError('Original RGB image required')
        bgr=rgb[:,:,::-1].copy();detected=self.detector(bgr,conf=.3,verbose=False)[0]
        boxes=[];sides=[];scores=[]
        for det in detected:
            values=det.boxes.data.detach().cpu().numpy().reshape(-1)
            boxes.append(values[:4]);scores.append(float(values[4]));sides.append(float(values[5]))
        if not boxes:return []
        dataset=ViTDetDataset(self.cfg,bgr,np.asarray(boxes),np.asarray(sides),rescale_factor=2.,fp16=False)
        loader=torch.utils.data.DataLoader(dataset,batch_size=4,shuffle=False,num_workers=0)
        rows=[];cursor=0
        for batch in loader:
            batch=recursive_to(batch,torch.device(self.device))
            with torch.inference_mode():prediction=self.model(batch)
            cam=prediction['pred_cam'].clone();cam[:,1]*=2*batch['right']-1
            focal=self.cfg.EXTRA.FOCAL_LENGTH/self.cfg.MODEL.IMAGE_SIZE*batch['img_size'].max()
            translation=cam_crop_to_full(cam,batch['box_center'].float(),batch['box_size'].float(),batch['img_size'].float(),focal).cpu().numpy()
            for j in range(len(cam)):
                right=bool(float(batch['right'][j]));local=prediction['pred_keypoints_3d'][j].cpu().numpy().copy()
                local[:,0]*=1. if right else -1.
                mono=local+translation[j]
                uv=mono[:,:2]/mono[:,2:3]*float(focal)+[rgb.shape[1]/2,rgb.shape[0]/2]
                if not np.isfinite(uv).all() or not np.isfinite(local).all():raise ValueError('Non-finite predicted hand')
                rows.append(dict(side='right' if right else 'left',detector_score=scores[cursor],
                    bbox_pixels=boxes[cursor].tolist(),uv_pixels=uv.tolist(),local_joints_camera_m=local.tolist(),
                    mano_root_camera=prediction['pred_mano_params']['global_orient'][j].cpu().numpy().reshape(3,3).tolist()))
                cursor+=1
        return rows
