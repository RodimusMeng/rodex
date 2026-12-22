"""Full FoundationPose on a predeclared sensor-only cohort, under a GPU lease.

Known CAD and an attributed SAM mask are inputs. A RUA seed can be selected
at any source frame and is tracked in both directions. No annotation
directory is accepted. The original scorer, refiner and iteration counts run
unchanged. In Prelude, recovery is requested explicitly and every candidate
remains bound to the same source and registered mesh.
"""
from pathlib import Path
from .rgbd_contract import intrinsics_at
import argparse
import hashlib
import json
import os
import sys
import time


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()


def continued_track(case, est, manifest_path, manifest, asset, seed, checkpoint, output, hands, tracking_view=None):
    from agent_retarget.common import dump
    from .object_recovery import read_mask_track, run_recovery
    from .segmentation import load_binary_mask, observed_mask

    parent_path=Path(case['parent_track']['path'])
    if digest(parent_path)!=case['parent_track']['sha256']:
        raise ValueError('Recovery parent track changed')
    parent=json.loads(parent_path.read_text())
    if (parent['object_ids']!=[asset['object_id']] or parent['input_manifest_sha256']!=digest(manifest_path)
            or parent['initial_mask_provenance']!=seed['mask_provenance']):
        raise ValueError('Recovery parent is not the same object, geometry and observed origin')
    raw=Path(case['observation_manifest'])
    identity=case['object_handle']
    candidates={}
    for binding in case.get('recovery_masks',[]):
        path=Path(binding['path'])
        if digest(path)!=binding['sha256']:
            raise ValueError('Retained SAM recovery mask receipt changed')
        for index,row in read_mask_track(path,raw,manifest_path,manifest,identity).items():
            previous=candidates.get(index)
            distance=abs(index-row['origin_frame']) if row['origin_frame'] is not None else len(manifest['frames'])
            if previous is None or distance<previous['origin_distance']:
                candidates[index]=dict(row,origin_distance=distance)
    for binding in case['observed_seeds']:
        for key in ('seeds','masks'):
            if digest(binding[key]['path'])!=binding[key]['sha256']:
                raise ValueError('Observed recovery seed inputs changed')
        other=observed_mask(raw,binding['seeds']['path'],binding['masks']['path'],identity)
        mask_path=other['mask_root']/other['initial_mask']
        width,height=(manifest['camera'][key] for key in ('width','height'))
        candidates[other['seed_index']]=dict(path=mask_path,mask=load_binary_mask(mask_path,width,height),
                                           provenance=other['mask_provenance'])
    anchors={}
    for binding in case.get('geometry_anchors',[]):
        path=Path(binding['path'])
        if digest(path)!=binding['sha256']:
            raise ValueError('Recovery geometry anchor changed')
        witness=json.loads(path.read_text())
        index=witness['frame_index']
        if (index not in candidates or witness['state']!='supported'
                or witness['input_manifest_sha256']!=digest(manifest_path)
                or witness['object_id']!=asset['object_id']
                or witness['mesh_sha256']!=digest(manifest_path.parent/asset['mesh'])
                or witness['mask_sha256']!=candidates[index]['provenance']['mask_sha256']):
            raise ValueError('Geometry anchor does not match the registered object and source mask')
        anchors[index]=witness
    value,summary=run_recovery(est,manifest_path,parent,case,checkpoint,
                               candidates=candidates,supported_anchors=anchors,output=output,hands=hands,
                               tracking_view=tracking_view)
    summary['parent']=case['parent_track']
    summary['evidence']=[*case.get('recovery_masks',[]),*case.get('geometry_anchors',[]),
                         *(item[key] for item in case['observed_seeds'] for key in ('seeds','masks'))]
    if camera_grid:=case.get('tracking_camera'):
        summary['evidence'].append(camera_grid)
    result=dict(value,automatic_seed_recovery=summary)
    dump(output/'ESTIMATED_OBJECT_REFERENCE.json',result)
    return result


def run(args):
    if not os.environ.get('DEX_RGBD_GPU_LEASE'):
        raise RuntimeError('Start through lease_worker.py, not an unleased GPU process')
    sys.path.insert(0,str(args.foundationpose.resolve()))
    from estimater import FoundationPose,ScorePredictor,PoseRefinePredictor
    from Utils import set_seed,draw_posed_3d_box
    import nvdiffrast.torch as dr
    import numpy as np
    import trimesh
    import imageio.v2 as imageio
    import cv2
    from .foundationpose_adapter import estimate_sequence
    from .rgbd_contract import load_manifest,relative_file
    plan=json.loads(args.plan.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    status_root=args.status_root or args.output
    status_root.mkdir(parents=True,exist_ok=True)
    weights=args.foundationpose/'weights'
    hashes={str(p.relative_to(weights)):digest(p) for p in sorted(weights.glob('*/*')) if p.is_file()}
    checkpoint=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    scorer=ScorePredictor();refiner=PoseRefinePredictor();glctx=dr.RasterizeCudaContext()
    results=[];started=time.time()
    for case in plan['cases']:
        key=case['sequence'];manifest_path=args.sensors/key/'OBJECT_INPUT.json'
        manifest=load_manifest(manifest_path)
        tracking_view=None
        if camera_grid:=case.get('tracking_camera'):
            from .visual_support import RGBMap

            if digest(camera_grid['path'])!=camera_grid['sha256']:
                raise ValueError('The declared tracking calibration changed')
            tracking_view=RGBMap(Path(case['observation_manifest']),Path(camera_grid['path']))
        asset_index=case.get('asset_index',0)
        if len(manifest['object_assets'])!=1 and 'asset_index' not in case:
            raise ValueError('Multiple declared assets require an explicit host binding')
        if type(asset_index) is not int or not 0<=asset_index<len(manifest['object_assets']):
            raise ValueError('Invalid declared asset binding')
        asset=manifest['object_assets'][asset_index]
        output=args.output/key;output.mkdir(parents=True,exist_ok=False)
        mesh=trimesh.load(relative_file(manifest_path.parent,asset['mesh']),force='mesh')
        # GLB stores a PBR material; upstream FoundationPose reads SimpleMaterial.image.
        # Trimesh preserves the base-color texture and UV coordinates in this conversion.
        material_conversion=None
        if mesh.visual.kind=='texture' and not hasattr(mesh.visual.material,'image'):
            original_type=type(mesh.visual.material).__name__
            mesh.visual.material=mesh.visual.material.to_simple()
            material_conversion=dict(source=original_type,target=type(mesh.visual.material).__name__,
                geometry_changed=False,uv_changed=False)
        seed_fields={'seed_manifest','mask_manifest','object_handle'}
        if case.get('given_initial_state'):
            from .given_object_seed import load as given_seed
            pose,provenance=given_seed(case['given_initial_state'],case['given_initial_state_sha256'],manifest_path,asset['object_id'],calibration_manifest=case.get('observation_manifest'))
            seed=dict(initial_mask=None,mask_provenance=None,seed_index=0,initial_pose_camera=pose,initial_pose_provenance=provenance)
        elif seed_fields.intersection(case):
            if not seed_fields.issubset(case):raise ValueError('Incomplete observed seed binding')
            from .segmentation import observed_mask
            observed=Path(case.get('observation_manifest',manifest_path))
            if observed.resolve()!=manifest_path.resolve():
                from .monocular_geometry import assert_same_rgb
                assert_same_rgb(observed,manifest_path)
            seed=observed_mask(observed,case['seed_manifest'],case['mask_manifest'],case['object_handle'])
        else:
            seed=dict(initial_mask='INITIAL_MASK.png',mask_provenance=json.loads((manifest_path.parent/'INITIAL_MASK.json').read_text()),seed_index=0)
        mask=seed['mask_provenance']
        hands=None
        if hand_reference:=case.get('hand_reference'):
            hand_path=Path(hand_reference['path'])
            if digest(hand_path)!=hand_reference['sha256']:
                raise ValueError('Frozen hand estimate for the seed window changed')
            hands=json.loads(hand_path.read_text())
        set_seed(0)
        est=FoundationPose(model_pts=mesh.vertices,model_normals=mesh.vertex_normals,
            mesh=mesh,scorer=scorer,refiner=refiner,glctx=glctx,debug=0,debug_dir=str(output/'internal'))
        bounds=np.asarray(mesh.bounds)
        fps=1/np.median(np.diff([r['source_time_s'] for r in manifest['frames']]))
        writer=imageio.get_writer(output/'OBJECT_TRACKING.mp4',fps=float(fps),codec='libx264',quality=7,macro_block_size=1)
        pose_rows=[]
        short_views=[]
        def frame(i,rgb,row):
            canvas=rgb.copy()
            k=tracking_view.K if tracking_view is not None else intrinsics_at(manifest,i)
            if row['object_estimates']:
                pose=np.asarray(row['object_estimates'][0]['T_camera_object'])
                canvas=draw_posed_3d_box(k,canvas,pose,bounds)
            if case.get('short_window') and (i in recovery_views if recovering else abs(i-seed['seed_index'])<=2):
                from .fp_registration import outline

                candidate = (row['object_estimates'][0]['T_camera_object'] if row['object_estimates'] else
                             row['diagnostics'].get('rejected_pose_camera'))
                if candidate is not None:
                    silhouette=outline(mesh.vertices,mesh.faces,np.asarray(candidate),k,rgb.shape[:2])
                    edges=cv2.Canny(silhouette.astype(np.uint8)*255,60,150)>0
                    canvas[edges]=(255,190,0)
                for relation in row['diagnostics'].get('hand_object_image_relation',[]):
                    for name in ('pinch_px','palm_px'):
                        cv2.circle(canvas,tuple(np.rint(relation[name]).astype(int)),4,(0,225,255),2)
                short_views.append((i,canvas.copy(),bool(row['object_estimates'])))
            cv2.putText(canvas,f"{key} / estimated object / frame {i}",(10,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            writer.append_data(canvas)
            pose_rows.append(row)
            if i%20==0:
                (status_root/'PROGRESS.json').write_text(json.dumps(dict(state='running',sequence=key,frames=i+1,total_frames=len(manifest['frames']),completed=len(results)),indent=2))
                (output/'POSE_CHECKPOINT.json').write_text(json.dumps(pose_rows))
        recovering=bool(case.get('parent_track'))
        recovery_views=[]
        try:
            if recovering:
                from .rgbd_contract import read_rgb
                from PIL import Image

                result=continued_track(case,est,manifest_path,manifest,asset,seed,checkpoint,output,hands,tracking_view)
                interesting=sorted(set(result.get('repair_review_frames',[])) | {seed['seed_index']})
                recovery_views=sorted({interesting[int(i)] for i in np.linspace(0,len(interesting)-1,min(8,len(interesting)))})
                for i,row in enumerate(result['frames']):
                    if tracking_view is None:
                        rgb=read_rgb(manifest_path,manifest,i)
                    else:
                        with Image.open(tracking_view.image(i)) as image:
                            rgb=np.asarray(image.convert('RGB'))
                    frame(i,rgb,row)
            else:
                recovery = dict(interval=case['tracking_interval']) if 'tracking_interval' in case else {}
                if case.get('rgb_preferred'):
                    recovery['skip_depth']=True
                result=estimate_sequence(est,manifest_path,asset['object_id'],checkpoint_sha256=checkpoint,
                    output=output/'ESTIMATED_OBJECT_REFERENCE.json',on_frame=frame,
                    compare_seed=case.get('compare_seed',False),short_window=case.get('short_window',False),
                    operation=case.get('source_operation'),hands=hands,
                    recovery=recovery or None,tracking_view=tracking_view,**seed)
        finally:writer.close()
        (output/'POSE_CHECKPOINT.json').unlink(missing_ok=True)
        receipt=dict(sequence=key,frames=len(result['frames']),pose_estimates=result['pose_estimates'],
            initial_registration_success=result['initial_registration_success'],input_manifest_sha256=digest(manifest_path),
            mesh_sha256=digest(relative_file(manifest_path.parent,asset['mesh'])),weights_sha256=hashes,
            initial_mask=mask,registration_iterations=result['registration_iterations'],initial_refinement_iterations=result.get('initial_refinement_iterations'),tracking_iterations=2,ground_truth_motion_loaded=False,
            initial_GT_supplied=result.get('initial_GT_supplied',False),supplied_initial_pose_provenance=result.get('supplied_initial_pose_provenance'),post_initial_GT_loaded=False,
            seed_frame_index=result['seed_frame_index'],processing_order=result['processing_order'],
            material_adapter=material_conversion,
            GPU_lease=os.environ['DEX_RGBD_GPU_LEASE'],retargeting_performed=False)
        if tracking_view is not None:
            receipt['tracking_camera']=camera_grid
        if short_views:
            from PIL import Image, ImageDraw

            tiles=[]
            for index,rgb,retained in short_views:
                tile=Image.fromarray(rgb)
                tile.thumbnail((360,360))
                tiles.append((index,tile,retained))
            sheet=Image.new('RGB',(365*len(tiles),max(tile.height for _,tile,_ in tiles)+24),(20,25,34))
            label=ImageDraw.Draw(sheet)
            for offset,(index,tile,retained) in enumerate(tiles):
                x=offset*365
                label.text((x+4,5),f'F{index} / '+('retained' if retained else 'needs new evidence'),fill='white')
                sheet.paste(tile,(x,24))
            image=output/'FP_SHORT_WINDOW.jpg'
            sheet.save(image,quality=88)
            receipt['short_window_review']=dict(path=image.name,sha256=digest(image))
            receipt['source_operation']=case.get('source_operation')
            receipt['hand_reference']=case.get('hand_reference')
        (output/'RECEIPT.json').write_text(json.dumps(receipt,indent=2));results.append(receipt)
    summary=dict(state='complete',elapsed_s=time.time()-started,cases=results,retargeting_performed=False)
    (status_root/'SUMMARY.json').write_text(json.dumps(summary,indent=2))
    (status_root/'PROGRESS.json').write_text(json.dumps(dict(state='complete',completed=len(results)),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--foundationpose',type=Path,required=True)
    p.add_argument('--sensors',type=Path,required=True);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--status-root',type=Path)
    run(p.parse_args())
