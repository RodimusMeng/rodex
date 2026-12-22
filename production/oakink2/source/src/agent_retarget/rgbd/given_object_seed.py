"""Route the explicitly supplied time-zero pose into camera-space tracking.

No sequence/annotation archive is accepted. The first observed RGB may occur
after time zero: its refined pose is still an estimate, not another GT sample.
"""
from pathlib import Path
import numpy as np
from agent_retarget.common import digest
from .rgbd_contract import load_manifest,relative_file,rigid_transform


def load(initial_state,initial_sha256,manifest,object_id,*,calibration_manifest=None):
    from agent_retarget.rua.initial_conditions import load as load_initial
    initial_state,manifest=Path(initial_state).resolve(),Path(manifest).resolve()
    if digest(initial_state)!=initial_sha256:raise ValueError('Supplied initial-state input changed')
    m=load_manifest(manifest);given=load_initial(initial_state,source_id=m['sequence_id'])
    assets=[a for a in m['object_assets'] if a['object_id']==object_id]
    if len(assets)!=1 or object_id not in given['object_ids']:raise ValueError('One supplied initial object/asset binding is required')
    mesh=relative_file(manifest.parent,assets[0]['mesh'])
    if digest(mesh)!=given['assets'][object_id]['sha256']:raise ValueError('Tracking mesh differs from the supplied initial asset frame')
    camera=m['camera'];calibration_receipt=None
    if calibration_manifest is not None:
        from .observations import load as load_observations
        from .monocular_geometry import assert_same_rgb
        calibration_manifest=Path(calibration_manifest).resolve();original=load_observations(calibration_manifest)
        assert_same_rgb(calibration_manifest,manifest)
        if not np.array_equal(camera['T_world_camera'],original['camera'].get('T_world_camera')):
            raise ValueError('Metric input changed the measured camera transform')
        camera=original['camera'];calibration_receipt=digest(calibration_manifest)
    if camera.get('extrinsic_source')!='measured' or 'T_world_camera' not in camera:
        raise ValueError('Measured camera-to-calibration-source transform is required')
    source_from_camera=rigid_transform(camera['T_world_camera'])
    source_from_object=rigid_transform(given['object_transforms_calibration'][given['object_ids'].index(object_id)])
    pose=np.linalg.inv(source_from_camera)@source_from_object
    provenance=dict(schema='dex-given-time-zero-object-pose-seed-v1',source_id=m['sequence_id'],object_id=object_id,
        initial_state_sha256=initial_sha256,asset_sha256=digest(mesh),source_time_s=0.,
        original_measured_calibration_manifest_sha256=calibration_receipt,
        first_observed_time_s=float(m['frames'][0]['source_time_s']),
        coordinate_frame='Original supplied mesh to measured primary camera; before estimator mesh centering',
        initial_GT_only=True,post_initial_GT_loaded=False,
        first_observation_pose_is_refined_estimate=True,source_clock_unchanged=True)
    return pose,provenance
