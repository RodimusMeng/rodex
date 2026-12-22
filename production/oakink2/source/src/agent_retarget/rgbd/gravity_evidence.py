"""One attributed up-direction contract for supplied frames and visual estimates."""
from pathlib import Path
import json
import numpy as np
from agent_retarget.common import digest,dump

VISUAL='dex-visual-gravity-v1'
CALIBRATED='dex-calibrated-frame-gravity-v1'


def _calibrated_direction(manifest,declaration,raw_manifest):
    from .rgbd_contract import rigid_transform
    m=json.loads(Path(manifest).read_text());raw=json.loads(Path(raw_manifest).read_text());spec=json.loads(Path(declaration).read_text())
    if (spec.get('schema')!='dex-calibration-frame-convention-v1' or spec.get('authority')!='declared_coordinate_convention'
            or spec.get('GT_motion_pose_contact_used') is not False or not str(spec.get('coordinate_definition','')).strip()):
        raise ValueError('Explicit independent calibration-frame convention is required')
    camera=raw['camera'];metric=m['camera']
    if camera.get('extrinsic_source')!='measured' or metric.get('calibration_source')!='measured':
        raise ValueError('Estimated or undeclared extrinsics cannot establish a supplied frame')
    transform=rigid_transform(camera['T_world_camera']);other=rigid_transform(metric['T_world_camera'])
    if not np.allclose(transform,other,atol=1e-10,rtol=0):raise ValueError('Depth and original RGB use different measured frames')
    if ([x['source_time_s'] for x in m['frames']]!=[x['source_time_s'] for x in raw['frames']]
            or m.get('source_interval_s')!=raw.get('source_interval_s')):
        raise ValueError('Original source clock changed')
    for rgb,depth in zip(raw['frames'],m['frames']):
        # RGB-only source contracts store measured K on each frame, not the
        # top-level camera. Keep that authority rather than inventing a tag.
        if (rgb.get('calibration_source',camera.get('calibration_source'))!='measured'
                or depth.get('calibration_source',metric.get('calibration_source'))!='measured'):
            raise ValueError('Source intrinsics must retain measured authority')
        if not np.array_equal(rgb.get('intrinsics',camera.get('intrinsics')),depth.get('intrinsics',metric.get('intrinsics'))):
            raise ValueError('Measured RGB intrinsics changed in depth preprocessing')
    if spec.get('coordinate_source_code'):
        if digest(spec['coordinate_source_code'])!=spec['coordinate_source_sha256']:raise ValueError('Coordinate convention implementation changed')
    up=np.asarray(spec['up_vector_calibration'],float)
    if up.shape!=(3,) or not np.isfinite(up).all() or np.linalg.norm(up)<1e-9:raise ValueError('Declared calibration up is invalid')
    up=up/np.linalg.norm(up)
    return transform[:3,:3].T@up,spec


def build(manifest,declaration,raw_manifest,output):
    manifest,declaration,raw_manifest,output=map(lambda p:Path(p).resolve(),(manifest,declaration,raw_manifest,output))
    if output.exists():return load(output,manifest)
    up,spec=_calibrated_direction(manifest,declaration,raw_manifest)
    record=dict(schema=CALIBRATED,source_manifest_sha256=digest(manifest),direction_camera=up.tolist(),
        authority='Supplied measured extrinsics and explicit coordinate convention',
        raw_manifest=str(raw_manifest),frame_declaration=str(declaration),coordinate_definition=spec['coordinate_definition'],
        input_sha256={str(p):digest(p) for p in (manifest,declaration,raw_manifest)},
        dataset_motion_truth_loaded=False,object_estimates_used=False,GT_motion_pose_contact_used=False,
        absolute_angular_uncertainty_deg=None,uncertainty_note='No fabricated model confidence or zero angular error; direction is derived from supplied frame authority',
        physical_scene_admission=False,task_success=False,calibration_values_changed=False)
    dump(output,record);return record


def load(path,manifest):
    path,manifest=Path(path).resolve(),Path(manifest).resolve();g=json.loads(path.read_text())
    if (g.get('schema') not in (VISUAL,CALIBRATED) or g.get('source_manifest_sha256')!=digest(manifest)
            or g.get('dataset_motion_truth_loaded') is not False or g.get('object_estimates_used') is not False):
        raise ValueError('Independent, same-source gravity/frame evidence is required')
    up=np.asarray(g['direction_camera'],float)
    if up.shape!=(3,) or not np.isfinite(up).all() or not np.isclose(np.linalg.norm(up),1.,atol=1e-5):raise ValueError('Invalid attributed up direction')
    if g['schema']==CALIBRATED:
        for p,h in g['input_sha256'].items():
            if digest(p)!=h:raise ValueError('Supplied frame evidence changed')
        expected,_=_calibrated_direction(manifest,g['frame_declaration'],g['raw_manifest'])
        if not np.allclose(up,expected,atol=1e-10,rtol=0):raise ValueError('Stored up direction contradicts measured frame')
    return g


def structural_angle_limit(g):
    # Preserve the existing five-degree structural floor. No invented
    # uncertainty is assigned to supplied calibration.
    return 5. if g['schema']==CALIBRATED else max(5.,3*float(g['p95_sample_direction_deviation_deg']))


def resolve(plan,geometry_manifest,output,fallback):
    """Known supplied frames take precedence over optional model inference."""
    declaration=plan.get('calibration_frame_convention')
    if not declaration:return fallback()
    declaration=Path(declaration).resolve()
    if plan['input_sha256'].get(str(declaration))!=digest(declaration):
        raise ValueError('Bind the supplied calibration-frame authority before use')
    manifest=Path(geometry_manifest()).resolve();key=digest(manifest)[:16]+'_'+digest(declaration)[:16]
    target=Path(output)/'frame_infrastructure'/key/'GRAVITY.json'
    build(manifest,declaration,plan['manifest'],target);load(target,manifest)
    return target


def bind_bundle(bundle,plan,gravity):
    """Carry the same supplied-frame authority into the native consumer."""
    bundle=Path(bundle);path=bundle/'BUNDLE.json';record=json.loads(path.read_text())
    declaration=Path(plan['calibration_frame_convention']).resolve()
    if plan['input_sha256'].get(str(declaration))!=digest(declaration):
        raise ValueError('Supplied frame convention changed before bundle handoff')
    g=load(gravity,record['metric_manifest'])
    if g['schema']!=CALIBRATED or Path(g['frame_declaration']).resolve()!=declaration:
        raise ValueError('One measured frame must be used by scene and bundle')
    with np.load(bundle/'MOTION.npz',allow_pickle=False) as z:world=z['world_from_source']
    if not np.allclose(world[2,:3],g['direction_camera'],atol=1e-7,rtol=0):
        raise ValueError('Scene orientation contradicts supplied up; refit scene with current frame authority')
    record['calibration_frame_authority']=dict(declaration=str(declaration),declaration_sha256=digest(declaration),
        gravity=str(Path(gravity).resolve()),gravity_sha256=digest(gravity),up_reference=g['direction_camera'])
    record['world_alignment']='Observed workspace anchor; up from supplied measured extrinsics and explicit coordinate convention'
    record['input_sha256'].update({str(declaration):digest(declaration),str(Path(gravity).resolve()):digest(gravity)})
    dump(path,record)
    return record
