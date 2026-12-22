"""Build finite measured scene boundaries without inventing load-bearing faces.

If hidden contact completion conflicts with Depth, it is rejected rather than
silently overriding the sensor. An observed front boundary remains usable as
collision geometry. No unmeasured floor or hidden top is asserted.
"""
from pathlib import Path
import argparse,itertools,json
import numpy as np
from .support_factors import sha
# Existing fixed numerical support-volume prior; not measured table thickness.
SUPPORT_VOLUME_THICKNESS_M=.01

def build(manifest,factors,output,gravity=None):
    manifest,factors,output=map(Path,[manifest,factors,output])
    if output.exists():raise FileExistsError('Scene evidence is immutable')
    m=json.loads(manifest.read_text());f=json.loads(factors.read_text())
    if f['source_manifest_sha256']!=sha(manifest):raise ValueError('Wrong sensor source')
    from .gravity_evidence import load as load_gravity,structural_angle_limit
    g=load_gravity(gravity,manifest) if gravity else None
    supports=[];reasons=[];cfg=dict(surface_thickness_m=SUPPORT_VOLUME_THICKNESS_M,plane_distance_m=f['settings']['plane_distance_m'])
    for row in f['rows']:
        if row['state']!='metric_face_and_boundary_estimated':continue
        x=np.array(row['horizontal_axis_camera']);z=np.array(row['structural_up_camera']);y=np.cross(z,x);basis=np.stack([x,y,z],axis=1)
        left,right=row['measured_front_horizontal_range_m'];front=row['front_plane']['offset_m']
        bottom=row['observed_front_vertical_range_m'][0];top=row['top_height_along_structural_up_m']
        local=np.array(list(itertools.product([left,right],[front,front+cfg['surface_thickness_m']],[bottom,top])))
        polygon=np.array([[left,front,top],[right,front,top],[right,front+cfg['surface_thickness_m'],top],[left,front+cfg['surface_thickness_m'],top]])@basis.T
        angle=None if g is None else float(np.rad2deg(np.arccos(np.clip(z@np.array(g['direction_camera']),-1,1))))
        supports.append(dict(component_id=row['support_id'],vertices_camera_m=polygon.tolist(),solid_vertices_camera_m=(local@basis.T).tolist(),
            normal_camera=z.tolist(),observed_face_normal_camera=(-y).tolist(),observations=row['front_plane']['points'],agent_region_points=row['front_plane']['points'],
            p95_fit_error_m=row['front_plane']['p95_fit_error_m'],surface_area_m2=float((right-left)*cfg['surface_thickness_m']),
            geometry_authority='Finite depth-measured front boundary, extruded inward using existing collider thickness',
            scene_role='observed_static_boundary',load_bearing_top_established=False,hidden_extent_measured=False,
            hidden_completion_used=False,gravity_angle_deg=angle))
        if g and angle>structural_angle_limit(g):reasons.append('Independent gravity disagrees with structural vertical')
    if not supports:reasons.append('No metric visible boundary')
    if not g:reasons.append('independent_visual_gravity_pending')
    T=None
    if supports:
        z=np.array(g['direction_camera']) if g else np.array(supports[0]['normal_camera']);z/=np.linalg.norm(z)
        x=np.array([1.,0,0]);x-=z*(x@z);x/=np.linalg.norm(x);rot=np.stack([x,np.cross(z,x),z]);center=np.mean(supports[0]['vertices_camera_m'],axis=0)
        T=np.eye(4);T[:3,:3]=rot;T[:3,3]=-rot@center
    inputs=[manifest,factors]+([Path(gravity)] if gravity else [])
    record=dict(schema='dex-measured-boundaries-v2',state='blocked' if reasons else 'proposed',sequence_id=m['sequence_id'],
        source_frames=len(m['frames']),source_duration_s=m['frames'][-1]['source_time_s'],supports=supports,settings=cfg,
        T_world_camera_estimated=None if T is None else T.tolist(),blocking_reasons=reasons,input_sha256={str(p.resolve()):sha(p) for p in inputs},
        object_trajectory_used=False,ground_truth_loaded=False,simulation_result_used=False,physical_admission=False,
        observed_scene_verified=False,world_gravity_authority=(g.get('authority','Independent RGB GeoCalib estimate, not robot extrinsic calibration') if g else 'Unknown up direction'),
        scope='Finite observed boundaries only; hidden load-bearing geometry and collision-free unknown space are not established',
        forbidden_fallbacks=['infinite floor','trajectory-fitted support disks','using image boundary meeting as verified 3D load-bearing contact'])
    output.mkdir(parents=True);(output/'OBSERVED_SCENE.json').write_text(json.dumps(record,indent=2));print(json.dumps({k:record[k] for k in ['schema','state','blocking_reasons']}));return record
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['manifest','factors','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--gravity',type=Path);build(**vars(p.parse_args()))
