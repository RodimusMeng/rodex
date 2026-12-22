"""One explicit geometric camera convention for generated reference views."""
import numpy as np


def normalize(requested,base_azimuth,base_mujoco_elevation):
    if requested is None:
        requested=[dict(azimuth_deg=float(base_azimuth),elevation_above_horizon_deg=-float(base_mujoco_elevation)),dict(azimuth_deg=float(base_azimuth)+65,elevation_above_horizon_deg=25.),dict(azimuth_deg=float(base_azimuth)-65,elevation_above_horizon_deg=70.)]
    if not 1<=len(requested)<=4:raise ValueError('Choose one to four useful native views')
    out=[]
    for v in requested:
        if set(v)!={'azimuth_deg','elevation_above_horizon_deg'}:raise ValueError('Use explicit elevation_above_horizon_deg: positive puts the camera above its target. Ambiguous legacy elevation_deg is not accepted by this new interface.')
        a,e=v['azimuth_deg'],v['elevation_above_horizon_deg']
        if type(a) not in (float,int) or type(e) not in (float,int) or not np.isfinite([a,e]).all() or not -85<=e<=85:raise ValueError('Finite native azimuth and elevation within85degrees required')
        out.append(dict(azimuth_deg=float(a),elevation_above_horizon_deg=float(e),mujoco_elevation_deg=-float(e)))
    return out


def witness(view,scene,requested):
    position=np.mean(np.asarray([c.pos for c in scene.camera],float),axis=0)
    target=np.asarray(view.lookat,float)
    if not np.isfinite([position,target]).all():raise ValueError('Actual native camera/target must be finite')
    return dict(**requested,camera_position_world_m=position.tolist(),look_at_world_m=target.tolist(),distance_m=float(view.distance),camera_height_relative_target_m=float(position[2]-target[2]),convention='Positive elevation_above_horizon_deg means camera ABOVE target; world camera height is reported separately, not assumed clear of geometry',occlusion_free_view_established=False)
