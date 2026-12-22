"""Auditable inertial estimation; geometry defects never become NaN inertias."""
import numpy as np


def estimated_inertia(source,density=1000.):
    from agent_retarget.retarget.physics_scene import source_inertia,ScenePhysics
    try:return source_inertia(source,ScenePhysics(source_density_kg_m3=density))
    except ValueError as error:
        import trimesh
        m=trimesh.load(source,force='mesh');h=m.convex_hull
        properties=h.mass_properties;volume=float(properties['volume']);I=np.asarray(properties['inertia'])*density
        if not np.isfinite(np.r_[volume,I.ravel()]).all() or volume<=0 or np.linalg.eigvalsh(I)[0]<=0:raise ValueError('No positive inertial envelope') from error
        return volume*density,np.asarray(properties['center_mass']),I,dict(method='Convex-envelope inertial proxy',
            reason=str(error),density_kg_m3=density,source_volume_m3=volume,measured_mass=False,
            collision_geometry_modified=False,visual_geometry_modified=False,
            interpretation='Explicit mass/inertia estimate for damaged scan; convex envelope applies only to inertia, never collision openings or task geometry. Test material/mass variants; replace with measured mass when available.')
