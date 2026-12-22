"""Full human-reference/work-plane measurements; no IK or dynamics.

Uses exactly the source-to-world convention used to build robot targets.
This conservative impossibility check is not a grasp/force certificate.
"""
import json
from pathlib import Path
import numpy as np

from .finite_work_support import measure as measure_finite_support


SPATIAL_SCHEMA = "dex-reference-spatial-v3"


def plane_clearances(hands, positions, normals):
    hands,positions,normals=map(lambda a:np.asarray(a,dtype=float),(hands,positions,normals))
    if hands.ndim!=4 or hands.shape[-2:]!=(21,3) or positions.ndim!=2 or positions.shape[1]!=3 or normals.shape!=positions.shape:
        raise ValueError('Full time/hand/21-joint geometry and explicit world planes required')
    if not all(np.isfinite(a).all() for a in (hands,positions,normals)) or not np.allclose(np.linalg.norm(normals,axis=1),1):
        raise ValueError('Finite geometry and unit world plane normals required')
    return np.einsum('tshpi,pi->tshp',hands[:,:,:,None,:]-positions,normals)


def _stationary_support_bodies(model, prepared):
    """Use declared fixture membership and world-owned collision primitives."""
    names = set()
    for filename in ('BINDINGS.json', 'BACKGROUND_BINDINGS.json'):
        path = Path(prepared)/filename
        if path.is_file():
            names.update(row['body_name'] for row in json.loads(path.read_bytes())
                         if row.get('kind') == 'fixed_environment')
    return {0, *(model.body(name).id for name in sorted(names))}


def _fixed_collisions(model, data, prepared, up, enums):
    planes, finite, complex_geometry = [], [], []
    support_bodies = _stationary_support_bodies(model, prepared)
    kinds = {int(enums.mjGEOM_BOX): 'box', int(enums.mjGEOM_CYLINDER): 'cylinder'}
    for geom in range(model.ngeom):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        body = int(model.geom_bodyid[geom])
        parent = body
        while parent and not (model.body_jntnum[parent] or model.body_mocapid[parent] >= 0):
            parent = int(model.body_parentid[parent])
        if parent:
            continue
        axes = data.geom_xmat[geom].reshape(3,3)
        normal = axes[:,2]
        kind = int(model.geom_type[geom])
        witness = dict(geom_id=geom, name=model.geom(geom).name,
                       position_world_m=data.geom_xpos[geom].tolist())
        if kind == int(enums.mjGEOM_PLANE) and normal@up > .95:
            planes.append(dict(witness, normal_world=normal.tolist()))
        elif body in support_bodies and kind in kinds:
            finite.append(dict(witness, kind=kinds[kind], axes_world=axes.tolist(),
                               size=np.asarray(model.geom_size[geom]).tolist(),
                               contact_masks=[int(model.geom_contype[geom]), int(model.geom_conaffinity[geom])]))
        elif body in support_bodies and kind == int(enums.mjGEOM_MESH):
            complex_geometry.append(dict(witness, kind='mesh',
                reason='Actual fixed mesh should use its installed convex geometry in source geometry review.'))
    return planes, finite, complex_geometry


def _synthetic_floor(prepared, finite, reliable_source):
    """Identify the documented Flash/CHORD fallback plane, not an observed arena."""
    folder = Path(prepared)
    path = folder/'SUPPORTS.json'
    if not reliable_source or not path.is_file() or (folder/'ARENA_GROUND.json').is_file():
        return False
    report = json.loads(path.read_bytes())
    return (report.get('provider') == 'FlashDexRetarget/CHORD'
            and report.get('estimated_geometry') is True
            and report.get('original_source_unchanged') is True
            and not report.get('arena_ground')
            and bool(report.get('disks'))
            and any(row['name'].startswith('support_inferred_') for row in finite))


def inspect(adapter, prepared, *, gross_penetration_m=.02, reliable_source=False):
    import mujoco
    from .reference_development import reference_arrays
    arrays = reference_arrays(adapter)
    sides = list(adapter.active_hands)
    hands = arrays['hand_joints_world_m'][:, [['left','right'].index(s) for s in sides]]
    model = mujoco.MjModel.from_binary_path(str(Path(prepared)/'model.mjb'))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model,data)
    gravity = np.asarray(model.opt.gravity,dtype=float)
    if np.linalg.norm(gravity) == 0:
        return dict(schema=SPATIAL_SCHEMA, available=False,
            reason='Frozen zero gravity does not define an upward work plane; inspect actual support geometry',
            reasons=[], contact_verified=False, physics_steps=0)
    up = -gravity / np.linalg.norm(gravity)
    planes, finite, complex_geometry = _fixed_collisions(model, data, prepared, up, mujoco.mjtGeom)
    if _synthetic_floor(prepared, finite, reliable_source):
        for plane in planes:
            if plane['name'] == 'floor':
                plane['source_admission_role'] = 'unobserved_simulation_fallback'
    if not planes and not finite:
        return dict(schema=SPATIAL_SCHEMA, available=False,
            reason='Inspect actual fixed collision geometry; no supported working primitive was identified',
            unsupported_fixed_meshes=complex_geometry, reasons=[], contact_verified=False, physics_steps=0)

    clear = (plane_clearances(hands, [p['position_world_m'] for p in planes],
                              [p['normal_world'] for p in planes]) if planes else None)
    measured_finite = [measure_finite_support(hands, arrays['time_s'], sides, row, gross_penetration_m)
                       for row in finite]
    no_physical_contact_checked = dict(contact_verified=False, robot_ik_executed=False, physics_steps=0)
    events = {0, len(hands)-1}
    rows, reasons, floor_minimum, worst = [], [], None, None
    if clear is not None:
        per_frame = clear.min(axis=(2,3))
        bad = per_frame < -gross_penetration_m
        floor_minimum = float(clear.min())
        wi = np.unravel_index(np.argmin(clear),clear.shape)
        worst = dict(frame=int(wi[0]),hand=sides[wi[1]],joint=int(wi[2]),plane=int(wi[3]))
        required = [i for i, plane in enumerate(planes)
                    if plane.get('source_admission_role') != 'unobserved_simulation_fallback']
        fallback = [i for i in range(len(planes)) if i not in required]
        if required and np.any(clear[..., required] < -gross_penetration_m):
            reasons.append('human_reference_below_fixed_work_plane')
        if fallback and np.any(clear[..., fallback] < -gross_penetration_m):
            for i in fallback:
                planes[i]['source_samples_below_gross_bound'] = int(
                    np.count_nonzero(clear[..., i] < -gross_penetration_m)
                )
        for index,side in enumerate(sides):
            i = int(np.argmin(per_frame[:,index]))
            events.add(i)
            changes = np.flatnonzero(np.diff(bad[:,index].astype(int))!=0)
            events.update(map(int,changes))
            events.update(map(int,changes+1))
            rows.append(dict(hand=side, initial_minimum_clearance_m=float(per_frame[0,index]),
                minimum_clearance_m=float(per_frame[i,index]), worst_frame=i,
                worst_source_time_s=float(arrays['time_s'][i]), invalid_frame_count=int(bad[:,index].sum())))
    if any(h['gross_inside_frames'] for row in measured_finite for h in row['per_hand']):
        reasons.append('human_reference_inside_fixed_work_support')
    for row in measured_finite:
        events.add(row['worst']['frame'])
        for incident in row['observed_transition_examples']:
            events.update(incident['frames'])
    return dict(schema=SPATIAL_SCHEMA, available=True, planes=planes,
        source_frames=len(hands), full_source_duration_s=float(arrays['time_s'][-1]), active_hands=sides,
        per_hand=rows, minimum_clearance_m=floor_minimum, worst=worst,
        finite_work_supports=measured_finite, unsupported_fixed_meshes=complex_geometry,
        gross_penetration_bound_m=gross_penetration_m,
        threshold_scope='Existing conservative 20mm gross source-geometry threshold. Thin-solid boundary crossings are separate stamped source-point diagnostics.',
        event_frame_indices=sorted(events), reasons=reasons, **no_physical_contact_checked,
        scope='Original full-clock joints against enabled fixed support; compiled infinite planes and actual finite solids evaluated separately.')
