"""Explicit arena ground, separate from reconstructed task supports.

The 0.8 m workspace-to-ground convention comes from robosuite TableArena.
It is an environment prior, not a recovered room measurement. No object pose,
trajectory, grasp result or evaluator is an input. Existing scenes are immutable;
this provider is for assembling a NEW scene only.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ArenaGround:
    workspace_point_m: tuple
    up: tuple
    workspace_to_ground_m: float
    authority: str
    evidence: str
    input_frame: str = 'camera'
    inherited_plane: dict | None = None

    @classmethod
    def from_existing_model(cls, model_path, *, geom_name='floor'):
        """Reuse an actual frozen world collision plane, not a fake workspace.

        This is a new-scene assembly operation. It neither estimates the table
        nor certifies the parent's original plane-estimation method.
        """
        import mujoco
        from pathlib import Path
        from .visual_evidence import digest
        path = Path(model_path).resolve()
        signature = digest(path)
        model = (mujoco.MjModel.from_binary_path(str(path)) if path.suffix == '.mjb'
                 else mujoco.MjModel.from_xml_path(str(path)))
        geom = model.geom(geom_name)
        if (model.geom_type[geom.id] != mujoco.mjtGeom.mjGEOM_PLANE
                or model.geom_bodyid[geom.id] != 0
                or not (model.geom_contype[geom.id] or model.geom_conaffinity[geom.id])):
            raise ValueError('Inherited ground must be a world-attached collision plane')
        fields = ('pos', 'quat', 'size', 'friction', 'solref', 'solimp', 'solmix',
                  'margin', 'gap', 'priority', 'contype', 'conaffinity', 'condim', 'group', 'rgba')
        values = {name: np.asarray(getattr(model, 'geom_'+name)[geom.id]).tolist() for name in fields}
        from scipy.spatial.transform import Rotation
        normal = Rotation.from_quat(np.asarray(values['quat'])[[1, 2, 3, 0]]).as_matrix()[:, 2]
        inherited = dict(model=str(path), model_sha256=signature, geom_name=geom_name, parameters=values)
        return cls(None, tuple(normal), None, 'inherited_frozen_collision_plane',
            'Exact collision plane from the declared parent model; not a measured tabletop or new workspace prior.',
            'world', inherited)

    @classmethod
    def record_from_scene(cls, scene_path):
        """Bind the existing arena prior to the selected measured workspace.

        Scene providers set their origin from observed support geometry and
        orient +Z with independently estimated gravity. Reuse that frame; no
        object trajectory, hand pose or rollout outcome sets the floor height.
        """
        from .scene_geometry import validate_scene
        from .visual_evidence import digest
        scene = validate_scene(scene_path, require_consistent=False)
        if (scene.get('object_trajectory_used') is not False
                or scene.get('simulation_result_used') is not False
                or scene.get('ground_truth_loaded') is not False):
            raise ValueError('Arena anchor requires independently observed scene geometry')
        transform = np.asarray(scene['T_world_camera_estimated'], dtype=float)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-7)
                or abs(np.linalg.det(transform[:3, :3]) - 1) > 1e-7):
            raise ValueError('Observed scene must supply a rigid workspace frame')
        record = dict(workspace_point_camera_m=(-transform[:3, :3].T @ transform[:3, 3]).tolist(),
                      up_camera=transform[2, :3].tolist(),
                      evidence='Observed scene workspace and attributed up direction ('+str(scene.get('world_gravity_authority','declared scene frame'))+'); scene SHA256 '+digest(scene_path)+
                      '. Workspace-to-ground clearance is the unchanged robosuite arena prior, not measured room geometry.')
        cls.from_record(record)
        return record

    @classmethod
    def from_record(cls, record):
        fields = {'workspace_point_camera_m', 'up_camera', 'input_frame',
                  'workspace_point_input_m', 'up_input', 'evidence', 'measured_clearance_m'}
        if not isinstance(record, dict) or set(record) - fields:
            raise ValueError('Unknown ground input fields')
        camera = {'workspace_point_camera_m', 'up_camera'}
        explicit = {'input_frame', 'workspace_point_input_m', 'up_input'}
        if camera <= record.keys() and not explicit & record.keys():
            return cls.from_workspace(record['workspace_point_camera_m'], record['up_camera'],
                measured_clearance_m=record.get('measured_clearance_m'), evidence=record['evidence'])
        if explicit <= record.keys() and not camera & record.keys():
            return cls.from_workspace(record['workspace_point_input_m'], record['up_input'],
                input_frame=record['input_frame'], measured_clearance_m=record.get('measured_clearance_m'),
                evidence=record['evidence'])
        raise ValueError('One complete, explicitly named camera or source coordinate frame required')

    @classmethod
    def from_workspace(cls, point, up, *, measured_clearance_m=None, evidence, input_frame='camera'):
        if input_frame not in ('camera', 'source'):
            raise ValueError('Ground coordinates must be explicitly camera or source')
        point, up = np.asarray(point, dtype=float), np.asarray(up, dtype=float)
        if point.shape != (3,) or up.shape != (3,) or not np.isfinite([point, up]).all():
            raise ValueError('Finite workspace anchor and independent up vector required')
        length = np.linalg.norm(up)
        if length < 1e-8 or not isinstance(evidence, str) or not evidence.strip():
            raise ValueError('Ground needs an orientation and attributed workspace evidence')
        clearance = .8 if measured_clearance_m is None else float(measured_clearance_m)
        if not np.isfinite(clearance) or clearance <= 0:
            raise ValueError('Workspace-to-ground clearance must be positive metres')
        return cls(tuple(point), tuple(up / length), clearance,
                   'robosuite_table_arena_prior' if measured_clearance_m is None else 'measured_clearance',
                   evidence, input_frame)

    @classmethod
    def from_source_workspace(cls, point, up, *, measured_clearance_m=None, evidence):
        """Use a declared dataset workspace; do not impersonate camera evidence."""
        return cls.from_workspace(point, up, measured_clearance_m=measured_clearance_m,
                                  evidence=evidence, input_frame='source')

    @property
    def point_input_m(self):
        if self.inherited_plane is not None:
            return np.asarray(self.inherited_plane['parameters']['pos'], dtype=float)
        return np.asarray(self.workspace_point_m) - self.workspace_to_ground_m * np.asarray(self.up)

    @property
    def workspace_point_camera_m(self):
        if self.input_frame != 'camera':raise ValueError('Source coordinates are not camera coordinates')
        return self.workspace_point_m

    @property
    def up_camera(self):
        if self.input_frame != 'camera':raise ValueError('Source coordinates are not camera coordinates')
        return self.up

    @property
    def point_camera_m(self):
        if self.input_frame != 'camera':raise ValueError('Source coordinates are not camera coordinates')
        return self.point_input_m

    def ray_depth(self, rays):
        """Depth of the collision plane for independent observed-free-space checks."""
        if self.input_frame != 'camera':
            raise ValueError('Camera ray checks require ground expressed in camera coordinates')
        rays = np.asarray(rays, dtype=float)
        denominator = rays @ np.asarray(self.up_camera)
        numerator = self.point_camera_m @ np.asarray(self.up_camera)
        depth = np.full(len(rays), np.inf)
        valid = np.abs(denominator) > 1e-12
        depth[valid] = numerator / denominator[valid]
        valid &= np.isfinite(depth) & (depth > 0)
        return np.where(valid, depth, np.inf), valid

    def add_to(self, spec, world_from_input, *, support_friction):
        """Replace only the template ground during pre-freeze assembly."""
        import mujoco
        from scipy.spatial.transform import Rotation
        transform = np.asarray(world_from_input, dtype=float)
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-7, rtol=0)
                or abs(np.linalg.det(transform[:3, :3]) - 1) > 1e-7):
            raise ValueError('One rigid input-frame-to-world transform is required')
        if self.inherited_plane is not None:
            from .visual_evidence import digest
            inherited = self.inherited_plane
            if self.input_frame != 'world' or not np.array_equal(transform, np.eye(4)):
                raise ValueError('An inherited compiled world plane cannot be transformed again')
            if digest(inherited['model']) != inherited['model_sha256']:
                raise ValueError('Inherited collision-plane model changed')
            # Reload the content-bound geometry rather than trusting mutable
            # caller dictionaries with modified friction/height parameters.
            original = type(self).from_existing_model(inherited['model'], geom_name=inherited['geom_name'])
            if original.inherited_plane != inherited:
                raise ValueError('Inherited collision-plane parameters changed')
            floors = [g for g in spec.geoms if g.name == 'floor']
            if len(floors) > 1:
                raise ValueError('Ambiguous inherited floor')
            floor = floors[0] if floors else spec.worldbody.add_geom(name='floor')
            floor.type = mujoco.mjtGeom.mjGEOM_PLANE
            for name, value in inherited['parameters'].items():
                setattr(floor, name, value)
            return dict(schema='dex-arena-ground-v1', authority=self.authority,
                evidence=self.evidence, input_frame='world', inherited_plane=inherited,
                point_world_m=self.point_input_m.tolist(), normal_world=list(self.up),
                collision_enabled=True, recovered_room_geometry=False,
                clearance_is_measured=False, workspace_to_ground_m=None,
                support_geometry_modified=False, original_plane_estimation='Not recertified by inheritance',
                object_trajectory_used=None, simulation_outcome_used=False,
                ground_contact_implies_task_success=False)
        if not np.isfinite(support_friction) or support_friction <= 0:
            raise ValueError('Use the frozen scene support friction')
        point = transform[:3, :3] @ self.point_input_m + transform[:3, 3]
        normal = transform[:3, :3] @ np.asarray(self.up)
        rotation, _ = Rotation.align_vectors(normal[None], np.array([[0., 0., 1.]]))
        floors = [g for g in spec.geoms if g.name == 'floor']
        if len(floors) > 1:
            raise ValueError('Ambiguous inherited floor')
        floor = floors[0] if floors else spec.worldbody.add_geom(name='floor')
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.pos = point
        floor.quat = rotation.as_quat()[[3, 0, 1, 2]]
        floor.size = [0, 0, .05]
        floor.contype, floor.conaffinity, floor.condim = 1, 3, 4
        floor.friction = [support_friction, .002, 0]
        floor.rgba = [.35, .38, .42, 1]
        # Reuse the robot-only world's existing visual environment. This sets
        # no contact/height/pose/material physics and introduces no task data.
        if not floor.material:
            names={m.name for m in spec.materials}
            for name in ('right_groundplane','left_groundplane'):
                if name in names:
                    floor.material=name
                    break
        coordinates = dict(workspace_point_input_m=list(self.workspace_point_m),
                           point_input_m=self.point_input_m.tolist(), normal_input=list(self.up))
        if self.input_frame == 'camera':
            # Retain the existing camera receipt fields for old consumers;
            # source-world records never acquire camera-labelled coordinates.
            coordinates.update(workspace_point_camera_m=list(self.workspace_point_m),
                               point_camera_m=self.point_input_m.tolist(), normal_camera=list(self.up))
        return dict(schema='dex-arena-ground-v1', authority=self.authority,
                    evidence=self.evidence, workspace_to_ground_m=self.workspace_to_ground_m,
                    input_frame=self.input_frame, **coordinates,
                    point_world_m=point.tolist(), normal_world=normal.tolist(),
                    collision_enabled=True, recovered_room_geometry=False,
                    clearance_is_measured=self.authority == 'measured_clearance',
                    display_material=floor.material or None,
                    display_material_authority='Existing robot-only world template; appearance only',
                    support_geometry_modified=False, object_trajectory_used=False,
                    simulation_outcome_used=False, ground_contact_implies_task_success=False,
                    reference='https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/models/arenas/table_arena.py')
