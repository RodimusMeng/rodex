"""Compiled object membership and SI wrench conventions shared by planning and replay."""
import numpy as np


WRENCH_CONVENTION = {
    'frame': 'world', 'acts_on': 'selected_component',
    'moment_about': 'instantaneous_component_com', 'length_unit': 'm',
    'mass_unit': 'kg', 'force_unit': 'N', 'moment_unit': 'N m',
    'order': ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'],
}


class RigidLoadScope:
    """A named root and its rigid descendants, bounded by joints and other instances."""
    def __init__(self, model, body):
        self.root = int(body)
        if not 0 < self.root < model.nbody:
            raise ValueError('Select a compiled object body for a load measurement')
        members = {self.root}
        boundaries = []
        for child in range(self.root + 1, model.nbody):
            if int(model.body_parentid[child]) in members:
                if model.body_jntnum[child] or model.body_mocapid[child] >= 0:
                    boundaries.append(child)
                else:
                    members.add(child)
        self.members = frozenset(members)
        self.ids = sorted(members)
        self.moving_children = boundaries
        self.masses = model.body_mass[self.ids].copy()
        self.mass = float(self.masses.sum())
        self.gravity = model.opt.gravity.tolist()
        self.names = [model.body(i).name or None for i in self.ids]
        self.boundary_names = [model.body(i).name or None for i in boundaries]

    def center(self, data):
        if self.mass <= 0:
            raise ValueError('A center of mass requires a positive compiled component mass')
        return np.average(data.xipos[self.ids], weights=self.masses, axis=0)

    def describe(self):
        return dict(WRENCH_CONVENTION, schema='rigid-load-v2', root_body_id=self.root,
                    body_ids=self.ids, body_names=self.names, gravity_world_m_s2=self.gravity,
                    excluded_joint_or_mocap_roots=self.moving_children, excluded_body_names=self.boundary_names,
                    mass_kg=self.mass, moment_about=('instantaneous_component_com'
                                                    if self.mass > 0 else 'massless_compiled_inertial_frame_origin'))

    def require_whole_rigid_object(self):
        if self.moving_children:
            raise ValueError('articulated_body_requires_multibody_dynamics: '+str(self.moving_children))


def comparable_scopes(first, second):
    if not first or not second:
        return False
    if first == second:
        return True
    # A different hand can renumber the exact same named physical object.
    for key in ('body_names', 'excluded_body_names'):
        if (key not in first or key not in second or None in first[key] or None in second[key]
                or sorted(first[key]) != sorted(second[key])):
            return False
    ids = {'root_body_id', 'body_ids', 'excluded_joint_or_mocap_roots', 'body_names', 'excluded_body_names'}
    return (first['body_names'][0] == second['body_names'][0]
            and {k:v for k,v in first.items() if k not in ids} == {k:v for k,v in second.items() if k not in ids})


def component(model, data, body):
    """Single-rigid-object demand, matching the external-wrench replay component."""
    import mujoco
    scope = RigidLoadScope(model, body)
    scope.require_whole_rigid_object()
    center = scope.center(data)
    inertia = np.zeros((3, 3))
    for member, mass in zip(scope.ids, scope.masses):
        rotation = data.ximat[member].reshape(3, 3)
        offset = data.xipos[member] - center
        inertia += (rotation @ np.diag(model.body_inertia[member]) @ rotation.T
                    + mass * ((offset @ offset) * np.eye(3) - np.outer(offset, offset)))
    linear = np.zeros((3, model.nv))
    angular = np.zeros_like(linear)
    mujoco.mj_jac(model, data, linear, angular, center, body)
    rotation = data.xmat[body].reshape(3, 3)
    return dict(mass_kg=scope.mass, com_world_m=center,
                COM_object_m=rotation.T @ (center - data.xpos[body]),
                inertia_world_kg_m2=inertia, com_velocity_world_m_s=linear @ data.qvel,
                angular_velocity_world_rad_s=angular @ data.qvel, body_ids=scope.ids,
                load_scope=scope.describe(), authority='compiled rigid component; parallel-axis inertia')


class ArticulatedLoadScope:
    """External demand of a compiled multibody tree, including moving components."""

    def __init__(self, model, body, excluded_roots=()):
        self.root = int(body)
        original = RigidLoadScope(model, body)
        if not original.moving_children:
            raise ValueError('Use the original rigid component measurement for a rigid object')
        members = {self.root}
        for node in range(self.root+1,model.nbody):
            if (node not in excluded_roots and int(model.body_parentid[node]) in members
                    and model.body_mocapid[node] < 0):
                members.add(node)
        self.members = frozenset(members)
        self.ids = sorted(members)
        self.masses = model.body_mass[self.ids].copy()
        self.mass = float(self.masses.sum())
        if self.mass <= 0:
            raise ValueError('An articulated load requires positive compiled mass')
        self.gravity = model.opt.gravity.copy()
        self.names = [model.body(node).name for node in self.ids]

    def describe(self):
        return dict(WRENCH_CONVENTION, schema='articulated-load-v1',
                    acts_on='whole_selected_assembly', moment_about='instantaneous_assembly_com',
                    root_body_id=self.root, body_ids=self.ids, body_names=self.names,
                    mass_kg=self.mass, gravity_world_m_s2=self.gravity.tolist(),
                    internal_reactions='Not counted as external assembly support. This result does not validate any one joint reaction or role.')

    def center(self, data):
        return np.average(data.xipos[self.ids], axis=0, weights=self.masses)

    def snapshot(self, model, data):
        import mujoco

        centers = data.xipos[self.ids].copy()
        com = np.average(centers,axis=0,weights=self.masses)
        offsets = centers-com
        velocity, angular, inertias = [], [], []
        linear_jac = np.zeros((3,model.nv))
        angular_jac = np.zeros_like(linear_jac)
        for part in self.ids:
            mujoco.mj_jacBodyCom(model,data,linear_jac,angular_jac,part)
            velocity.append(linear_jac@data.qvel)
            angular.append(angular_jac@data.qvel)
            rotation = data.ximat[part].reshape(3,3)
            inertias.append(rotation @ np.diag(model.body_inertia[part]) @ rotation.T)
        velocity, angular, inertias = map(np.asarray,(velocity,angular,inertias))
        parallel = (np.einsum('ij,ij->i',offsets,offsets)[:,None,None]*np.eye(3)
                    -np.einsum('ij,ik->ijk',offsets,offsets))
        inertia = np.sum(inertias+self.masses[:,None,None]*parallel,axis=0)
        rotation = data.xmat[self.root].reshape(3,3)
        return dict(mass_kg=self.mass,com_world_m=com,
            COM_object_m=rotation.T@(com-data.xpos[self.root]),inertia_world_kg_m2=inertia,
            com_velocity_world_m_s=np.average(velocity,axis=0,weights=self.masses),
            angular_velocity_world_rad_s=None,body_ids=self.ids,load_scope=self.describe(),
            member_centers_world_m=centers,member_inertias_world_kg_m2=inertias,
            member_linear_velocity_world_m_s=velocity,member_angular_velocity_world_rad_s=angular,
            authority='Compiled multibody assembly; individual body COM Jacobians and inertias')

    def demand_terms(self, clock, samples, index, derivative):
        current = samples[index]
        accel = np.asarray([derivative(clock,[row['member_linear_velocity_world_m_s'][j] for row in samples],index)['value']
                            for j in range(len(self.ids))])
        alpha = np.asarray([derivative(clock,[row['member_angular_velocity_world_rad_s'][j] for row in samples],index)['value']
                            for j in range(len(self.ids))])
        inertia = current['member_inertias_world_kg_m2']
        omega = current['member_angular_velocity_world_rad_s']
        centers = current['member_centers_world_m']
        forces = self.masses[:,None] * (accel-self.gravity)
        moments = (np.einsum('ijk,ik->ij',inertia,alpha)
                   + np.cross(omega,np.einsum('ijk,ik->ij',inertia,omega))
                   + np.cross(centers-current['com_world_m'],forces))
        return dict(force_world_N=forces.sum(axis=0),moment_about_assembly_com_world_Nm=moments.sum(axis=0),
                    part_forces_world_N=forces,part_moments_about_assembly_com_world_Nm=moments,
                    member_linear_acceleration_world_m_s2=accel,member_angular_acceleration_world_rad_s2=alpha,
                    clock_s=list(clock),approximation='Local derivative of each compiled reference body COM velocity and angular velocity')
