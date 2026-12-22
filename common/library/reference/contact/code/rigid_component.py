"""Single compiled rigid-component mass, COM and inertia authority."""
import numpy as np

def component(model, data, body):
    import mujoco
    ids=[]
    for candidate in range(model.nbody):
        p=candidate
        while p and p!=body:p=int(model.body_parentid[p])
        if p==body:ids.append(candidate)
    articulated=[b for b in ids if b!=body and model.body_jntnum[b]]
    if articulated:
        raise ValueError('articulated_body_requires_multibody_dynamics: '+str(articulated))
    masses=np.asarray(model.body_mass[ids]);mass=float(masses.sum())
    if mass<=0:raise ValueError('nonpositive_object_mass')
    com=(masses[:,None]*data.xipos[ids]).sum(0)/mass
    inertia=np.zeros((3,3))
    for b,mb in zip(ids,masses):
        rotation=data.ximat[b].reshape(3,3);delta=data.xipos[b]-com
        inertia+=rotation@np.diag(model.body_inertia[b])@rotation.T+mb*((delta@delta)*np.eye(3)-np.outer(delta,delta))
    jp=np.zeros((3,model.nv));jr=jp.copy()
    mujoco.mj_jac(model,data,jp,jr,com,body)
    rotation=data.xmat[body].reshape(3,3)
    return dict(mass_kg=mass,com_world_m=com,COM_object_m=rotation.T@(com-data.xpos[body]),
                inertia_world_kg_m2=inertia,com_velocity_world_m_s=jp@data.qvel,
                angular_velocity_world_rad_s=jr@data.qvel,body_ids=ids,
                authority='compiled root plus all fixed descendants; parallel-axis inertia; moving descendants explicitly unsupported')
