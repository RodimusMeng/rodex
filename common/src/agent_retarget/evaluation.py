"""Independent evaluator: no imports from agent decisions or reward presets."""
import numpy as np


def checked_step(model, data):
    """MuJoCo may auto-reset to finite state on numerical failure; reject that reset."""
    import mujoco
    kinds=[mujoco.mjtWarning.mjWARN_BADQPOS,mujoco.mjtWarning.mjWARN_BADQVEL,mujoco.mjtWarning.mjWARN_BADQACC]
    before=float(data.time)
    warnings=[int(data.warning[k].number) for k in kinds]
    if model.ntext:
        from .scene_init.mechanisms import model_runtime
        model_runtime(model)(data)
    mujoco.mj_step(model,data)
    finite=all(np.isfinite(getattr(data,k)).all() for k in ('qpos','qvel','qacc'))
    grew=any(int(data.warning[k].number)>n for k,n in zip(kinds,warnings))
    continuous=np.isclose(float(data.time),before+model.opt.timestep,atol=1e-9,rtol=0)
    if not finite or grew or not continuous:
        raise FloatingPointError(f'Invalid integration: time {before} -> {data.time}, finite={finite}, numerical_warning={grew}')

def rotation_error_deg(a,b):
    a=np.asarray(a); b=np.asarray(b)
    a=a/np.linalg.norm(a,axis=-1,keepdims=True)
    b=b/np.linalg.norm(b,axis=-1,keepdims=True)
    return np.degrees(2*np.arccos(np.clip(np.abs(np.sum(a*b,axis=-1)),0,1)))

def quaternion_matrix(q):
    q=np.asarray(q);q=q/np.linalg.norm(q,axis=-1,keepdims=True)
    w,x,y,z=np.moveaxis(q,-1,0)
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
       2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
       2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=-1).reshape(q.shape[:-1]+(3,3))
