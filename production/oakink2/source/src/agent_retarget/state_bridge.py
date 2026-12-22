"""Transfer committed integration state into every speculative world.

SPIDER sync_env broadcasts world zero and ignores its mj_data argument.
Copy integration inputs explicitly; MuJoCo Warp recomputes derived quantities.
"""
import numpy as np

def sync_committed(env, data):
    import torch
    import warp as wp
    import mujoco_warp as mjw
    errors={}
    for name in ('qpos','qvel','act','ctrl','qacc_warmstart','qfrc_applied',
                 'xfrc_applied','mocap_pos','mocap_quat','time','eq_active'):
        target=wp.to_torch(getattr(env.data_wp,name))
        source=np.asarray(getattr(data,name))
        if not source.size: continue
        source=torch.as_tensor(source.copy(),device=target.device,dtype=target.dtype)
        source=source.reshape(target.shape[1:])
        target.copy_(source.expand_as(target))
        errors[name]=float(torch.any(target!=source).item()) if target.dtype==torch.bool else float((target-source).abs().max().item())
    mjw.forward(env.model_wp,env.data_wp)
    for name in ('qpos','qvel'):
        actual=wp.to_torch(getattr(env.data_wp,name))
        expected=torch.as_tensor(np.asarray(getattr(data,name)).copy(),device=actual.device,dtype=actual.dtype)
        if not torch.allclose(actual,expected.expand_as(actual),atol=1e-6,rtol=1e-6):
            raise AssertionError('Committed/GPU state mismatch: '+name)
    return errors
