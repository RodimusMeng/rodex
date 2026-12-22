"""Official parallel MuJoCo dynamics with the unchanged SPIDER scorer.

Only speculative execution changes backend. Sampling/selection, the compiled
model, every microstep and committed CPU control execution remain unchanged.
Models needing Python microstep mechanism callbacks must keep the Warp backend.
"""
import os
import numpy as np


class NativeCpuRollout:
    def __init__(self,config,env,ticks,objective):
        import mujoco
        from mujoco.rollout import Rollout
        from agent_retarget.scene_init.mechanisms import model_mechanisms
        self.config,self.env,self.ticks,self.objective=config,env,ticks,objective
        model=env.model_cpu
        if model_mechanisms(model) or model.na or model.nmocap or model.nuserdata or model.nplugin:
            raise ValueError('Native CPU rollout requires no unrepresented microstep callback, actuation state, mocap, userdata or plugin')
        self.threads=int(os.environ.get('DEX_RUA_CPU_THREADS','32'))
        if not 1<=self.threads<=len(os.sched_getaffinity(0)):
            raise ValueError('CPU rollout thread count exceeds host allocation')
        self.engine=Rollout(nthread=self.threads)
        self.data=[mujoco.MjData(model) for _ in range(self.threads)]
        self.scoring_env=None

    def score(self,q,v,clock,window):
        """Batch the existing per-state objective; retain temporal sum order."""
        from copy import copy
        import torch,warp as wp
        n,horizon=q.shape[:2];count=n*horizon
        if self.scoring_env is None or self.scoring_env.num_worlds!=count:
            env=copy(self.env);env.data_wp=copy(self.env.data_wp);env.num_worlds=count
            env.data_wp.nworld=count
            # This view is used only by the official kinematics and objective
            # functions. Dynamics always run in the independent native pool.
            for name in ('mocap_pos','mocap_quat','xpos','xquat','xmat','xipos','ximat',
                         'xanchor','xaxis','geom_xpos','geom_xmat','site_xpos','site_xmat'):
                original=getattr(self.env.data_wp,name)
                target=wp.empty((count,*original.shape[1:]),dtype=original.dtype,device=original.device)
                # Kinematics leaves the fixed world body in its initialized
                # state. Preserve native initialization for every field.
                if original.size:wp.to_torch(target).copy_(wp.to_torch(original)[0].expand(count,*wp.to_torch(original).shape[1:]))
                setattr(env.data_wp,name,target)
            self.scoring_env=env
        env=self.scoring_env
        self.scoring_tensors=(q.reshape(count,-1),v.reshape(count,-1),clock.reshape(count))
        env.data_wp.qpos=wp.from_torch(self.scoring_tensors[0])
        env.data_wp.qvel=wp.from_torch(self.scoring_tensors[1])
        env.data_wp.time=wp.from_torch(self.scoring_tensors[2])
        references=[r.unsqueeze(0).expand(n,*r.shape).reshape(count,*r.shape[1:]) for r in window]
        values,_=self.objective.get_reward(self.config,env,references)
        values=values.reshape(n,horizon);reward=torch.zeros(n,device=q.device,dtype=q.dtype)
        for t in range(horizon):
            value=values[:,t]
            if t==horizon-1:value=self.config.terminal_rew_scale*value
            reward+=value
        return reward/horizon

    def evaluate(self,data,candidates,window):
        import mujoco,torch,warp as wp,mujoco_warp as mjw
        model=self.env.model_cpu;cfg=self.config
        if np.any(data.qfrc_applied) or np.any(data.xfrc_applied):
            raise ValueError('CPU candidate rollout cannot omit applied forces')
        controls=candidates.detach().cpu().numpy().astype(np.float64,copy=False)
        n,horizon=controls.shape[:2]
        initial=np.empty(mujoco.mj_stateSize(model,mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(model,data,initial,mujoco.mjtState.mjSTATE_FULLPHYSICS)
        # Equality activity is an integration input, including recovery states.
        spec=mujoco.mjtState.mjSTATE_CTRL|mujoco.mjtState.mjSTATE_EQ_ACTIVE
        command=np.concatenate((controls,np.broadcast_to(np.asarray(data.eq_active,dtype=float),
            (n,horizon,model.neq))),axis=-1)
        states,_=self.engine.rollout(model,self.data,initial[None],np.repeat(command,self.ticks,axis=1),
            control_spec=int(spec),initial_warmstart=data.qacc_warmstart[None])
        full_clock=data.time+np.arange(1,horizon*self.ticks+1)*model.opt.timestep
        if not np.all(np.abs(states[:,:,0]-full_clock)<1e-7):
            from .sampling_integrity import PlanningFailure
            raise PlanningFailure('Native candidate rollout did not execute every frozen microstep')
        endpoints=states[:,self.ticks-1::self.ticks]
        # A native rollout warning can stop and repeat a state. Such a candidate
        # cannot enter selection even if its repeated state remains finite.
        expected=data.time+np.arange(1,horizon+1)*cfg.sim_dt
        valid=np.isfinite(states).all(axis=(1,2))&np.all(np.abs(endpoints[:,:,0]-expected)<1e-7,axis=1)
        dtype=candidates.dtype;device=candidates.device
        q=torch.as_tensor(np.ascontiguousarray(endpoints[:,:,1:1+model.nq]),device=device,dtype=dtype)
        v=torch.as_tensor(np.ascontiguousarray(endpoints[:,:,1+model.nq:1+model.nq+model.nv]),device=device,dtype=dtype)
        clock=torch.as_tensor(np.ascontiguousarray(endpoints[:,:,:1]),device=device,dtype=dtype)
        trace=torch.cat((q,v,clock),dim=-1)
        reward=self.score(q,v,clock,window)
        valid=torch.as_tensor(valid,device=device)
        trace=torch.where(valid[:,None,None],trace,torch.full_like(trace,float('nan')))
        return reward,dict(trace=trace)
