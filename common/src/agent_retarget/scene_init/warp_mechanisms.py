"""The same passive mechanism transition in every speculative Warp world."""
import numpy as np
import warp as wp
from .mechanisms import MechanismRuntime,model_mechanisms


@wp.kernel
def _physical_thread_transition(q:wp.array2d(dtype=float),active:wp.array2d(dtype=bool),
                                layout:wp.array2d(dtype=int),parameters:wp.array2d(dtype=float)):
    world,mechanism=wp.tid()
    x=q[world,layout[mechanism,0]];y=q[world,layout[mechanism,1]];z=q[world,layout[mechanism,2]]
    yaw=q[world,layout[mechanism,3]];ty=q[world,layout[mechanism,4]];tx=q[world,layout[mechanism,5]]
    if active[world,layout[mechanism,6]]:
        if z>=parameters[mechanism,0]:
            count=int(0);engaged_phase=float(0.0)
            for k in range(9):
                if active[world,layout[mechanism,10+k]]:
                    count+=1;engaged_phase=parameters[mechanism,1+k]
            lead=parameters[mechanism,10]/6.283185307179586
            if count==1 and wp.abs(z-lead*(yaw-6.283185307179586*engaged_phase))<0.001 and wp.sqrt(x*x+y*y)<0.001 and wp.sqrt(ty*ty+tx*tx)<0.05:
                for k in range(13):active[world,layout[mechanism,6+k]]=False
    elif wp.abs(z)<0.0005 and wp.sqrt(x*x+y*y)<0.0005 and wp.sqrt(ty*ty+tx*tx)<0.03:
        phase=int(0);distance=float(1.0e10)
        for k in range(9):
            difference=wp.abs(yaw-parameters[mechanism,1+k]*6.283185307179586)
            if difference<distance:phase=k;distance=difference
        if distance<0.1:
            for k in range(13):active[world,layout[mechanism,6+k]]=False
            for k in range(4):active[world,layout[mechanism,6+k]]=True
            active[world,layout[mechanism,10+phase]]=True


@wp.kernel
def _detachable_transition(q:wp.array2d(dtype=float),v:wp.array2d(dtype=float),active:wp.array2d(dtype=bool),
                           layout:wp.array2d(dtype=int),params:wp.array2d(dtype=float)):
    w,n=wp.tid();pa=layout[n,0];ca=layout[n,1];tq=layout[n,2];lq=layout[n,3]
    td=layout[n,4];ld=layout[n,5];eid=layout[n,6];kind=layout[n,7]
    engaged=active[w,eid]
    check_pair=not engaged
    if engaged and q[w,lq]>=params[n,0]:
        if kind==0:
            lead=params[n,1]/6.283185307179586
            check_pair=wp.abs(q[w,lq]-lead*q[w,tq])<params[n,17]
        else:
            active[w,eid]=False
    if check_pair:
        a=wp.quat(q[w,pa+4],q[w,pa+5],q[w,pa+6],q[w,pa+3])
        b=wp.quat(q[w,ca+4],q[w,ca+5],q[w,ca+6],q[w,ca+3])
        relative=wp.quat_inverse(a)*b
        xyz=wp.quat_rotate_inv(a,wp.vec3(q[w,ca]-q[w,pa],q[w,ca+1]-q[w,pa+1],q[w,ca+2]-q[w,pa+2]))
        axis=wp.vec3(params[n,2],params[n,3],params[n,4])
        pivot=wp.vec3(params[n,5],params[n,6],params[n,7])
        zero_t=wp.vec3(params[n,8],params[n,9],params[n,10])
        zero_r=wp.quat(params[n,11],params[n,12],params[n,13],params[n,14])
        delta=relative*wp.quat_inverse(zero_r)
        if delta[3]<0.0:delta=-delta
        dxyz=wp.vec3(delta[0],delta[1],delta[2]);length=wp.length(dxyz)
        theta=float(0.0)
        if length>1.0e-8:theta=2.0*wp.atan2(length,delta[3])*wp.dot(dxyz,axis)/length
        turn=wp.quat_from_axis_angle(axis,theta)
        predicted=pivot+wp.quat_rotate(turn,zero_t-pivot)
        lift=wp.dot(xyz-predicted,axis);transverse=wp.length(xyz-predicted-lift*axis)
        swing_q=wp.quat_inverse(turn*zero_r)*relative
        swing=2.0*wp.atan2(wp.length(wp.vec3(swing_q[0],swing_q[1],swing_q[2])),wp.abs(swing_q[3]))
        helix_error=float(0.0)
        if kind==0:
            lead=params[n,1]/6.283185307179586
            theta+=6.283185307179586*wp.round((lift/lead-theta)/6.283185307179586)
            helix_error=wp.abs(lift-lead*theta)
        if engaged:
            if lift>=params[n,0] and transverse<params[n,15] and swing<params[n,16] and helix_error<params[n,17]:
                active[w,eid]=False
        else:
            capture=(lift>=-params[n,15] and lift<params[n,0]-params[n,15] and transverse<params[n,15] and swing<params[n,16] and helix_error<params[n,17])
            if kind==2 and wp.abs(theta)>=params[n,16]:capture=False
            if capture:
                q[w,lq]=lift;v[w,ld]=0.0
                if tq>=0:q[w,tq]=theta;v[w,td]=0.0
                active[w,eid]=True


class WarpMechanismRuntime:
    def __init__(self,model,device):
        cpu=MechanismRuntime(model,model_mechanisms(model));self.count=len(cpu.records);self.detachable_count=len(cpu.detachable.records)
        layout=[];parameters=[]
        for m,q,eq in cpu.records:
            if len(eq)!=13 or len(m['thread_phase_turns'])!=9:raise ValueError('Unrecognized native thread state schema')
            layout.append([q[j] for j in ['x','y','z','yaw','tilt_y','tilt_x']]+eq)
            parameters.append([m['engagement_m']]+m['thread_phase_turns']+[m['pitch_m']])
        if self.count:
            self.layout=wp.array(np.asarray(layout,dtype=np.int32),dtype=int,device=device)
            self.parameters=wp.array(np.asarray(parameters,dtype=np.float32),dtype=float,device=device)
        from scipy.spatial.transform import Rotation
        layouts=[];values=[]
        for m,free,joints,eid in cpu.detachable.records:
            turn=joints.get('turn',(-1,-1));travel=joints['travel'];zero=np.asarray(m['zero_relative_transform'])
            layouts.append([free[m['parent_component_id']],free[m['child_component_id']],turn[0],travel[0],turn[1],travel[1],eid,['screw','press_fit','guide'].index(m['connection'])])
            values.append([m['release_travel_m'],m.get('pitch_m') or 0.]+m['axis_parent']+m['pivot_parent_m']+zero[:3,3].tolist()+Rotation.from_matrix(zero[:3,:3]).as_quat().tolist()+[m['capture_position_tolerance_m'],m['capture_rotation_tolerance_rad'],m['capture_helix_tolerance_m']])
        if self.detachable_count:
            self.detachable_layout=wp.array(np.asarray(layouts,dtype=np.int32),dtype=int,device=device)
            self.detachable_params=wp.array(np.asarray(values,dtype=np.float32),dtype=float,device=device)
    def __call__(self,data):
        if self.count:wp.launch(_physical_thread_transition,dim=(data.qpos.shape[0],self.count),
            inputs=[data.qpos,data.eq_active,self.layout,self.parameters],device=data.qpos.device)
        if self.detachable_count:wp.launch(_detachable_transition,dim=(data.qpos.shape[0],self.detachable_count),
            inputs=[data.qpos,data.qvel,data.eq_active,self.detachable_layout,self.detachable_params],device=data.qpos.device)
