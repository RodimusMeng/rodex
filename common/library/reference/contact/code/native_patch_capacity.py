"""Current MuJoCo contact-dimension wrench cones, with shared hand actuation.

Pyramidal cones use their actual axis-edge representation. Elliptic cones use
an explicitly conservative inner set. Contact couples have N*m units; their
native friction coefficients have length units. No contact parameter is edited.
"""
import numpy as np
from scipy.optimize import linprog

def solve(points,normals,frames,frictions,dimensions,com,demand,*,cone='pyramidal',actuator_constraints=None,normal_force_limits=None):
 p=np.asarray(points,float);n=np.asarray(normals,float);frames=np.asarray(frames,float);mu=np.asarray(frictions,float);dim=np.asarray(dimensions,int);com=np.asarray(com,float);demand=np.asarray(demand,float)
 if p.shape!=n.shape or p.ndim!=2 or p.shape[1]!=3 or len(p)==0 or frames.shape!=(len(p),3,3) or mu.shape!=(len(p),5) or dim.shape!=(len(p),) or com.shape!=(3,) or demand.shape!=(6,) or cone not in ['pyramidal','elliptic'] or not all(np.isfinite(x).all()for x in [p,n,frames,mu,com,demand])or np.any(mu<0)or any(d not in [1,3,4,6]for d in dim):raise ValueError('Finite native contact arrays/dimensions required')
 columns=[];couples=[];owners=[]
 for i in range(len(p)):
  normal=n[i]/np.linalg.norm(n[i]);t1=frames[i,1];t2=frames[i,2]
  edges=[(normal,np.zeros(3))]
  if dim[i]>=3:
   angles=np.arange(4 if cone=='pyramidal'else 16)*2*np.pi/(4 if cone=='pyramidal'else 16)
   edges.extend((normal+mu[i,0]*np.cos(a)*t1+mu[i,1]*np.sin(a)*t2,np.zeros(3))for a in angles)
  if dim[i]>=4:edges.extend((normal,s*mu[i,2]*normal)for s in [-1,1])
  if dim[i]>=6:
   for t,j in [(t1,3),(t2,4)]:edges.extend((normal,s*mu[i,j]*t)for s in [-1,1])
  for force,torque in edges:columns.append(np.r_[force,np.cross(p[i]-com,force)+torque]);couples.append(torque);owners.append(i)
 W=np.array(columns).T;couples=np.array(couples).T;K=W.shape[1];N=np.zeros((len(p),K))
 for k,i in enumerate(owners):N[i,k]=1.
 cap=np.full(len(p),np.inf)if normal_force_limits is None else np.asarray(normal_force_limits,float)
 if cap.shape!=(len(p),)or np.any(np.isnan(cap))or np.any(cap<0):raise ValueError('One nonnegative normal-force limit per contact')
 finite=np.isfinite(cap);inequality=N[finite];upper=cap[finite];equality=W;rhs=demand;bounds=[(0,None)]*K
 if actuator_constraints is not None:
  c=actuator_constraints;J=np.asarray(c['contact_jacobians']);Jr=np.asarray(c['contact_rotational_jacobians']);M=np.asarray(c['actuator_moment']);bias=np.asarray(c['hand_bias_minus_passive']);limits=np.asarray(c['actuator_force_bounds'])
  if J.shape!=(len(p),3,M.shape[0])or Jr.shape!=J.shape or bias.shape!=(M.shape[0],)or limits.shape!=(M.shape[1],2)or not all(np.isfinite(x).all()for x in [J,Jr,M,bias,limits]):raise ValueError('Consistent finite shared force/couple Jacobians required')
  H=np.column_stack([J[i].T@W[:3,k]+Jr[i].T@couples[:,k]for k,i in enumerate(owners)])
  equality=np.block([[W,np.zeros((6,M.shape[1]))],[-H,M]]);rhs=np.r_[demand,bias];inequality=np.c_[inequality,np.zeros((len(inequality),M.shape[1]))];bounds+=list(map(tuple,limits))
 fit=linprog(np.r_[np.ones(K),np.zeros(len(bounds)-K)],A_eq=equality,b_eq=rhs,A_ub=inequality if len(inequality)else None,b_ub=upper if len(upper)else None,bounds=bounds,method='highs')
 out=dict(discretized_model_feasible=bool(fit.success),solver_status=int(fit.status),message=fit.message,contact_dimensions=dim.tolist(),native_cone=cone,cone_representation='native pyramidal axis edges'if cone=='pyramidal'else'conservative elliptic inner rays',torsion_and_rolling_not_fabricated=True,contact_couple_unit='N*m',angular_friction_coefficient_unit='m',accepted=False,measured_force=False)
 if fit.success:
  w=fit.x[:K];f=[];tau=[]
  for i in range(len(p)):
   indices=[k for k,o in enumerate(owners)if o==i];f.append(W[:3,indices]@w[indices]);tau.append(couples[:,indices]@w[indices])
  out.update(normal_force_N=(N@w).tolist(),proposed_patch_forces_N=np.array(f).tolist(),proposed_patch_couples_Nm=np.array(tau).tolist(),wrench_residual=(W@w-demand).tolist(),minimum_total_normal_force_N=float(w.sum()))
  if actuator_constraints is not None:out.update(proposed_actuator_forces=fit.x[K:].tolist(),hand_equilibrium_residual=(equality[6:]@fit.x-rhs[6:]).tolist(),shared_actuator_constraints=True)
 return out
