"""Recover bounded Cartesian-wrist IK across rotation-coordinate branches.

Preserve the exact requested SE3 and limits. Re-evaluate original solution,
neutral and alternate Euler charts; choose a feasible continuous branch.
Failure returns measured residual/limits rather than a generic provider error.
"""
import numpy as np
from scipy.optimize import least_squares

def recover(residual,seed,lower,upper,initial,*,threshold=.015):
 lo=np.asarray(lower)+1e-8;hi=np.asarray(upper)-1e-8;s=np.asarray(seed);candidates=[s,np.asarray(initial),(lo+hi)/2]
 # Alternative Tait-Bryan chart; all candidates are re-solved against actual
 # compiled FK, so chart convention never substitutes for measured residual.
 for sign in [-1,1]:
  x=s.copy();x[3]+=sign*np.pi;x[4]=sign*np.pi-x[4];x[5]+=sign*np.pi
  for k in range(3,6):
   while x[k]>hi[k]and x[k]-2*np.pi>=lo[k]:x[k]-=2*np.pi
   while x[k]<lo[k]and x[k]+2*np.pi<=hi[k]:x[k]+=2*np.pi
  candidates.append(x)
 results=[]
 for x in candidates:
  fit=least_squares(residual,np.clip(x,lo,hi),bounds=(lo,hi),max_nfev=160,ftol=1e-10,xtol=1e-10,gtol=1e-10)
  error=float(np.linalg.norm(fit.fun));results.append((error,float(np.linalg.norm(fit.x-s)),fit))
 feasible=[x for x in results if x[0]<=threshold]
 chosen=min(feasible,key=lambda x:x[1])if feasible else min(results,key=lambda x:x[0])
 return chosen[2],dict(request_changed=False,limits_changed=False,threshold=threshold,attempts=[dict(residual=a,coordinate_change=b)for a,b,c in results],recovered=bool(feasible))
