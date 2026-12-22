"""Interpolate explicit current-model material closure anchors."""
import numpy as np
from scipy.spatial.transform import Rotation

def sample(rows,t,names,start,end):
 times=np.array([r['time_s']for r in rows],float)
 if len(rows)<2 or not np.isfinite(times).all()or np.any(np.diff(times)<=0)or abs(times[0]-start)>1e-7 or abs(times[-1]-end)>1e-7:raise ValueError('Material closure anchors must span current pregrasp-to-closure phase')
 for r in rows:
  p=np.asarray(r['position_m'],float);R=np.asarray(r['rotation_matrix'],float);q=r['finger_joints_rad']
  if p.shape!=(3,)or R.shape!=(3,3)or not np.isfinite(p).all()or not np.isfinite(R).all()or np.max(abs(R.T@R-np.eye(3)))>1e-6 or np.linalg.det(R)<.999 or set(q)!=set(names)or not np.isfinite(list(q.values())).all():raise ValueError('Current complete native joint map and finite SE3 material anchors required')
 k=min(max(int(np.searchsorted(times,t,side='right')-1),0),len(rows)-2);a,b=rows[k:k+2];u=float(np.clip((t-times[k])/(times[k+1]-times[k]),0,1));u=u**3*(10-15*u+6*u*u);R=np.asarray(a['rotation_matrix']);RR=Rotation.from_rotvec(u*Rotation.from_matrix(np.asarray(b['rotation_matrix'])@R.T).as_rotvec()).as_matrix()@R
 return (1-u)*np.asarray(a['position_m'])+u*np.asarray(b['position_m']),RR,{n:(1-u)*a['finger_joints_rad'][n]+u*b['finger_joints_rad'][n]for n in names}
