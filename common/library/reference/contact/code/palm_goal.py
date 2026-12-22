"""Resolve an object-relative palm goal without repeating an old increment."""
import numpy as np
from scipy.spatial.transform import Rotation

def resolve(spec, object_rotation, current_palm_rotation):
 R=np.asarray(object_rotation,float);P=np.asarray(current_palm_rotation,float)
 if 'palm_rotation_object_matrix' in spec:
  A=np.asarray(spec['palm_rotation_object_matrix'],float)
  if A.shape!=(3,3)or not np.isfinite(A).all()or not np.allclose(A.T@A,np.eye(3),atol=1e-6)or np.linalg.det(A)<.99999:raise ValueError('An object-frame palm rotation must be a finite proper rotation matrix')
  return R@A
 return R@Rotation.from_rotvec(spec.get('palm_rotation_delta_object_rotvec',[0,0,0])).as_matrix()@R.T@P
