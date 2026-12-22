"""Thin adapter of the existing RUA geometry and grasp-reference primitives."""
import json,sys
from pathlib import Path
import numpy as np
import mujoco
from agent_retarget.retarget.reference_geometry import full_clearance
from agent_retarget.retarget.conditioning import _preserved,_robot_channels
from agent_retarget.retarget.grasp_reference import refine
from agent_retarget.common import dump

request=json.loads(Path(sys.argv[1]).read_bytes())
out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
def mounted(key,default):
    p=Path('/inputs')/request.get(key,default)
    if p.parent!=Path('/inputs'):raise ValueError('Use a validated mounted input name')
    return p
model=mujoco.MjModel.from_binary_path(str(mounted('model','compiled_model.mjb')))
with np.load(mounted('reference','compiled_reference.npz'),allow_pickle=False) as z:raw={k:z[k] for k in z.files}
bindings=json.loads(mounted('bindings','compiled_BINDINGS.json').read_bytes())
clock=raw['time_s'];lo,hi=request.get('window_s',[float(clock[0]),float(clock[-1])])
sel=(clock>=lo-1e-9)&(clock<=hi+1e-9)
if not np.any(sel):raise ValueError('Use a window on the actual source clock')
hands=request.get('hands',['left','right'])
if request['operation']=='construct':
    changed,details=refine(model,raw,request['stages'],request['recipe'],bindings=bindings)
    _,qa,va=_robot_channels(model);passive=np.setdiff1d(np.arange(model.nv),va)
    changed['qvel'][:,passive]=raw['qvel'][:,passive];changed['qvel'][:2]=raw['qvel'][:2]
    _preserved(model,raw,changed)
    np.savez_compressed(out/'reference.npz',**changed)
    q=changed['qpos']
elif request['operation']=='clearance':
    q=raw['qpos'];details={}
else:raise ValueError('Choose clearance or construct.')
if request['operation']=='clearance':
    from agent_retarget.retarget.workbench_polytope import workbench_clearance
    result=workbench_clearance(model,q[sel],clock[sel],hands,bindings)
else:
    result=full_clearance(model,q[sel],clock[sel],hands,bindings)
dump(out/'report.json',dict(operation=request['operation'],details=details,clearance=result,physics_steps=0,
                            original_source_objects_unchanged=True))
