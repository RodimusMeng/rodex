"""Bind a proposed robot repair to measured changes and same-event replay evidence.
Reports effects, not task acceptance. Uses current lawful native state only.
"""
from pathlib import Path
import hashlib,json
import numpy as np

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _numeric_leaves_legacy(value,prefix=''):
 out={}
 if isinstance(value,dict):
  for k,v in value.items():out.update(_numeric_leaves_legacy(v,prefix+'.'+k if prefix else k))
 elif isinstance(value,list):
  for k,v in enumerate(value):out.update(_numeric_leaves_legacy(v,prefix+'['+str(k)+']'))
 elif isinstance(value,(float,int)) and not isinstance(value,bool) and np.isfinite(value):out[prefix]=float(value)
 return out

def numeric_leaves(value, prefix=''):
    import re
    rows=_numeric_leaves_legacy(value,prefix)
    # Keep every historical foo[0] key unchanged. A dot-index alias lets a
    # caller cite the same already-returned scalar without changing authority.
    for path,value in list(rows.items()):
        alias=re.sub(r'\[(\d+)\]',r'.\1',path)
        rows.setdefault(alias,value)
    return rows

def build(before,after,specification,before_evidence,after_evidence,*,code_paths=()):
 import mujoco
 bp,ap=Path(before['prepared']),Path(after['prepared'])
 for name in ('model.mjb','INITIALIZATION.npz'):
  if digest(bp/name)!=digest(ap/name):raise ValueError('Repair comparison changed '+name)
 old=dict(np.load(bp/'reference.npz',allow_pickle=False));new=dict(np.load(ap/'reference.npz',allow_pickle=False))
 if not np.array_equal(old['time_s'],new['time_s']):raise ValueError('Repair comparison changed source clock')
 m=mujoco.MjModel.from_binary_path(str(bp/'model.mjb'));clock=old['time_s'];diff=new['qpos']-old['qpos']
 requested=set(specification['allowed_joints']);rows=[];actual=set()
 for j in range(m.njnt):
  start=int(m.jnt_qposadr[j]);end=int(m.jnt_qposadr[j+1]) if j+1<m.njnt else m.nq
  delta=np.max(np.abs(diff[:,start:end]),axis=1);idx=np.flatnonzero(delta>1e-10)
  if len(idx):
   name=m.joint(j).name;actual.add(name);peak=int(np.argmax(delta))
   rows.append(dict(name=name,qpos_address=start,qpos_width=end-start,explicitly_allowed=name in requested,
    first_changed_s=float(clock[idx[0]]),last_changed_s=float(clock[idx[-1]]),peak_change=float(delta[peak]),peak_time_s=float(clock[peak])))
 comparison={}
 for event,interval in specification['events'].items():
  a=before_evidence.get('events',{}).get(event);b=after_evidence.get('events',{}).get(event)
  if a is None or b is None:comparison[event]={'status':'missing_comparable_event'};continue
  ia=a.get('requested_interval_s',a.get('interval_s'));ib=b.get('requested_interval_s',b.get('interval_s'))
  if ia!=ib:comparison[event]={'status':'interval_mismatch','before':ia,'after':ib};continue
  aa=numeric_leaves(a);bb=numeric_leaves(b)
  comparison[event]=dict(status='same_event_measured',interval_s=ia,
   measurements={k:dict(before=aa[k],after=bb[k],delta=bb[k]-aa[k])for k in aa.keys()&bb.keys() if aa[k]!=bb[k]})
 expected=[]
 for target in specification.get('effect_checks',[]):
  event=target['event'];key=target['metric'];a=numeric_leaves(before_evidence.get('events',{}).get(event,{}));b=numeric_leaves(after_evidence.get('events',{}).get(event,{}))
  row=dict(event=event,metric=key,expected=target['direction'],status='unmeasured')
  if key in a and key in b:
   delta=b[key]-a[key];direction=target['direction'];tol=float(target.get('minimum_change',0))
   met=delta>tol if direction=='increase' else delta < -tol if direction=='decrease' else abs(delta)<=tol if direction=='preserve' else None
   row.update(before=a[key],after=b[key],delta=delta,status='met'if met else'not_met'if met is False else'unsupported_direction')
  expected.append(row)
 bindings=[bp/'model.mjb',bp/'INITIALIZATION.npz',bp/'reference.npz',ap/'reference.npz',*map(Path,code_paths)]
 for state in (before,after):
  bindings.extend(Path(state['execution'])/name for name in ('execution.npz','EXECUTION.json','CONTACTS.json'))
 return dict(schema='dex-native-repair-effect-witness-v1',observed_failure=specification['repair_rationale']['observed_failure'],
  proposed_effect=specification['repair_rationale']['expected_effect'],same_model_initialization_clock=True,
  changes=rows,requested_but_unchanged=sorted(requested-actual),unexpected_changed_joints=sorted(actual-requested),
  event_comparison=comparison,effect_checks=expected,automatic_task_acceptance=False,
  input_sha256={str(p):digest(p)for p in bindings},
  decision_guidance='Assess the measured event effect, source grasp family, neighboring events and full replay. An edited DOF or lower local residual alone does not prove successful manipulation.')
