"""Read-only physical event cache for a current native target and its actual replay."""
from pathlib import Path
import json,numpy as np

def build(prepared,execution,object_id,hand,reference_version,events):
 import mujoco
 from agent_retarget.common import digest
 from event_evidence import build_event_evidence
 from agent_retarget.retarget.rigid_object import component
 from agent_retarget.retarget.rigid_object import component
 p=Path(prepared);e=Path(execution);m=mujoco.MjModel.from_binary_path(str(p/'model.mjb'));d=mujoco.MjData(m);body=next(x['body_id']for x in json.loads((p/'BINDINGS.json').read_text())if x['object_id']==object_id);site=m.site(hand+'_palm').id
 ref=dict(np.load(p/'reference.npz'));actual=dict(np.load(e/'execution.npz'));clock=actual['reference_source_time_s'];contacts=json.loads((e/'CONTACTS.json').read_text());com=[];palms=[];rots=[];target=[];origins=[];targetorigins=[]
 for q,t in zip(actual['qpos'],clock):
  d.qpos[:]=q;mujoco.mj_fwdPosition(m,d);c=component(m,d,body)['com_world_m'];com.append(c.copy());palms.append(d.site_xpos[site].copy());rots.append(d.site_xmat[site].reshape(3,3).copy());origins.append(d.xpos[body].copy());d.qpos[:]=ref['qpos'][np.argmin(abs(ref['time_s']-t))];mujoco.mj_fwdPosition(m,d);target.append(d.site_xmat[site].reshape(3,3).T@(component(m,d,body)['com_world_m']-d.site_xpos[site]));targetorigins.append(d.xpos[body].copy())
 forces={k:[]for k in ['acting_hand','other_hand','environment','other']};actors=[]
 for row in contacts:
  fs={k:np.zeros(3)for k in forces};named=[]
  for c in row[object_id]['contacts']:
   n=c['other_geom'];from physical_state_evidence import owner as classify_owner;owner=classify_owner(m,n,hand)['owner'];fs[owner]+=np.asarray(c['wrench_world_com'])[:3]
   if owner=='acting_hand':named.append(dict(actor_geom=n,normal_force_N=c['normal_force_n'],wrench_world_com=c['wrench_world_com'],position_world_m=c['position_world_m'],normal_on_object_world=c['normal_on_object_world']))
  for k in forces:forces[k].append(fs[k])
  actors.append(named)
 rigid=component(m,d,body)
 geoms=[i for i in range(m.ngeom)if m.geom_bodyid[i]in rigid['body_ids'] and(m.geom_contype[i]or m.geom_conaffinity[i])]
 hashes={str(q):digest(q)for q in[p/'model.mjb',p/'BINDINGS.json',p/'reference.npz',e/'execution.npz',e/'CONTACTS.json',Path(__file__),Path(__file__).with_name('physical_state_evidence.py')]}
 physics=dict(contact_owner_basis='compiled_geom_body_ancestry; legacy raw group is not authoritative; fixed support meshes are environment',mass_kg=rigid['mass_kg'],com_asset_m=rigid['COM_object_m'].tolist(),inertia_world_kg_m2=rigid['inertia_world_kg_m2'].tolist(),mass_authority=rigid['authority'],gravity_m_s2=m.opt.gravity.tolist(),weight_N=float(rigid['mass_kg']*np.linalg.norm(m.opt.gravity)),friction_min=np.min(m.geom_friction[geoms],axis=0).tolist(),friction_max=np.max(m.geom_friction[geoms],axis=0).tolist())
 # Control traces store samples on [start,end); the reference includes its end.
 # Map only an explicitly requested native-clock endpoint to a real sample,
 # expose its displacement, never fabricate terminal forces or truncate replay.
 mapped={};mapping={};tol=float(np.max(np.diff(clock)))+1e-9
 for event,times in events.items():
  ts=np.asarray(times,float)
  if ts.ndim!=1 or not len(ts) or not np.all(np.isfinite(ts)):raise ValueError('Invalid event clock: '+event)
  if ts.min()<ref['time_s'][0]-1e-9 or ts.max()>ref['time_s'][-1]+1e-9:raise ValueError('Event outside full reference clock: '+event)
  mapped[event]=[];mapping[event]=[]
  for requested in ts:
   i=int(np.argmin(abs(clock-requested)));actual_t=float(clock[i])
   if requested<clock[0] or requested>clock[-1]:
    if abs(actual_t-requested)>tol:raise ValueError('Requested event outside available replay coverage: '+event)
    mapped[event].append(actual_t)
   else:mapped[event].append(float(requested))
   mapping[event].append(dict(requested_time_s=float(requested),actual_source_time_s=actual_t,clock_delta_s=actual_t-float(requested)))
 result=build_event_evidence(reference_version,hashes,physics,clock,mapped,com,palms,rots,forces,target_com_in_palm=target,target_origin_world=targetorigins,actual_origin_world=origins,contact_actors=actors)
 for event,rows in mapping.items():
  result['events'][event]['requested_interval_s']=[float(min(events[event])),float(max(events[event]))]
  for sample,row in zip(result['events'][event]['instants'],rows):sample.update(row)
 result['clock_contract']=dict(full_reference_interval_s=[float(ref['time_s'][0]),float(ref['time_s'][-1])],actual_sample_interval_s=[float(clock[0]),float(clock[-1])],maximum_boundary_mapping_s=tol,actual_samples_only=True,forces_interpolated=False)
 return result
