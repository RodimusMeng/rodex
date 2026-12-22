"""Immutable first-coarse baseline, current-parent binding and explicit edit scope."""
from pathlib import Path
import json,hashlib,shutil
from functools import lru_cache
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2));tmp.replace(p)

class Lineage:
 def __init__(self,root):self.root=Path(root);self.manifest=self.root/'ORIGINAL.json'
 def capture(self,reference,*,source_identity,source_artifacts,hand_identity,authority='first_coarse'):
  if authority!='first_coarse':raise ValueError('A later candidate cannot silently be labelled first coarse; restore an explicitly verified original')
  reference=Path(reference);identity=dict(source_identity=source_identity,source_artifacts=source_artifacts,hand_identity=hand_identity)
  if self.manifest.exists():
   r=self.inspect()
   if r['identity']!=identity:raise ValueError('Original source/hand identity differs; use an explicit new input epoch')
   return r
  self.root.mkdir(parents=True,exist_ok=True)
  for p,h in source_artifacts.items():
   if sha(p)!=h:raise ValueError('Upstream artifact identity changed')
  with np.load(reference)as z:
   for k in ('time_s','qpos'):assert k in z
   if np.any(np.diff(z['time_s'])<=0):raise ValueError('Original clock must increase')
  dst=self.root/'original_reference.npz';shutil.copy2(reference,dst);r=dict(identity=identity,reference_sha256=sha(dst),original_path=str(reference.resolve()),authority=authority)
  save(self.manifest,r);return r
 def inspect(self):
  r=json.loads(self.manifest.read_text())
  if sha(self.root/'original_reference.npz')!=r['reference_sha256']:raise ValueError('Immutable original changed')
  return r
 def validate_plan(self,parent,plan):
  r=self.inspect()
  if plan.get('original_sha256')!=r['reference_sha256']or plan.get('parent_sha256')!=sha(parent):raise ValueError('Bind both FIRST coarse and actual current parent; they are different identities')
  if not plan.get('event_ids')or not plan.get('qpos_indices')or not plan.get('intervals_s'):raise ValueError('Declare affected events, native DOFs and source-clock intervals')
  for key in ('evidence','cause','predicted_effect','source_relationship_effect','recheck'):
   if not isinstance(plan.get(key),str)or not plan[key].strip():raise ValueError('Explain '+key)
  if plan.get('mode')not in('local_revision','justified_reconstruction'):raise ValueError('Use a local revision or explicitly justified reconstruction; no implicit wholesale replacement')
  with np.load(parent)as z:
   t=z['time_s'];q=z['qpos']
   for a,b in plan['intervals_s']:
    if not t[0]<=a<b<=t[-1]:raise ValueError('Edit interval outside current full clock')
   cols=plan['qpos_indices']
   if len(set(cols))!=len(cols)or any(type(i)is not int or not 0<=i<q.shape[1]for i in cols):raise ValueError('Exact unique native qpos columns required')
  if plan['mode']=='justified_reconstruction'and not plan.get('why_original_is_wrong'):raise ValueError('Explain the original estimate defect before a broad reconstruction')
  return r
 def audit(self,parent,candidate,plan):
  r=self.validate_plan(parent,plan)
  with np.load(parent)as z:p={k:z[k].copy()for k in z.files}
  with np.load(candidate)as z:c={k:z[k].copy()for k in z.files}
  with np.load(self.root/'original_reference.npz')as z:o={k:z[k].copy()for k in z.files}
  if not np.array_equal(p['time_s'],c['time_s']):raise ValueError('Retiming needs an explicit source/native clock map, not silent resampling')
  if p['qpos'].shape!=c['qpos'].shape or not np.isfinite(c['qpos']).all():raise ValueError('Finite current native shape required')
  t=p['time_s'];mask=np.zeros(p['qpos'].shape,bool)
  for a,b in plan['intervals_s']:mask[np.ix_((t>=a)&(t<=b),plan['qpos_indices'])]=True
  diff=c['qpos']!=p['qpos']
  if np.any(diff&~mask):raise ValueError('Actual changed samples/DOFs exceed justified scope')
  if not np.array_equal(p['qpos'][0],c['qpos'][0]):
   raise ValueError('This native trajectory edit cannot rewrite initialized state. Use its authorized initialization owner and bind the resulting epoch.')
  guide=o['qpos'] if np.array_equal(o['time_s'],t)else None
  report=dict(original_sha256=r['reference_sha256'],parent_sha256=sha(parent),candidate_sha256=sha(candidate),plan=plan,changed_samples=int(diff.any(1).sum()),changed_qpos_indices=np.flatnonzero(diff.any(0)).tolist(),changed_interval_s=[float(t[diff.any(1)][0]),float(t[diff.any(1)][-1])]if diff.any()else None,original_comparison='same_native_clock'if guide is not None else'requires_explicit_clock_mapping',native_max_abs_difference_from_original=np.max(abs(c['qpos']-guide),axis=0).tolist()if guide is not None and guide.shape==c['qpos'].shape else None,accepted=False,scope='Native-coordinate deltas only; quaternion/palm SE3, source intent, current images and actual replay remain required')
  out=self.root/'revisions'/report['candidate_sha256']/report['parent_sha256'];out.mkdir(parents=True,exist_ok=True)
  if (out/'AUDIT.json').exists():
   if json.loads((out/'AUDIT.json').read_text())!=report:raise ValueError('Existing audit differs; do not overwrite its plan')
   return report
  save(out/'AUDIT.json',report);return report

def capture_source(root, source):
 """Freeze the first attributed inputs even before a native proposal exists."""
 root=Path(root).resolve()
 record_path=root/'SOURCE_ESTIMATE.json'
 identity=getattr(source,'original_source_id',source.key)
 if record_path.exists():
  record=json.loads(record_path.read_text())
  if record['source_identity']!=identity:raise ValueError('Original source identity differs; create a new input epoch')
  for name,signature in record['snapshot_sha256'].items():
   if sha(root/name)!=signature:raise ValueError('Original source snapshot changed: '+name)
  return record
 if source.record.get('native_target_proposal'):raise ValueError('Restore the original source receipt before revising an edited native reference')
 root.mkdir(parents=True,exist_ok=True)
 files={'source_motion.npz':source.motion_path,'source_geometry.npz':source.geometry_path,'source_bundle.json':source.manifest}
 for name,path in files.items():shutil.copy2(path,root/name)
 record=dict(source_identity=identity,source_artifacts={str(path):sha(path) for path in files.values()},
             snapshot_sha256={name:sha(root/name) for name in files})
 save(record_path,record)
 return record


def _native_model_binding(original_record, current_model):
 """Accept only relocation of the serialized resource paths in a compiled model."""
 expected = original_record['identity']['hand_identity']['model_sha256']
 current_model = Path(current_model)
 current_bytes = current_model.read_bytes()
 current_sha = hashlib.sha256(current_bytes).hexdigest()
 if current_sha == expected:
  return dict(kind='identical_compiled_model', model_sha256=current_sha)
 original = Path(original_record['original_path']).parent/'model.mjb'
 if not original.is_file():
  return None
 original_bytes = original.read_bytes()
 if len(original_bytes) != len(current_bytes) or hashlib.sha256(original_bytes).hexdigest() != expected:
  return None
 import mujoco
 original_paths = mujoco.MjModel.from_binary_path(str(original)).paths
 current_paths = mujoco.MjModel.from_binary_path(str(current_model)).paths
 if not original_paths or len(original_paths) != len(current_paths):
  return None
 start = original_bytes.find(original_paths)
 if (start < 0 or current_bytes.find(current_paths) != start
         or original_bytes.count(original_paths) != 1 or current_bytes.count(current_paths) != 1):
  return None
 end = start + len(original_paths)
 if (memoryview(original_bytes)[:start] != memoryview(current_bytes)[:start]
         or memoryview(original_bytes)[end:] != memoryview(current_bytes)[end:]):
  return None
 return dict(kind='relocated_compiled_resource_paths', model_sha256=current_sha,
             original_model_sha256=expected, path_table_bytes=end-start)


def _check_display_models(original, revised):
 """Compare compiled physical, kinematic and actuator data, including semantic native names."""
 import mujoco
 models=[mujoco.MjModel.from_binary_path(str(path)) for path in (original,revised)]
 display_fields={'geom_matid','geom_rgba','mesh_facetexcoord','mesh_pathadr','nbuffer','nmat',
                 'nmeshtexcoord','nnames','nnames_map','npaths','ntex','ntexdata','paths','names','names_map'}
 def labels(model, offsets):
  return [None if offset<0 else model.names[int(offset):].split(b'\0',1)[0] for offset in offsets]
 for field in dir(models[0]):
  if field.startswith(('_','tex_','mat_','mesh_texcoord')) or field in display_fields:
   continue
  a,b=(getattr(m,field) for m in models)
  if field.startswith('name_') and field.endswith('adr'):
   if field in ('name_texadr','name_matadr'):
    continue
   if labels(models[0],a)!=labels(models[1],b):
    raise ValueError(f'Compiled native entity names changed at {field}')
  elif isinstance(a,(np.ndarray,int,float,bytes,str)) and not np.array_equal(a,b):
   raise ValueError(f'Compiled geometry or physics differs at {field}; open a new scene epoch')
 for group in ('opt','stat'):
  left,right=(getattr(m,group) for m in models)
  for field in dir(left):
   if field.startswith('_') or callable(getattr(left,field)):
    continue
   if not np.array_equal(getattr(left,field),getattr(right,field)):
    raise ValueError(f'Compiled solver setting differs at {group}.{field}')


@lru_cache(maxsize=8)
def _check_bound_display_pair(original, revised, original_hash, revised_hash):
 if sha(original)!=original_hash or sha(revised)!=revised_hash:
  raise ValueError('Models changed during the visual lineage check')
 _check_display_models(original,revised)


def bind_display_revision(previous_prepared, prepared, replay_audit):
 """Publish a checked visual revision without recapturing the first native trajectory."""
 previous_prepared,prepared,replay_audit=map(Path,(previous_prepared,prepared,replay_audit))
 line=from_prepared(previous_prepared)
 record=json.loads((previous_prepared/'TRAJECTORY_LINEAGE.json').read_text())
 previous,current=previous_prepared/'model.mjb',prepared/'model.mjb'
 audit=json.loads(replay_audit.read_text())
 hashes=[sha(previous),sha(current)]
 if (not audit.get('exact_motion_and_contacts') or audit.get('differences') or not audit.get('contact_match')
     or [audit.get('source_model_sha256'),audit.get('revised_model_sha256')]!=hashes):
  raise ValueError('Bind the exact, independently verified display-only replay for this model pair')
 original=Path(line.inspect()['original_path']).parent/'model.mjb'
 if sha(original)!=line.inspect()['identity']['hand_identity']['model_sha256']:
  raise ValueError('Restore the original compiled native embodiment before verifying the display revision')
 _check_bound_display_pair(original,current,sha(original),hashes[1])
 record['compiled_model']=dict(kind='verified_visual_revision',original_model_sha256=sha(original),
     model_sha256=hashes[1],replay_audit_path=str(replay_audit.resolve()),replay_audit_sha256=sha(replay_audit))
 save(prepared/'TRAJECTORY_LINEAGE.json',record)
 return record


@lru_cache(maxsize=8)
def _check_recompiled_native_coordinates(original, revised, original_hash, revised_hash, passive_bodies=()):
 """Require the same coordinates before reusing the original native motion."""
 import mujoco

 if sha(original)!=original_hash or sha(revised)!=revised_hash:
  raise ValueError('The compared native models changed')
 before,after=(mujoco.MjModel.from_binary_path(str(path)) for path in (original,revised))
 if passive_bodies:
  suffix=tuple(after.body(i).name for i in range(before.nbody,after.nbody))
  additional=after.njnt-before.njnt
  if (suffix!=passive_bodies or additional!=len(suffix) or after.nq!=before.nq+7*additional
      or after.nv!=before.nv+6*additional or after.nu!=before.nu or after.nsite!=before.nsite):
   raise ValueError('The context extension must contain only appended free passive bodies')
  for i,name in enumerate(suffix):
   body=after.body(name).id
   joint=before.njnt+i
   if (after.body_parentid[body]!=0 or after.body_mocapid[body]!=-1
       or after.body_jntnum[body]!=1 or after.body_jntadr[body]!=joint
       or after.jnt_type[joint]!=mujoco.mjtJoint.mjJNT_FREE
       or after.jnt_qposadr[joint]!=before.nq+7*i or after.jnt_dofadr[joint]!=before.nv+6*i):
    raise ValueError(f'{name}: the appended context is not a free world body')
 for kind,count in (('body','nbody'),('joint','njnt'),('actuator','nu'),('site','nsite')):
  names=lambda model: [getattr(model,kind)(i).name for i in range(getattr(before if passive_bodies else model,count))]
  if names(before)!=names(after):
   raise ValueError(f'Native {kind} identity changed; reproject the source trajectory')
 for name in ('body_parentid','body_mocapid','jnt_type','jnt_bodyid','jnt_qposadr','jnt_dofadr',
              'actuator_trntype','actuator_trnid','site_bodyid'):
  first=getattr(before,name);second=getattr(after,name)
  if not np.array_equal(first,second[:len(first)] if passive_bodies else second):
   raise ValueError(f'Native coordinate allocation changed at {name}')
 for name in ('body_pos','body_quat','jnt_pos','jnt_axis','site_pos','site_quat','qpos0',
              'jnt_range','actuator_ctrlrange'):
  first=getattr(before,name);second=getattr(after,name)
  if not np.allclose(first,second[:len(first)] if passive_bodies else second,rtol=0.,atol=1.e-7):
   raise ValueError(f'Native coordinate convention changed at {name}')


def bind_scene_geometry_revision(previous_prepared, prepared, current_membership):
 """Bind a new physical geometry condition while retaining first-coarse coordinates."""
 import mujoco
 from agent_retarget.scene_init.background import verify_derived_source_geometry, verify_preserved_members

 previous_prepared,prepared,current_membership=map(Path,(previous_prepared,prepared,current_membership))
 line=from_prepared(previous_prepared)
 marker=json.loads((previous_prepared/'TRAJECTORY_LINEAGE.json').read_text())
 original=Path(line.inspect()['original_path']).parent/'model.mjb'
 original_hash=line.inspect()['identity']['hand_identity']['model_sha256']
 current=prepared/'model.mjb'
 current_hash=sha(current)
 membership=json.loads(current_membership.read_text())
 if (membership.get('model_sha256')!=current_hash or membership.get('membership_verified') is not True
     or sha(current_membership)!=sha(prepared/'SCENE_MEMBERSHIP.json')):
  raise ValueError('Bind the recompiled scene membership for the current model')
 prior_membership=json.loads((previous_prepared/'SCENE_MEMBERSHIP.json').read_text())
 if membership['tracked_object_ids']!=prior_membership['tracked_object_ids']:
  raise ValueError('A scene geometry revision must preserve all source trajectory targets')
 old_context={row['object_id'] for row in prior_membership['context_objects']}
 additions=[row for row in membership['context_objects'] if row['object_id'] not in old_context]
 if any(row['scene_geometry_role']!='registered_passive_prop' or row['free_body'] is not True
        or row['source_pose_track_required'] is not False or row['collision_geometry_count']<1 for row in additions):
  raise ValueError('Only physically registered untracked passive bodies can extend the native trajectory')
 prior_context=marker.get('compiled_model',{}).get('appended_passive_bodies',[])
 passive_bodies=tuple(prior_context+[row['native_body'] for row in additions])
 _check_recompiled_native_coordinates(original,current,original_hash,current_hash,passive_bodies)
 previous_assets=json.loads((previous_prepared/'ASSETS.json').read_text())
 assets=json.loads((prepared/'ASSETS.json').read_text())
 previous_bindings=json.loads((previous_prepared/'BINDINGS.json').read_text())
 bindings=json.loads((prepared/'BINDINGS.json').read_text())
 derived=[]
 for identity,asset in assets.items():
  if 'source_geometry_derivation' in asset:
   if asset.get('source_sha256')!=previous_assets.get(identity,{}).get('source_sha256'):
    raise ValueError(f'{identity}: revised asset must retain its attributed source')
   verify_derived_source_geometry(prepared,identity,asset,current_hash)
   derived.append(identity)
 before_model=mujoco.MjModel.from_binary_path(str(previous_prepared/'model.mjb'))
 after_model=mujoco.MjModel.from_binary_path(str(current))
 verify_preserved_members(after_model,bindings,before_model,previous_bindings,
     [row['object_id'] for row in previous_bindings],old_assets=previous_assets,assets=assets,mesh_revisions=derived)
 with np.load(line.root/'original_reference.npz',allow_pickle=False) as coarse, np.load(prepared/'reference.npz',allow_pickle=False) as current_motion:
  if (not np.array_equal(coarse['time_s'],current_motion['time_s'])
      or coarse['qpos'].shape[1]+7*len(passive_bodies)!=current_motion['qpos'].shape[1]):
   raise ValueError('The new physical scene needs an explicit source/native motion mapping')
 marker['compiled_model']=dict(kind='verified_scene_geometry_revision',original_model_sha256=original_hash,
     model_sha256=current_hash,membership_sha256=sha(current_membership),appended_passive_bodies=list(passive_bodies))
 save(prepared/'TRAJECTORY_LINEAGE.json',marker)
 return marker

def ensure(prepared,source,root=None):
 """Bind the first native mapping and original estimator inputs separately."""
 p=Path(prepared);marker=p/'TRAJECTORY_LINEAGE.json'
 if marker.exists():
  from_prepared(p)
  return json.loads(marker.read_text())
 line=Lineage(root or(p/'original_guidance'))
 if not(p/'reference.npz').is_file():
  capture_source(line.root,source)
  return None
 if source.record.get('native_target_proposal') and not line.manifest.exists():
  raise ValueError('Restore the verified first coarse reference before revising this edited input')
 source_record=capture_source(line.root,source)
 model_sha=sha(p/'model.mjb')
 if not line.manifest.exists():
  line.capture(p/'reference.npz',source_identity=source_record['source_identity'],
   source_artifacts={str(line.root/name):sig for name,sig in source_record['snapshot_sha256'].items()},
   hand_identity=dict(model_sha256=model_sha))
 record=line.inspect()
 model_binding=_native_model_binding(record,p/'model.mjb')
 if model_binding is None:
  raise ValueError('Original native model differs; explicitly create a new embodiment or scene epoch')
 binding=dict(root=str(line.root.resolve()),manifest_sha256=sha(line.manifest),original_sha256=record['reference_sha256'],
              authority='first_native_coarse_plus_immutable_upstream_estimates',compiled_model=model_binding)
 save(marker,binding)
 return binding


def from_prepared(prepared):
 p=Path(prepared)/'TRAJECTORY_LINEAGE.json'
 if not p.is_file():raise ValueError('Original coarse guidance absent; restore the first coarse receipt instead of rebasing to current')
 r=json.loads(p.read_text());line=Lineage(r['root']);line.inspect()
 if sha(line.manifest)!=r['manifest_sha256']:raise ValueError('Original lineage receipt changed')
 checked=r.get('compiled_model',{})
 if checked.get('kind')=='verified_scene_geometry_revision':
  current=Path(prepared)/'model.mjb'
  membership=Path(prepared)/'SCENE_MEMBERSHIP.json'
  original=Path(line.inspect()['original_path']).parent/'model.mjb'
  original_hash=line.inspect()['identity']['hand_identity']['model_sha256']
  if (sha(current)!=checked['model_sha256'] or sha(membership)!=checked['membership_sha256']
      or original_hash!=checked['original_model_sha256']):
   raise ValueError('Current physical scene or original track lineage changed')
  _check_recompiled_native_coordinates(original,current,original_hash,checked['model_sha256'],
                                       tuple(checked.get('appended_passive_bodies',())))
  return line
 if checked.get('kind')=='verified_visual_revision':
  model=Path(prepared)/'model.mjb'
  current=sha(model)
  audit=Path(checked['replay_audit_path'])
  if (current!=checked['model_sha256'] or sha(audit)!=checked['replay_audit_sha256']
      or checked['original_model_sha256']!=line.inspect()['identity']['hand_identity']['model_sha256']):
   raise ValueError('The checked visual revision or its original embodiment changed')
  earlier=Path(line.inspect()['original_path']).parent/'model.mjb'
  _check_bound_display_pair(earlier,model,checked['original_model_sha256'],current)
  return line
 binding=_native_model_binding(line.inspect(),Path(prepared)/'model.mjb')
 if binding is None or ('compiled_model' in r and r['compiled_model'] != binding):
  raise ValueError('Prepared model differs from the original native embodiment')
 return line


def read_original_native_coordinates(prepared, clock, samples, columns):
 """Read the first coarse motion. A changed scene may retain comparable hand coordinates."""
 prepared=Path(prepared)
 marker=json.loads((prepared/'TRAJECTORY_LINEAGE.json').read_text())
 line=Lineage(marker['root'])
 original=line.inspect()
 if sha(line.manifest)!=marker['manifest_sha256'] or marker['original_sha256']!=original['reference_sha256']:
  raise ValueError('Restore the original trajectory lineage receipt before comparing native coordinates')
 with np.load(line.root/'original_reference.npz',allow_pickle=False) as guide:
  if not np.array_equal(guide['time_s'],clock):
   return dict(first_coarse_authority='original_native_clock_mapping_required')
  current=prepared/'model.mjb'
  identity=original['identity']['hand_identity']['model_sha256']
  recorded=marker.get('compiled_model',{})
  if sha(current) in (identity,recorded.get('model_sha256')):
   from_prepared(prepared)
   return dict(first_coarse=guide['qpos'][np.ix_(samples,columns)].tolist(),
               first_coarse_authority='same_compiled_embodiment',first_coarse_sha256=original['reference_sha256'])
  import mujoco
  first=Path(original['original_path']).parent/'model.mjb'
  if not first.is_file() or sha(first)!=identity:
   raise ValueError('Restore the original native model to compare hand coordinates across scene epochs')
  live,old=[mujoco.MjModel.from_binary_path(str(path)) for path in (current,first)]
  from agent_retarget.retarget.robot_binding import hands
  hand_sides=[{j:side for side,info in hands(m).items() for j in info['wrist_joints']+info['finger_joints']}
              for m in (live,old)]
  named={live.jnt_qposadr[j]:j for j in range(live.njnt)}
  source_columns=[]
  for column in columns:
   j=named.get(column)
   if j is None or live.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE):
    raise ValueError('Only named scalar hand coordinates can be read across different physical scenes')
   name=live.joint(j).name
   if j not in hand_sides[0]:
    raise ValueError('Inspect the affected object in its own scene epoch; the original guide is hand-only here')
   oj=mujoco.mj_name2id(old,mujoco.mjtObj.mjOBJ_JOINT,name)
   if hand_sides[1].get(oj)!=hand_sides[0][j] or any(not np.array_equal(getattr(live,k)[j],getattr(old,k)[oj])
                   for k in ('jnt_type','jnt_axis','jnt_pos','jnt_range')):
    raise ValueError(f'Native hand coordinate or unit changed at {name}')
   lb,ob=live.jnt_bodyid[j],old.jnt_bodyid[oj]
   while lb or ob:
    if (live.body(lb).name!=old.body(ob).name or
        not all(np.array_equal(getattr(live,k)[lb],getattr(old,k)[ob]) for k in ('body_pos','body_quat'))):
     raise ValueError(f'Native hand chain or frame changed at {name}')
    lb,ob=live.body_parentid[lb],old.body_parentid[ob]
   source_columns.append(int(old.jnt_qposadr[oj]))
  return dict(first_coarse=guide['qpos'][np.ix_(samples,source_columns)].tolist(),
              first_coarse_authority='hand_coordinates_only_across_different_physical_scenes',
              first_native_qpos_indices=source_columns,first_coarse_sha256=original['reference_sha256'],
              physical_equivalence_claimed=False)

def window(prepared,start_s,stop_s,qpos_indices):
 line=from_prepared(prepared);r=line.inspect()
 with np.load(line.root/'original_reference.npz')as z:
  t=z['time_s'];q=z['qpos'];ii=np.flatnonzero((t>=start_s)&(t<=stop_s))
  if not len(ii)or len(ii)>200 or len(qpos_indices)>64:raise ValueError('Query a bounded source-clock window (<=200 samples, <=64 native columns)')
  if any(type(i)is not int or not 0<=i<q.shape[1]for i in qpos_indices):raise ValueError('Resolve exact native qpos columns from hand inventory')
  return dict(original_sha256=r['reference_sha256'],parent_sha256=sha(Path(prepared)/'reference.npz'),time_s=t[ii].tolist(),qpos_indices=qpos_indices,qpos=q[np.ix_(ii,qpos_indices)].tolist(),authority='immutable initial estimated native guide, not a replacement pose target')
