"""Resolve native actor/link and surface from the selected compiled hand profile."""
def describe(model,geom_id):
 from agent_retarget.retarget.hand_model import inventory
 g=int(geom_id);b=int(model.geom_bodyid[g]);chain=[];k=b
 while k:
  for j in range(int(model.body_jntadr[k]),int(model.body_jntadr[k]+model.body_jntnum[k])):
   import mujoco
   acts=[a for a in range(model.nu)if int(model.actuator_trntype[a])==int(mujoco.mjtTrn.mjTRN_JOINT)and int(model.actuator_trnid[a,0])==j]
   chain.append(dict(name=model.joint(j).name,range=model.jnt_range[j].tolist(),qpos_adr=int(model.jnt_qposadr[j]),dof_adr=int(model.jnt_dofadr[j]),actuator_ids=acts))
  k=int(model.body_parentid[k])
 for side in ('left','right'):
  try:profile=inventory(model,side)
  except ValueError:continue
  for actor,data in profile['actors'].items():
   for row in data['surfaces']:
    if row['geometry_id']==g:return dict(hand_geom=model.geom(g).name,geometry_id=g,native_body_name=model.body(b).name,actor=actor,hand=side,hand_family=profile['family'],anatomical_link=row['link'],joint_chain=chain)
  if g in profile['palm_surfaces']:return dict(hand_geom=model.geom(g).name,geometry_id=g,native_body_name=model.body(b).name,actor='palm',hand=side,hand_family=profile['family'],anatomical_link='palm',joint_chain=chain)
 raise ValueError('Geometry is not a physical surface of a registered hand')

def resolve(model,hand,contact):
 from agent_retarget.retarget.hand_model import select_surface,inventory
 explicit=contact.get('hand_geom');gid=contact.get('geometry_id')
 if explicit:
  named=int(model.geom(explicit).id)
  if gid is not None and int(gid)!=named:raise ValueError('Explicit geometry ID and name disagree')
  gid=named
 if gid is None and 'segment' in contact:
  profile=inventory(model,hand)
  if profile['family']!='sharpa':raise ValueError('Legacy ordinal segments are not a portable selector; use current anatomical link and geometry')
  gid=int(model.geom('collision_hand_'+hand+'_'+contact['actor']+'_'+str(int(contact['segment']))).id)
 row=select_surface(model,hand,contact['actor'],link=contact.get('anatomical_link'),geometry_id=gid,native_body=contact.get('native_body_name'));g=row['geometry_id'];info=describe(model,g)
 if explicit and info['hand_geom']!=explicit:raise ValueError('Geometry selectors disagree')
 if 'segment'in contact:
  if info['hand_family']!='sharpa':raise ValueError('Legacy ordinal segments belong only to the Sharpa profile; select a Wuji native link/geometry')
  if int(contact['segment'])!=int(info['hand_geom'].rsplit('_',1)[-1]):raise ValueError('Explicit native link and legacy ordinal disagree')
 if contact.get('patch')=='distal_pad'and info['anatomical_link']!='distal':raise ValueError('distal_pad requires the actual distal link')
 return g,info
