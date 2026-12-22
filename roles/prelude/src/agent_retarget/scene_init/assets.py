"""Physical asset registry; scan part identity is never a mechanical joint.

URDF/MJCF are the native mechanism formats, as in CHORD's articulated import.
Independent contact assemblies are declared explicitly; constrained mechanisms
must provide their complete native model. No semantic-name weld heuristics.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from .source_frame_registration import native_body_targets, source_frame_bindings, source_pose_from_body


class NativeInitialPoseMismatch(ValueError):
    def __init__(self, asset, components, initial_joint_positions):
        self.diagnostic = dict(asset=asset, components=components,
                               initial_joint_positions=initial_joint_positions)
        super().__init__('Native mechanism cannot reproduce registered initial component poses: '
                         + json.dumps(self.diagnostic, sort_keys=True))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def component_groups(context,object_ids):
    groups={}
    for oid in map(str,object_ids):
        root=context['objects'].get(oid,{}).get('instance_root_id') or oid
        groups.setdefault(root,[]).append(oid)
    return groups


def asset_inventory(context,object_ids,library):
    ids=list(map(str,object_ids));groups=component_groups(context,ids);rows=[]
    for root,parts in groups.items():
        declared=library.get(root)
        if declared is None:
            row=dict(asset_id=root,parts=parts,kind='rigid' if len(parts)==1 else 'unresolved_assembly',
                     ready=len(parts)==1,reason='Single tracked body' if len(parts)==1 else 'Part tree has no mechanical definition; physical asset required')
        else:
            row=dict(declared,asset_id=root,parts=parts)
            kind=row['kind']
            if kind not in ('rigid','contact_assembly','native_mechanism'):raise ValueError('Unknown physical asset kind')
            if not row.get('evidence'):raise ValueError('Asset model requires physical evidence/provenance')
            allowed=set(row.get('component_ids',[]))
            if set(parts)!=allowed:
                row.update(ready=False,reason='Recorded component identities differ from complete physical model')
            elif kind=='native_mechanism':
                path=Path(row['model_path']) if row.get('model_path') else None
                row.update(ready=bool(path and path.is_file()),reason='Native articulated asset present' if path and path.is_file() else 'Missing native articulated asset')
                if row['ready']:
                    if path.suffix not in ('.urdf','.xml'):raise ValueError('Mechanism must use URDF or MJCF')
                    if sha(path)!=row.get('model_sha256'):raise ValueError('Physical asset changed since registration')
                    if set(row.get('body_mapping',{}))!=set(parts):raise ValueError('Every recorded component needs a native body mapping')
            else:row.update(ready=True,reason='Explicit physical topology')
        rows.append(row)
    return rows


def _unspecified_contact_defaults(spec, path, record):
    """Apply platform contact defaults only to unconfigured URDF collision channels."""
    from xml.etree import ElementTree as ET

    defaults = dict(contype=1, conaffinity=3, condim=4, friction=[.8,.002,0], margin=0)
    if path.suffix == '.urdf':
        explicit = {}
    else:
        native = (record.get('evidence') or {}).get('native') or {}
        if not any(Path(name).suffix == '.urdf' for name in native.get('input_sha256', {})):
            return
        root = ET.parse(path).getroot()
        # A native author can set these fields via class defaults or includes.
        if root.find('default') is not None or root.find('.//include') is not None:
            return
        explicit = {geom.get('name'): dict(geom.attrib)
                    for geom in root.findall('worldbody//geom')
                    if geom.get('name', '').startswith('author_')}
    for geom in spec.geoms:
        if not (geom.contype or geom.conaffinity):
            continue
        if path.suffix != '.urdf' and geom.name not in explicit:
            continue
        for field, value in defaults.items():
            if field == 'friction' and geom.name in ((record.get('evidence') or {}).get('native') or {}).get('authored_physics',{}).get('geoms',{}):
                # The author specified sliding only. Retain ordinary platform
                # torsion and rolling defaults when not otherwise declared.
                geom.friction[1:]=value[1:]
                continue
            if field not in explicit.get(geom.name, {}):
                setattr(geom, field, value)


def _floating_pair_parameters(model, first, second):
    """Use the normal MuJoCo contact mix for a scoped explicit geom pair."""
    candidates = [first, second]
    priorities = model.geom_priority[candidates]
    if priorities[0] != priorities[1]:
        preferred = candidates[int(np.argmax(priorities))]
        condim = model.geom_condim[preferred]
        friction = model.geom_friction[preferred]
        solref = model.geom_solref[preferred]
        solimp = model.geom_solimp[preferred]
    else:
        condim = np.max(model.geom_condim[candidates])
        friction = np.max(model.geom_friction[candidates], axis=0)
        weights = model.geom_solmix[candidates]
        if weights.sum() < 1e-15:
            weights = [1., 1.]
        solref_rows = model.geom_solref[candidates]
        if np.any(solref_rows[:,0] <= 0):
            solref = np.min(solref_rows, axis=0)
        else:
            solref = np.average(solref_rows, axis=0, weights=weights)
        solimp = np.average(model.geom_solimp[candidates], axis=0, weights=weights)
    slide, torsion, rolling = friction
    return dict(condim=int(condim), friction=[slide,slide,torsion,rolling,rolling],
                margin=float(model.geom_margin[candidates].sum()),
                gap=float(model.geom_gap[candidates].sum()), solref=solref, solimp=solimp)


def _add_floating_member_contacts(scene, model, record, prefix, placement=None):
    """Retain contact between two independently movable, tracked source members."""
    if record.get('mechanism', {}).get('kind') != 'native_passive':
        return
    native = (record.get('evidence') or {}).get('native') or {}
    tracked = {model.body(link).id for link in record['body_mapping'].values()}
    authored_pairs = {frozenset((int(left),int(right)))
                      for left,right in zip(model.pair_geom1,model.pair_geom2)}
    for joint_names in native.get('floating_coordinates', {}).values():
        if placement is not None:
            parent,child=(model.body(name).id for name in placement)
        else:
            child, = {int(model.jnt_bodyid[model.joint(name).id]) for name in joint_names}
            parent = int(model.body_parentid[child])
        if child not in tracked or parent not in tracked:
            continue
        # The floating edge only expresses relative SE(3) placement. MuJoCo
        # otherwise suppresses parent-child contacts even between the two free parts.
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        for geom1 in np.flatnonzero((model.geom_bodyid == parent) & collidable):
            for geom2 in np.flatnonzero((model.geom_bodyid == child) & collidable):
                if (frozenset((int(geom1),int(geom2))) in authored_pairs
                        or not (model.geom_contype[geom1] & model.geom_conaffinity[geom2]
                                or model.geom_contype[geom2] & model.geom_conaffinity[geom1])):
                    continue
                scene.add_pair(geomname1=prefix+model.geom(int(geom1)).name,
                               geomname2=prefix+model.geom(int(geom2)).name,
                               **_floating_pair_parameters(model, geom1, geom2))


def _world_placement(record, path):
    """Install a signed, unconstrained URDF floating pair in world coordinates.

    The two tracked bodies have their own source poses and velocities. This
    changes only their generalized coordinates, preserving local body/material
    frames, contact parameters, meshes and the immutable author artifact.
    """
    import mujoco
    from xml.etree import ElementTree as ET
    native=record['evidence']['native']
    motion=record['mechanism']
    free=native.get('floating_coordinates',{})
    mapping=record['body_mapping']
    if (motion.get('kind')!='native_passive' or len(mapping)!=2 or len(free)!=1
        or len(native.get('links',()))!=2 or record.get('initial_joint_positions')
        or motion.get('release_equalities') or record.get('owner_source_fixture')
        or record['model_sha256']!=native['sha256'] or path.resolve()!=Path(native['path']).resolve()):
        raise ValueError('Select an unconstrained authored floating pair with two separate motion tracks.')
    joint,names=next(iter(free.items()))
    hashes=native['input_sha256']
    urdfs=[f for f in hashes if f.endswith('.urdf')]
    if len(urdfs)!=1 or sha(urdfs[0])!=hashes[urdfs[0]] or len(names)!=4:
        raise ValueError('Missing exact two-member URDF origin')
    joints=ET.parse(urdfs[0]).findall('joint')
    if (len(joints)!=1 or joints[0].get('name')!=joint or joints[0].get('type')!='floating'
            or any(x.tag not in ('parent','child','origin') for x in joints[0])):
        raise ValueError('A declared mechanical constraint cannot become independent placement')
    parent,child=[joints[0].find(k).get('link')for k in ('parent','child')]
    if {parent,child}!=set(mapping.values()) or mapping.get(record['root_component_id'])!=parent:
        raise ValueError('Wrong floating placement component frames')
    doc=ET.parse(path)
    world=doc.find('worldbody')
    if (len(world.findall('body'))!=1 or len(world.findall('.//body'))!=2
            or any(n.get('file') and not Path(n.get('file')).is_absolute() for n in doc.findall('./asset/*'))):
        raise ValueError('Floating placement requires one fully resolved two-link native model')
    root=world.find('body');member=root.find('body')
    if root.get('name')!=parent or member is None or member.get('name')!=child:
        raise ValueError('The placement does not identify the signed moving link')
    original=mujoco.MjModel.from_xml_path(str(path))
    jt=[int(mujoco.mjtJoint.mjJNT_SLIDE)]*3+[int(mujoco.mjtJoint.mjJNT_BALL)]
    if (original.nbody!=3 or original.njnt!=4 or original.jnt_type.tolist()!=jt
            or [original.joint(i).name for i in range(4)]!=names
            or [e.get('name')for e in member.findall('joint')]!=names
            or original.nu or original.neq or original.ntendon or original.nexclude or original.nkey
            or np.any(original.jnt_limited) or np.any(original.dof_damping)
            or np.any(original.dof_frictionloss) or np.any(original.dof_armature)
            or np.any(original.jnt_stiffness) or not np.allclose(original.jnt_axis[:3],np.eye(3))
            or np.any(original.jnt_pos) or np.any(original.qpos0[:3])):
        raise ValueError('Only an unconstrained placement with no force or displacement terms can be expressed as two world roots')
    for j in member.findall('joint'):member.remove(j)
    root.remove(member);world.append(member)
    # No body transforms from the other component become physical offsets.
    # import_mechanism uses registered native_body_targets for BOTH roots.
    spec=mujoco.MjSpec.from_string(ET.tostring(doc.getroot(),encoding='unicode'))
    assigned=dict(motion.get('free_joints',{record['root_component_id']:'root_free'}))
    uid=next(k for k,v in mapping.items()if v==child)
    assigned[uid]=joint+'_free'
    if set(assigned)!=set(mapping) or len(set(assigned.values()))!=2:
        raise ValueError('Independent source roots require distinct joint names')
    return spec,dict(motion,free_joints=assigned), (parent,child)


def import_mechanism(parent_spec,record,initial_poses,prefix):
    """Import a complete native kinematic tree, with no object actuators.

    Native import is used rather than a custom parser/converter. Mass, inertia,
    origins, passive joints and limits remain in the supplied physical asset.
    Registration includes the model hash and part-to-body binding.
    """
    import mujoco
    from scipy.spatial.transform import Rotation
    path=Path(record['model_path']);spec=mujoco.MjSpec.from_file(str(path))
    if sha(path)!=record['model_sha256']:raise ValueError('Native asset changed since registration')
    frame_bindings=source_frame_bindings(record)
    native_poses=native_body_targets(record,initial_poses,bindings=frame_bindings)
    if record.get('mechanism',{}).get('kind')=='detachable_connection':
        from .detachable import register_initial_connection
        record=register_initial_connection(record,native_poses)
    if len(spec.actuators):raise ValueError('Native mechanism must be passive')
    equalities=list(spec.equalities)
    mechanism=record.get('mechanism',{})
    placement=None
    if mechanism.get('independent_placement') is True:
        spec,mechanism,placement=_world_placement(record,path)
    # Pose-holding connectors declare finite dry friction. Soft default
    # regularization permits sustained slip even below the breakaway torque.
    if mechanism.get('kind') == 'flexible_connector' and mechanism.get('gravity_hold_friction_nm'):
        for name in mechanism['joint_names']:
            joint = spec.joint(name)
            if joint.type == mujoco.mjtJoint.mjJNT_BALL and joint.frictionloss > 0:
                joint.solimp_friction[:2] = .9999
    allowed=set(mechanism.get('release_equalities',[]))
    allowed_types={mujoco.mjtEq.mjEQ_JOINT}
    if mechanism.get('kind')=='detachable_connection':allowed_types.add(mujoco.mjtEq.mjEQ_WELD)
    if any(e.type not in allowed_types or e.name not in allowed for e in equalities):
        raise ValueError('Only registered internal passive equalities are permitted')
    for e in equalities:
        if e.type==mujoco.mjtEq.mjEQ_WELD and (set([e.name1,e.name2])!={mechanism['carrier_body'],record['body_mapping'][mechanism['child_component_id']]}):
            raise ValueError('A detachable connection may only weld its carrier to its own child')
        if e.type==mujoco.mjtEq.mjEQ_WELD and mechanism.get('registered_weld_relative_pose') is not None:
            e.data[3:10]=mechanism['registered_weld_relative_pose']
    if record.get('mechanism',{}).get('kind')=='threaded_cap':
        parent_spec.option.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    roots=list(spec.worldbody.bodies)
    multi=mechanism.get('kind')=='detachable_connection'
    if len(roots)!=(2 if multi or placement else 1):raise ValueError('Unexpected native physical asset roots')
    if record.get('fixed_base',False):raise ValueError('Tracked movable object may not be attached to the world')
    root_id=record['root_component_id']
    fixture = record.get('owner_source_fixture')
    free_joints=mechanism.get('free_joints',{root_id:'root_free'})
    if fixture is not None:
        if fixture['object_id'] != root_id or len(record['body_mapping']) != 1 or len(roots) != 1:
            raise ValueError('A fixed fixture installation must address one authored rigid root.')
        root = roots[0]
        if root.name != record['body_mapping'][root_id] or any(
                joint.type != mujoco.mjtJoint.mjJNT_FREE for joint in spec.joints):
            raise ValueError('A fixed fixture installation may remove only the root free joint.')
        for joint in list(root.joints):
            spec.delete(joint)
        T=np.asarray(native_poses[root_id])
        root.pos=T[:3,3]
        root.quat=Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]
        free_joints={}
    for oid,name in free_joints.items():
        root=next((b for b in roots if b.name==record['body_mapping'][oid]),None)
        if root is None:raise ValueError('Free component must bind a native root body')
        if not any(j.type==mujoco.mjtJoint.mjJNT_FREE for j in root.joints):root.add_freejoint(name=name)
        if not any(j.name==name and j.type==mujoco.mjtJoint.mjJNT_FREE for j in root.joints):raise ValueError('Free joint mapping differs from native model')
        T=np.asarray(native_poses[oid]);root.pos=T[:3,3];root.quat=Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]
    _unspecified_contact_defaults(spec, path, record)
    retained = record.get('retained_inertials')
    if retained:
        from .retained_source_inertia import retain, verify_retained

        expected_inertials = retain(spec, record['body_mapping'], frame_bindings, retained)
    model=spec.compile();data=mujoco.MjData(model)
    if retained:
        verify_retained(model, expected_inertials)
    initial_positions=dict(record.get('initial_joint_positions',{}))
    for name,value in initial_positions.items():
        jid=model.joint(name).id
        if model.jnt_type[jid]==mujoco.mjtJoint.mjJNT_BALL:
            value=np.asarray(value)
            if value.shape!=(4,) or not np.isfinite(value).all() or abs(np.linalg.norm(value)-1)>1e-7:raise ValueError('Normalized native ball-joint seed required')
            address=model.jnt_qposadr[jid];data.qpos[address:address+4]=value;continue
        if model.jnt_type[jid] not in (mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE):raise ValueError('Scalar passive joint seed required')
        if not np.isfinite(value):
            raise ValueError('Non-finite native joint seed: '+name)
        if model.jnt_limited[jid]:
            lo,hi=model.jnt_range[jid]
            nearest=float(np.clip(value,lo,hi))
            # Composing rigid frames at a joint stop can put the seed a few floating-point units outside it.
            roundoff=16*np.finfo(float).eps*max(1.,abs(nearest),abs(value))
            if abs(nearest-value)>roundoff:
                raise ValueError(f'Initial joint outside physical limits: {name}={value}, allowed [{lo}, {hi}]')
            initial_positions[name]=value=nearest
        data.qpos[model.jnt_qposadr[jid]]=value
    from .native_seed import seed_missing_joints

    fitted = seed_missing_joints(model, data, record, native_poses, initial_positions)
    initial_positions.update(fitted)
    mujoco.mj_forward(model,data)
    residual=[]
    for oid,body in record['body_mapping'].items():
        bid=model.body(body).id
        actual=np.eye(4)
        actual[:3,:3]=data.xmat[bid].reshape(3,3)
        actual[:3,3]=data.xpos[bid]
        observed=source_pose_from_body(actual,frame_bindings.get(oid))
        target=np.asarray(initial_poses[oid])
        residual.append(dict(object_id=oid,translation_m=float(np.linalg.norm(observed[:3,3]-target[:3,3])),
            rotation_rad=float(Rotation.from_matrix(target[:3,:3].T@observed[:3,:3]).magnitude())))
    # Alignment tolerance is an asset registration setting, not task success.
    if any(r['translation_m']>record.get('registration_position_tolerance_m',.01) or r['rotation_rad']>record.get('registration_rotation_tolerance_rad',.1) for r in residual):
        raise NativeInitialPoseMismatch(record.get('asset_id'), residual, initial_positions)
    frame=parent_spec.worldbody.add_frame();parent_spec.attach(spec,prefix=prefix,frame=frame)
    _add_floating_member_contacts(parent_spec, model, record, prefix,placement)
    if record.get('mechanism',{}).get('kind') in ('hinge','slide'):
        child_id=record['mechanism']['child_component_id']
        parent_spec.add_exclude(name=prefix+'mechanical_neighbors',bodyname1=prefix+record['body_mapping'][root_id],bodyname2=prefix+record['body_mapping'][child_id])
    result=dict(component_bodies={oid:prefix+body for oid,body in record['body_mapping'].items()},registration_residuals=residual,
                initial_joint_positions={prefix+k:v for k,v in initial_positions.items()},
                source_fitted_joint_positions=fitted,
                source_model_sha256=sha(path),joint_model='native URDF/MJCF',actuated=False,
                prefix=prefix,mechanism=record.get('mechanism',{}),root_component_id=root_id,
                free_joints={oid:prefix+name for oid,name in free_joints.items()},
                asset_provenance=record.get('evidence'),functional_scope=record.get('functional_scope'),
                estimated_physical_properties=record.get('candidate_only',False))
    if placement:
        # Retain the signed origin for auditing. The historical relative
        # coordinates must not be seeded or projected onto the new free roots.
        before=record['evidence']['native']
        actual=dict(before,source_floating_coordinates=before['floating_coordinates'],
                    floating_coordinates={},world_placement_links=list(placement))
        result.update(mechanism=mechanism,asset_provenance=dict(record['evidence'],native=actual))
    if fixture is not None:
        result['owner_source_fixture']=fixture
        if mechanism:
            result['mechanism']=dict(mechanism,free_joints={})
    if frame_bindings:
        result['source_frame_registration']=record['source_frame_registration']
    return result
