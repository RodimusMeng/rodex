"""Object-only real MuJoCo pulse/release experiment on installed scene, no automatic verdict."""
import argparse,json
from pathlib import Path
import mujoco as mj
import numpy as np
from source_node_pair import fixture, project, geom_groups, pose_delta, relative, read, targets_at
from agent_retarget.scene_init.bindings import component_poses
from agent_retarget.rua.prelude_delivery import bind

def reset_fidelity(model, initial_path, ordered, ids, poses, roles):
    from agent_retarget.rua.native_initial_boundary import load_compiled_state
    target=targets_at(poses[:1])[0]
    selected=[ids.index(x) for x in roles]
    states={}
    for name in ('source_initial_state','settled_state','episode_initial_state'):
        try: d=load_compiled_state(model,Path(initial_path),name)
        except ValueError as e:states[name]={'unavailable':str(e)};continue
        mj.mj_forward(model,d)
        measured=component_poses(model,np.asarray([d.qpos]),ordered)[0]
        groups=geom_groups(model,ordered);owner={g:obj for obj,geoms in groups.items() for g in geoms}
        contacts={}
        for c in d.contact:
            a,b=int(c.geom1),int(c.geom2); pair=(owner.get(a,'__untracked_scene__'),owner.get(b,'__untracked_scene__'))
            if pair[0]==pair[1] or not set(pair)&set(roles):continue
            key=tuple(pair);row=contacts.setdefault(key,dict(objects=list(pair),minimum_distance_mm=float(c.dist*1000),geoms=[model.geom(a).name,model.geom(b).name]))
            if c.dist*1000<row['minimum_distance_mm']:row.update(minimum_distance_mm=float(c.dist*1000),geoms=[model.geom(a).name,model.geom(b).name])
        states[name]=dict(objects={ids[i]:dict(pose_xyz_wxyz=measured[i].tolist(),error_to_original_source=pose_delta(measured[i],target[i])) for i in selected},
             relative_to_original_source={ids[i]+' relative_to '+ids[j]:pose_delta(relative(measured[i],measured[j]),relative(target[i],target[j])) for i in selected for j in selected if i!=j},
             actual_contacts=list(contacts.values()))
    return states


def mesh_surface_witness(model,data,geom_id,point_world):
    """Distinguish the physical convex hull from the stored triangle material."""
    import trimesh
    from scipy.spatial import ConvexHull
    geom_id=int(geom_id);mid=int(model.geom_dataid[geom_id])
    if int(model.geom_type[geom_id])!=int(mj.mjtGeom.mjGEOM_MESH) or mid<0:
        raise ValueError('Choose an actual compiled mesh geometry.')
    va=int(model.mesh_vertadr[mid]);fa=int(model.mesh_faceadr[mid])
    vertices=model.mesh_vert[va:va+int(model.mesh_vertnum[mid])].copy()
    faces=model.mesh_face[fa:fa+int(model.mesh_facenum[mid])].copy()
    rotation=data.geom_xmat[geom_id].reshape(3,3);origin=data.geom_xpos[geom_id]
    query=np.asarray(point_world,float).reshape(-1,3)
    local=(query-origin)@rotation
    tri=trimesh.Trimesh(vertices,faces,process=False)
    surface,distance,_=trimesh.proximity.closest_point_naive(tri,local)
    hull=trimesh.Trimesh(vertices,ConvexHull(vertices).simplices,process=False)
    closest,hull_distance,_=trimesh.proximity.closest_point_naive(hull,local)
    return dict(geom=model.geom(geom_id).name,triangle_gap_m=distance,
        physical_convex_hull_gap_m=hull_distance,triangle_points_world_m=surface@rotation.T+origin,
        hull_points_world_m=closest@rotation.T+origin)

def visual_surface_gap(model,data,ordered,object_id,point_world):
    """Measure registered visible mesh, independently of collision proxies."""
    import trimesh
    owner={int(row['body_id']) if 'body_id' in row else int(model.body(row['body_name']).id):str(row['object_id']) for row in ordered}
    geoms=set(geom_groups(model,ordered)[object_id]);hits=[]
    for g in range(model.ngeom):
        if int(model.geom_type[g])!=int(mj.mjtGeom.mjGEOM_MESH):continue
        if g in geoms and 'visual' not in (model.geom(g).name or '').lower():continue
        b=int(model.geom_bodyid[g])
        while b and b not in owner:b=int(model.body_parentid[b])
        if owner.get(b)!=object_id:continue
        mid=int(model.geom_dataid[g]);va=int(model.mesh_vertadr[mid]);fa=int(model.mesh_faceadr[mid])
        vertices=model.mesh_vert[va:va+int(model.mesh_vertnum[mid])].copy()
        faces=model.mesh_face[fa:fa+int(model.mesh_facenum[mid])].copy()
        rotation=data.geom_xmat[g].reshape(3,3);origin=data.geom_xpos[g]
        local=(np.asarray(point_world)-origin)@rotation
        tri=trimesh.Trimesh(vertices,faces,process=False)
        closest,distance,_=trimesh.proximity.closest_point_naive(tri,local.reshape(1,3))
        hits.append((float(distance[0]),g,closest[0]@rotation.T+origin))
    if not hits:return None
    gap,g,near=min(hits,key=lambda x:x[0])
    return dict(geom=model.geom(g).name,gap_m=gap,point_world_m=near.tolist())

def material_point(model,data,ordered,ids,object_id,site):
    """Measure the owner-chosen source material location against real collision geoms."""
    j=ids.index(object_id);local=np.asarray(site['point_local_m'],float)
    if local.shape!=(3,) or not np.isfinite(local).all():raise ValueError('Use a finite registered source-local point.')
    tol=float(site['max_surface_gap_m'])
    if not np.isfinite(tol) or tol<=0:raise ValueError('State the actual source registration tolerance for the material surface.')
    from scipy.spatial.transform import Rotation
    pose=component_poses(model,np.asarray([data.qpos]),ordered)[0,j]
    point=pose[:3]+Rotation.from_quat(pose[3:][[1,2,3,0]]).apply(local)
    geoms=geom_groups(model,ordered)[object_id]
    hits=[]
    for g in geoms:
        if site.get('geom') and model.geom(g).name!=site['geom']:continue
        # Probe directions sample the actual compiled surface. This is a
        # directional gap witness, not a claim of globally exact distance.
        distances=[]
        gt=int(model.geom_type[g])
        if gt==int(mj.mjtGeom.mjGEOM_MESH):
            witness=mesh_surface_witness(model,data,g,point)
            hits.append((float(witness['physical_convex_hull_gap_m'][0]),g,witness['hull_points_world_m'][0],float(witness['triangle_gap_m'][0])))
            continue
        for axis in np.vstack((np.eye(3),-np.eye(3))):
            if gt in (int(mj.mjtGeom.mjGEOM_BOX),int(mj.mjtGeom.mjGEOM_SPHERE),int(mj.mjtGeom.mjGEOM_CAPSULE),int(mj.mjtGeom.mjGEOM_CYLINDER),int(mj.mjtGeom.mjGEOM_ELLIPSOID)):
                distance=mj.mju_rayGeom(data.geom_xpos[g],data.geom_xmat[g],model.geom_size[g],point,axis,gt)
            else:continue
            if distance>=0:distances.append((distance,axis))
        if distances:
            gap,axis=min(distances,key=lambda x:x[0]);hits.append((gap,g,point+axis*gap,None))
    if not hits:return dict(status='no_collision_surface_ray_hit',world_point_m=point.tolist(),tolerance_m=tol,geom_count=len(geoms)),None
    gap,g,hit,triangle_gap=min(hits,key=lambda x:x[0])
    body=int(model.geom_bodyid[g])
    witness=dict(status='material_surface_measured' if gap<=tol else 'gap_exceeds_chosen_tolerance',
                 geom=model.geom(g).name,body=model.body(body).name,directional_gap_m=float(gap),
                 world_point_m=point.tolist(),surface_world_point_m=hit.tolist(),tolerance_m=tol)
    if triangle_gap is not None:witness['stored_triangle_gap_m']=triangle_gap
    visual=visual_surface_gap(model,data,ordered,object_id,point)
    if visual is not None:witness['registered_visual_surface']=visual
    if gap>tol:return witness,None
    if (triangle_gap is not None and triangle_gap>tol) or (visual is not None and visual['gap_m']>tol):
        witness['status']='collision_proxy_off_registered_material'
        witness['note']='A collision surface is present at the tested point, but not the registered material. The owner can use the measured geometry to revise the proxy; do not claim an actual material interface from this isolated force test.'
        return witness,None
    # Store the point in the actual moving body's local frame; force is
    # applied at this point during the experiment, not at its joint or COM.
    return witness,(body,data.xmat[body].reshape(3,3).T@(hit-data.xpos[body]))


def source_hand_material_neighborhood(model_path,initial_path,bindings_path,assets_path,track_path,hand_geometry_path,*,object_id,source_times_s,hand,joint_indices,tolerance_m):
    """Source joint centers near actual collision and visual material. No inferred skin or force."""
    from scipy.spatial.transform import Rotation
    from agent_retarget.scene_init.source import world_from_source
    model,data,bindings,assets,tracks=fixture(model_path,initial_path,bindings_path,assets_path,track_path)
    clock,ids,poses=tracks
    if hand not in ('left','right') or object_id not in ids or not joint_indices or any(type(j) is not int or not 0<=j<21 for j in joint_indices):
        raise ValueError('Use an actual source hand, object, and source joint indices.')
    with np.load(track_path,allow_pickle=False) as motion, np.load(hand_geometry_path,allow_pickle=False) as hg:
        if 'frame_ids' not in motion or not np.array_equal(motion['frame_ids'],hg['frame_ids']):
            raise ValueError('Source hand geometry and object GT frame identities differ.')
        matrix=world_from_source({k:motion[k] for k in ('world_from_source',) if k in motion})
        points=np.array(hg[hand+'_joints'])@matrix[:3,:3].T+matrix[:3,3]
    selected=[]
    for t in source_times_s:
        if not np.isfinite(t) or not clock[0]<=t<=clock[-1]:raise ValueError('Select actual source clock times.')
        selected.append(int(np.argmin(abs(clock-t))))
    q,_,ordered=project(model,data,bindings,assets,ids,poses[selected])
    observed=component_poses(model,q,ordered);rows=[]
    for k,i in enumerate(selected):
        data.qpos[:]=q[k];data.qvel[:]=0;mj.mj_forward(model,data)
        pose=observed[k,ids.index(object_id)]
        rot=Rotation.from_quat(pose[3:][[1,2,3,0]])
        for j in joint_indices:
            point=points[i,j]
            if not np.isfinite(point).all():continue
            local=rot.inv().apply(point-pose[:3])
            witness,_=material_point(model,data,ordered,ids,object_id,dict(point_local_m=local.tolist(),max_surface_gap_m=tolerance_m))
            rows.append(dict(source_time_s=float(clock[i]),hand=hand,joint_index=j,source_joint_world_m=point.tolist(),source_local_m=local.tolist(),surface_neighborhood=witness))
    return dict(kind='source_hand_joint_center_material_neighborhood',scope='Only source joint-center geometry, not skin contact, target-hand feasibility or actual force.',object=object_id,rows=rows,inputs={name:bind(path) for name,path in dict(model=model_path,initialization=initial_path,bindings=bindings_path,assets=assets_path,track=track_path,hand_geometry=hand_geometry_path).items()})


def source_hand_scene_clearance(model_path,initial_path,bindings_path,assets_path,track_path,request,*,trace_path=None):
    """Signed distance from observed source joint centers to named installed physical geometry."""
    from agent_retarget.scene_init.source import world_from_source
    from scipy.spatial import ConvexHull
    import trimesh
    model,data,bindings,assets,tracks=fixture(model_path,initial_path,bindings_path,assets_path,track_path)
    clock,ids,poses=tracks
    start,end=map(float,request['window_s'])
    if not np.isfinite([start,end]).all() or start>end or start<clock[0] or end>clock[-1]:raise ValueError('Select a window on the actual source clock.')
    idx=np.flatnonzero((clock>=start)&(clock<=end))
    if not len(idx):raise ValueError('No actual source samples in this window.')
    names=request['geom_names'];hands=request.get('hands',['left','right']);joint_ids=request.get('joint_indices',list(range(21)))
    if not names or len(set(names))!=len(names) or not hands or not set(hands)<={'left','right'} or not joint_ids or any(type(k) is not int or not 0<=k<21 for k in joint_ids):
        raise ValueError('Choose unique installed geometry names, actual source hands and joint indices.')
    gids=[]
    explicit=set(map(int,np.r_[model.pair_geom1,model.pair_geom2]))
    for name in names:
        g=mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,name)
        if g<0 or not (model.geom_contype[g] or model.geom_conaffinity[g] or g in explicit):
            raise ValueError('Choose physical installed geometry: '+str(name))
        gids.append(g)
    hp=request['source_hand_geometry']
    hand_clock=request.get('source_hand_clock',track_path)
    radius=float(request.get('access_radius_m',0.))
    if not np.isfinite(radius) or radius<0:raise ValueError('Use a nonnegative, source-supported access radius in metres.')
    from agent_retarget.scene_init.source import source_times
    with np.load(hand_clock,allow_pickle=False) as motion,np.load(hp,allow_pickle=False) as hg:
        wanted={k:motion[k] for k in ('source_time_s','relative_time_s','source_nominal_fps','frame_ids','world_from_source','object_transforms') if k in motion}
        raw_clock=source_times(wanted)
        if (not np.array_equal(motion['frame_ids'],hg['frame_ids']) or clock.shape!=raw_clock.shape
                or not np.allclose(clock,raw_clock,rtol=0,atol=1e-8)):
            raise ValueError('Source hand and object clock identities differ.')
        matrix=world_from_source(wanted)
        point_data=[np.array(hg[h+'_joints'])[idx][:,joint_ids]@matrix[:3,:3].T+matrix[:3,3] for h in hands]
    labels=[f'{hand}:joint-{j}' for hand in hands for j in joint_ids]
    points=np.concatenate(point_data,axis=1)
    q,_,_=project(model,data,bindings,assets,ids,poses[idx])
    gaps=np.full((len(idx),len(gids),len(labels)),np.nan);hulls={}
    def sdf(g,x):
        kind=int(model.geom_type[g]);size=model.geom_size[g]
        if kind==0:return x[:,2]
        if kind==2:return np.linalg.norm(x,axis=1)-size[0]
        if kind==3:
            v=x.copy();v[:,2]-=np.clip(v[:,2],-size[1],size[1])
            return np.linalg.norm(v,axis=1)-size[0]
        if kind==5:
            d=np.column_stack((np.linalg.norm(x[:,:2],axis=1)-size[0],np.abs(x[:,2])-size[1]))
        elif kind==6:d=np.abs(x)-size
        elif kind==7:
            mid=int(model.geom_dataid[g])
            if mid not in hulls:
                adr=int(model.mesh_vertadr[mid]);v=model.mesh_vert[adr:adr+int(model.mesh_vertnum[mid])].copy()
                hull=ConvexHull(v);hulls[mid]=(trimesh.Trimesh(v,hull.simplices,process=False),hull.equations)
            mesh,equations=hulls[mid]
            _,dist,_=trimesh.proximity.closest_point_naive(mesh,x)
            inside=np.max(x@equations[:,:3].T+equations[:,3],axis=1)<=1e-10
            return np.where(inside,-dist,dist)
        else:return np.full(len(x),np.nan)
        return np.linalg.norm(np.maximum(d,0.),axis=1)+np.minimum(np.max(d,axis=1),0.)
    for i in range(len(idx)):
        data.qpos[:]=q[i];data.qvel[:]=0;mj.mj_kinematics(model,data);mj.mj_comPos(model,data)
        good=np.isfinite(points[i]).all(axis=1)
        for j,g in enumerate(gids):
            if not good.any():continue
            local=(points[i,good]-data.geom_xpos[g])@data.geom_xmat[g].reshape(3,3)
            gaps[i,j,good]=sdf(g,local)
    summary=[]
    for j,g in enumerate(gids):
        column=gaps[:,j]
        row=dict(geom=names[j],body=model.body(int(model.geom_bodyid[g])).name,samples=int(np.isfinite(column).sum()))
        if row['samples']:
            ii,jj=np.unravel_index(np.nanargmin(column),column.shape)
            row.update(minimum_signed_gap_mm=float(column[ii,jj]*1000),source_time_s=float(clock[idx[ii]]),
                       point=labels[jj],source_point_world_m=points[ii,jj].tolist(),
                       inside_point_samples=int(np.sum(column<0)),
                       access_radius_m=radius,minimum_access_gap_mm=float((column[ii,jj]-radius)*1000),
                       occupied_access_samples=int(np.sum(column<radius)))
        else:row['measurement']='unsupported geometry or missing source joints'
        summary.append(row)
    trace=None
    if trace_path is not None:
        np.savez_compressed(trace_path,time_s=clock[idx],source_points_world_m=points,point_labels=np.asarray(labels),
                            geom_names=np.asarray(names),signed_distance_m=gaps,access_radius_m=radius)
        trace=dict(path=Path(trace_path).name,sha256=bind(trace_path)['sha256'],samples=len(idx),scope='source_hand_joint_centers_to_installed_collision')
    return dict(kind='source_hand_joint_center_clearance',scope='Signed distance of measured human joint centers, not full skin, target-hand contact, or dynamics. Negative means the source point lies inside the physical collision shape.',
                actual_window_s=[float(clock[idx[0]]),float(clock[idx[-1]])],geometry=summary,trace=trace,
                inputs={k:bind(v) for k,v in dict(model=model_path,initialization=initial_path,bindings=bindings_path,assets=assets_path,
                                           object_track=track_path,hand_geometry=hp,hand_clock=hand_clock).items()})


def clock_time(value, clock):
    # An original frame/time value may be rounded in a tool argument.
    # Accept roundoff at a recorded endpoint and use the exact source stamp.
    if not np.isfinite(value) or not clock[0]-1e-8 <= value <= clock[-1]+1e-8:
        raise ValueError('Use an actual source time within the recorded interval')
    return float(np.clip(value,clock[0],clock[-1]))


def experiment(model_path,initial_path,bindings_path,assets_path,track_path,request,*,trace_path=None):
    model,data,bindings,assets,tracks=fixture(model_path,initial_path,bindings_path,assets_path,track_path)
    clock,ids,poses=tracks
    by={str(x['object_id']):x for x in bindings}
    ordered=[by[x] for x in ids]
    roles=list(dict.fromkeys(request['objects']));moving=request.get('moving_object')
    if not roles or not set(roles)<=set(ids) or (moving is not None and moving not in roles):
        raise ValueError('Choose registered primary and affected objects')
    reset=reset_fidelity(model,initial_path,ordered,ids,poses,roles)
    def saved_trace():
        from agent_retarget.rua.native_initial_boundary import load_compiled_state
        labels=[name for name,row in reset.items() if 'objects' in row]
        states=[load_compiled_state(model,Path(initial_path),name) for name in labels]
        if trace_path is None:return None
        np.savez_compressed(trace_path,scope=np.asarray('saved_reset_states_no_integration'),snapshot=np.asarray(labels),qpos=np.asarray([d.qpos for d in states]),qvel=np.asarray([d.qvel for d in states]),object_poses=component_poses(model,np.asarray([d.qpos for d in states]),ordered),object_ids=np.asarray(ids))
        return dict(path=Path(trace_path).name,sha256=bind(trace_path)['sha256'],samples=len(states),scope='saved_reset_states_no_integration')
    if request.get('reset_only'):
        return dict(kind='saved_reset_fidelity',solver_status='not_integrated',reset_states=reset,steps=0,trace=saved_trace())
    t=request.get('source_time_s')
    if request.get('passive_window_s') is not None:
        start,end=map(float,request['passive_window_s'])
        start,end=clock_time(start,clock),clock_time(end,clock)
        if not start<end:raise ValueError('Use a nonempty source passive interval.')
        if request.get('wrenches'):raise ValueError('A passive source interval uses no imposed wrench.')
        request=dict(request,release_s=end-start,goal_source_time_s=end)
        if start>clock[0]+1e-8:t=start
    if t is None and request.get('snapshot','episode_initial_state')!='episode_initial_state':
        from agent_retarget.rua.native_initial_boundary import load_compiled_state
        data=load_compiled_state(model,Path(initial_path),request['snapshot'])
    at=None
    if t is not None:
        t=clock_time(t,clock)
        at=int(np.argmin(abs(clock-t)))
        q,_,_=project(model,data,bindings,assets,ids,poses[at:at+1])
        data.qpos[:]=q[0];data.qvel[:]=0
    # Only the declared functional body receives force/torque. Other objects
    # and supports are passive; no pose resets occur once integration starts.
    schedule=request.get('wrenches',[])
    dt=float(model.opt.timestep)
    driven=request.get('source_drive_objects',[])
    watch=request.get('watch_bodies',[])
    if not isinstance(driven,list) or len(set(driven))!=len(driven) or not set(driven)<=set(ids):
        raise ValueError('Source-driven carriers must be distinct tracked object IDs.')
    if not isinstance(watch,list) or len(set(watch))!=len(watch):
        raise ValueError('Choose distinct actual installed body names to observe.')
    watched=[]
    for name in watch:
        bid=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,name)
        if bid<=0:raise ValueError('Unknown installed body: '+str(name))
        watched.append(bid)
    # A prescribed moving receiver is a test fixture, not a demonstration
    # of its own dynamics or available hand forces. Start from the original
    # reset and leave all other bodies (including untracked stock) passive.
    driver=None
    if driven:
        if schedule or moving is not None or request.get('material_site') or request.get('source_time_s') is not None or request.get('passive_window_s') is not None:
            raise ValueError('Source drive is a separate carrier experiment, not a hand/load or passive test.')
        start,end=map(float,request['source_drive_window_s'])
        if not abs(start-clock[0])<1e-7 or not start<end<=clock[-1]+1e-8:
            raise ValueError('Drive from the actual beginning so passive stock history is preserved.')
        last=min(len(clock)-1,int(np.searchsorted(clock,end,side='left')))
        qtarget,_,_=project(model,data,bindings,assets,ids,poses[:last+1])
        roots={int(model.body_rootid[int(by[x]['body_id'])]) for x in driven}
        if any(int(model.body_rootid[b]) in roots for b in watched):
            raise ValueError('Watched passive bodies cannot belong to a prescribed carrier assembly.')
        jnts=[j for j in range(model.njnt) if int(model.body_rootid[int(model.jnt_bodyid[j])]) in roots]
        # The selected rigid/articulated assembly moves as one external source
        # fixture. Never include free payload descendants of another root.
        if not jnts:raise ValueError('Selected source carrier has no movable joint.')
        qs=[];vs=[]
        for j in jnts:
            ja=int(model.jnt_qposadr[j]);va=int(model.jnt_dofadr[j])
            qn,vn={0:(7,6),1:(4,3),2:(1,1),3:(1,1)}[int(model.jnt_type[j])]
            qs.extend(range(ja,ja+qn));vs.extend(range(va,va+vn))
        velocities=[]
        for i in range(last):
            vel=np.zeros(model.nv)
            mj.mj_differentiatePos(model,vel,float(clock[i+1]-clock[i]),qtarget[i],qtarget[i+1])
            velocities.append(vel)
        driver=(start,end,qtarget,velocities,np.asarray(qs),np.asarray(vs),jnts)
        release=float(request.get('release_s',0.))
        if not np.isfinite(release) or release<0:raise ValueError('Choose an optional nonnegative release duration.')
    else:
        if 'source_drive_window_s' in request:raise ValueError('Name the source-driven carrier objects.')
        release=float(request.get('release_s',.3))
    sample_s=float(request.get('sample_s',.02))
    if not np.isfinite([release,sample_s]).all() or (release<=0 and driver is None) or sample_s<dt:raise ValueError('Choose positive release and sampling intervals')
    if (moving is None) and schedule:raise ValueError('Name the functional body for applied wrenches')
    spans=[]
    for phase in schedule:
        duration=float(phase['duration_s']);force=np.asarray(phase.get('force_N_world',[0,0,0]),float);torque=np.asarray(phase.get('torque_Nm_world',[0,0,0]),float)
        if duration<=0 or not np.isfinite(duration) or force.shape!=(3,) or torque.shape!=(3,) or not np.isfinite(np.r_[force,torque]).all():raise ValueError('Supply a finite force/torque and duration supported by the source task')
        spans.append((duration,np.r_[force,torque]))
    if driver is not None:spans.append((driver[1]-driver[0],np.zeros(6)))
    if release>0:spans.append((release,np.zeros(6)))
    bodyid=int(by[moving]['body_id']) if moving else None
    groups=geom_groups(model,ordered);owner={g:obj for obj,geoms in groups.items() for g in geoms}
    indices={x:ids.index(x) for x in roles}
    rows=[];qstates=[];elapsed=0.;error=None;stride=max(1,round(sample_s/dt));steps=0
    watch_ids=set(watched);watch_poses=[];watch_contacts=[];watch_pairs={}
    relative_id=request.get('watch_relative_to')
    if relative_id is not None and relative_id not in ids:raise ValueError('Name a tracked reference object for body-relative observations.')
    def apply_driver(at):
        if driver is None:return
        start,end,qtarget,velocities,qs,vs,_=driver
        t=min(end,start+at)
        i=min(len(velocities)-1,max(0,int(np.searchsorted(clock,t,side='right')-1)))
        q=qtarget[i].copy()
        vel=velocities[i]
        mj.mj_integratePos(model,q,vel,float(t-clock[i]))
        data.qpos[qs]=q[qs];data.qvel[vs]=vel[vs]
    if driver is not None:apply_driver(0.)
    mj.mj_forward(model,data)
    interface=None;application=None
    if request.get('material_site'):
        if moving is None:raise ValueError('Choose the source object bearing the material point.')
        interface,application=material_point(model,data,ordered,ids,moving,request['material_site'])
        if application is None:
            return dict(kind='material_interface_not_available',solver_status='not_integrated',steps=0,
                 reset_states=reset,material_interface=interface,trace=saved_trace(),scope='Repair or identify the actual source material surface before asserting force transfer.')
    qvels=[]
    def sample(phase):
        mj.mj_forward(model,data)
        qstates.append(data.qpos.copy());qvels.append(data.qvel.copy())
        contacts={}
        if watched:watch_poses.append(np.column_stack((data.xpos[watched],data.xquat[watched])).copy())
        for k,c in enumerate(data.contact):
            g,h=int(c.geom1),int(c.geom2)
            pair=[owner.get(g,'__untracked_scene__'),owner.get(h,'__untracked_scene__')]
            observe=bool(watch_ids & {int(model.geom_bodyid[g]),int(model.geom_bodyid[h])})
            relevant=pair[0]!=pair[1] and bool(set(pair)&set(roles))
            if not observe and not relevant:continue
            w=np.zeros(6)
            if c.efc_address>=0:mj.mj_contactForce(model,data,k,w)
            if observe:
                watch_contacts.append((len(rows),g,h,float(c.dist),float(w[0]),*map(float,c.pos)))
                key=tuple(sorted((g,h)))
                entry=watch_pairs.setdefault(key,dict(geoms=[model.geom(i).name for i in key],
                    bodies=[model.body(int(model.geom_bodyid[i])).name for i in key],samples=0,
                    minimum_distance_mm=float(c.dist*1e3),minimum_time_s=float(elapsed),peak_normal_force_N=0.))
                entry['samples']+=1;entry['peak_normal_force_N']=max(entry['peak_normal_force_N'],float(w[0]))
                if float(c.dist*1e3)<entry['minimum_distance_mm']:entry.update(minimum_distance_mm=float(c.dist*1e3),minimum_time_s=float(elapsed))
            if relevant:
                key=tuple(pair)
                entry=contacts.setdefault(key,dict(objects=pair,count=0,normal_force_N=0.,minimum_distance_mm=float('inf')))
                entry['count']+=1;entry['normal_force_N']+=float(w[0]);entry['minimum_distance_mm']=min(entry['minimum_distance_mm'],float(c.dist*1e3))
        rows.append(dict(elapsed_s=elapsed,phase=phase,contacts=list(contacts.values())))
    sample('initial')
    for k,(duration,wrench) in enumerate(spans):
        driving=driver is not None and k==0
        phase='source_driven_carrier' if driving else 'release' if k==len(spans)-1 else k
        for i in range(max(1,round(duration/dt))):
            if driving:apply_driver(elapsed)
            data.xfrc_applied[:]=0;data.qfrc_applied[:]=0
            if application is not None:
                body,local=application
                point=data.xpos[body]+data.xmat[body].reshape(3,3)@local
                mj.mj_applyFT(model,data,wrench[:3],wrench[3:],point,body,data.qfrc_applied)
            elif bodyid is not None:data.xfrc_applied[bodyid]=wrench
            mj.mj_step(model,data);elapsed+=dt;steps+=1
            if not np.isfinite(data.qpos).all() or any(data.warning[w].number for w in (mj.mjtWarning.mjWARN_BADQPOS,mj.mjtWarning.mjWARN_BADQVEL,mj.mjtWarning.mjWARN_BADQACC)):
                error='solver warning or nonfinite qpos';break
            if driving:apply_driver(elapsed)
            if i%stride==0 or i==round(duration/dt)-1:sample(phase)
        if error:break
    data.xfrc_applied[:]=0;data.qfrc_applied[:]=0
    observed=component_poses(model,np.array(qstates),ordered)
    goal=request.get('goal_source_time_s')
    target=None
    if goal is not None:
        goal=clock_time(goal,clock)
        from source_node_pair import targets_at
        target=targets_at(poses[[int(np.argmin(abs(clock-goal)))]] )[0]
    for k,row in enumerate(rows):
        row['objects']={}
        for obj,i in indices.items():
            entry=dict(pose_xyz_wxyz=observed[k,i].tolist(),change_from_start=pose_delta(observed[k,i],observed[0,i]))
            if target is not None:entry['error_to_goal_source_pose']=pose_delta(observed[k,i],target[i])
            row['objects'][obj]=entry
        if moving:
            if target is not None:
                row['relative_pose_error_to_goal']={obj:pose_delta(relative(observed[k,indices[moving]],observed[k,i]),relative(target[indices[moving]],target[i])) for obj,i in indices.items() if obj!=moving}
            row['relative_to_counterparts']={obj:relative(observed[k,indices[moving]],observed[k,i]).tolist() for obj,i in indices.items() if obj!=moving}
    watched_summary={}
    archive_extra={}
    if watched:
        wp=np.asarray(watch_poses);archive_extra.update(watched_body_names=np.asarray(watch),watched_body_poses=wp,
            watched_contact_events=np.asarray(watch_contacts,dtype=float).reshape(-1,8),
            watched_contact_columns=np.asarray(['sample_index','geom1','geom2','distance_m','normal_force_N','x_m','y_m','z_m']),
            geom_names=np.asarray([model.geom(i).name or str(i) for i in range(model.ngeom)]))
        for j,name in enumerate(watch):
            values=wp[:,j]
            entry=dict(initial_world=values[0].tolist(),terminal_world=values[-1].tolist(),
                peak_world_translation_mm=float(np.max(np.linalg.norm(values[:,:3]-values[0,:3],axis=1))*1000))
            if relative_id is not None:
                ref=observed[:,ids.index(relative_id)]
                rel=np.asarray([relative(a,b) for a,b in zip(values,ref)])
                entry.update(initial_relative=rel[0].tolist(),terminal_relative=rel[-1].tolist(),
                    minimum_relative_xyz_m=rel[:,:3].min(axis=0).tolist(),maximum_relative_xyz_m=rel[:,:3].max(axis=0).tolist())
            watched_summary[name]=entry
    scope='prescribed_carrier_passive_bodies' if driver else 'actual_object_only_samples'
    trace=None
    if trace_path is not None:
        np.savez_compressed(trace_path,scope=np.asarray(scope),qpos=np.asarray(qstates),qvel=np.asarray(qvels),time_s=np.asarray([r['elapsed_s'] for r in rows]),object_poses=observed,object_ids=np.asarray(ids),**archive_extra)
        trace=dict(path=Path(trace_path).name,sha256=bind(trace_path)['sha256'],samples=len(rows),scope=scope)
    return dict(kind='object_only_actual_mujoco',solver_status='failed' if error else 'measured',error=error,steps=steps,dt_s=dt,
                reset_states=reset,material_interface=interface,
                **(dict(prescribed_carrier=dict(objects=driven,window_s=[driver[0],driver[1]],driven_joints=[model.joint(j).name for j in driver[-1]],basis='Externally prescribed source carrier; only passive-body response is physical evidence. No hand-force or carrier feasibility claim.')) if driver else {}),
                **(dict(watched_bodies=watched_summary,watched_relative_to=relative_id,watched_contact_pairs=sorted(watch_pairs.values(),key=lambda r:r['minimum_distance_mm'])) if watched else {}),
                wrench_basis='externally prescribed carrier; passive response only' if driver else 'measured collision material point' if application is not None else 'isolated body wrench, not proof of a source hand material interface' if schedule else 'unforced passive motion',
                trace=trace,
                initial_source_time_s=None if at is None else float(clock[at]),goal_source_time_s=goal,wrench_body=moving,
                request=request,inputs={k:bind(Path(v)) for k,v in dict(model=model_path,initialization=initial_path,bindings=bindings_path,assets=assets_path,source_track=track_path).items()},
                initial=rows[0],terminal=rows[-1],rows=rows)
def owner_summary(result):
    """Compact source and measured pose facts from the same evidence file."""
    fields = ('kind', 'solver_status', 'steps', 'dt_s', 'initial_source_time_s',
              'goal_source_time_s', 'wrench_basis', 'trace', 'material_interface')
    summary = {key: result[key] for key in fields if key in result}
    summary['reset_error_to_original_source'] = {
        label: ({obj: pose['error_to_original_source'] for obj, pose in state['objects'].items()}
                if 'objects' in state else state)
        for label, state in result.get('reset_states', {}).items()}
    if rows := result.get('rows'):
        summary['measured_elapsed_s'] = [rows[0]['elapsed_s'], rows[-1]['elapsed_s']]
        summary['object_motion'] = {
            object_id: {
                'final_displacement_from_start': value['change_from_start'],
                'peak_displacement_from_start': {
                    key: max(row['objects'][object_id]['change_from_start'][key] for row in rows)
                    for key in ('position_mm', 'rotation_deg')},
                **({'final_error_to_source_goal': value['error_to_goal_source_pose']}
                   if 'error_to_goal_source_pose' in value else {})}
            for object_id, value in rows[-1]['objects'].items()}
        if relative := rows[-1].get('relative_pose_error_to_goal'):
            summary['final_relative_error_to_source_goal'] = relative
    if 'prescribed_carrier' in result:
        summary['prescribed_carrier'] = result['prescribed_carrier']['basis']
    if 'watched_bodies' in result:
        summary['watched_body_count'] = len(result['watched_bodies'])
        summary['deepest_named_contacts'] = result['watched_contact_pairs'][:5]
    return summary


def support_and_access(model,initialization,bindings,assets,source_track,request,*,output):
    from agent_retarget.rua.scene_source_clock import rgb_frame_to_motion
    evidence = Path(output)
    args = (model,initialization,bindings,assets,source_track)
    bearing=dict(request['bearing'])
    access=dict(request['access'])
    task_card=request['task_card']
    with np.load(source_track,allow_pickle=False) as z:
        clock=z['time_s'] if 'time_s' in z else None
    if clock is None:
        from source_node_pair import fixture
        clock=fixture(*args)[-1][0]
    if 'source_frames' in bearing:
        _, rows=rgb_frame_to_motion(task_card,bearing.pop('source_frames'),clock)
        if len(rows)!=2:raise ValueError('Choose two source RGB frames for passive bearing.')
        bearing['passive_window_s']=clock[rows].tolist()
    if 'source_frames' in access:
        _, rows=rgb_frame_to_motion(task_card,access.pop('source_frames'),clock)
        if len(rows)!=2:raise ValueError('Choose two source RGB frames for access.')
        access['window_s']=clock[rows].tolist()
    limiting=source_hand_scene_clearance(*args,access,trace_path=evidence.with_suffix('.access.npz'))
    observed=experiment(*args,bearing,trace_path=evidence.with_suffix('.npz'))
    result=dict(kind='source_support_and_access',source_card=bind(task_card),bearing=observed,access=limiting)
    evidence.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
    o=owner_summary(observed)
    contact_summary={}
    for row in observed.get('rows',[]):
        for contact in row['contacts']:
            k=tuple(contact['objects'])
            total=contact_summary.setdefault(k,dict(objects=contact['objects'],sample_count=0,peak_normal_N=0.))
            total['sample_count']+=1
            total['peak_normal_N']=max(total['peak_normal_N'],contact['normal_force_N'])
    o['loaded_pairs']=list(contact_summary.values())
    return dict(kind=result['kind'],bearing=o,access={k:limiting[k] for k in ('actual_window_s','geometry','trace')},
                basis='Source-joint and optional clearance-envelope geometry on the installed scene. Original RGB defines the access need; the no-hand bearing test supplies loads and drift.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('model','initialization','bindings','assets','source_track','request','output'):parser.add_argument(k)
    a=parser.parse_args();request=json.loads(a.request) if a.request.lstrip().startswith('{') else read(a.request)
    if 'bearing' in request and 'access' in request:
        summary=support_and_access(a.model,a.initialization,a.bindings,a.assets,a.source_track,request,output=a.output)
        print(json.dumps(summary,ensure_ascii=False,allow_nan=False))
        return
    if request.get('source_hand_geometry') is not None:
        result=source_hand_scene_clearance(a.model,a.initialization,a.bindings,a.assets,a.source_track,request,trace_path=Path(a.output).with_suffix('.npz'))
        Path(a.output).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
        print(json.dumps({k:result[k] for k in ('kind','scope','actual_window_s','geometry','trace')},ensure_ascii=False))
        return
    result=experiment(a.model,a.initialization,a.bindings,a.assets,a.source_track,request,trace_path=Path(a.output).with_suffix('.npz'))
    Path(a.output).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
    print(json.dumps(owner_summary(result),ensure_ascii=False))
if __name__=='__main__': main()
