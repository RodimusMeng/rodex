"""Frame the actual finite scene, operation and hand geometry at the requested pose."""
import itertools
import numpy as np


def geom_points(model,data,ids):
    import mujoco as mj
    pts=[]
    for g in sorted(set(map(int,ids))):
        if model.geom_type[g]==int(mj.mjtGeom.mjGEOM_PLANE):continue
        c,s=np.asarray(model.geom_aabb[g]).reshape(2,3)
        if not np.isfinite(s).all() or not np.isfinite(c).all():continue
        local=np.array(list(itertools.product((-1.,1.),repeat=3)))*s+c
        pts.extend(data.geom_xpos[g]+local@data.geom_xmat[g].reshape(3,3).T)
    return np.asarray(pts)


def hand_scope(model,data,targets,bindings,group):
    import mujoco as mj
    from ..retarget.hand_model import inventory
    from ..retarget.operation_contacts import geometry_roles
    roles=geometry_roles(model,bindings or [])
    hands={}
    for side in ('left','right'):
        try:inv=inventory(model,side)
        except ValueError:continue
        bodies={inv['palm_body']}
        for b in range(inv['palm_body']+1,model.nbody):
            if int(model.body_parentid[b]) in bodies:bodies.add(b)
        ids=[g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in bodies and
             model.geom_type[g]!=int(mj.mjtGeom.mjGEOM_PLANE)]
        pts=geom_points(model,data,ids)
        if len(pts):hands[side]=(inv,ids,pts)
    selected=[side for side,(_,ids,_) in hands.items() if set(ids)&set(targets)]
    object_ids={roles[g].get('object_id') for g in targets if roles[g].get('object_id') is not None}
    object_geoms=[g for g,r in roles.items() if r.get('object_id') in object_ids and r.get('object_id') is not None]
    finite=[g for g in range(model.ngeom) if model.geom_type[g]!=int(mj.mjtGeom.mjGEOM_PLANE)]
    if group=='context':
        ids=[g for g in finite if roles[g].get('object_id') is not None or int(model.geom_bodyid[g])!=0]
        pts=geom_points(model,data,ids)
        return pts,dict(framing_group=group,framing_geom_ids=list(map(int,ids)),hand_sides=list(hands)),[]
    if not selected and hands:
        centers=data.geom_xpos[targets]
        selected=[min(hands,key=lambda side:float(np.min(np.linalg.norm(
                    hands[side][2][:,None,:]-centers[None,:,:],axis=2))))]
    if group=='manipulation':
        ids=sorted(set(targets)|set(object_geoms)|{g for h in selected for g in hands[h][1]})
        return geom_points(model,data,ids),dict(framing_group=group,framing_geom_ids=list(map(int,ids)),hand_sides=selected),[]
    if group!='contact_detail' or not selected:
        return geom_points(model,data,targets),dict(framing_group=group,framing_geom_ids=list(map(int,targets)),hand_sides=selected),[]
    # Prefer one actual hand, or both when they interact within a hand-sized neighborhood.
    omitted=[]
    if len(selected)>1:
        p,q=[hands[s][2] for s in selected];d=float(np.linalg.norm(p.mean(0)-q.mean(0)))
        extent=max(np.linalg.norm(np.ptp(p,axis=0)),np.linalg.norm(np.ptp(q,axis=0)))
        combined=np.vstack((p,q))
        if d>.70*extent or np.linalg.norm(np.ptp(combined,axis=0))>1.30*extent:
            centers=data.geom_xpos[[g for g in targets if g not in set(hands[selected[0]][1]+hands[selected[1]][1])]]
            if len(centers):
                primary=min(selected,key=lambda side:float(np.min(np.linalg.norm(hands[side][2][:,None,:]-centers[None,:,:],axis=2))))
            else:primary=selected[0]
            omitted=[h for h in selected if h!=primary];selected=[primary]
    ids=sorted({g for h in selected for g in hands[h][1]})
    pts=geom_points(model,data,ids)
    center=(pts.min(0)+pts.max(0))*.5;length=float(np.linalg.norm(np.ptp(pts,axis=0)))
    # A whole laptop, tray or table must not shrink the hand. Include the
    # actual local counterpart surface, or a small nearby object in full.
    for g in targets:
        if g in ids or g not in finite:continue
        v=geom_points(model,data,[g])
        if len(v) and np.linalg.norm(np.ptp(v,axis=0))<=.45*length and np.min(np.linalg.norm(v-center,axis=1))<=length:
            pts=np.vstack((pts,v));continue
        # Use the real local material region without including a remote hull.
        best=None
        for h in ids:
            if not (model.geom_contype[h] or model.geom_conaffinity[h]):continue
            ray=np.zeros(6);dist=float(mj.mj_geomDistance(model,data,h,g,max(length,.01),ray))
            if dist<length and (best is None or dist<best[0]):best=(dist,ray[3:].copy())
        if best is not None and np.linalg.norm(best[1]-center)<=length*1.1:
            pts=np.vstack((pts,best[1]))
    inv=hands[selected[0]][0]
    directions=hand_directions(model,data,inv)
    return pts,dict(framing_group=group,framing_geom_ids=list(map(int,ids)),hand_sides=selected,other_hand_outside_detail=omitted),directions


def hand_directions(model,data,inv):
    import mujoco as mj
    def unit(v):
        n=np.linalg.norm(v);return v/n if n>1e-8 else None
    palm=data.xpos[inv['palm_body']]
    bases={}
    for digit in ('index','middle','ring','pinky'):
        j=inv['actors'][digit]['joints'][0]['id'];bases[digit]=data.xanchor[j].copy()
    across=unit(bases['index']-bases['pinky'])
    if across is None:return []
    v=np.mean(list(bases.values()),axis=0)-palm
    along=unit(v-across*np.dot(v,across))
    if along is None:return []
    normal=unit(np.cross(across,along))
    if normal is None:return []
    # Positive flexion in the compiled hand model establishes which anatomical
    # side is the palm, independently of vendor axes and world orientation.
    votes=[]
    for digit in ('index','middle','ring'):
        actor=inv['actors'][digit];name=actor.get('positive_flexion_probe')
        distal=[s['geometry_id'] for s in actor['surfaces'] if s['link']=='distal']
        if not name or not distal:continue
        j=model.joint(name).id;adr=int(model.jnt_qposadr[j])
        d=mj.MjData(model);d.qpos[:]=data.qpos
        d.qpos[adr]+=.05;mj.mj_kinematics(model,d)
        shift=np.mean(d.geom_xpos[distal]-data.geom_xpos[distal],axis=0)
        votes.append(float(shift@normal))
    if votes and sum(votes)<0:normal=-normal
    return [('palm_facing',normal),('dorsal',-normal),('thumb_side',across),('little_finger_side',-across),('finger_end_oblique',unit(along+np.array([0.,0.,.5]))) ]


def camera_angles(v):
    return float(np.degrees(np.arctan2(-v[1],-v[0]))%360),float(np.clip(np.degrees(np.arcsin(np.clip(v[2],-1.,1.))),-79.,79.))


def perspective_distance(points,center,az,el,fovy,aspect,fill=.86):
    a,e=np.radians([az,el])
    eye=np.array([-np.cos(a)*np.cos(e),-np.sin(a)*np.cos(e),np.sin(e)])
    forward=-eye;right=np.cross(forward,[0.,0.,1.]);right/=np.linalg.norm(right)
    vertical=np.cross(right,forward)
    r=points-center;tan=np.tan(np.radians(fovy)*.5)
    d=float(np.max(np.maximum(r@eye+abs(r@right)/(tan*aspect*fill),
                                 r@eye+abs(r@vertical)/(tan*fill))))
    return max(.035,d+.002),eye
