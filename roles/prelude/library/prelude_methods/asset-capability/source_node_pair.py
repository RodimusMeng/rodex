"""Registered GT geometry over a source clock. Zero integration, not a physical pass."""
import argparse,json
from pathlib import Path
from itertools import combinations
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from agent_retarget.scene_init.downstream import project_configuration
from agent_retarget.scene_init.bindings import component_poses
from agent_retarget.scene_init.dexagent.scene import collidable_geoms
from agent_retarget.rua.native_initial_boundary import load_compiled_state
from agent_retarget.rua.prelude_delivery import bind

def read(path):
    return json.loads(Path(path).read_bytes())

def fixture(model_path, initial_path, bindings_path, assets_path, track_path=None):
    model=mj.MjModel.from_binary_path(str(model_path))
    if model.nu: raise ValueError("Use the object-only Prelude scene")
    initial=load_compiled_state(model,Path(initial_path),'episode_initial_state')
    bindings=read(bindings_path);assets=read(assets_path)
    if isinstance(assets,list): assets={x['asset_id']:x for x in assets}
    tracks=None
    if track_path is not None:
        with np.load(track_path,allow_pickle=False) as z:
            ids=list(map(str,z['object_ids']))
            if 'object_transforms_world' in z:
                tracks=(np.array(z['time_s']),ids,np.array(z['object_transforms_world']))
            else:
                from agent_retarget.scene_init.source import source_times,world_from_source
                motion={k:z[k] for k in ('source_time_s','frame_ids','world_from_source','object_transforms') if k in z}
                tracks=(source_times(motion),ids,world_from_source(motion)@motion['object_transforms'])
    return model,initial,bindings,assets,tracks

def targets_at(poses):
    return np.concatenate((poses[...,:3,3],
        Rotation.from_matrix(poses[...,:3,:3].reshape(-1,3,3)).as_quat()[:,[3,0,1,2]].reshape(*poses.shape[:2],4)),axis=-1)

def project(model,initial,bindings,assets,ids,poses):
    by={str(x['object_id']):x for x in bindings}
    if len(by)!=len(bindings) or not set(ids)<=set(by):raise ValueError("Use matching source tracks and installed bindings")
    ordered=[by[x] for x in ids];target=targets_at(poses)
    q=project_configuration(model,initial.qpos.copy(),np.zeros((len(target),model.nu)),target,ordered,assets,actuator_order=True)
    return q,target,ordered

def geom_groups(model,bindings):
    # Assign each collider to nearest tracked ancestor so a hinged lid does
    # not belong to its base's collision set just because it is a descendant.
    owners={}
    for row in bindings:
        bid=int(row['body_id']) if 'body_id' in row else int(model.body(row['body_name']).id)
        if bid in owners:raise ValueError("Distinct source components require distinct installed functional bindings")
        owners[bid]=str(row['object_id'])
    groups={obj:[] for obj in owners.values()};groups['__untracked_scene__']=[]
    explicit={int(g) for g in np.r_[model.pair_geom1,model.pair_geom2]}
    for g in sorted(set(collidable_geoms(model,range(model.nbody)))|explicit):
        b=int(model.geom_bodyid[g])
        while b and b not in owners:b=int(model.body_parentid[b])
        groups[owners.get(b,'__untracked_scene__')].append(g)
    return groups

def rotation(q):
    return Rotation.from_quat(q[3:][[1,2,3,0]])
def pose_delta(observed,target):
    return dict(position_mm=float(1000*np.linalg.norm(observed[:3]-target[:3])),
                rotation_deg=float(np.rad2deg((rotation(target).inv()*rotation(observed)).magnitude())))
def relative(a,b):
    r=rotation(b).inv()
    return np.r_[r.apply(a[:3]-b[:3]),(r*rotation(a)).as_quat()[[3,0,1,2]]]

def geometry(model,initial,bindings,assets,ids,poses,times,pairs):
    q,target,ordered=project(model,initial,bindings,assets,ids,poses)
    groups=geom_groups(model,ordered);observed=component_poses(model,q,ordered)
    index={x:i for i,x in enumerate(ids)}
    active=list(dict.fromkeys(x for pair in pairs for x in pair if x in index))
    for a,b in pairs:
        if a==b or a not in groups or b not in groups:raise ValueError("Name distinct registered objects or __untracked_scene__")
    data=mj.MjData(model);rows=[]
    limits=[j for j in range(model.njnt) if model.jnt_limited[j] and model.jnt_type[j] in (mj.mjtJoint.mjJNT_HINGE,mj.mjtJoint.mjJNT_SLIDE)]
    for k,t in enumerate(times):
        data.qpos[:]=q[k];data.qvel[:]=0
        mj.mj_kinematics(model,data);mj.mj_comPos(model,data)
        row=dict(source_time_s=float(t),objects={o:pose_delta(observed[k,index[o]],target[k,index[o]]) for o in active},pairs=[],out_of_range_joints=[])
        for j in limits:
            v=float(q[k,model.jnt_qposadr[j]]);lo,hi=map(float,model.jnt_range[j])
            if not lo-1e-9<=v<=hi+1e-9:row['out_of_range_joints'].append(dict(joint=model.joint(j).name,value=v,range=[lo,hi]))
        for a,b in pairs:
            ga,gb=groups[a],groups[b];result=dict(objects=[a,b],geom_counts=[len(ga),len(gb)])
            if ga and gb:
                explicit_pairs={tuple(sorted((int(i),int(j)))) for i,j in zip(model.pair_geom1,model.pair_geom2)}
                candidates=[(i,j) for i in ga for j in gb if ((model.geom_contype[i]&model.geom_conaffinity[j]) or (model.geom_contype[j]&model.geom_conaffinity[i]) or tuple(sorted((i,j))) in explicit_pairs)]
                if candidates:
                    closest,i,j=min((float(mj.mj_geomDistance(model,data,i,j,1.,None)),i,j) for i,j in candidates)
                    result.update(distance_mm=1000*closest,geoms=[model.geom(i).name,model.geom(j).name],collision_masks_match=bool((model.geom_contype[i]&model.geom_conaffinity[j]) or (model.geom_contype[j]&model.geom_conaffinity[i])),explicit_pair=tuple(sorted((i,j))) in explicit_pairs)
                else:result.update(distance_mm=None,reason='No pair joins these collision masks or explicit pairs.')
            else:result.update(distance_mm=None,reason="no enabled collision geometry for one role")
            if a in index and b in index:
                ia,ib=index[a],index[b]
                result['relative_pose_error']=pose_delta(relative(observed[k,ia],observed[k,ib]),relative(target[k,ia],target[k,ib]))
            row['pairs'].append(result)
        rows.append(row)
    return rows

def summarize(rows,pairs):
    out=[]
    for i,pair in enumerate(pairs):
        vals=[dict(source_time_s=r['source_time_s'],**r['pairs'][i]) for r in rows if r['pairs'][i]['distance_mm'] is not None]
        out.append(dict(objects=list(pair),samples=len(vals),closest=min(vals,key=lambda v:v['distance_mm']) if vals else None,
                        initial=vals[0] if vals else None,terminal=vals[-1] if vals else None,first_negative=next((v for v in vals if v['distance_mm']<0),None)))
    return out

def summarize_objects(rows):
    out={}
    for obj in rows[0]['objects']:
        values=[dict(source_time_s=r['source_time_s'],**r['objects'][obj]) for r in rows]
        out[obj]=dict(initial=values[0],terminal=values[-1],worst_position=max(values,key=lambda x:x['position_mm']),
                      worst_rotation=max(values,key=lambda x:x['rotation_deg']))
    return out

def measure_window(model_path,initial_path,bindings_path,assets_path,track_path,window_s,pairs=None,primary=None,secondary=None):
    model,initial,bindings,assets,tracks=fixture(model_path,initial_path,bindings_path,assets_path,track_path)
    clock,ids,poses=tracks;start,end=map(float,window_s)
    if not np.isfinite([start,end]).all() or start>end or start<clock[0]-1e-7 or end>clock[-1]+1e-7:raise ValueError("Select a real source-clock interval")
    if pairs is None:
        focus=set(primary or [])|set(secondary or [])
        if not focus or not focus<=set(ids):raise ValueError("Choose actual primary and secondary object IDs")
        pairs=[(a,b) for a,b in combinations(ids,2) if a in focus or b in focus]
        pairs.extend((a,'__untracked_scene__') for a in ids if a in focus)
    if not pairs or any(len(p)!=2 for p in pairs):raise ValueError("Specify relevant named pairs")
    first=int(np.argmin(abs(clock-start)));last=int(np.argmin(abs(clock-end)));idx=np.arange(first,last+1)
    rows=geometry(model,initial,bindings,assets,ids,poses[idx],clock[idx],pairs)
    return dict(kind='source_gt_geometry_zero_integration',requested_window_s=[start,end],actual_window_s=[float(clock[first]),float(clock[last])],
                count=len(rows),inputs={k:bind(Path(v)) for k,v in dict(model=model_path,initialization=initial_path,bindings=bindings_path,assets=assets_path,source_track=track_path).items()},
                pairs=summarize(rows,pairs),objects=summarize_objects(rows),joint_range_violations=sum(len(r['out_of_range_joints']) for r in rows),rows=rows)

def measure_pair(folder,frames,frame_times,gt_times,gt_poses,object_indices,objects):
    """Backward-compatible exact-frame interface, including articulated bindings."""
    folder=Path(folder)
    if len(objects)!=2 or len(set(objects))!=2 or len(frames)==0:raise ValueError("Bind two distinct objects and source frames")
    model,initial,bindings,assets,_=fixture(folder/'model.mjb',folder/'INITIALIZATION.npz',folder/'BINDINGS.json',folder/'ASSETS.json')
    ids=sorted(object_indices,key=object_indices.get);requested=[float(frame_times[f]) for f in frames]
    indices=[int(np.argmin(abs(gt_times-t))) for t in requested]
    result=geometry(model,initial,bindings,assets,ids,gt_poses[indices][:,[object_indices[x] for x in ids]],np.asarray(gt_times)[indices],[tuple(objects)])
    rows=[dict(frame=int(f),source_time_s=t,gt_time_s=r['source_time_s'],**r['pairs'][0]) for f,t,r in zip(frames,requested,result)]
    valid=[r for r in rows if r['distance_mm'] is not None]
    return dict(model=bind(folder/'model.mjb'),initialization=bind(folder/'INITIALIZATION.npz'),count=len(rows),
                closest=min(valid,key=lambda r:r['distance_mm']) if valid else None,
                median_distance_mm=float(np.median([r['distance_mm'] for r in valid])) if valid else None,
                geom_counts=dict(zip(objects,rows[0]['geom_counts'])),rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','initialization','bindings','assets','source_track','request','output'):p.add_argument(k)
    a=p.parse_args();request=json.loads(a.request) if a.request.lstrip().startswith('{') else read(a.request)
    result=measure_window(a.model,a.initialization,a.bindings,a.assets,a.source_track,**request)
    Path(a.output).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
    print(json.dumps({k:result[k] for k in ('kind','actual_window_s','count','pairs','objects','joint_range_violations')},ensure_ascii=False))
if __name__=='__main__':main()
