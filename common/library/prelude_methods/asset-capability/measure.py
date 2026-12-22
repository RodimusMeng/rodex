"""Parameterized, read-only asset capability checks for an installed MuJoCo scene."""
import argparse
from fnmatch import fnmatchcase
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from agent_retarget.scene_init.dexagent import scene


def reset(model, initial):
    if initial == "-":
        return scene.forward(model)
    from agent_retarget.rua.native_initial_boundary import load_compiled_state
    return load_compiled_state(model, initial, "episode_initial_state")


def matching(model, patterns, body=None):
    if body:
        return sorted(scene.collidable_geoms(model,{scene.body_id(model,body)}))
    matched = []
    for pattern in patterns:
        ids = [i for i in range(model.ngeom)
               if fnmatchcase(model.geom(i).name, pattern) and (model.geom_contype[i] or model.geom_conaffinity[i])]
        if not ids:
            raise ValueError(f"No enabled geom matches {pattern!r}")
        matched.extend(ids)
    return sorted(set(matched))


def vector(cfg, key, size):
    value = np.asarray(cfg[key], dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"{key} must contain {size} finite coordinates")
    return value


def seating(model, data, cfg):
    index = scene.joint_id(model, cfg["joint"])
    if model.jnt_type[index] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("Seating requires a free joint")
    address = model.jnt_qposadr[index]
    left = matching(model,cfg.get("moving",[]),cfg.get("moving_body"))
    right = matching(model,cfg.get("reference",[]),cfg.get("reference_body"))
    if not left or not right or set(left)&set(right):
        raise ValueError("Use two disjoint sets of actual collision geoms")
    if "quaternion_wxyz" in cfg:
        quat=vector(cfg,"quaternion_wxyz",4)
        if np.linalg.norm(quat)<1e-8:
            raise ValueError("Use a nonzero orientation quaternion")
        data.qpos[address+3:address+7]=quat/np.linalg.norm(quat)
    start=vector(cfg,"start_xyz_m",3)
    end=vector(cfg,"end_xyz_m",3)
    steps=int(cfg.get("samples",41))
    if not 2<=steps<=1001:
        raise ValueError("samples must be between 2 and 1001")
    rows=[]
    for number, xyz in enumerate(np.linspace(start,end,steps)):
        data.qpos[address:address+3]=xyz
        mj.mj_forward(model,data)
        gap,i,j=min((float(mj.mj_geomDistance(model,data,i,j,1,None)),i,j) for i in left for j in right)
        rows.append({"sample":number,"position_m":xyz.tolist(),"distance_mm":1000*gap,
                     "geoms":[model.geom(i).name,model.geom(j).name]})
    return {"samples":steps,"start":rows[0],"end":rows[-1],"closest":min(rows,key=lambda r:r["distance_mm"])}


def joint(model, data, cfg):
    index=scene.joint_id(model,cfg["joint"])
    kind=model.jnt_type[index]
    scalar=(mj.mjtJoint.mjJNT_HINGE,mj.mjtJoint.mjJNT_SLIDE)
    if kind not in scalar:
        raise ValueError("Check a scalar slide or hinge")
    begin,end=float(cfg["start"]),float(cfg["end"])
    if not np.isfinite([begin,end]).all():
        raise ValueError("Use finite joint targets")
    if model.jnt_limited[index] and not all(model.jnt_range[index,0]<=x<=model.jnt_range[index,1] for x in (begin,end)):
        raise ValueError(f"Requested target exceeds installed joint limits {model.jnt_range[index]}")
    watched={name:scene.body_id(model,name) for name in cfg.get("hold",[])}
    driven=int(model.jnt_bodyid[index])
    face=cfg.get("face_geom")
    gid=None
    if face is not None:
        if kind!=mj.mjtJoint.mjJNT_SLIDE:
            raise ValueError("Face access uses a prismatic joint")
        [gid]=matching(model,[face])
        if model.geom_bodyid[gid]!=driven:
            raise ValueError("Face must belong to the requested joint's body")
    samples=[]
    origin=None
    for target in (begin,end,begin):
        data.qpos[model.jnt_qposadr[index]]=target
        mj.mj_forward(model,data)
        row={"target":target,"driven_xyz_m":data.xpos[driven].tolist(),
             "held_pose":{name:[data.xpos[i].tolist(),data.xquat[i].tolist()] for name,i in watched.items()}}
        if gid is not None:
            axis=data.xaxis[index].copy()
            if origin is None:
                origin=data.geom_xpos[gid]-.08*axis
            hit=np.zeros(1,dtype=np.int32)
            distance=mj.mj_ray(model,data,origin,axis,None,True,-1,hit)
            row["access"]={"first_hit":model.geom(hit[0]).name if hit[0]>=0 else None,
                           "requested_face_first":bool(hit[0]==gid),"distance_m":float(distance)}
        samples.append(row)
    return {"unit":"m" if kind==mj.mjtJoint.mjJNT_SLIDE else "rad","states":samples,
            "observed_body_translation_mm":float(1000*np.linalg.norm(np.asarray(samples[1]["driven_xyz_m"])-samples[0]["driven_xyz_m"])),
            "held_poses_unchanged":samples[0]["held_pose"]==samples[1]["held_pose"]==samples[2]["held_pose"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("check",choices=["joint","seating"])
    parser.add_argument("model")
    parser.add_argument("initial")
    parser.add_argument("config",type=Path)
    args=parser.parse_args()
    model=scene.load_model(args.model)
    report={"check":args.check,"measurements":globals()[args.check](model,reset(model,args.initial),
                                                                   json.loads(args.config.read_bytes()))}
    print(json.dumps(report))
