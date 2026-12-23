"""Source interaction diagnostics for visual scene hypotheses, without control.

Use original motion and metric surfaces. A cavity proxy is space inside a CAD's
convex envelope but outside its material; handle holes can also satisfy it and
are explicitly not certified as a functional cavity. Agent semantics and source
images remain necessary. No retarget rollout score enters this diagnostic.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import json,time
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from agent_retarget.common import digest,dump
from .pipeline import transform_source


def sampled_surface(mesh,count,seed=1):
    rng=np.random.default_rng(seed);areas=mesh.area_faces;valid=np.flatnonzero(areas>1e-14)
    faces=rng.choice(valid,count,p=areas[valid]/areas[valid].sum());uv=rng.random((count,2));flip=uv.sum(1)>1;uv[flip]=1-uv[flip]
    t=mesh.triangles[faces]
    return t[:,0]+uv[:,0,None]*(t[:,1]-t[:,0])+uv[:,1,None]*(t[:,2]-t[:,0])


def source_void_probes(mesh,output):
    """Existing fixed asset-audit surface/multi-ray void probe protocol.

    Keep the RNG sequence and 6k/10k probes of audit_flash_collision_assets;
    reuse this for estimated context meshes without running another CoACD fit.
    """
    from scipy.spatial.transform import Rotation
    from agent_retarget.retarget.physics_scene import source_surface_query
    rng=np.random.default_rng(1);tri=mesh.triangles;valid=np.isfinite(mesh.area_faces)&(mesh.area_faces>1e-14)
    chosen=rng.choice(np.flatnonzero(valid),6000,p=mesh.area_faces[valid]/mesh.area_faces[valid].sum())
    uv=rng.random((len(chosen),2));flip=uv.sum(1)>1;uv[flip]=1-uv[flip]
    samples=tri[chosen,0]+uv[:,0,None]*(tri[chosen,1]-tri[chosen,0])+uv[:,1,None]*(tri[chosen,2]-tri[chosen,0])
    probes=rng.uniform(mesh.bounds[0],mesh.bounds[1],(10000,3));outside=np.ones(len(probes),bool)
    for angles in [[0,0,0],[.7,.3,1.1],[-.4,.9,.2]]:
        rotation=Rotation.from_euler('xyz',angles).as_matrix();rotated=trimesh.Trimesh(mesh.vertices@rotation.T,mesh.faces,process=False)
        outside &= ~rotated.contains(probes@rotation.T)
    trusted=outside&(source_surface_query(mesh)(probes)>.001)
    atomic_npz(np.savez_compressed, output,source_samples=samples,probes=probes,trusted_source_void=trusted)


def material_and_envelope(mesh,points,chunk=512):
    """Positive signed distance means material penetration, not cavity entry."""
    equations=ConvexHull(mesh.vertices).equations
    # Same millimetre conditioning as physics_scene.source_surface_query;
    # original metric coordinates, geometry and returned units stay unchanged.
    origin=mesh.bounds.mean(axis=0)
    conditioned=trimesh.Trimesh(vertices=(mesh.vertices-origin)*1000.,faces=mesh.faces,process=False)
    signed=[];envelope=[]
    for part in np.array_split(points,max(1,int(np.ceil(len(points)/chunk)))):
        signed.append(trimesh.proximity.signed_distance(conditioned,(part-origin)*1000.)/1000.)
        envelope.append(np.all(part@equations[:,:3].T+equations[:,3]<=1e-10,axis=1))
    return np.concatenate(signed),np.concatenate(envelope)


def inspect(motion,mesh_paths,registrations,output,*,source_inputs,rate_hz=10.,samples=300,extra_indices=()):
    started=time.monotonic();output=Path(output);output.mkdir(parents=True,exist_ok=False)
    times,transforms=transform_source(motion);ids=list(map(str,motion['object_ids']))
    indices=np.unique(np.r_[0,len(times)-1,np.searchsorted(times,np.arange(0,times[-1],1/rate_hz)),list(extra_indices)]).astype(int)
    if np.any(indices<0) or np.any(indices>=len(times)):raise ValueError('Source diagnostic index outside original clock')
    frozen=dict(source_inputs);results=[]
    for candidate in registrations:
        path=Path(candidate['mesh_path']);frozen[str(path)]=digest(path)
        if digest(path)!=candidate['mesh_sha256']:raise ValueError('Registered CAD changed')
        container=trimesh.load(path,force='mesh',process=False);pose=np.asarray(candidate['initial_transform_world']);rows=[];arrays={}
        for oid,p in mesh_paths.items():
            p=Path(p);frozen[str(p)]=digest(p);object_mesh=trimesh.load(p,force='mesh',process=False);points=sampled_surface(object_mesh,samples)
            t=transforms[indices,ids.index(oid)];world=np.einsum('tij,pj->tpi',t[:,:3,:3],points)+t[:,None,:3,3]
            local=(world-pose[:3,3])@pose[:3,:3]
            signed,envelope=material_and_envelope(container,local.reshape(-1,3))
            signed=signed.reshape(len(indices),samples);envelope=envelope.reshape(len(indices),samples)
            material=np.maximum(signed,0.);bounded_void=envelope&(signed<0)
            key='object_'+str(ids.index(oid));arrays[key+'_signed_material_distance_m']=signed;arrays[key+'_inside_convex_envelope']=envelope
            arrays[key+'_bounded_void_fraction']=bounded_void.mean(1);arrays[key+'_maximum_material_penetration_m']=material.max(1)
            peak=np.unravel_index(material.argmax(),material.shape)
            rows.append(dict(object_id=oid,source_mesh=str(p),source_mesh_sha256=digest(p),
                initial_maximum_material_penetration_m=float(material[0].max()),
                initial_bounded_void_fraction=float(bounded_void[0].mean()),
                maximum_material_penetration_m=float(material.max()),peak_source_time_s=float(times[indices[peak[0]]]),
                frames_with_material_penetration_over_surface_bound=int(np.sum(material.max(1)>.00025)),
                source_object_height_range_at_initial_m=[float(world[0,:,2].min()),float(world[0,:,2].max())],
                material_distance_reliable=bool(container.is_watertight),array_prefix=key))
        result=dict(asset_id=candidate['asset_id'],source_mesh_sha256=candidate['mesh_sha256'],source_watertight=bool(container.is_watertight),
            initial_transform_world=pose.tolist(),objects=rows,
            bounded_void_scope='Inside convex envelope and outside material; may include handle holes/exterior concavities. Not a functional-cavity certificate.',
            signed_distance_scope='Original CAD surface distance; sign is uncertain for non-watertight source meshes',
            retarget_result_consulted=False,physics_integrated=False)
        target=output/candidate['asset_id'];target.mkdir();atomic_npz(np.savez_compressed, target/'RELATIONS.npz',source_indices=indices,source_time_s=times[indices],**arrays)
        result['arrays_sha256']=digest(target/'RELATIONS.npz');dump(target/'RELATIONS.json',result);results.append(result)
        print(candidate['asset_id'],[(r['object_id'],r['initial_maximum_material_penetration_m'],r['initial_bounded_void_fraction']) for r in rows],flush=True)
    if any(digest(path)!=signature for path,signature in frozen.items()):raise ValueError('Source input changed during geometry diagnostics')
    dump(output/'COMPARISON.json',dict(schema='dex-source-interaction-geometry-v1',candidates=results,
        input_sha256=frozen,program_sha256=digest(__file__),source_frames=len(times),diagnostic_frames=len(indices),
        diagnostic_source_indices=indices.tolist(),diagnostic_rate_hz=rate_hz,surface_samples_per_object=samples,
        source_clock_policy='Original indices spanning complete source plus supplied semantic boundaries; diagnostic subsampling, never a replacement for full evaluation',
        geometry_bound_m=.00025,geometry_bound_scope='Existing source-surface approximation diagnostic, not a new task success threshold',
        wall_s=time.monotonic()-started,selection_automated=False))
    return results
