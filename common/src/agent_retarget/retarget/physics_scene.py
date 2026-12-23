"""Task-independent scene physics and axis-independent scan collision assets.

No object pose, task goal, external force, gravity, or assembly constraint is
created by this module. Every reconstructed mesh is cached by source and profile.
"""
from agent_retarget.storage_pressure import atomic_npz
from dataclasses import asdict,dataclass
from pathlib import Path
import hashlib
import json
import os
import tempfile
import numpy as np


@dataclass(frozen=True)
class ScenePhysics:
    version: str='dex-source-surface-contact-v14'
    spatial_cell_m: float=.03
    surface_half_thickness_m: float=.0001
    maximum_surface_error_m: float=.00025
    hand_sliding: float=1.
    object_sliding: float=.8
    support_sliding: float=1.
    torsional_radius_m: float=.002
    contact_margin_m: float=0.
    hand_self_collision: bool=True
    source_density_kg_m3: float=1000.
    support_gap_tolerance_m: float=.00025
    support_contact_band_m: float=.001
    support_surface_clearance_m: float=.0001

    def __post_init__(self):
        for key,value in asdict(self).items():
            if key in ('version','hand_self_collision'):continue
            if not np.isfinite(value) or value<0 or (value==0 and key!='contact_margin_m'):raise ValueError('Finite valid physics profile required')

    def packet(self):
        return dict(asdict(self),estimated_materials=True,task_dependent_fit=False,
                    collision_algorithm='connected-spatial-normal-surface-patches-v1',
                    inertia_algorithm='single-source-mesh-signed-volume-v1')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_inertia(source,cfg=None):
    """Estimate inertia once from the source, never add overlapping hull masses.

    Released repairs are not necessarily closed. Accept only consistent winding,
    positive finite volume/inertia, contained COM and rigid-body triangle bounds.
    These geometric checks do not turn an estimated density into measured mass.
    """
    import trimesh
    cfg=cfg or ScenePhysics();mesh=trimesh.load(source,force='mesh')
    properties=mesh.mass_properties
    volume=float(properties['volume']);center=np.asarray(properties['center_mass'])
    inertia=np.asarray(properties['inertia'])*cfg.source_density_kg_m3
    moments=np.linalg.eigvalsh(inertia)
    if (not mesh.is_winding_consistent or not np.isfinite(np.r_[volume,center,inertia.ravel()]).all()
            or volume<=1e-12 or moments[0]<=0 or moments[-1]>moments[:2].sum()+1e-10
            or np.any(center<mesh.bounds[0]) or np.any(center>mesh.bounds[1])):
        raise ValueError('Original scan cannot supply a plausible single-body inertia estimate')
    mass=volume*cfg.source_density_kg_m3
    edge_counts=np.bincount(mesh.edges_unique_inverse,minlength=len(mesh.edges_unique))
    boundary=mesh.edges_unique[edge_counts==1]
    boundary_length=float(np.linalg.norm(mesh.vertices[boundary[:,1]]-mesh.vertices[boundary[:,0]],axis=1).sum())
    return mass,center,inertia,dict(method='single-source-mesh-signed-volume-v1',
        density_kg_m3=cfg.source_density_kg_m3,source_volume_m3=volume,
        source_mesh_watertight=bool(mesh.is_watertight),source_winding_consistent=True,
        open_boundary_length_m=boundary_length,measured_mass=False,
        interpretation='Uniform density estimate of the original repaired scan; open boundaries remain an explicit uncertainty. Collision hull overlap is never counted as additional material.')


def source_surface_query(mesh):
    """Use millimetres internally so tiny triangles exceed library tolerances.

    Returned distances remain metres. This changes only a numerical query,
    never the physical mesh, geometry bound, source coordinates or units.
    """
    import trimesh
    origin=mesh.bounds.mean(axis=0);scale=1000.
    conditioned=trimesh.Trimesh(vertices=(mesh.vertices-origin)*scale,faces=mesh.faces,process=False)
    nearest=trimesh.proximity.ProximityQuery(conditioned)
    def distances(points):return nearest.on_surface((np.asarray(points)-origin)*scale)[1]/scale
    return distances


def surface_patches(mesh,cfg):
    """Separate connected surfaces and opposing normals; bound hull deviation.

    Global orientation and semantic object names are irrelevant. Convex patches
    retain source cavities. A failed approximation is split spatially, rather
    than filling the opening with a coarse whole-object convex hull.
    """
    import trimesh
    # Some released repairs contain isolated zero-area scan triangles. They
    # have no physical surface, but their zero normals create invalid hulls.
    # Keep the visual/source unchanged and report exactly what was discarded.
    original_faces=len(mesh.faces)
    valid=np.isfinite(mesh.area_faces)&(mesh.area_faces>1e-14)
    if not np.isfinite(mesh.vertices).all():raise ValueError('Nonfinite source mesh')
    if not valid.any():raise ValueError('Source has no nondegenerate physical surface')
    if not valid.all():mesh=trimesh.Trimesh(vertices=mesh.vertices,faces=mesh.faces[valid],process=False)
    # A closed convex asset already is a valid solid collider. Reusing its
    # entire source volume avoids turning a box/support into independent thin
    # face patches. No names, poses, trajectories or task results are consulted.
    # Trimesh excludes open and disconnected surfaces from its convex test.
    if mesh.is_watertight and mesh.is_winding_consistent and mesh.is_convex:
        hull=trimesh.convex.convex_hull(mesh.vertices)
        scale=max(float(mesh.scale),np.finfo(float).tiny)
        numerical_volume=64*np.finfo(float).eps*scale**3
        if abs(float(hull.volume)-abs(float(mesh.volume)))<=numerical_volume:
            probes=np.r_[hull.vertices,hull.triangles_center]
            error=float(source_surface_query(mesh)(probes).max())
            if not np.isfinite(error) or error>cfg.maximum_surface_error_m:
                raise ValueError('Convex source boundary exceeds the unchanged collision profile')
            return [hull],dict(hulls=1,maximum_sampled_surface_error_m=error,
                maximum_construction_surface_bound_m=error,
                discarded_zero_area_source_faces=int(original_faces-len(mesh.faces)),
                minimum_source_face_area_m2=1e-14,solid_material_preserved=True,
                construction='Closed convex source volume, reused as one convex component',
                source_volume_m3=abs(float(mesh.volume)),collision_volume_m3=float(hull.volume),
                error_check='Closed connected convex source; volume agrees to floating-point roundoff; actual hull/source boundary probes checked. Independent surface, material and void audit remains required.')
    vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.faces)
    centers=vertices[faces].mean(axis=1);normals=np.asarray(mesh.face_normals)
    cells=np.floor((centers-mesh.bounds[0])/cfg.spatial_cell_m).astype(int)
    dominant=np.abs(normals).argmax(axis=1)
    directions=dominant*2+(normals[np.arange(len(faces)),dominant]<0)
    labels=np.c_[cells,directions]
    _,inverse=np.unique(labels,axis=0,return_inverse=True)
    neighbors=[[] for _ in faces]
    for a,b in mesh.face_adjacency:
        if inverse[a]==inverse[b]:neighbors[a].append(b);neighbors[b].append(a)
    visited=np.zeros(len(faces),dtype=bool);groups=[]
    for seed in range(len(faces)):
        if visited[seed]:continue
        stack=[seed];visited[seed]=True;group=[]
        while stack:
            face=stack.pop();group.append(face)
            for other in neighbors[face]:
                if not visited[other]:visited[other]=True;stack.append(other)
        groups.append(np.asarray(group))
    distance_to_source=source_surface_query(mesh)
    parts=[];errors=[];certified_bounds=[]
    def partition(indices,depth=0):
        points=vertices[np.unique(faces[indices])]
        # A local average normal gives planar patches finite thickness without
        # displacing the original triangle surface or changing scan winding.
        n=normals[indices].mean(axis=0);n/=max(np.linalg.norm(n),1e-12)
        cloud=np.r_[points+n*cfg.surface_half_thickness_m,points-n*cfg.surface_half_thickness_m]
        try:hull=trimesh.convex.convex_hull(cloud)
        except Exception:
            cloud=np.concatenate([cloud,*[points+sign*axis*cfg.surface_half_thickness_m for axis in np.eye(3) for sign in [-1,1]]])
            hull=trimesh.convex.convex_hull(cloud)
        if np.linalg.svd(hull.vertices-hull.vertices.mean(axis=0),compute_uv=False)[-1]<1e-7:
            cloud=np.concatenate([cloud,*[points+sign*axis*cfg.surface_half_thickness_m for axis in np.eye(3) for sign in [-1,1]]])
            hull=trimesh.convex.convex_hull(cloud)
        if len(hull.vertices)<4 or np.linalg.matrix_rank(hull.vertices-hull.vertices[0],tol=1e-12)<3:
            raise ValueError('Degenerate reconstructed collision hull')
        # Samples alone cannot bound the unsampled face interiors. Distance to
        # the unchanged source surface is 1-Lipschitz: each point in a grid
        # cell is within longest_edge/4 of a sampled vertex. Add that covering
        # radius before accepting a multi-face hull; otherwise keep splitting
        # the original source faces. This is a construction bound, not a
        # relaxation of the independent production audit.
        uv=np.asarray([(i/4,j/4) for i in range(5) for j in range(5-i)])
        triangles=hull.triangles
        interior=(triangles[:,None,0]+uv[None,:,0,None]*(triangles[:,None,1]-triangles[:,None,0])
                  +uv[None,:,1,None]*(triangles[:,None,2]-triangles[:,None,0])).reshape(-1,3)
        probes=np.r_[hull.vertices,hull.triangles_center,interior]
        error=float(distance_to_source(probes).max())
        if not np.isfinite(error):raise ValueError('Nonfinite source-surface distance')
        if len(indices)==1:
            # A thickened source triangle is a convex triangular prism (or
            # its axis-offset fallback). Every cloud vertex is a source
            # triangle vertex plus an offset of norm <= half_thickness.
            # Convexity gives the same bound over the entire hull, including
            # unsampled faces. Do not use this argument for a concave union.
            bound=float(cfg.surface_half_thickness_m)
        else:
            edges=triangles[:,[1,2,0]]-triangles[:,[0,1,2]]
            covering_radius=float(np.linalg.norm(edges,axis=-1).max())/4.
            bound=error+covering_radius
        if max(error,bound)>cfg.maximum_surface_error_m and len(indices)>1 and depth<20:
            axis=np.ptp(centers[indices],axis=0).argmax()
            ordered=indices[np.argsort(centers[indices,axis],kind='stable')]
            middle=len(ordered)//2
            partition(ordered[:middle],depth+1);partition(ordered[middle:],depth+1)
        elif max(error,bound)>cfg.maximum_surface_error_m:
            raise ValueError('Collision surface deviation remains above profile bound')
        else:parts.append(hull);errors.append(error);certified_bounds.append(bound)
    for indices in groups:partition(indices)
    if not parts:raise ValueError('Empty scan collision reconstruction')
    return parts,dict(hulls=len(parts),maximum_sampled_surface_error_m=max(errors),
                     maximum_construction_surface_bound_m=max(certified_bounds),
                     discarded_zero_area_source_faces=int(original_faces-len(mesh.faces)),
                     minimum_source_face_area_m2=1e-14,
                     error_check='Source-distance grid plus face covering radius for grouped faces; convex single-source-triangle extrusion bound at leaves. Independent bidirectional surface and void audit still required; no full-scene or material certificate')



def solid_components(mesh,cfg):
    """Reuse mature constrained tetrahedralization for a closed source solid.

    Only exact duplicate vertex indices are welded. TetGen's p switch constrains
    the complete PLC boundary, permitting numerical facet retriangulation; no world pose, trajectory or task name
    enters the construction. Its output still requires independent production
    union/material/free-space measurement before installation.
    """
    import trimesh
    vertices,inverse=np.unique(mesh.vertices,axis=0,return_inverse=True)
    faces=inverse[mesh.faces]
    if not np.array_equal(mesh.triangles,vertices[faces]):
        raise ValueError('Exact source topology normalization changed geometry')
    source=trimesh.Trimesh(vertices,faces,process=False)
    if not source.is_watertight or not source.is_winding_consistent:
        raise ValueError('Solid collision provider requires a closed consistently wound source; repair missing geometry explicitly, never substitute surface skins')
    if source.is_convex:
        hull=trimesh.convex.convex_hull(source.vertices)
        roundoff=64*np.finfo(float).eps*max(float(source.scale),np.finfo(float).tiny)**3
        if abs(float(hull.volume)-abs(float(source.volume)))<=roundoff:
            return surface_patches(source,cfg)
    try:
        from meshpy import tet
        from importlib.metadata import version
    except ImportError as exc:
        raise RuntimeError('Install the declared geometry dependency MeshPy/TetGen in the numerical provider') from exc
    package_version=version('meshpy')
    if package_version!='2026.1.1':
        raise ValueError('Frozen solid collision provider requires meshpy==2026.1.1')
    info=tet.MeshInfo();info.set_points(vertices.tolist());info.set_facets(faces.tolist())
    switches='pQzC'
    result=tet.build(info,options=tet.Options(switches))
    points=np.asarray(result.points,dtype=np.float64)
    elements=np.asarray(result.elements,dtype=np.int64)
    if elements.ndim!=2 or elements.shape[1]!=4 or not len(elements):
        raise ValueError('TetGen produced no actual tetrahedral solid')
    if not np.array_equal(points[:len(vertices)],vertices):
        raise ValueError('TetGen modified original source vertices')
    face_indices=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
    boundary,counts=np.unique(np.sort(elements[:,face_indices].reshape(-1,3),axis=1),axis=0,return_counts=True)
    expected=np.unique(np.sort(faces,axis=1),axis=0)
    same_facets=np.array_equal(boundary[counts==1],expected)
    if np.any(counts>2):
        raise ValueError('TetGen returned inconsistent volume-cell topology')
    tetrahedra=points[elements]
    volumes=np.linalg.det(tetrahedra[:,1:,:]-tetrahedra[:,:1,:])/6
    if not np.isfinite(np.r_[points.ravel(),volumes]).all() or np.any(volumes==0):
        raise ValueError('Nonfinite or zero-volume tetrahedral collision component')
    parts=[trimesh.Trimesh(v,face_indices if volume>0 else face_indices[:,::-1],process=False)
           for v,volume in zip(tetrahedra,volumes)]
    return parts,dict(hulls=len(parts),maximum_sampled_surface_error_m=None,
        maximum_construction_surface_bound_m=None,solid_material_preserved=True,
        construction='TetGen constrained volume decomposition of the complete source PLC',
        provider_version=package_version,tetgen_switches=switches,
        _raw_cell_complex=dict(points=points,elements=elements),
        source_triangle_coordinates_identical=True,source_vertices_preserved=True,source_boundary_faces_identical=bool(same_facets),
        exact_duplicate_vertex_weld=len(vertices)!=len(mesh.vertices),
        source_volume_m3=abs(float(source.volume)),collision_volume_m3=float(np.abs(volumes).sum()),
        error_check='Original vertex coordinates retained; native PLC boundary constraints permit facet subdivision/retriangulation. Independent measured cell-complex boundary, material and void remain required. No sampled distance is fabricated from this construction.')


def collision_asset(source,cache,cfg=None):
    import fcntl
    import shutil
    import trimesh
    cfg=cfg or ScenePhysics();source=Path(source);cache=Path(cache)
    source_hash=digest(source);algorithm_hash=digest(__file__)
    fingerprint=hashlib.sha256(json.dumps(dict(source_sha256=source_hash,profile=cfg.packet(),algorithm_sha256=algorithm_hash),sort_keys=True).encode()).hexdigest()
    target=cache/fingerprint;cache.mkdir(parents=True,exist_ok=True)
    with (cache/(fingerprint+'.lock')).open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (target/'COLLISION.json').exists():
            record=json.loads((target/'COLLISION.json').read_text())
            for name,value in record['files_sha256'].items():
                if digest(target/name)!=value:raise ValueError('Changed cached collision surface')
            return target,record
        temporary=Path(tempfile.mkdtemp(prefix=fingerprint+'.building.',dir=cache))
        try:
            mesh=trimesh.load(source,force='mesh',process=False)
            parts,quality=solid_components(mesh,cfg)
            hashes={}
            cells=quality.pop('_raw_cell_complex',None)
            if cells is not None:
                cell_path=temporary/'CELL_COMPLEX.npz'
                atomic_npz(np.savez_compressed, cell_path,**cells)
                hashes[cell_path.name]=digest(cell_path)
                quality['cell_complex']=dict(path=str((target/cell_path.name).resolve()),sha256=digest(cell_path))
            for i,part in enumerate(parts):
                path=temporary/(str(i)+'.obj');part.export(path,file_type='obj',digits=17);hashes[path.name]=digest(path)
            record=dict(quality,source_sha256=source_hash,algorithm_sha256=algorithm_hash,profile=cfg.packet(),fingerprint=fingerprint,
                        files_sha256=hashes,source_visual_unchanged=True)
            (temporary/'COLLISION.json').write_text(json.dumps(record,indent=2)+'\n')
            temporary.rename(target)
        except BaseException:
            shutil.rmtree(temporary);raise
    return target,record


def activate_template_hand_contacts(spec, cfg=None):
    """Restore named native collision geoms in a geometry-only robot template."""
    cfg = cfg or ScenePhysics()
    geoms = [g for g in spec.geoms if g.name.startswith('collision_hand_')]
    if not geoms or any(g.contype or g.conaffinity for g in geoms) or spec.pairs:
        return []
    bodies = {g.parent.name:g.parent for g in geoms}
    for geom in geoms:
        geom.contype = 2
        geom.conaffinity = 3 if cfg.hand_self_collision else 1
        geom.condim = 4
        geom.friction = [cfg.hand_sliding, cfg.torsional_radius_m, 0.]
        geom.margin = geom.gap = cfg.contact_margin_m
        geom.solref = [.02, 1.]
    if cfg.hand_self_collision:
        excluded = {frozenset((entry.bodyname1,entry.bodyname2)) for entry in spec.excludes}
        for name, body in bodies.items():
            ancestor = body.parent
            while ancestor is not None and ancestor.name not in bodies and ancestor.name!='world':
                ancestor = ancestor.parent
            if ancestor is not None and ancestor.name in bodies and frozenset((name,ancestor.name)) not in excluded:
                spec.add_exclude(bodyname1=name,bodyname2=ancestor.name)
    return [g.name for g in geoms]


def apply_contacts(root,cfg=None):
    """Native broadphase avoids an explicit Cartesian product of all hulls."""
    import xml.etree.ElementTree as ET
    cfg=cfg or ScenePhysics();objects=set();hands=set();supports=set()
    for geom in root.findall('.//geom'):
        name=geom.get('name','')
        if name.startswith('obj_') and not name.endswith('_visual'):
            objects.add(name);sliding=cfg.object_sliding;contype='1';affinity='3'
        elif name.startswith('collision_hand_'):
            hands.add(name);sliding=cfg.hand_sliding;contype='2';affinity='3' if cfg.hand_self_collision else '1'
        elif name=='floor' or name.startswith('support_inferred_'):
            supports.add(name);sliding=cfg.support_sliding;contype='1';affinity='3'
        else:continue
        geom.attrib.update(contype=contype,conaffinity=affinity,condim='4',
            friction=f'{sliding} {cfg.torsional_radius_m} 0',
            margin=str(cfg.contact_margin_m),gap=str(cfg.contact_margin_m),solref='.02 1')
    contact=root.find('contact')
    if contact is None:contact=ET.SubElement(root,'contact')
    controlled=objects|hands|supports
    for pair in list(contact.findall('pair')):
        if pair.get('geom1') in controlled and pair.get('geom2') in controlled:contact.remove(pair)
    # Robot joints can contain intermediate, collision-free virtual bodies.
    # Native parent exclusion does not skip those bodies. Exclude only nearest
    # collision-bearing kinematic neighbours, keeping distal, other-finger and
    # cross-hand collisions active. This is geometry topology, not pose fitting.
    adjacent=[]
    def visit(body,last_collision_body=None):
        current=body.get('name')
        has_hand=any(g.get('name') in hands for g in body.findall('geom'))
        if has_hand:
            if last_collision_body is not None:
                if not any({e.get('body1'),e.get('body2')}=={last_collision_body,current} for e in contact.findall('exclude')):
                    ET.SubElement(contact,'exclude',body1=last_collision_body,body2=current)
                adjacent.append([last_collision_body,current])
            last_collision_body=current
        for child in body.findall('body'):visit(child,last_collision_body)
    for body in root.findall('worldbody/body'):visit(body)
    for weld in root.findall('equality/weld'):
        if not weld.get('name','').startswith('assembly_rigid_'):raise ValueError('Unreviewed scene equality')
        first,second=weld.get('body1',''),weld.get('body2','')
        if not first.startswith('object_') or not second.startswith('object_'):raise ValueError('World or robot attachment forbidden')
        if not any({x.get('body1'),x.get('body2')}=={first,second} for x in contact.findall('exclude')):
            ET.SubElement(contact,'exclude',body1=first,body2=second)
    return dict(profile=cfg.packet(),object_geom_count=len(objects),hand_geom_count=len(hands),
                support_geom_count=len(supports),robot_control_unchanged=True,
                excluded_adjacent_robot_body_pairs=adjacent,
                collision_backend='Same native MuJoCo contact definition for CPU and GPU',
                friction_combine='MuJoCo native maximum of participating geom material coefficients')


def replace_collision_surfaces(root,baseline_model,object_ids,cache,cfg=None):
    import xml.etree.ElementTree as ET
    cfg=cfg or ScenePhysics();asset=root.find('asset');world=root.find('worldbody');records={}
    for index,oid in enumerate(map(str,object_ids)):
        visual=next(x for x in asset.findall('mesh') if x.get('name')==f'obj_{index}_visual')
        path,record=collision_asset(visual.get('file'),cache,cfg)
        body=next(x for x in world.findall('body') if x.get('name')==f'object_{index}')
        bid=baseline_model.body(f'object_{index}').id
        inertial=body.find('inertial')
        if inertial is None:inertial=ET.SubElement(body,'inertial')
        mass,center,inertia,inertia_record=source_inertia(visual.get('file'),cfg)
        inertial.attrib.clear()
        inertial.attrib.update(pos=' '.join(map(str,center)),mass=str(mass),
            fullinertia=' '.join(map(str,[inertia[0,0],inertia[1,1],inertia[2,2],inertia[0,1],inertia[0,2],inertia[1,2]])))
        for geom in list(body.findall('geom')):
            if geom.get('name','').startswith('obj_') and not geom.get('name','').endswith('_visual'):
                old=next(x for x in asset.findall('mesh') if x.get('name')==geom.get('mesh'))
                body.remove(geom);asset.remove(old)
        # Remove all superseded pairs now; native contact definitions are rebuilt.
        contact=root.find('contact')
        for pair in list(contact.findall('pair')):
            if any(pair.get(k,'').startswith(f'obj_{index}_') for k in ('geom1','geom2')):contact.remove(pair)
        for j in range(record['hulls']):
            name=f'obj_{index}_{j}'
            ET.SubElement(asset,'mesh',name=name,file=str((path/(str(j)+'.obj')).resolve()))
            ET.SubElement(body,'geom',name=name,type='mesh',mesh=name,density='0',group='3')
        records[oid]=dict(record,estimated_mass_kg=mass,
                          legacy_overlap_mass_kg=float(baseline_model.body_mass[bid]),
                          inertia_preserved=False,inertia_estimation=inertia_record,measured_mass_or_material=False)
    return dict(version=cfg.version,objects=records,contacts=apply_contacts(root,cfg),
                source_or_task_pose_changed=False,object_force_or_actuation_added=False)
