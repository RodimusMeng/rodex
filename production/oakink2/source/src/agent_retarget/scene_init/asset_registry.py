"""Dataset-independent, versioned object asset registry.

Dataset IDs are aliases. Source geometry, topology and build parameters form
the immutable identity. Robots and running scene files are never destinations.
"""
from pathlib import Path
import hashlib,json,fcntl,copy


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def native_dependencies(model):
    import xml.etree.ElementTree as ET
    model=Path(model);root=ET.parse(model).getroot();compiler=root.find('compiler')
    meshdir=compiler.get('meshdir','') if compiler is not None else ''
    result={}
    for mesh in root.findall('.//mesh'):
        name=mesh.get('file') or mesh.get('filename')
        if not name:continue
        p=Path(name)
        if not p.is_absolute():p=model.parent/meshdir/p
        p=p.resolve()
        if not p.is_file():raise ValueError('Unresolved native geometry: '+str(p))
        result[str(p)]=digest(p)
    return result


def normalize_mesh(path,cache,units_to_m=1.):
    """Bake supported mesh containers to metric OBJ without recentering them."""
    path=Path(path)
    if path.suffix.lower() in ('.obj','.stl','.msh') and units_to_m==1.:return path
    import trimesh
    key=hashlib.sha256(canonical(dict(source_sha256=digest(path),units_to_m=units_to_m,method='baked-scene-no-recentering-v1'))).hexdigest()
    folder=Path(cache)/key;target=folder/'visual.obj'
    if not target.exists():
        folder.mkdir(parents=True,exist_ok=True)
        mesh=trimesh.load(path,force='mesh',process=False)
        mesh.apply_scale(units_to_m)
        mesh.export(target,file_type='obj',include_texture=False)
        (folder/'SOURCE.json').write_text(json.dumps(dict(source=str(path),source_sha256=digest(path),units_to_m=units_to_m,mesh_sha256=digest(target),method='Original geometry and node transforms, explicit scale only; no centering or shape repair'),indent=2))
    return target


def collision_input(path,cache):
    """Restore exact geometric connectivity lost at UV/material seams.

    No tolerance welding, decimation, convex replacement or hole repair.
    Coincident vertex entries and repeated undirected triangles describe the
    same surface. Keeping them split can turn a scanned mesh into thousands
    of independent patches for the common collision provider.
    """
    path=Path(path);key=hashlib.sha256(canonical(dict(source=digest(path),method='exact-triangle-connectivity-v1'))).hexdigest()
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    with (cache/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _collision_input_locked(path,cache/key)


def _collision_input_locked(path,folder):
    import numpy as np,trimesh
    target=folder/'collision_input.obj';receipt=folder/'CONNECTIVITY.json'
    if receipt.exists():
        proof=json.loads(receipt.read_text())
        result=Path(proof['result'])
        if digest(result)!=proof['result_sha256']:raise ValueError('Collision input changed after normalization')
        return result,proof
    mesh=trimesh.load(path,force='mesh',process=False);v=np.asarray(mesh.vertices,dtype=np.float64);v=np.where(v==0.,0.,v)
    vertices,inverse=np.unique(v,axis=0,return_inverse=True);faces=inverse[np.asarray(mesh.faces)]
    ordered=np.sort(faces,axis=1);_,first=np.unique(ordered,axis=0,return_index=True);first=np.sort(first);faces=faces[first]
    def surface_hash(points,triangles):
        # Unreferenced vertex entries are not part of the triangle surface.
        cloud=np.asarray(points)[np.asarray(triangles).ravel()];cloud=np.where(cloud==0.,0.,cloud)
        points,back=np.unique(cloud,axis=0,return_inverse=True)
        triangles=np.unique(np.sort(back.reshape(-1,3),axis=1),axis=0)
        return hashlib.sha256(points.astype('<f8').tobytes()+triangles.astype('<i8').tobytes()).hexdigest()
    before=surface_hash(v,np.asarray(mesh.faces));after=surface_hash(vertices,faces)
    if before!=after:raise ValueError('Exact collision conditioning changed triangle surfaces')
    folder.mkdir(parents=True,exist_ok=True)
    changed=len(vertices)!=len(v) or len(faces)!=len(mesh.faces)
    if changed:
        partial=target.with_suffix('.partial')
        with partial.open('w') as stream:
            for point in vertices:stream.write('v '+' '.join(format(float(x),'.17g') for x in point)+'\n')
            for triangle in faces:stream.write('f '+' '.join(str(int(x)+1) for x in triangle)+'\n')
        partial.replace(target);loaded=trimesh.load(target,force='mesh',process=False)
        if surface_hash(loaded.vertices,loaded.faces)!=before:raise ValueError('Written collision input changed surfaces')
    result=target if changed else path
    proof=dict(method='exact-triangle-connectivity-v1',source=str(path),source_sha256=digest(path),result=str(result),result_sha256=digest(result),
        original_vertices=len(v),connected_vertices=len(vertices),original_faces=len(mesh.faces),connected_faces=len(faces),
        removed_coincident_vertices=int(len(v)-len(vertices)),removed_duplicate_triangles=int(len(mesh.faces)-len(faces)),
        exact_surface_sha256=before,exact_surface_preserved=True,weld_tolerance_m=0.,visual_geometry_modified=False,decimation=False)
    receipt.write_text(json.dumps(proof,indent=2));return result,proof


class AssetRegistry:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)

    def register(self,namespace,alias,record,components,*,component_aliases=None,provenance=None):
        """Publish one reusable object model; an alias cannot silently change."""
        if not namespace or not alias or ':' in namespace:raise ValueError('Explicit dataset namespace and object identity required')
        if namespace.lower() in ('robot','robots'):raise ValueError('Object registry cannot overwrite robot assets')
        if set(record['component_ids'])!=set(components):raise ValueError('Complete component geometry identity required')
        normalized={}
        for name,source in components.items():
            source=dict(source);path=Path(source['path']).resolve()
            if not path.is_file() or digest(path)!=source['sha256']:raise ValueError('Missing or changed geometry: '+name)
            scale=source.get('units_to_m',1.)
            if not isinstance(scale,(int,float)) or not 0<scale<1e6:raise ValueError('Explicit finite source units required')
            normalized[name]=dict(source,path=str(path),units_to_m=float(scale))
        record=copy.deepcopy(record)
        if record.get('model_path'):
            model=Path(record['model_path']).resolve()
            if not model.is_file() or digest(model)!=record['model_sha256']:raise ValueError('Missing or changed native model')
            dependencies=native_dependencies(model)
        else:dependencies={}
        if record.get('fixed_base') or record.get('actuated'):raise ValueError('Tracked object model must remain passive and movable')
        key_content=dict(kind=record['kind'],model_sha256=record.get('model_sha256'),native_geometry_hashes=sorted(dependencies.values()),component_geometry={n:dict(sha256=s['sha256'],units_to_m=s['units_to_m']) for n,s in normalized.items()},mechanism=record.get('mechanism'),body_mapping=record.get('body_mapping'),root_component_id=record.get('root_component_id'),build_parameters=record.get('build_parameters'))
        key=hashlib.sha256(canonical(key_content)).hexdigest();folder=self.root/'objects'/key
        mapping=component_aliases or {name:name for name in components}
        if len(mapping)!=len(components) or set(mapping.values())!=set(components):raise ValueError('Alias must bind every physical component exactly once')
        alias_key=namespace+':'+alias
        with (self.root/'registry.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            index_path=self.root/'INDEX.json';index=json.loads(index_path.read_text()) if index_path.exists() else dict(version=1,aliases={})
            entry=dict(content_key=key,component_aliases=mapping)
            if alias_key in index['aliases'] and index['aliases'][alias_key]!=entry:
                raise ValueError('Version the alias explicitly; existing model is immutable: '+alias_key)
            folder.mkdir(parents=True,exist_ok=True);target=folder/'ASSET.json'
            if not target.exists():
                target.write_text(json.dumps(dict(schema_version=1,content_key=key,record=record,components=normalized,native_dependencies=dependencies,provenance=provenance or {},role='passive_object'),indent=2,allow_nan=False))
            index['aliases'][alias_key]=entry;temp=index_path.with_suffix('.partial');temp.write_text(json.dumps(index,indent=2));temp.replace(index_path)
        return key

    def resolve(self,namespace,alias,component_aliases=None):
        index=json.loads((self.root/'INDEX.json').read_text());entry=index['aliases'].get(namespace+':'+alias)
        if entry is None:
            return dict(ready=False,reason='Unregistered physical asset',request=dict(namespace=namespace,alias=alias,required='Official native model, explicit contact assembly, or shared category reconstruction'))
        asset=json.loads((self.root/'objects'/entry['content_key']/'ASSET.json').read_text())
        record=asset['record'];mapping=component_aliases or entry['component_aliases']
        if len(mapping)!=len(record['component_ids']) or set(mapping.values())!=set(record['component_ids']):raise ValueError('Incomplete canonical component binding')
        reverse={canonical:local for local,canonical in mapping.items()}
        for name,component in asset['components'].items():
            if digest(component['path'])!=component['sha256']:raise ValueError('Registered geometry changed: '+name)
        if record.get('model_path') and digest(record['model_path'])!=record['model_sha256']:raise ValueError('Registered native model changed')
        for path,expected in asset['native_dependencies'].items():
            if digest(path)!=expected:raise ValueError('Registered collision or native mesh changed: '+path)
        # Translate semantic component IDs only. Native body/joint names and
        # paths belong to the immutable physical model, even if they happen to
        # equal a dataset component ID.
        record=copy.deepcopy(record)
        # Native imports can store their source evidence in the registry
        # envelope. Preserve it at the scene interface, which requires evidence
        # for every declared asset. Do not manufacture evidence for old records
        # that have neither field, and do not change physical model identity.
        record['registry_provenance']=copy.deepcopy(asset.get('provenance',{}))
        if not record.get('evidence') and record['registry_provenance']:
            record['evidence']=copy.deepcopy(record['registry_provenance'])
        record['component_ids']=[reverse[x] for x in record['component_ids']]
        if 'root_component_id' in record:record['root_component_id']=reverse[record['root_component_id']]
        for field in ('body_mapping','source_components','collision_components'):
            if field in record:record[field]={reverse[k]:v for k,v in record[field].items()}
        mechanism=record.get('mechanism',{})
        for field in ('parent_component_id','child_component_id'):
            if field in mechanism:mechanism[field]=reverse[mechanism[field]]
        if 'free_joints' in mechanism:mechanism['free_joints']={reverse[k]:v for k,v in mechanism['free_joints'].items()}
        return dict(record,ready=True,registry_content_key=entry['content_key'],registry_namespace=namespace,registry_alias=alias,registry_component_aliases=mapping,
                    registry_components={local:asset['components'][canonical] for local,canonical in mapping.items()})

    def scene_library(self,namespace,aliases):
        """Existing scene_init accepts the result without dataset-specific code."""
        result={}
        for local_root,binding in aliases.items():
            # Dataset-local grouping and canonical asset identity may differ.
            alias=binding.get('alias',local_root) if 'components' in binding else local_root
            component_map=binding['components'] if 'components' in binding else binding
            record=self.resolve(namespace,alias,component_map)
            if not record['ready']:raise LookupError('Explicit physical asset request is unresolved: '+namespace+':'+alias)
            result[local_root]=record
        return result

    def scene_inputs(self,namespace,aliases):
        """Common metric meshes, collisions and native models for any adapter."""
        from agent_retarget.retarget.physics_scene import collision_asset,ScenePhysics
        library=self.scene_library(namespace,aliases);meshes={};collisions={}
        for record in library.values():
            for oid,source in record['registry_components'].items():
                mesh=normalize_mesh(source['path'],self.root/'normalized_geometry',source['units_to_m'])
                if oid in meshes and meshes[oid]!=mesh:raise ValueError('Component has multiple geometry providers: '+oid)
                meshes[oid]=mesh
                if record.get('model_path'):collisions[oid]=[]
                elif record.get('collision_components'):
                    parts=record['collision_components'][oid]
                    for part in parts:
                        if digest(part['path'])!=part['sha256']:
                            raise ValueError('Registered collision component changed: '+oid)
                    collisions[oid]=[Path(part['path']) for part in parts]
                else:
                    collision,proof=collision_input(mesh,self.root/'collision_inputs')
                    cache,info=collision_asset(collision,self.root/'collision_assets',ScenePhysics())
                    collisions[oid]=[cache/(str(i)+'.obj') for i in range(info['hulls'])]
        return library,meshes,collisions

    def resolve_geometry(self,components,*,kind=None):
        """Find a previously built model across dataset namespaces by identity.

        Exact metric source geometry only. Similar names, category labels and
        approximate shapes never authorize reusing a mechanical connection.
        Multiple physical variants require an explicit versioned alias.
        """
        def signature(source):return (source['sha256'],float(source.get('units_to_m',1.)))
        for oid,s in components.items():
            if digest(s['path'])!=s['sha256']:raise ValueError('Incoming source geometry changed: '+oid)
        desired=sorted(signature(s) for s in components.values())
        index_path=self.root/'INDEX.json'
        if not index_path.exists():return dict(ready=False,reason='No registered geometry matches',candidates=[])
        index=json.loads(index_path.read_text());matches={}
        for name,entry in index['aliases'].items():
            key=entry['content_key']
            if key in matches:continue
            asset=json.loads((self.root/'objects'/key/'ASSET.json').read_text())
            if kind is not None and asset['record']['kind']!=kind:continue
            if sorted(signature(s) for s in asset['components'].values())==desired:
                matches[key]=(name,asset)
        if len(matches)!=1:return dict(ready=False,reason='No registered geometry matches' if not matches else 'Multiple physical variants; choose a versioned alias',candidates=list(matches))
        name,asset=next(iter(matches.values()));binding={}
        for oid,s in components.items():
            names=[n for n,c in asset['components'].items() if signature(c)==signature(s)]
            if len(names)!=1:return dict(ready=False,reason='Identical component meshes need an explicit one-to-one binding',candidates=list(matches))
            binding[oid]=names[0]
        namespace,alias=name.split(':',1)
        return self.resolve(namespace,alias,binding)


def rigid_asset(folder,object_id,mesh,collisions,*,density=1000.,evidence=None):
    """Common passive rigid-object factory, shared by all mesh datasets."""
    import xml.etree.ElementTree as ET
    from .mechanisms import add_component
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    root=ET.Element('mujoco',model=object_id);ET.SubElement(root,'compiler',angle='radian')
    assets=ET.SubElement(root,'asset');world=ET.SubElement(root,'worldbody')
    body,inertia=add_component(assets,world,'base',mesh,collisions,density=density)
    ET.SubElement(body,'freejoint',name='root_free')
    model=folder/'asset.xml';ET.ElementTree(root).write(model,encoding='unicode')
    return dict(kind='rigid',component_ids=[object_id],model_path=str(model),model_sha256=digest(model),
        body_mapping={object_id:'base'},root_component_id=object_id,actuated=False,
        build_parameters=dict(density_kg_m3=density,inertia_method=inertia['inertia'],measured_mass=False),
        evidence=evidence or 'Original geometry, shared passive factory',functional_scope='Rigid motion/contact only')
