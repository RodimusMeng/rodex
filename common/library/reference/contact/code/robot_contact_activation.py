"""Install the existing native hand-contact policy during physical scene construction."""
import xml.etree.ElementTree as ET


def install(spec):
    from agent_retarget.retarget.physics_scene import apply_contacts,ScenePhysics
    tree=ET.fromstring(spec.to_xml())
    # The temporary tree is a policy calculator, not a scene rewrite: retain
    # actual non-robot material/support/multipart constraints unchanged.
    for eq in list(tree.findall('equality')):tree.remove(eq)
    policy=apply_contacts(tree,ScenePhysics());changes=[]
    for node in tree.findall('.//geom'):
        name=node.get('name','')
        if not name.startswith('collision_hand_'):continue
        g=spec.geom(name)
        before=dict(contype=int(g.contype),conaffinity=int(g.conaffinity),condim=int(g.condim),friction=list(g.friction),margin=float(g.margin),gap=float(g.gap),solref=list(g.solref))
        for k in ('contype','conaffinity','condim'):setattr(g,k,int(node.get(k)))
        for k in ('margin','gap'):setattr(g,k,float(node.get(k)))
        for k in ('friction','solref'):setattr(g,k,[float(v)for v in node.get(k).split()])
        changes.append(dict(name=name,before=before,after={k:node.get(k)for k in ('contype','conaffinity','condim','friction','margin','gap','solref')}))
    if not changes:raise ValueError('Robot-only template has no named hand collision geometry')
    existing={frozenset((x.bodyname1,x.bodyname2))for x in spec.excludes}
    for a,b in policy['excluded_adjacent_robot_body_pairs']:
        if frozenset((a,b))not in existing:
            spec.add_exclude(bodyname1=a,bodyname2=b);existing.add(frozenset((a,b)))
    return dict(policy=policy,hand_changes=changes,scope='Original ScenePhysics hand policy and adjacent collision-body exclusions; non-hand geometry/material/constraints unchanged; no task-specific tuning')


def audit(model):
    names={g:model.geom(g).name for g in range(model.ngeom)if(model.geom(g).name or'').startswith('collision_hand_')}
    paired=set(map(int,model.pair_geom1))|set(map(int,model.pair_geom2))
    disabled=[name for g,name in names.items()if not(model.geom_contype[g]or model.geom_conaffinity[g])and g not in paired]
    return dict(hand_geometry_count=len(names),hand_geometries_without_masks_or_explicit_pairs=disabled,hand_contacts_configured=bool(names)and not disabled,explicit_pair_count=int(model.npair),note='Configuration audit only; geometric reachability and actual load transfer still require checks')
