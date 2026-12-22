"""Find payload-scale side openings in the installed collision shell of an upright holder."""
import re

import mujoco as mj
import numpy as np


def collider_ids(model, body):
    explicit = set(model.pair_geom1) | set(model.pair_geom2)
    return [i for i in range(model.ngeom) if model.geom_bodyid[i] == body and
            (model.geom_contype[i] or model.geom_conaffinity[i] or i in explicit)]


def local_bounds(model, data, body, geoms):
    rotation = data.xmat[body].reshape(3,3)
    signs = np.array(np.meshgrid(*[[-1.,1.]]*3)).reshape(3,-1).T
    corners = [
        ((model.geom_aabb[i,:3] + signs*model.geom_aabb[i,3:]) @
         data.geom_xmat[i].reshape(3,3).T + data.geom_xpos[i] - data.xpos[body]) @ rotation
        for i in geoms
    ]
    points = np.concatenate(corners)
    return points.min(axis=0), points.max(axis=0)


def wall_sections(model, data, holder, payload):
    geoms = collider_ids(model, holder)
    partner = collider_ids(model, payload)
    if not geoms or not partner:
        return None
    low, high = local_bounds(model, data, holder, geoms)
    p_low, p_high = local_bounds(model, data, payload, partner)
    rotation = data.xmat[holder].reshape(3,3)
    gravity = rotation.T @ model.opt.gravity
    axis = int(np.argmax(np.abs(gravity)))
    # This method is for a supported upright cup, not an inclined or slotted holder.
    if abs(gravity[axis]) < .95*np.linalg.norm(gravity) or not gravity[axis]:
        return None
    a,b = [i for i in range(3) if i != axis]
    if min(high-low) <= 0:
        return None
    n = 144
    steps = np.arange(n)*2*np.pi/n
    directions = (np.cos(steps)[:,None]*rotation[:,a] + np.sin(steps)[:,None]*rotation[:,b])
    # Escape can be edge-on. Use the payload's smallest actual extent, not
    # the width of its widest tool head when passing through the top.
    footprint = float(np.min(p_high-p_low))
    if not footprint:
        return None
    rows = []
    for fraction in (.16,.28,.40,.54,.68,.80):
        center = (low+high)/2
        for direction in (a,b):
            if abs(center[direction]) <= .25*(high-low)[direction]:
                center[direction]=0.0
        center[axis] = low[axis]+fraction*(high[axis]-low[axis]) if gravity[axis]<0 else high[axis]-fraction*(high[axis]-low[axis])
        origin = data.xpos[holder] + rotation @ center
        first_hits = []
        for ray in directions:
            distances = []
            for i in geoms:
                kind = model.geom_type[i]
                if kind == mj.mjtGeom.mjGEOM_MESH:
                    distance = mj.mj_rayMesh(model,data,i,origin,ray)
                else:
                    distance = mj.mju_rayGeom(data.geom_xpos[i],data.geom_xmat[i],model.geom_size[i],origin,ray,kind)
                if distance >= 0:
                    distances.append(distance)
            first_hits.append(min(distances,default=None))
        hits = [value for value in first_hits if value is not None]
        if not hits:
            # An entirely open section has neither an inside nor a circumference
            # estimate. Report it as measurement, rather than inventing a width.
            rows.append(dict(section_local_m=center.tolist(), fraction=fraction, rays_without_wall=n,
                             open_sector_deg=360.0, gap_chord_m=None))
            continue
        start = next(i for i,value in enumerate(first_hits) if value is not None)
        best = run = 0
        direction = 0
        for step in range(1,n):
            if first_hits[(start+step)%n] is None:
                run += 1
                if run > best:
                    best = run
                    direction = (start+step-(run-1)/2)%n
            else:
                run = 0
        gap = 2*float(np.median(hits))*np.sin(min(best,np.floor(n/2))*np.pi/n)
        rows.append(dict(section_local_m=center.tolist(), fraction=fraction, rays_without_wall=n-len(hits),
                         open_sector_deg=float(best*360/n), gap_direction_deg=float(direction*360/n),
                         gap_chord_m=float(gap)))
    large = [row for row in rows if row['gap_chord_m'] is not None and row['gap_chord_m'] >= footprint]
    # Demand two payload-sized sections, so a rim bevel or tiny seam cannot
    # create a scenario-level blocker.
    return dict(holder=model.body(holder).name, payload=model.body(payload).name, local_axis=axis,
                compiled_holder_geoms=[model.geom(i).name for i in geoms],
                payload_cross_section_m=footprint, radial_samples=n, sections=rows,
                payload_sized_sidewall_gap=len(large)>=2)


def check(operation, model, prepared, members):
    """Use only explicit observed mouth relations for simple deep tool holders."""
    from agent_retarget.retarget.execution import restore_integration_state

    entities = {row['id']:row for row in operation.card['entities']}
    bodies = {uid:rows[0]['body_id'] for uid,rows in members.items() if len(rows)==1}
    pairs = {}
    for relation in (operation.card.get('scene_setup') or {}).get('relations', ()):
        holder, payload = relation['reference'], relation['subject']
        entity = entities.get(holder)
        if entity is None:
            continue
        name = entity['name']
        if (relation['kind'] not in ('opening','containment') or
                relation['requirement']['authority'] != 'observed' or
                {'receiver','support'} - set(entity['roles']) or
                not re.search(r'\b(cup|tumbler|beaker)\b|杯', name, re.I) or
                holder not in bodies or payload not in bodies):
            continue
        pairs.setdefault((holder,payload),relation)
    if not pairs:
        return []
    with np.load(prepared/'INITIALIZATION.npz', allow_pickle=False) as reset:
        data = restore_integration_state(model, reset['episode_initial_state'])
    # Restoring the integration vector leaves derived positions to be computed.
    mj.mj_forward(model,data)
    measurements = []
    for (holder,payload),relation in pairs.items():
        measured = wall_sections(model,data,bodies[holder],bodies[payload])
        if measured is not None:
            measurements.append(dict(entity=holder,reference_object=payload,relation_id=relation['id'],
                source_frames=relation['requirement']['frames'],source_statement=relation['requirement']['statement'],
                **measured))
    return measurements
