"""Shape a functional author request from the current source card and delivered evidence."""
import json
import re

SCHEMA = "dex-prelude-component-work-order-v1"
FUNCTIONAL_SCHEMA = "dex-prelude-component-work-order-v2"

METHODS = {
    'opening': ('open-vessel',
        'With the named counterpart check entry/exit through the open mouth, and support in the released pose. Check enabled collision at multiple heights and azimuths. Preserve rigid working surfaces and the open mouth. Check actual independently manipulated rigid pieces where present. Keep the published visual mesh and source local frame for collision-only patches.'),
    'containment': ('open-container-payload',
        'Check passage and seating of the named rigid tool or workpiece. Leave untracked contents to source semantics. Preserve genuinely open collision cavities and complete wall coverage.'),
    'support': ('support-and-spacers',
        'Use the supported part at its observed pose. Place the top at the bearing face, and measure the base datum only if raised. Use the existing plane or a fixed box covering the bearing patch with exit clearance. Width and depth are free within those functional limits. Use the host support primitive, and check named contact and passive load.'),
    'height_difference': ('support-and-spacers',
        'Use the supported part at its observed pose. Place the top at the bearing face, and measure the base datum only if raised. Use the existing plane or a fixed box covering the bearing patch with exit clearance. Width and depth are free within those functional limits. Use the host support primitive, and check named contact and passive load.'),
    'alignment': ('spatial-foundations',
        'Locate the actual functional face or axis in the counterpart frame. Record local axes, units and a witnessed approach pose, then test the required relative motion.'),
    'attachment': ('nested-assembly',
        'Use a joint work order when directly mating parts must be authored together. Bind each member frame and use positive contact plus a clearance/release counterexample appropriate to the source.'),
    'clearance': ('inspect-compiled-scene',
        'Check the actual task-side path on enabled collision solids using the named counterpart. Keep adjacent material and avoid inventing tighter whole-surface tolerances.'),
    'initial_placement': ('source-object-reset',
        'Record the observed pose and support. Check both the source and settled states in the exact compiled assembly when the interface has a physical initial role.'),
}

def method_hints(relations, parts=(), subjects=()):
    hints = {}
    terms = ' '.join([
        *subjects,
        *(row.get('task_effect', '') for row in relations),
        *(' '.join(str(row.get(key, '')) for key in ('name', 'role', 'mobility')) for row in parts),
    ])
    port = re.search(r'\b(plug|usb|connector|prongs|electrical)\b|插头|插孔|插座', terms, re.I)
    rack = re.search(r'\b(rack|nested|tier|perforated\s+rail)\b|试管架|叠放', terms, re.I)
    vessel_ends = re.search(
        r'\b(tubes?|vials?|microtubes?|test tubes?|vessel wall|closed end)\b|试管|封底', terms, re.I)
    mechanism = any(row.get('mobility') in {
        'hinge', 'slider', 'rotation', 'translation', 'revolute', 'prismatic', 'articulated'
    } for row in parts)
    mechanism = mechanism or re.search(r'\b(hinge|drawer|sliding|slider|latch)\b|滑轨|铰链|抽屉', terms, re.I)
    detach = re.search(r'\b(removable|detachable|pen cap)\b|笔帽|卡扣', terms, re.I)
    if port:
        hints['plug-and-port'] = (
            'Locate the actual port from source image and metric counterpart. Test from outside through the mouth to the observed seat, '
            'and withdrawal when required. Preserve shoulder and any real blind stop. Extra travel beyond the observed seat is diagnostic. '
            'Bind any visible lead to its own connector, with hidden constraints recorded as unknown.')
    if rack:
        hints['layered-tool-rack'] = (
            'Check each occupied bore at the observed initial and return poses. Identify the bearing layer in each pose, '
            'and test each required insertion and withdrawal with the actual counterpart and the installed collider budget.')
    if vessel_ends:
        hints['open-vessel'] = (
            'Before dispatch, compare the two ends of the released metric mesh and the calibrated source pose for each vessel separately. '
            'Send a witnessed working mouth, opposite end, and required tilt or transfer frame. '
            'In the same author run check the compiled collision at centre and off-axis from both ends, as well as lateral wall continuity. '
            'A rack bore, the vessel lumen, and the closed distal seat are separate checks. Preserve the shown end orientation; '
            'if camera and metric evidence cannot disambiguate it, say so without flipping the asset.')
    if mechanism:
        hints['axis-and-slide'] = (
            'Bind parent and child link IDs, pivot or rail axis, rest state and source range. Limit hard dimensions to the working interfaces. '
            'For any observed linkage test its input and resulting movement together. Record uncertain hidden mechanisms as assumptions.')
    linkage = re.search(r'\b(button|release|lever|latch)\b|按钮|锁扣', terms, re.I)
    closure = re.search(r'\b(door|lid|latch)\b|炉门|门闩', terms, re.I)
    if linkage and closure:
        hints['mechanism-linkage'] = (
            'Use the source sequence to define initiating input and resulting motion. Test both on the installed assembly '
            'where the causal link is evidenced. Keep unknown stroke or hidden linkage as an explicit assumption.')
    if detach and not port:
        hints['detachable-fit'] = (
            'Use one order for both mating faces. On the installed pair check stable initial seating and the source-directed separation or recapture required by the task.')
    for row in relations:
        kind = row.get('kind')
        if kind == 'opening' and (port or rack or mechanism or detach):
            continue
        if kind in METHODS:
            name, action = METHODS[kind]
            hints.setdefault(name, action)
    return [dict(skill='prelude:'+name, application=action) for name,action in hints.items()]

def _unique(rows, key):
    return list({key(row):row for row in rows}.values())



def _relations(operation):
    return [
        {"subject": row["subject"], "counterpart": row["reference"],
         "task_effect": row["requirement"]["statement"],
         "source_authority": row["requirement"].get("authority"),
         "frames": row["requirement"].get("frames", []), "verify": row["check"]}
        for row in (operation.get("scene_context") or {}).get("relations", ())
    ]


def order(source_card, operation, *, source_view, scale_context=None, preserved=(), parent=None,
          functional=False, counterparts=(), additional_members=()):
    if not source_card or not source_card.get("sha256"):
        raise ValueError("Bind the actual source task card to the author order.")
    entity = operation["entity"]
    scale_context = scale_context or {}
    exact = [{"object_id": row["object_id"], "dimensions_m": row["extents_m"],
              "authority": row["authority"]}
             for row in scale_context.get("known_mesh_extents", ())]
    calibrated_measurements = dict(
        scale_status=scale_context.get("metric_scale_status", "Use metric released mesh/parts where available."),
        anchor_dimensions_m=exact, limitations=scale_context.get("limitations"))
    result = dict(
        schema=SCHEMA, source_card=source_card, entity_id=entity["id"],
        phase_ids=[phase["id"] for phase in operation.get("phases", ())],
        observed_source_view=source_view,
        task_effect=(entity.get("participation") or {}).get("statement", entity["name"]),
        interfaces=_relations(operation), protected_members=list(preserved), parent=parent,
        dimensions=calibrated_measurements,
        scope="USDCraft owns asset authorship. The host owns placement, installed functional checks and the kinematic handoff.",
        author_guidance=(
            "Use the simplest asset satisfying the physical relationships. Preserve unrelated authored geometry and source axes. "
            "Treat unmeasured size as an estimate. A rigid fit still needs a metric anchor or an explicitly measured range. "
            "Use tight dimensions only when a source-supported interface needs them. "
            "Keep uncertain hidden construction as an engineering assumption. "
            "Reuse the existing signed model for a localized patch when a parent has been supplied."),
        acceptance=(
            "Check the actual compiled link, collision and relevant supported pose. The host binds the active MuJoCo model, "
            "source phase, frame and initialization. Device appearance by itself is not evidence of load, motion or containment."))


    if not functional:
        return result
    from agent_retarget.scene_init.dexagent.collision_budget import MAX_LOCAL_GEOMS, REACH_M

    result['compiled_contact_geometry'] = dict(
        neighborhood_radius_m=REACH_M, max_active_geoms=MAX_LOCAL_GEOMS,
        check=('At the installed source reset, count nearby enabled collider bounding spheres, '
               'including the named counterpart. Prefer a few native primitives or convex surfaces '
               'for the demonstrated bearing and clearance. Keep the opening or working edge and '
               'avoid per-triangle or tetrahedron collision pieces. This is a runtime complexity '
               'budget, not a tighter dimensional requirement.'))
    members = (operation, *additional_members)
    relevant_parts = _unique([p for member in members for p in member.get('parts', ())], lambda row:row['id'])
    relevant_effects = _unique([e for member in members for e in member.get('effects', ())], lambda row:row['id'])
    relevant_sites = _unique([site for member in members for site in member.get('attachment_sites', ())], lambda row:row['id'])
    relation_rows = _unique([row for member in members for row in (member.get('scene_context') or {}).get('relations',())],
                            lambda row:row['id'])
    relations = [dict(id=row['id'],kind=row['kind'],subject=row['subject'],counterpart=row['reference'],
        task_effect=row['requirement']['statement'],source_authority=row['requirement'].get('authority'),
        frames=row['requirement'].get('frames',[]), source_basis=row['requirement'].get('basis'),
        phase_ids=row['phase_ids'], verify=row['check'], if_unresolved=row.get('if_unresolved'))
        for row in relation_rows]
    result.update(schema=FUNCTIONAL_SCHEMA, owned_members=[member['entity']['id'] for member in members],
        interfaces=relations, interaction_counterparts=list(counterparts),
        required_effects=[{k:row[k] for k in ('id','entity_ids','part_ids','required_state','visible_outcome','verification')
                           if k in row} for row in relevant_effects],
        working_parts=[{k:row[k] for k in ('id','entity_id','name','role','mobility','observed_motion_or_fixed_relation',
            'required_geometry','required_movement_and_clearance','check_on_compiled_asset','unresolved_parameters')
                        if k in row} for row in relevant_parts],
        connection_sites=relevant_sites, test_methods=method_hints(
            relations, relevant_parts, (member['entity']['name'] for member in members)),
        work_order_boundary='Use observations, asset geometry and metric witnesses for function. Preserve unknowns. '
            'Where visual and collision representations differ, test the collision geometry actually exported. '
            'Preserve source registration and unrelated dependencies. The host checks final assembly.')
    if not (result['interfaces'] or result['working_parts'] or result['required_effects']):
        result['evidence_gap'] = 'The source establishes no specific interface. Preserve observed shape and state without adding hidden mechanisms.'
    return result


def author_text(work_order):
    if work_order.get("schema") not in (SCHEMA, FUNCTIONAL_SCHEMA):
        raise ValueError("Unknown functional author order.")
    return json.dumps(work_order, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
