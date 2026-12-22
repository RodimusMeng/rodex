"""Discover qualified physical parts by exact source identity; never inherit destination acceptance."""
from agent_retarget.site_config import ROOT as _rodex_root
from pathlib import Path
from hashlib import sha256
import json
from functools import lru_cache

from .prelude_delivery import bind, read

CATALOGUE = Path(__file__).resolve().parents[3] / 'library/prelude_methods/references/verified-components.json'
SHARED = (_rodex_root / 'library/prelude-assets/verified-components.json')

def component_hashes(row):
    return row.get('component_mesh_sha256') or {row['object_id']:row['source_mesh_sha256']}

def reuse_id(row):
    ref=row.get('native_model') or row.get('topology') or row.get('collider_artifact')
    return sha256(json.dumps([row['object_id'],component_hashes(row),ref['sha256']],sort_keys=True).encode()).hexdigest()[:24]

@lru_cache(maxsize=1)
def _preferred():
    # A frozen default per component group. Exact matches, provenance and
    # the current owner's chosen topology always take precedence.
    path = CATALOGUE.with_name('asset-preferences.json')
    return json.loads(path.read_bytes()) if path.is_file() else {}


def exact_components(meshes):
    catalogue=SHARED if SHARED.is_file() else CATALOGUE
    if not catalogue.is_file():return []
    packet=read(bind(catalogue))
    if packet['schema']!='prelude-verified-components-v1':raise ValueError('Unknown Prelude component catalogue')
    hashes={}; result=[]
    for row in packet['components']:
        expected=component_hashes(row)
        if not set(expected).issubset(meshes):continue
        for uid in expected:
            if uid not in hashes:hashes[uid]=bind(meshes[uid])['sha256']
        if all(hashes[uid]==h for uid,h in expected.items()):
            result.append(dict(row,reuse_asset_id=reuse_id(row),reuse_action='reuse_verified_scene_asset' if row['kind'] in ('native_asset','native_collision_only') else 'use as a measured collision reference'))
    preferred = _preferred()
    result.sort(key=lambda r: r['reuse_asset_id'] != preferred.get(r['object_id']))
    return result


def _relation(row, *, destination=False):
    """Keep a relation's own wording and authority, including pre-card formats."""
    raw = row.get('requirement')
    claim = raw if isinstance(raw, dict) else {}
    text = raw if isinstance(raw, str) else claim.get('statement')
    result = dict(id=row['id'], subject=row['subject'], reference=row['reference'],
                  kind=row.get('kind'), requirement=text or row.get('required_state') or row.get('description'))
    if claim.get('authority'):
        result['authority'] = claim['authority']
    if destination:
        if 'frames' in claim:
            result['frames'] = claim['frames']
        for key in ('phase_ids', 'check', 'if_unresolved'):
            if key in row:
                result[key] = row[key]
    return result


def _compact_requirements(card, members, *, destination=False):
    setup=card.get('scene_setup',{})
    members=set(members)
    relations=[_relation(r, destination=destination)
               for r in setup.get('relations',()) if members.intersection((r.get('subject'),r.get('reference')))]
    sites=[{k:v for k,v in r.items() if k in ('id','subject','reference','subject_site','reference_site','subject_region','reference_region','name','collision_required','role','relation','check')}
           for r in setup.get('attachment_sites',()) if members.intersection((r.get('subject'),r.get('reference')))]
    parts=[dict(id=r['id'],name=r.get('name'),entity_id=r.get('entity_id'),geometry=r.get('required_geometry'),check=r.get('check_on_compiled_asset'))
           for r in card.get('parts',()) if r.get('entity_id') in members]
    return dict(parts=parts,attachment_sites=sites,relations=relations)


def _evidence_summary(ref, entry, source, verdict, card):
    """Only summarize a donor's own evidence. Never use it as a current-scene pass."""
    obj = entry['object_id']
    relations = entry.get('relations') or entry.get('relation_ids', [])
    frames = entry.get('frames') or entry.get('source_frames', [])
    result = dict(receipt=ref, object_id=obj, relation_ids=relations, source_frames=frames,
                  measured_checks=[])
    try:
        if entry.get('kind') == 'owner_workbench_diagnostic':
            result['scope'] = 'diagnostic_only'
            return result
        if entry.get('kind') == 'visible_noninteracting_scene_neighbor':
            result['scope'] = 'visible_neighbor_only'
            return result
        from .prelude_functional_verifier import SCHEMA, TASK_INPUTS, measured_output
        if entry.get('schema') == SCHEMA:
            relations, frames = entry['relations'], entry['frames']
            if not isinstance(relations, list) or not isinstance(frames, list) or not relations or not frames:
                raise ValueError('Invalid donor scope')
            compiled = entry['compiled']
            if (entry['source_card'] != source or entry['source'] != verdict['source']
                    or compiled['task_card.json']['sha256'] != source['sha256']
                    or any(compiled[k]['sha256'] != verdict['compiled'][k]['sha256'] for k in TASK_INPUTS)):
                raise ValueError('Mismatched donor evidence')
            known = {r['id'] for r in card['scene_setup']['relations']
                     if obj in (r['subject'], r['reference'])
                     and r['requirement']['authority'] in ('observed','inferred')}
            if not set(relations) <= known:
                raise ValueError('Unknown donor relation')
            checks = measured_output(entry['execution']['measurements'], obj, relations, frames)
        elif not entry.get('execution'):
            # Legacy signed receipts can carry inline checks instead of a sealed job.
            checks = entry.get('checks') or entry.get('measurements')
            if not isinstance(checks, list) or not checks:
                raise ValueError('No inline checks')
            if entry.get('source_card', source) != source:
                raise ValueError('Mismatched legacy source')
        else:
            raise ValueError('Unknown workbench receipt')
        summary = [{k:row[k] for k in ('relation_id','frame','status')} for row in checks]
        if any(row['status'] not in ('pass','fail','unresolved')
               or not isinstance(row['relation_id'],str) or type(row['frame']) is not int
               or (relations and row['relation_id'] not in relations)
               or (frames and row['frame'] not in frames) for row in summary):
            raise ValueError('Invalid check declaration')
        result['measured_checks'] = summary
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        # A broken optional archive is neither a reason to block work nor a pass.
        result['scope'] = 'evidence_unavailable'
    return result


@lru_cache(maxsize=64)
def donor_scope(path, sha, members):
    """Exact source requirements and signed evidence references, not inherited qualification."""
    try:
        accepted=read(dict(path=path,sha256=sha));source=accepted.get('source_card')
        if not source:return dict(status='source_scope_unavailable')
        packet=read(source);card=packet.get('card',packet)
        verdict_ref=accepted.get('verdict')
        verdict=read(verdict_ref) if verdict_ref else accepted
        evidence=[]
        for ref in verdict.get('evidence',()):
            try:
                entry=read(ref)
                if entry.get('object_id') in members:
                    evidence.append(_evidence_summary(ref, entry, source, verdict, card))
            except (OSError,ValueError,KeyError,TypeError,AttributeError):continue
        return dict(status='donor_scope_only',source_card=source,verdict=verdict_ref,
                    requirements=_compact_requirements(card,members),measured_evidence=evidence)
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return dict(status='source_scope_unavailable')


def component_scope(row, current_card=None):
    members=tuple(sorted(row.get('component_ids') or component_hashes(row)))
    ref=row['verified_scene']
    out=dict(donor=donor_scope(ref['path'],ref['sha256'],members),
             scope='Donor requirements and actual evidence belong to that task. Verify destination material contacts, support, clearance and poses; a mesh or donor signoff does not qualify new functions.')
    if current_card:
        dest=_compact_requirements(current_card,members,destination=True);out['destination']=dest
        donor=out['donor'].get('requirements',{})
        known={(x.get('subject'),x.get('reference'),x.get('id')) for x in donor.get('attachment_sites',()) if x.get('collision_required')}
        out['new_or_unverified_collision_sites']=[x for x in dest['attachment_sites'] if x.get('collision_required') and (x.get('subject'),x.get('reference'),x.get('id')) not in known]
    return out


def entry_components(rows, card=None):
    """One view for the entry prompt. Full paths and per-asset detail stay in query_scene_assets."""
    seen = {}
    visible = []
    for row in rows:
        # donor_scope is cached. Build the prompt without modifying the cached result.
        entry = dict(row)
        for key in ('native_model','verified_scene'):
            if entry.get(key):
                entry[key+'_sha256'] = entry.pop(key)['sha256']
        scope = dict(row['functional_scope'])
        # Preserve component-specific scope and one common warning for the list.
        if visible:
            scope.pop('scope',None)
        else:
            scope['scope'] = 'All donor checks are historical. Verify local material contact, support, clearance and GT.'
        donor = dict(scope['donor'])
        # The verified_scene digest already binds the source card and verdict.
        # Detailed asset queries still return the complete original references.
        if entry.get('verified_scene_sha256'):
            donor.pop('source_card',None)
            donor.pop('verdict',None)
        if donor.get('measured_evidence'):
            summaries = []
            for record in donor['measured_evidence']:
                item = dict(record)
                item['receipt_sha256'] = item.pop('receipt')['sha256']
                summaries.append(item)
            donor['measured_evidence'] = summaries
        scope['donor'] = donor
        if card and 'destination' in scope:
            dest = dict(scope['destination'])
            dest['relation_ids'] = [r['id'] for r in dest.pop('relations')]
            sites = scope['new_or_unverified_collision_sites']
            # The contact descriptions are already present on these exact sites.
            ids = [s.get('id') for s in dest['attachment_sites']]
            if not sites:
                del scope['new_or_unverified_collision_sites']
            elif all(isinstance(k,str) and k for k in ids) and len(set(ids)) == len(ids):
                scope['new_or_unverified_collision_site_ids'] = [s['id'] for s in sites]
                del scope['new_or_unverified_collision_sites']
            key = json.dumps(dest, sort_keys=True, separators=(',',':'))
            if key in seen and seen[key] != row['reuse_asset_id']:
                dest = dict(same_parts_and_sites_as=seen[key], relation_ids=dest['relation_ids'])
            else:
                seen[key] = row['reuse_asset_id']
            scope['destination'] = dest
        entry['functional_scope'] = scope
        visible.append(entry)
    return visible


def scene_entry(rows, card):
    # Include context-only supports and obstacles even when no reusable asset matched.
    context = {}
    if card:
        relations = card.get('scene_setup',{}).get('relations',())
        if relations:
            context['source_scene_relations'] = [_relation(r,destination=True) for r in relations]
    if rows:
        context['qualified_source_components'] = entry_components(rows,card)
    return context


def _installed_digest(row):
    ref = row.get('native_model')
    if ref:
        return ref['sha256']
    if row['kind'] == 'native_asset':
        # Early signed physical assets pin the model through their topology.
        # Keep the original reuse ID for historical callers.
        try:
            return read(row['topology'])[row['object_id']]['model_sha256']
        except (OSError, ValueError, KeyError):
            return None
    return None


def public_components(meshes, *, per_group=1, current_card=None, installed=None, scene_handle=None, draft=False, query=None):
    installed = installed or {}
    groups={}
    for row in exact_components(meshes):
        groups.setdefault(row['object_id'],[]).append(row)
    result=[]
    for uid,rows in groups.items():
        # Existing qualified mechanism and rigid-repair variants are visible
        # separately. Do not treat another scene's signoff as this scene's.
        active = installed.get(uid)
        if active:
            rows.sort(key=lambda r: _installed_digest(r) != active)
        explicit = (query or '').strip().casefold()
        show_all = per_group is None or bool(explicit and any(
            explicit in {uid.casefold(), str(r.get('family') or '').casefold(), r['reuse_asset_id'],
                         *(k.casefold() for k in component_hashes(r))} for r in rows))
        for i,row in enumerate(rows if show_all else rows[:per_group]):
            out={k:row[k] for k in ('object_id','family','kind','component_ids','reuse_asset_id','source_case','scope') if k in row}
            out.update(verified_scene=row.get('verified_scene'),native_model=row.get('native_model'),
                       functional_scope=component_scope(row,current_card))
            if active and _installed_digest(row) == active:
                out['already_installed'] = True
            elif not draft and row['kind'] in ('native_asset','native_collision_only'):
                out['reuse_call']={'tool':'reuse_verified_scene_asset','arguments':{
                   'reuse_asset_id':row['reuse_asset_id'],'scene_handle':scene_handle or '<choose installed parent>',
                   'reason':'Exact source-local qualified component; adapt and verify this scene'}}
            if i==0 and not show_all and len(rows)>per_group:
                out['other_variants']=len(rows)-per_group
                out['discover_all']={'tool':'query_scene_assets','arguments':{'query':uid}}
            if draft:
                out.pop('discover_all', None)
            result.append(out)
    return result

def native_candidate(row,source,group,*,retained_inertials=None):
    from agent_retarget.scene_init.assets import component_groups
    groups=component_groups(source.context,source.motion['object_ids'])
    parts=groups.get(group)
    expected=component_hashes(row)
    if row['kind'] not in ('native_asset','native_collision_only') or row['object_id']!=group or parts is None or set(parts)!=set(expected):
        raise ValueError('Stored native component does not match the complete destination source group.')
    if any(uid not in source.meshes or bind(source.meshes[uid])['sha256']!=h for uid,h in expected.items()):
        raise ValueError('Source-local native asset needs the exact released component geometry.')
    read(row['verified_scene'])
    candidate=read(row['topology'])[group]
    if (set(candidate['component_ids'])!=set(parts) or candidate['root_component_id'] not in parts
        or candidate['kind']!='native_mechanism' or set(candidate['body_mapping'])!=set(parts)):
        raise ValueError('Stored native model has a different complete component binding.')
    deps={**candidate['evidence']['native']['input_sha256'],candidate['model_path']:candidate['model_sha256']}
    for path,wanted in deps.items():
        if bind(path)['sha256']!=wanted:raise ValueError('Stored asset dependency changed: '+path)
    if row['kind']=='native_collision_only':
        if (not retained_inertials or set(retained_inertials.get('source_members',()))!=set(parts)
                or len(parts)!=1 or candidate.get('mechanism',{}).get('kind')!='native_passive'
                or candidate.get('source_frame_registration')):
            raise ValueError('Collision template needs this scene’s own exact rigid source member/inertia.')
        # Inertia is a property of the destination baseline, not the donor's model.
        read(retained_inertials['bindings'])
        if bind(retained_inertials['model']['path'])!=retained_inertials['model']:
            raise ValueError('Destination inertia model changed')
        candidate=dict(candidate,retained_inertials=retained_inertials)
    return candidate

def scene_components(work, card, query=None):
    from .prelude_delivery import read, bind
    # Never choose a parent when several revisions are available.
    handle = next(iter(work.scenes)) if len(work.scenes)==1 else None
    installed = {}
    if handle:
        row=work.scenes[handle]
        revision=read(dict(path=row['revision'],sha256=row['sha256']))
        if revision.get('handoff'):
            handoff=read(bind(revision['handoff']))
            manifest=Path(handoff['prepared'])/'ASSETS.json'
            sha=handoff.get('input_sha256',{}).get(str(manifest))
            if sha:
                assets=read(dict(path=str(manifest),sha256=sha))
                installed={k:v.get('source_model_sha256') for k,v in assets.items() if isinstance(v,dict)}
    return public_components(work.source.meshes,current_card=card,installed=installed,
                             scene_handle=handle,query=query)


def _register_at_source(candidate, uid, parts, source):
    # Same start transform, joint seed and passive importer as prepare_scene.
    # Never edit a source pose or a tolerance to make an asset fit.
    if len(parts)<2:
        return
    import mujoco
    from agent_retarget.scene_init.assets import import_mechanism
    from agent_retarget.scene_init.mechanisms import initial_joint_positions
    from agent_retarget.scene_init.pipeline import transform_source
    from agent_retarget.scene_init.source_frame_registration import source_frame_bindings
    ids=list(map(str,source.motion['object_ids']))
    _,poses=transform_source(source.motion)
    target={k:poses[0,ids.index(k)] for k in parts}
    record=dict(candidate,asset_id=uid,parts=parts)
    if record.get('source_frame_registration'):
        source_frame_bindings(record,source_mesh_sha256={k:bind(source.meshes[k])['sha256'] for k in parts})
    if record.get('mechanism'):
        record=dict(record,initial_joint_positions=initial_joint_positions(record,target))
    import_mechanism(mujoco.MjSpec(),record,target,'mechanism_0_')


def retained_native(topology, source):
    from agent_retarget.scene_init.assets import component_groups
    groups=component_groups(source.context,source.motion['object_ids'])
    output=dict(topology);reused=[];unavailable=[]
    for row in exact_components(source.meshes):
        uid=row['object_id']
        if row['kind']!='native_asset' or uid in output or set(groups.get(uid,[]))!=set(component_hashes(row)):continue
        try:
            candidate=native_candidate(row,source,uid)
            _register_at_source(candidate,uid,groups[uid],source)
        except (OSError,ValueError,KeyError) as e:
            unavailable.append(dict(object_id=uid,detail=str(e)));continue
        output[uid]=candidate
        reused.append(dict(object_id=uid,component_mesh_sha256=component_hashes(row),source_mesh_sha256=row.get('source_mesh_sha256'),
                           local_asset=bind(candidate['model_path']),donor=row['verified_scene'],reuse_asset_id=row['reuse_asset_id']))
    return output,dict(installed_inputs=reused,unavailable=unavailable,target_scene_functional_signoff=False)


def published_templates():
    path=SHARED.with_name('published-templates.json')
    if not path.is_file():return []
    packet=read(bind(path))
    if packet.get('schema')!='prelude-signed-templates-v1':return []
    return packet['rows']
