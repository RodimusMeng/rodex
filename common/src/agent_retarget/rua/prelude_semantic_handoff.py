"""Render reviewed source semantics into scene, asset and event work orders."""

from copy import deepcopy
from os.path import relpath
from pathlib import Path
import re

from agent_retarget.common import atomic_text, digest, dump
from .source_hand_state import contact_patches, maintained_grasp_gaps


AUTHORITIES = {'observed': '可见', 'inferred': '推断', 'unknown': '待核'}
REVIEW_PRIORITY = '独立复核修正了描述时，以复核意见为准，并保留原始观察供追溯。'
ATTACHMENT_LINK = re.compile(r'\[([^\]\n]+)\]\(/input/image-(\d+)\.(?:jpe?g|png)\)')
MODULES = {'depth': '深度生成与复核', 'tracking': '手物轨迹重建',
           'kinematics': '运动学修订', 'dynamics': '动力学修订'}
TRACKERS = {
    'WiLoR': ('按原始帧和手侧复查手部 ROI、腕部、掌向和可见指节。对无法分辨的手侧或关节保留不确定性。'
              ' 若配置依赖 RGB-D 对齐，记录实际读取的已采用深度版本。'),
    'SAM3': ('分别维护手、操作物、对照物和活动部件的实例 ID。选择无遮挡的种子帧，并在遮挡恢复和功能节点复查掩码。'
             ' 将直立展示坐标换算到实际工具输入坐标。提示检测分数和实际非空掩码分别检查。'),
    'FoundationPose': ('使用已匹配的实例掩码、相机内参、同钟 RGB-D 和对应资产。比较部件方向、落点与源图重投影。'
                       ' 先补齐缺失输入，保留登记失败区间，避免将一次重置当作物体运动。'),
}


def claim(row):
    frames = '、'.join(f'F{i}' for i in row['frames'])
    return f'**{AUTHORITIES[row["authority"]]}** · {row["statement"]}（{frames}）\n  - 依据 · {row["basis"]}'


def claim_text(fact):
    return f"{fact['statement']}（{AUTHORITIES[fact['authority']]}）"


def write_markdown(path, lines, evidence_paths):
    def portable_link(match):
        label, index = match[1], int(match[2])
        return f'[{label}]({relpath(evidence_paths[index], path.parent)})' if index < len(evidence_paths) else label

    text = '\n'.join(lines).rstrip() + '\n'
    atomic_text(path, ATTACHMENT_LINK.sub(portable_link, text))


def evidence_path(page, evidence_root):
    path=Path(page['path'])
    return Path(evidence_root)/path.parent.name/path.name if evidence_root is not None else path


def evidence_sources(packet, frames, evidence_root):
    for page in packet['evidence']:
        samples = [sample for sample in page['samples'] if sample['frame'] in frames]
        if samples:
            path=evidence_path(page,evidence_root)
            yield dict(path=str(path), sha256=page['sha256'], samples=samples)


def evidence_links(sources, directory):
    return [f'- [{page["samples"][0]["frame"]} 帧所在证据页]({relpath(page["path"], directory)}) · '
            + '、'.join(f'F{sample["frame"]}' for sample in page['samples']) for page in sources]


def review_notes(rows):
    return [f'- **{row["section"]}** · {row["correction"]} '
            + '（' + '、'.join(f'F{i}' for i in row['frames']) + '）' for row in rows]


def tracker_context(phase, entities, parts, excluded):
    return {
        'WiLoR': dict(hand=phase['hand'], approach=phase['approach_path_speed'],
                      palm_and_grip=phase['wrist_palm_and_grip'], visible_contact_cues=phase['contacts']),
        'SAM3': dict(instances=[row['id'] for row in entities if row['disposition']!='omit'],
                     parts=[row['id'] for row in parts],
                     exclude_from_task_targets=excluded),
        'FoundationPose': dict(pose_targets=[row['id'] for row in entities if 'manipulated' in row['roles']],
                               orientation_reference=phase['orientation_reference'],
                               start_orientation=phase['orientation_before'], end_orientation=phase['orientation_after'],
                               start_support=phase['support_before'], end_support=phase['support_after']),
    }


def phase_record(packet, phase, evidence_root):
    card = packet['card']
    ident = phase['id']
    times = packet['source']['times_s']
    key_frames = {i for value in phase.values() if isinstance(value, dict) and 'frames' in value
                  for i in value['frames']}
    key_frames.update(i for contact in phase['contacts'] for i in contact['relation']['frames'])
    for grasp in phase.get('grasp_relationships', ()):
        facts=[grasp['posture'],grasp['grip_location'],grasp['support_and_motion'],
               *(row['contact'] for row in grasp['surfaces'])]
        key_frames.update(i for fact in facts for i in fact['frames'])
    key_frames.update(i for item in phase.get('acceptance_checks',()) for i in item['expected']['frames'])
    key_frames.update(row['frame'] for row in phase.get('key_hand_states',()))
    checkpoint = checkpoint_context(phase, times)
    if checkpoint:
        key_frames.update(row['frame'] for row in checkpoint['samples'])
    scene_relations = [row for row in card.get('scene_setup',{}).get('relations',())
                       if ident in row['phase_ids']]
    key_frames.update(i for row in scene_relations for i in row['requirement']['frames'])
    replay=phase.get('replication')
    if replay:
        cues=replay['approach_cues'] or {}
        claims=[replay['left_hand'], replay['right_hand'], *cues.values(),
                *(row['evidence'] for row in replay['relations'])]
        key_frames.update(i for value in claims for i in value['frames'])
    modules = {key: [row for row in rows if ident in row['phase_ids']]
               for key, rows in card['downstream'].items()}
    notes = [row for row in packet['review']['findings']
             if any(phase['start'] <= i <= phase['end'] for i in row['frames'])]
    key_frames.update(i for row in notes for i in row['frames'])
    key_frames.update(i for rows in modules.values() for row in rows for i in row['frames']
                      if phase['start'] <= i <= phase['end'])
    entities = [row for row in card['entities'] if row['id'] in phase['entity_ids']]
    parts = [row for row in card['parts'] if row['id'] in phase['part_ids']]
    tracking_ids = set(phase['entity_ids']) | {ident for row in modules['tracking'] for ident in row['entity_ids']}
    excluded = [row['id'] for row in card['entities'] if row['disposition']=='omit' and row['id'] in tracking_ids]
    missing = maintained_grasp_gaps(phase)
    return dict(phase=phase, **({'missing_source_hand_anchors': missing} if missing else {}), time_s=[times[phase['start']], times[phase['end']]],
                observed_samples=list(evidence_sources(packet, key_frames, evidence_root)),
                entities=entities, parts=parts,
                effects=[row for row in card['effects'] if row['id'] in phase['effect_ids']],
                module_guidance=modules, tracker_checks=TRACKERS,
                tracker_context=tracker_context(phase, entities, parts, excluded),
                uncertainties=[row for row in card['uncertainties'] if ident in row['phase_ids']],
                review_notes=notes, **({'checkpoint':checkpoint} if checkpoint else {}),
                **({'scene_relations':scene_relations} if scene_relations else {}),
                **({'hand_review_frames':[
                    dict(frame=row['frame'],source_time_s=times[row['frame']],hands=[h['hand'] for h in row['hands']])
                    for row in phase['key_hand_states']]} if phase.get('key_hand_states') else {}))


def hand_state_markdown(states, frames):
    authorities={'observed':'可见','inferred':'推断','unknown':'未知'}
    def fact(row):
        return f'{row["statement"]}（{authorities[row["authority"]]}）'

    def touch(rows):
        return [f'  - {row["hand_surface"]} → {row["entity_id"]}/{row["part_id"] or "部位未定"}，'
                f'目标侧 {row["object_side"]}，{row["role"]} · {fact(row["observation"])}' for row in rows]

    lines=[]
    for state,frame in zip(states,frames,strict=True):
        lines.extend([f'### F{state["frame"]} · {frame["source_time_s"]:.3f} s',''])
        for hand in state['hands']:
            lines.extend([f'- {hand["hand"]} 手，参照 {hand["orientation_reference"]} · {fact(hand["whole_hand"])}',
                          f'  - 腕向 · {fact(hand["wrist_orientation"])}',
                          f'  - 掌向与掌面 · {fact(hand["palm_orientation"])} · {hand["palm_contact_state"]}',
                          *touch(hand['palm_contacts'])])
            for group in hand['finger_groups']:
                lines.append(f'  - 协同 · {"、".join(group["digits"])} · {fact(group["coordination"])}')
            for finger in hand['fingers']:
                lines.append(f'  - **{finger["digit"]}** · {fact(finger["role"])}')
                for unit in finger['units']:
                    lines.append(f'    - {unit["segment"]} · {fact(unit["direction"])} · {unit["contact_state"]}')
                    lines.extend('    '+link for link in touch(unit['contacts']))
                for joint in finger['joints']:
                    angles=joint['degree_range']
                    estimate=f'，约 {angles[0]:g}–{angles[1]:g}°，{joint["estimate_basis"]}' if angles is not None else ''
                    lines.append(f'    - {joint["joint"]} · {fact(joint["flexion"])}{estimate}')
        for action in state['actions']:
            lines.extend([f'- **{action["entity_id"]} · {action["goal"]}** · {"、".join(action["actors"])}',
                          f'  - 物体运动及朝向 · {fact(action["motion"])}；{fact(action["object_orientation"])}',
                          f'  - 手物方向与承托部位 · {fact(action["hand_object_direction"])}；{fact(action["supported_region"])}'])
            if function:=action['function']:
                lines.append(f'  - 功能部位 {function["part_id"]} · {fact(function["working_direction"])}；'
                             f'{fact(function["operation"])}；{fact(function["outcome"])}')
        lines.append('')
    return lines


def checkpoint_context(phase, times):
    checkpoint = phase.get('checkpoint')
    if checkpoint is None:
        return None
    return dict(checkpoint, preserve=phase['preserve'], allowed_adjustment=phase['allowed_adjustment'],
                samples=[dict(row, time_s=times[row['frame']]) for row in checkpoint['samples']])


def narrative_context(card):
    objective = card.get('object_objective')
    if objective is None:
        effects = card['effects']
        objective = dict(
            statement=' '.join(effect['required_state'].strip().rstrip('.。')+'.' for effect in effects),
            authority='inferred',
            frames=sorted({i for effect in effects for i in effect['visible_outcome']['frames']}),
            basis='Derived from the task card’s required states. Evidence for each visible result is listed below.')
    context = dict(object_objective=objective)
    if 'operation_narrative' in card:
        context['operation_narrative'] = card['operation_narrative']
    if any('grasp_relationships' in phase for phase in card['phases']):
        context['grasp_phase_index'] = [
            dict(phase_id=phase['id'], actors=[
                dict(hand=row['hand'],entity_id=row['entity_id'],behavior=row['behavior'],
                     contact_actors=sorted({surface['actor'] for surface in row['surfaces']}))
                for row in phase.get('grasp_relationships',())])
            for phase in card['phases'] if phase.get('grasp_relationships')]
    if any('acceptance_checks' in phase for phase in card['phases']):
        context['phase_goal_index']=[
            dict(phase_id=phase['id'], checks=[dict(id=row['id'],domain=row['domain'],
                 target=row['entity_id'],expected=row['expected']['statement'])
                for row in phase.get('acceptance_checks',())]) for phase in card['phases']]
    return context


def hand_gap_text(gaps):
    return "、".join(f"F{row['frame']} {row['hand']} → {row['entity_id']}" for row in gaps)


def node_markdown(node, folder):
    phase = node['phase']
    start, end = node['time_s']
    lines = [f'# {phase["id"]} · {phase["label"]}', '',
             f'原始帧 F{phase["start"]}–F{phase["end"]} · {start:.3f}–{end:.3f} s · 手侧 `{phase["hand"]}`',
             '', '## 物体位姿与手物关系', '']
    if pending := node.get('missing_source_hand_anchors'):
        lines.append('- 持握待补源图细查 · ' + hand_gap_text(pending))
    if checkpoint := node.get('checkpoint'):
        lines.extend([f'- **节点目标** · {checkpoint["goal"]}', f'- **通过判据** · {checkpoint["pass_condition"]}'])
        if 'object_state_check' in checkpoint:
            lines.extend([f'- **物体位姿检查** · {checkpoint["object_state_check"]}',
                          f'- **手物关系检查** · {checkpoint["hand_object_check"]}'])
    lines.extend([f'- **进入时物体方向** · {claim(phase["orientation_before"])}',
                  f'- **退出时物体方向** · {claim(phase["orientation_after"])}',
                  f'- 方向参照 · {phase["orientation_reference"]}',
                  '', '## 动作与承托过程', ''])
    for key, label in {'change': '节点语义', 'initial_state': '初态', 'approach_path_speed': '进场方向、轨迹与速度',
                       'wrist_palm_and_grip': '腕、掌与抓握', 'support_before': '进入前承托',
                       'support_during': '节点内承托', 'support_after': '退出时承托',
                       'final_state': '末态'}.items():
        lines.append(f'- **{label}** · {claim(phase[key])}')
    lines.extend([f'- 复现保留项 · {phase["preserve"]}', f'- 允许调整项 · {phase["allowed_adjustment"]}'])
    for row in phase['contacts']:
        lines.append(f'- 手物接触 · `{row["hand"]}` {row["hand_region"]} → '
                     f'{row["entity_id"]} {", ".join(row["part_ids"])} · {claim(row["relation"])}')
    for grasp in phase.get('grasp_relationships',()):
        lines.extend([f'- **{grasp["hand"]} 手 · {grasp["entity_id"]} · {grasp["behavior"]}**',
                      f'  - 整体手型与腕掌方向 · {claim(grasp["posture"])}',
                      f'  - 在物体上的握持位置 · {claim(grasp["grip_location"])}',
                      f'  - 承托与物体随动 · {claim(grasp["support_and_motion"])}'])
        for surface in grasp['surfaces']:
            lines.append(f'  - {surface["actor"]} / {surface["segment"]} / {surface["surface"]} → '
                         f'{surface["object_part_id"] or grasp["entity_id"]} · {surface["role"]} · {claim(surface["contact"])}')
    for row in node['effects']:
        lines.extend([f'- 功能目标 · {row["required_state"]}', f'- 视频结果 · {claim(row["visible_outcome"])}',
                      f'- 计划验证 · {row["verification"]}'])
    if tests := phase.get('acceptance_checks'):
        lines.extend(['', '## 源动作目标与验收条件', ''])
        for item in tests:
            lines.extend([f'- **{item["id"]} · {item["domain"]} · {item["when"]}** · {item["entity_id"]}，参照 {item["reference"]}',
                          f'  - 预期 · {claim(item["expected"])}',
                          f'  - 复查 · {item["verification"]}',
                          f'  - 可调整量 · {item["allowed_variation"]}'])
    if states := phase.get('key_hand_states'):
        lines.extend(['', '## 关键帧逐指、腕掌和并发动作', '', *hand_state_markdown(states,node['hand_review_frames'])])
    if relations := node.get('scene_relations'):
        lines.extend(['', '## 场景关系与编译检查', ''])
        for row in relations:
            lines.extend([f'- {row["subject"]} → {row["reference"]} · {claim(row["requirement"])}',
                          f'  - 检查 · {row["check"]}', f'  - 待确认时 · {row["if_unresolved"]}'])
    if checkpoint:
        lines.extend(['', '## 节点内关键帧', ''])
        for row in checkpoint['samples']:
            lines.extend([f'### F{row["frame"]} · {row["time_s"]:.3f} s', '', f'- 参照 · {row["reference"]}'])
            for key, label in (('object_pose','物体相对位姿'),('relative_pose','手物相对位姿'),
                               ('functional_direction','功能方向'),('contact','接触'),('support','承托')):
                if key not in row:
                    continue
                fact = row[key]
                lines.append(f'- **{label}** · **{AUTHORITIES[fact["authority"]]}** · {fact["statement"]}')
            lines.extend([f'- 图像依据 · {row["basis"]}', ''])
    if replay:=phase.get('replication'):
        lines.extend(['', '## 仿照示范时要保留的操作关系', '',
                      f'- 左手 · {claim(replay["left_hand"])}', f'- 右手 · {claim(replay["right_hand"])}',
                      f'- 进场证据状态 · `{replay["approach"]}`'])
        for key, cue in (replay['approach_cues'] or {}).items():
            label={'origin':'起手姿态与参照','corridor':'近物路径、接近侧与节奏',
                   'precontact_shape':'接触前腕掌与手型','acquisition':'到位、闭合及进入下一状态'}[key]
            lines.append(f'- {label} · {claim(cue)}')
        for row in replay['relations']:
            target=' / '.join(value for value in (row['entity_id'],row['part_id']) if value)
            lines.extend([f'- `{row["interval"]}` · `{row["constraint"]}` · {row["subject"]} → {target} '
                          f'· {row["relation"]} · 参照 {row["reference"]}',
                          f'  - 证据 · {claim(row["evidence"])}', f'  - 检查 · {row["check"]}',
                          f'  - 待补时 · {row["if_unresolved"]}'])
    lines.extend(['', '## 下游工程说明', ''])
    for key, label in MODULES.items():
        lines.extend([f'### {label}', ''])
        rows = node['module_guidance'][key]
        for row in rows:
            lines.extend([f'- 调用意图 · {row["question_or_action"]}', f'- 验证 · {row["check"]}',
                          f'- 证据不足时 · {row["if_unresolved"]}',
                          '- 相关源帧 · ' + '、'.join(f'F{i}' for i in row['frames'])])
        if not rows:
            lines.append('- 本节点沿用全片交接配置。额外调用由实际观测缺口触发。')
        if key == 'tracking':
            lines.extend(f'- **{tool}** · {check}' for tool, check in node['tracker_checks'].items())
        lines.append('')
    if node['uncertainties']:
        lines.extend(['## 仍需确认', ''])
        for row in node['uncertainties']:
            lines.extend([f'- {claim(row["description"])}', f'  - 下一项证据 · {row["next_evidence"]}',
                          f'  - 影响 · {row["downstream_consequence"]}'])
        lines.append('')
    if node['review_notes']:
        lines.extend(['## 独立复核补充', '', REVIEW_PRIORITY, '', *review_notes(node['review_notes']), ''])
    return [*lines, '## 原始 RGB 证据', '', *evidence_links(node['observed_samples'], folder)]


def attachment_markdown(rows):
    lines = []
    for row in rows:
        lines.extend([
            f'### {row["id"]}', '',
            f'- 部件 · {row["subject"]} 的{row["subject_region"]}与 {row["reference"]} 的{row["reference_region"]}',
            f'- 位置与依据 · {claim(row["location"])}',
            f'- 编译后实测 · {row["check"]}',
            f'- 碰撞接口 · {"需检查实际连通" if row["collision_required"] else "按工单核对可见接合"}', '',
        ])
    return lines


def scene_requirements(card):
    """Route scene and single-asset jobs separately from motion-reference scope."""
    from .prelude_scene_scope import member_route, scope_by_id

    setup = card.get('scene_setup')
    layout = {row['entity_id']:row for row in setup['members']} if setup else {}
    scope = scope_by_id(card)
    routes = {'generate':'usdcraft_generation','proxy':'scene_geometry','reuse':'validate_existing',
              'omit':'exclude','query':'resolve_from_source'}
    footprints = {r['entity_id']:r for r in (setup or {}).get('support_footprints', [])}
    fidelity = {r['entity_id']:r for r in (setup or {}).get('fidelity_requirements', [])}
    members = []
    for row in card['entities']:
        ident=row['id']
        item=dict(entity=row,job=routes[row['disposition']])
        if ident in layout:
            item['setup']=layout[ident]
        if ident in footprints:
            item['support_footprint']=footprints[ident]
        if ident in fidelity:
            item['reconstruction_fidelity']=fidelity[ident]
        if ident in scope:
            item['representation']=member_route(row,layout.get(ident),scope[ident])
            role=scope[ident]['relevance']
            if role=='embodiment':
                item['job']='native_hand'
            elif role=='visual_reference':
                item['job']='visual_reference'
            elif role=='irrelevant':
                item['job']='exclude'
        members.append(item)
    return dict(scene_description=card['scene'], members=members,
                datum=setup['datum'] if setup else None,
                relations=setup['relations'] if setup else [],
                attachment_sites=setup.get('attachment_sites',[]) if setup else [],
                inclusion_audit=list(scope.values()),
                coverage_status='audited_entity_scope' if scope else 'legacy_scope_not_independently_itemized',
                assembly_acceptance=[
                    'Require a separate current geometry/placement binding for each physical participant.',
                    'Check full-scene projection, actual support levels/usable boundaries, task-relevant proportions, '
                    'initial placement, gaps/openings and collision roles together.',
                    'Measure the working footprint for task-relevant edges, stop positions and clearances. For a passive flat support '
                    'use the actual bearing height and a sufficient contact patch; treat unneeded dimensions as assumptions.',
                    'Reconcile the complete join inventory with the delivered asset. Inspect every local seam '
                    'on the compiled visuals and also its collision interface where it must transmit load.',
                    'Untracked passive props have independent movable bodies and no desired source-motion track.',
                    'Omit nonconsequential clutter; visual references are not collision bodies.',
                ],
                source_status='reviewed_layout_requirements' if setup else 'reviewed_semantics_without_explicit_layout')


def asset_requirements(card, entity):
    matching = [row for row in card['entities'] if entity in (row['id'], row['name'])]
    if len(matching) != 1:
        return None
    row = matching[0]
    ident = row['id']
    setup = card.get('scene_setup',{})
    member = next((item for item in setup.get('members',()) if item['entity_id']==ident),None)
    from .prelude_scene_scope import scope_by_id
    scope=scope_by_id(card)
    scope_row=scope.get(ident)
    fidelity=next((item for item in setup.get('fidelity_requirements',()) if item['entity_id']==ident),None)
    related=[r for r in setup.get('relations',()) if ident in (r['subject'],r['reference'])]
    joins=[r for r in setup.get('attachment_sites',()) if ident in (r['subject'],r['reference'])]
    other_ids={r[k] for r in related for k in ('subject','reference')}-{ident}
    phase_ids={p['id'] for p in card['phases'] if ident in p['entity_ids']}
    related_layout=[r for r in setup.get('relations',()) if phase_ids.intersection(r['phase_ids'])
                    and (r['subject'] in other_ids or r['reference'] in other_ids)]
    other_ids.update(r[k] for r in related_layout for k in ('subject','reference'))
    other_ids.discard(ident)
    context_entities=[dict(entity_id=e['id'],name=e['name'],representation=scope.get(e['id']),
                           placement=e.get('location_and_support'))
                      for e in card['entities'] if e['id'] in other_ids and e['disposition']!='omit']
    return dict(entity=row, parts=[part for part in card['parts'] if part['entity_id'] == ident],
                briefs=[brief for brief in card['asset_briefs'] if brief['entity_id'] == ident],
                effects=[effect for effect in card['effects'] if ident in effect['entity_ids']],
                phases=[dict(id=phase['id'], label=phase['label'], frames=[phase['start'], phase['end']],
                             change=phase['change'], preserve=phase['preserve'])
                        for phase in card['phases'] if ident in phase['entity_ids']],
                **({'scene_member':member} if member else {}),
                **({'reconstruction_fidelity':fidelity} if fidelity else {}),
                attachment_sites=joins,scene_context=dict(relations=related,
                    **({'entity_scope':scope_row,'related_members':context_entities,
                        'layout_constraints':related_layout}
                       if scope_row else {})),
                authoring_contract=dict(
                    role='supplement_native_generation_not_replace_it',
                    inputs='Complete original scene, source-bound target and reference contours, '
                           'attributed available camera/metric calibration and original frame IDs.',
                    compiled_review='Measure actual compiled mesh extents and task-critical part ratios. '
                        'Compare projected boundaries in original source views and scale references. '
                        'Revise parameters and recompile on evidenced discrepancies; retain uncertainty.',
                    scene_authority='Standalone local asset; host assembles other members and supports.'))


def reference_replication_context(packet, task_card_sha256):
    """Give the reference agent the source relations without its asset-generation payload."""
    card=packet['card']
    times=packet['source']['times_s']
    phases=[]
    for phase in card['phases']:
        keys=('id','label','entity_ids','part_ids','contacts','preserve','allowed_adjustment',
              'initial_state','final_state','support_before','support_during','support_after',
              'orientation_before','orientation_after','orientation_reference')
        node={key:phase[key] for key in keys}
        node.update(frame_range=[phase['start'],phase['end']], time_s=[times[phase['start']],times[phase['end']]])
        if 'replication' in phase:
            node['replication']=phase['replication']
        else:
            node.update(approach=phase['approach_path_speed'],grip=phase['wrist_palm_and_grip'])
        if checkpoint := checkpoint_context(phase,times):
            node['checkpoint'] = checkpoint
        relations = [row for row in card.get('scene_setup',{}).get('relations',())
                     if phase['id'] in row['phase_ids']]
        if relations:
            node['scene_relations'] = relations
        phases.append(node)
    return dict(task_card_sha256=task_card_sha256, activity=card['activity'],
                entities={e['id']:e['name'] for e in card['entities']}, parts={p['id']:p['name'] for p in card['parts']},
                phases=phases,effects=card['effects'],review_notes=packet['review']['findings'],
                unknowns=card['uncertainties'], **narrative_context(card))


def object_goal_context(node):
    """A read-only view of reviewed object effect, relation, and source uncertainty."""
    phase=node['phase']
    checks=[row for row in phase.get('acceptance_checks',())
            if row.get('domain')!='hand_object']
    return dict(
        targets=[dict(entity_id=row['id'],roles=row.get('roles',[]),name=row.get('name'))
                 for row in node['entities'] if set(row.get('roles',[]))&{'target','manipulated','receiver','tool','support','fixture'}],
        parts=[dict(id=row['id'],entity_id=row['entity_id'],role=row.get('role'),
                    mobility=row.get('mobility'),required_movement_and_clearance=row.get('required_movement_and_clearance'))
               for row in node['parts']],
        expected_relative_change=phase['change'],
        preserve=phase['preserve'],
        support={key:phase[key] for key in ('support_before','support_during','support_after') if key in phase},
        reference_relations=[dict(id=row['id'],object_id=row['entity_id'],reference=row['reference'],
                                  expected=row['expected'],allowed_variation=row['allowed_variation'])
                             for row in checks],
        effects=[dict(id=row['id'],entity_ids=row['entity_ids'],required_state=row['required_state'],
                      verification=row['verification']) for row in node['effects']],
        uncertainty=node.get('uncertainties',[]),
        authority='Reviewed source card only; hand style remains guidance. Choose actual physical object/part IDs from current compiled scene.')


class SourceOperation:
    """Read one verified semantic card by original-timeline event ID."""

    def __init__(self, binding, manifest):
        from .prelude_semantics import verify_task_card

        self.binding = dict(binding)
        self.manifest = Path(manifest).resolve()
        self._check()
        self.packet = verify_task_card(self.binding['path'], self.manifest)
        self.card = self.packet['card']
        self.phases = {phase['id']: phase for phase in self.card['phases']}
        self.clock = self.packet['source']['times_s']
        self._nodes = {}

    def _check(self):
        from .perception import digest
        if digest(self.binding['path']) != self.binding['sha256']:
            raise ValueError('Reviewed source operation changed after binding')
        if hasattr(self, 'packet') and digest(self.manifest)!=self.packet['source']['manifest_sha256']:
            raise ValueError('The original source clock changed after binding')

    def overview(self):
        self._check()
        attachments = (self.card.get('scene_setup') or {}).get('attachment_sites',[])
        return dict(task_card_sha256=self.binding['sha256'], activity=self.card['activity'],
                    scene=self.card['scene'], effects=self.card['effects'],
                    natural_motion_principles=self.card['natural_motion_principles'],
                    phases=[dict(id=p['id'],label=p['label'],frame_range=[p['start'],p['end']],
                                 time_s=[self.clock[p['start']],self.clock[p['end']]],
                                 **({'hand_detail_frames':[row['frame'] for row in p['key_hand_states']]}
                                    if p.get('key_hand_states') else {}),
                                 object_goal=dict(change=p['change'],preserve=p['preserve'],
                                     entities=p['entity_ids'],parts=p['part_ids']),
                                 **({'checkpoint_goal':p['checkpoint']['goal']} if 'checkpoint' in p else {}))
                            for p in self.phases.values()], **narrative_context(self.card),
                    **({'scene_layout_available':True} if 'scene_setup' in self.card else {}),
                    **({'attachment_sites':attachments} if attachments else {}))

    def node(self, phase_id, modules):
        from .program import ToolFeedbackError

        self._check()
        if phase_id not in self.phases:
            raise ToolFeedbackError('Choose a phase ID from read_source_operation')
        key = phase_id, tuple(modules)
        if key in self._nodes:
            return deepcopy(self._nodes[key])
        phase = self.phases[phase_id]
        node = phase_record(self.packet,phase,None)
        node['object_goal'] = object_goal_context(node)
        related=set(phase['entity_ids'])
        following=min((x for x in self.phases.values() if x['start']>phase['start']
                       and x['start']>=phase['end'] and set(x['entity_ids'])&related),
                      key=lambda x:x['start'],default=None)
        node['object_goal']['handoff_state']=phase.get('final_state')
        if following:
            node['object_goal']['next_dependency']=dict(phase_id=following['id'],
                time_s=[self.clock[following['start']],self.clock[following['end']]],
                required_entry_state=following.get('initial_state'),preserve=following.get('preserve'))
        node['observed_samples'] = [sample for page in node['observed_samples'] for sample in page['samples']]
        node['module_guidance'] = {key: node['module_guidance'][key] for key in modules}
        if 'tracking' not in modules:
            node.pop('tracker_context')
            node.pop('tracker_checks')
        result = dict(task_card_sha256=self.binding['sha256'], **node)
        self._nodes[key] = result
        return deepcopy(result)

    def hand_state(self, phase_id, frame, hand=None, detail='complete'):
        """Read one reviewed anatomical instant and its simultaneous object actions on the source clock."""
        from .program import ToolFeedbackError
        self._check()
        phase = self.phases.get(phase_id, {})
        states = {row['frame']: row for row in phase.get('key_hand_states', ())}
        if frame not in states:
            raise ToolFeedbackError(f'{phase_id}: choose a detailed original frame from {sorted(states)}')
        state = states[frame]
        hands = [row for row in state['hands'] if hand is None or row['hand'] == hand]
        if not hands:
            raise ToolFeedbackError(f'F{frame}: recorded hands are {[row["hand"] for row in state["hands"]]}')
        evidence = dict(task_card_sha256=self.binding['sha256'], phase_id=phase_id, frame=frame,
                        source_time_s=self.clock[frame], actions=state['actions'])
        if detail == 'contacts':
            evidence['material_patches'] = {row['hand']:contact_patches(row) for row in hands}
            context = ('orientation_reference', 'whole_hand', 'wrist_orientation', 'palm_orientation',
                       'palm_contact_state', 'finger_groups')
            evidence['hand_object_context'] = {row['hand']:{key: row[key] for key in context if key in row}
                                               for row in hands}
        else:
            evidence['hands'] = hands
        return deepcopy(evidence)

    def request(self, phase_id, module, *, frames=()):
        from .program import ToolFeedbackError

        node = self.node(phase_id,(module,))
        phase = node['phase']
        pending = node.get('missing_source_hand_anchors', ())
        if any(not phase['start']<=index<=phase['end'] for index in frames):
            raise ToolFeedbackError(f'Choose original frames within source operation phase {phase_id}')
        return dict(task_card_sha256=node['task_card_sha256'],phase_id=phase_id,
                    frame_range=[phase['start'],phase['end']],time_s=node['time_s'],
                    guidance=node['module_guidance'][module],
                    **({'missing_source_hand_anchors':pending} if pending else {}),
                    **({'scene_relations':node['scene_relations']} if 'scene_relations' in node else {}),
                    **({'checkpoint':node['checkpoint']} if 'checkpoint' in node else {}),
                    **({'hand_review_frames':node['hand_review_frames']} if 'hand_review_frames' in node else {}))

    def tracking_context(self, seed_frame, phase_id=None):
        """Pin the reviewed node even when a legacy caller omits its ID."""
        matches = [p for p in self.phases.values() if p['start'] <= seed_frame <= p['end']]
        if phase_id is None and matches:
            phase_id = max(matches, key=lambda p: p['start'])['id']
        request = self.request(phase_id, 'tracking', frames=[seed_frame])
        node = self.node(phase_id, ('tracking',))
        phase = node['phase']
        return dict(request, tracker_context=node['tracker_context'], tracker_checks=node['tracker_checks'],
                    contacts=phase['contacts'], preserve=phase['preserve'],
                    orientation_reference=phase['orientation_reference'],
                    hand=phase['hand'], evidence_frames=self.evidence_frames(phase_id))

    def evidence_frames(self, phase_id):
        node = self.node(phase_id,())
        phase = node['phase']
        first,last = phase['start'],phase['end']
        indices = sorted({first,last,*(sample['frame'] for sample in node['observed_samples']
                                       if first<=sample['frame']<=last)})
        if len(indices)>8:
            if 'checkpoint' not in node:
                return [indices[round(i*(len(indices)-1)/7)] for i in range(8)]
            anchors=sorted({first,last,*(row['frame'] for row in phase.get('key_hand_states',()))})
            if len(anchors)>=8:
                return [anchors[round(i*(len(anchors)-1)/7)] for i in range(8)]
            anchors_set=set(anchors)
            checkpoints=sorted({row['frame'] for row in node['checkpoint']['samples']}-anchors_set)
            count=min(len(checkpoints),8-len(anchors))
            main=sorted(anchors+[checkpoints[round(i*(len(checkpoints)-1)/max(1,count-1))] for i in range(count)])
            if len(main)>=8:
                return [main[round(i*(len(main)-1)/7)] for i in range(8)]
            others=[i for i in indices if i not in main]
            count=8-len(main)
            return sorted(main+[others[round(i*(len(others)-1)/max(1,count-1))] for i in range(count)])
        return indices

    def depth_review_context(self, metric_manifest):
        from .prelude_semantics import source_frames

        self._check()
        original=source_frames(self.manifest)
        registered=source_frames(Path(metric_manifest).resolve())
        if (len(original)!=len(registered) or any(abs(a['time_s']-b['time_s'])>1e-9
                or digest(a['path'])!=digest(b['path']) for a,b in zip(original,registered))):
            raise ValueError('Depth review must use the same original RGB bytes and source clock as the operation card')
        phases=[]
        for phase in self.phases.values():
            node=self.node(phase['id'],('depth',))
            phases.append(dict(id=phase['id'],label=phase['label'],frame_range=[phase['start'],phase['end']],
                time_s=node['time_s'],evidence_frames=self.evidence_frames(phase['id']),
                kind=phase.get('replication',{}).get('kind'),hand=phase['hand'],contacts=phase['contacts'],
                support_before=phase['support_before'],support_after=phase['support_after'],
                guidance=node['module_guidance']['depth'],unknowns=node['uncertainties'],
                **({'hand_review_frames':node['hand_review_frames']} if 'hand_review_frames' in node else {}),
                **({'checkpoint':node['checkpoint']} if 'checkpoint' in node else {})))
        return dict(task_card_sha256=self.binding['sha256'],activity=self.card['activity'],
                    display_clockwise_degrees=self.packet['source']['rotation'],phases=phases,
                    **narrative_context(self.card))

    def tools(self, modules, *, inspect=None, registered_depth=None, current=None, on_read=None, on_hand_read=None):
        from .observe import obj
        from .program import Tool, ToolFeedbackError

        def read_source_operation(phase_id=None, phase_ids=None):
            if phase_ids is not None:
                if phase_id is not None:
                    raise ToolFeedbackError('Choose phase_id for one node or phase_ids for a group')
                nodes = [self.node(key, modules) for key in phase_ids]
                if current is not None:
                    for key, node in zip(phase_ids, nodes):
                        node['current_stage'] = current(key)
                if on_read is not None:
                    for key, node in zip(phase_ids, nodes):
                        on_read(key, node['task_card_sha256'])
                return dict(task_card_sha256=self.binding['sha256'], nodes=nodes)
            value = self.overview() if phase_id is None else self.node(phase_id,modules)
            if current is not None:
                value['current_stage'] = current(phase_id)
            if on_read is not None:
                on_read(phase_id, value['task_card_sha256'])
            return value

        arguments=obj(dict(phase_id=dict(type=['string','null'],minLength=1),
            phase_ids=dict(type=['array','null'],minItems=1,uniqueItems=True,items=dict(type='string',minLength=1))))
        arguments['required']=[]
        result=[Tool('read_source_operation', 'Call read_source_operation() with no arguments for the reviewed RGB operation overview and phase IDs. '
                     'Passing phase_id or phase_ids reads only the requested original nodes, not the overview. '
                     'Already read nodes need not be repeated. Each node returns source '
                     'evidence, object pose and hand–object checks, and stage guidance. '
                     'Compare task-facing part direction and wrist/palm/finger relationships separately.',
                     read_source_operation,arguments,dict(type='object'))]
        def read_source_hand_state(phase_id, frame, hand=None, detail='complete'):
            phase = self.phases.get(phase_id)
            if phase is None or type(frame) is not int or not phase['start'] <= frame <= phase['end']:
                raise ToolFeedbackError('Choose an original frame inside the named source phase.')
            if not phase.get('key_hand_states'):
                self._check()
                relations = [row for row in phase['contacts'] if frame in row['relation']['frames']
                             and hand in (None, row['hand'])]
                evidence = dict(status='anatomy_unresolved', task_card_sha256=self.binding['sha256'],
                    phase_id=phase_id, source_frame=frame, source_time_s=self.clock[frame],
                    contacts_recorded_for_frame=relations,
                    note='This reviewed card has no detailed anatomy for this phase. Use the original pixels to resolve visible surfaces. Keep obscured surfaces unknown.')
                if inspect is not None:
                    evidence['observation'] = inspect([frame], 'Resolve visible wrist, finger segment, surface and object contact on this source frame.')
                return evidence
            value = self.hand_state(phase_id, frame, hand, detail)
            if on_hand_read is not None and detail == 'complete':
                on_hand_read(phase_id, frame, [row['hand'] for row in value['hands']])
            return value

        selectors=obj(dict(phase_id=dict(type='string'), frame=dict(type='integer', minimum=0),
                           hand=dict(enum=['left','right',None]), detail=dict(enum=['complete','contacts'])))
        selectors['required']=['phase_id','frame']
        result.append(Tool('read_source_hand_state',
            'Read one reviewed source frame, optionally one hand. Returns wrist/palm, five digit roles, '
            'joints, material facets, object sides and all concurrent object actions when observed. Use detail=contacts '
            'for the compact surface lookup. A legacy phase without detailed anatomy returns the unresolved source frame '
            'and requests its original image when this role has source observation.',
            read_source_hand_state, selectors, dict(type='object')))
        if 'scene_setup' in self.card:
            def read_scene_work_order():
                self._check()
                return dict(task_card_sha256=self.binding['sha256'], **scene_requirements(self.card))

            result.append(Tool('read_source_scene_work_order',
                'Read the scene geometry jobs, initial placement, height and clearance relations, and assembly checks from the reviewed source card.',
                read_scene_work_order,obj({}),dict(type='object')))
        def handler(observe, module):
            def read(phase_id, reason, indices=None):
                frames=self.evidence_frames(phase_id) if indices is None else indices
                event=self.request(phase_id,module,frames=frames)
                return dict(source_operation=event, observation=observe(frames,reason))
            return read

        inspection_arguments=obj(dict(phase_id=dict(type='string',minLength=1),reason=dict(type='string',minLength=1),
            indices=dict(type=['array','null'],items=dict(type='integer',minimum=0),minItems=1,maxItems=8,uniqueItems=True)))
        inspection_arguments['required'].remove('indices')
        rgb_module = next((module for module in modules if module != 'depth'), modules[0])
        for name, consumer, module in (('inspect_source_operation_frames',inspect,rgb_module),
                                      ('inspect_source_operation_depth',registered_depth,'depth')):
            if consumer is None:
                continue
            result.append(Tool(name, 'Request real evidence on the original clock for one reviewed phase. '
                               'Omit indices to use its evidence anchors. Images are prepared for the next model round.',
                               handler(consumer,module),inspection_arguments,dict(type='object')))
        return result


def export_handoff(packet, task_card, output, *, evidence_root=None):
    """Write the same engineering handoff for CLI runs and reviewed test output."""
    card, review = packet['card'], packet['review']
    output = Path(output).resolve()
    verified_card = Path(task_card).with_name('TASK_CARD.json')
    evidence_paths=[evidence_path(page,evidence_root) for page in packet['evidence']]
    node_folder, asset_folder = output/'02_重要节点', output/'03_USDCraft'
    binding = dict(schema=packet['schema'], task_card_sha256=digest(task_card), source=packet['source'])
    overview = ['# Prelude 视频语义综述', '']
    if narrative := card.get('operation_narrative'):
        overview.extend([narrative['statement'], '', f'证据说明 · {narrative["basis"]}',
                         '源帧 · ' + '、'.join(f'F{i}' for i in narrative['frames']), ''])
    overview.extend([f'- {claim(card["activity"])}', f'- 场景 · {claim(card["scene"])}',
                     '', '## 物体状态与任务目标', ''])
    objective = narrative_context(card)['object_objective']
    overview.extend([objective['statement'], '', f'证据说明 · {objective["basis"]}',
                     '源帧 · ' + '、'.join(f'F{i}' for i in objective['frames']), ''])
    for row in card['effects']:
        nodes = [f'[{phase["id"]}](02_重要节点/{i:02d}.md)' for i,phase in enumerate(card['phases'],1)
                 if row['id'] in phase['effect_ids']]
        overview.extend([f'- 目标状态 · {row["required_state"]}', f'  - 视频结果 · {claim(row["visible_outcome"])}',
                         f'  - 后续验证 · {row["verification"]}', '  - 关联节点 · ' + '、'.join(nodes)])
    overview.extend(['', '## 任务拆分与选择节点的依据', '',
                     '节点边界沿原始 RGB 时钟。手侧、接触拓扑、承托、方向或功能发生变化时拆分。', ''])
    event_index = []
    for number, phase in enumerate(card['phases'], 1):
        node = phase_record(packet, phase, evidence_root)
        path = node_folder/f'{number:02d}.md'
        write_markdown(path, node_markdown(node, node_folder), evidence_paths)
        dump(path.with_suffix('.json'), dict(binding=binding, **node))
        start, end = node['time_s']
        overview.append(f'- [{phase["id"]} · {phase["label"]}]({relpath(path, output)}) · '
                        f'F{phase["start"]}–F{phase["end"]} · {start:.3f}–{end:.3f} s\n'
                        f'  - {phase["change"]["statement"]}')
        if checkpoint := node.get('checkpoint'):
            overview.extend([f'  - 节点目标 · {checkpoint["goal"]}', f'  - 通过判据 · {checkpoint["pass_condition"]}'])
        for item in phase.get('acceptance_checks', ()):
            overview.append(f'  - {item["domain"]} · {item["expected"]["statement"]} · 参照 {item["reference"]}')
        for grasp in phase.get('grasp_relationships', ()):
            fingers='、'.join(sorted({row['actor']+' '+row['segment']+' '+row['surface'] for row in grasp['surfaces']}))
            overview.append(f'  - {grasp["hand"]} 手 / {grasp["entity_id"]} · {grasp["posture"]["statement"]} · '
                            f'{grasp["grip_location"]["statement"]} · {fingers}')
        if pending := node.get('missing_source_hand_anchors'):
            overview.append('  - 持握待补源图细查 · ' + hand_gap_text(pending))
        if anchors:=node.get('hand_review_frames'):
            overview.append('  - 逐指关键帧 · ' + '、'.join(
                f'F{item["frame"]}（{"/".join(item["hands"])}）' for item in anchors))
            last_by_hand = {}
            for state in phase['key_hand_states']:
                for hand in state['hands']:
                    patches = [
                        f"{p['digit']}/{p['segment']} {p['hand_surface']} → "
                        f"{p['entity_id']}/{p['part_id'] or '?'} {p['object_side']} "
                        f"({p['role']}, {p['observation']['authority']})"
                        for p in contact_patches(hand) if p['role'] != 'clearance']
                    groups = ['+'.join(g['digits'])+' '+claim_text(g['coordination'])
                              for g in hand['finger_groups'] if g['coordination']['authority'] != 'unknown']
                    detail = ' · '.join([hand['orientation_reference'],
                        '腕 '+claim_text(hand['wrist_orientation']), '掌 '+claim_text(hand['palm_orientation']),
                        *groups, *patches])
                    side = hand['hand']
                    if last_by_hand.get(side) != detail:
                        overview.append(f'  - F{state["frame"]} {side} · {detail}')
                        last_by_hand[side] = detail
        event_index.append(dict(id=phase['id'], frame_range=[phase['start'],phase['end']], time_s=node['time_s'],
                                work_order=relpath(path.with_suffix('.json'), output)))
    overview.extend(['', '## 自然动作约束', ''])
    overview.extend(f'- {claim(row)}' for row in card['natural_motion_principles'])
    overview.extend(['', '## 独立复核补充', '', REVIEW_PRIORITY, '', *review_notes(review['findings']), '',
                     '- [场景布设与逐物资产要求](03_USDCraft/场景布设.md)',
                     f'- [原始结构化任务单]({relpath(verified_card, output)})'])
    if review.get('landmarks'):
        overview.extend(['', '## 独立复核看到的关键变化', ''])
        for row in review['landmarks']:
            frames='、'.join(f'F{i}' for i in row['frames'])
            overview.append(f'- `{row["status"]}` · {row["event"]}（{frames}；{"、".join(row["phase_ids"])}）')
    write_markdown(output/'01_语义综述.md', overview, evidence_paths)
    dump(output/'INDEX.json', dict(binding=binding, task_card=relpath(verified_card, output), important_events=event_index,
                                  scene_work_order='03_USDCraft/场景布设.json'))

    setup = scene_requirements(card)
    routes = {'usdcraft_generation':'USDCraft 逐物生成','scene_geometry':'测量并组装场景几何',
              'validate_existing':'复用并核验现有几何','exclude':'省略','resolve_from_source':'补充源证据','native_hand':'挂载所选原生手型','visual_reference':'仅作源图参照'}
    scene = ['# USDCraft 场景布设与仿真组装工单', '', f'- {claim(card["scene"])}', '',
             '逐物工单定义局部几何和功能。场景工单确定独立实体、承托面和组装后相对位置，'
             '以原场景标定、完整画面和特写复核。', '']
    if datum := setup['datum']:
        scene.extend(['## 场景坐标与基准', '', claim(datum), ''])
    else:
        scene.extend(['## 场景坐标与基准', '', '原任务卡未单列组装坐标。根据源标定和可见支撑补测基准、'
                      '高度、边界、相对位姿及净空，并记录各项测量依据。', ''])
    scene.extend(['## 场景清单', '',
                  f'范围核查状态：{setup["coverage_status"]}', ''])
    for item in setup['members']:
        row = item['entity']
        scene.extend([f'### {row["id"]} · {row["name"]} `{row["disposition"]}`', '',
                      f'- 用途 · {claim(row["participation"])}', f'- 位置与承托 · {claim(row["location_and_support"])}',
                      f'- 工序 · {routes[item["job"]]}', f'- 建模依据 · {row["representation_reason"]}'])
        if scope := item.get('representation'):
            scene.extend([f'- 物理作用 · {scope["physics_role"]}',
                          f'- 是否需要源运动轨迹 · {scope["source_pose_track_required"]}',
                          f'- 不纳入后的影响 · {scope["removal_consequence"]}',
                          f'- 证据 · {claim(scope["evidence"])}',
                          f'- 组装入口 · {scope["assembly_route"]}'])
        if footprint := item.get('support_footprint'):
            scene.append(f'- 承托轮廓 · {footprint["outline"]} · {claim(footprint["evidence"])}')
        if member := item.get('setup'):
            scene.extend([f'- 实体模式 · `{member["mode"]}` · 碰撞 `{member["collision"]}`',
                          f'- 初态 · {claim(member["initial_pose"])}',
                          *(f'- 几何 · {geometry}' for geometry in member['geometry']),
                          f'- 组装检查 · {member["assembly_check"]}'])
        if reconstruction := item.get('reconstruction_fidelity'):
            from .prelude_scene_scope import FIDELITY_FIELDS
            labels=('轮廓与比例','功能几何与连接','可见颜色与材质','初态与承托')
            scene.extend(f'- {label} · {claim(reconstruction[field])}'
                         for field,label in zip(FIDELITY_FIELDS,labels,strict=True))
        scene.append('')
    scene.extend(['## 完整场景组装验收', '',
                  *(f'- {line}' for line in setup['assembly_acceptance']), ''])
    scene_frames = set(card['scene']['frames'])
    scene_frames.update(i for row in setup['inclusion_audit'] for i in row['evidence']['frames'])
    scene_frames.update(f for row in setup['members'] if 'support_footprint' in row
                        for f in row['support_footprint']['evidence']['frames'])
    scene_frames.update(i for row in card['entities'] for i in row['location_and_support']['frames'])
    scene_frames.update(i for item in setup['members'] for value in
        item.get('reconstruction_fidelity',{}).values() if isinstance(value,dict) for i in value['frames'])
    if setup['datum']:
        scene_frames.update(setup['datum']['frames'])
    scene_frames.update(f for row in setup['members'] if 'setup' in row for f in row['setup']['initial_pose']['frames'])
    if setup['relations']:
        scene.extend(['## 相对布设与检查', ''])
        for row in setup['relations']:
            scene.extend([f'### {row["id"]} · {row["subject"]} → {row["reference"]}', '',
                          f'- 要求 · {claim(row["requirement"])}',
                          '- 节点 · ' + '、'.join(row['phase_ids']), f'- 组装后检查 · {row["check"]}',
                          f'- 待确认时 · {row["if_unresolved"]}', ''])
            scene_frames.update(row['requirement']['frames'])
    if setup['attachment_sites']:
        scene.extend(['## 逐接合处验收', '', *attachment_markdown(setup['attachment_sites'])])
        scene_frames.update(i for row in setup['attachment_sites'] for i in row['location']['frames'])
    scene.extend(['## 编译交付', '',
                  '按同一场景版本保存实际几何 ID、标定坐标、实体或代理位姿、初始承托和碰撞配置。'
                  '逐项复核承托高度及边缘、邻物净空、功能方向和接收区域，并记录当前产物或未决实测。', ''])
    scene_evidence = list(evidence_sources(packet, scene_frames, evidence_root))
    scene.extend(['## 原始 RGB 证据', '', *evidence_links(scene_evidence, asset_folder), ''])
    scene.extend(['## 独立复核补充', '', REVIEW_PRIORITY, '', *review_notes(review['findings']), '', '## 逐物资产工单', ''])
    asset_paths = []
    for number, brief in enumerate(card['asset_briefs'], 1):
        requirement = asset_requirements(card, brief['entity_id'])
        row = requirement['entity']
        relevant_frames = set(brief['reference_frames'])
        for part in requirement['parts']:
            relevant_frames.update(part['role']['frames'])
            relevant_frames.update(part['observed_motion_or_fixed_relation']['frames'])
        relevant_frames.update(i for join in requirement['attachment_sites'] for i in join['location']['frames'])
        visual = list(evidence_sources(packet, relevant_frames, evidence_root))
        notes = [note for note in review['findings'] if relevant_frames.intersection(note['frames'])]
        path = asset_folder/f'资产_{number:02d}.md'
        asset = [f'# {row["id"]} · {row["name"]}', '', f'- {claim(row["participation"])}',
                 f'- {claim(row["location_and_support"])}', '', '## 补充工单与原生生成流程', '',
                 '保留 USDCraft 自有的输入理解、建模、编译、观察、检查与修订闭环。本单只补充任务要求与源证据。',
                 '随生成请求传全场景原图、目标与参照物轮廓、可用公制标定；未确定的绝对尺度不可伪造。',
                 '对实际编译后的网格做源视角投影、部件与参照物比例核查；有依据的偏差应主动修正、重新编译并复查。',
                 '', '## 形状与比例', '',
                 *(f'- {item}' for item in brief['visual_requirements']), '', '## 功能与交互', '',
                 *(f'- {item}' for item in brief['functional_requirements']), '']
        for part in requirement['parts']:
            asset.extend([f'### {part["id"]} · {part["name"]} `{part["mobility"]}`', '',
                          f'- 操作角色 · {claim(part["role"])}',
                          f'- 相对运动 · {claim(part["observed_motion_or_fixed_relation"])}',
                          f'- 形状与拓扑 · {part["required_geometry"]}',
                          f'- 运动范围和净空 · {part["required_movement_and_clearance"]}',
                          f'- 编译检查 · {part["check_on_compiled_asset"]}',
                          '- 待测项 · ' + ('、'.join(part['unresolved_parameters']) or '见整物工单'), ''])
        if requirement['attachment_sites']:
            asset.extend(['## 逐接合处验收', '', *attachment_markdown(requirement['attachment_sites'])])
        asset.extend(['## 相关节点', '', *(f'- {row["id"]} · {row["label"]}' for row in requirement['phases']),
                      '', '## 整物编译检查', '', *(f'- {item}' for item in brief['compiled_checks']), '',
                      '## 待确认项', '', *(f'- {item}' for item in brief['unknowns']), '',
                      '## 独立复核补充', '', REVIEW_PRIORITY, '', *review_notes(notes), '', '## 原始 RGB 证据', '',
                      *evidence_links(visual, asset_folder)])
        write_markdown(path, asset, evidence_paths)
        dump(path.with_suffix('.json'), dict(binding=binding, **requirement, observed_samples=visual, review_notes=notes))
        asset_paths.append(path.with_suffix('.json').name)
        scene.append(f'- [{row["id"]} · {row["name"]}]({path.name})')
    issued = {brief['entity_id'] for brief in card['asset_briefs']}
    for row in card['entities']:
        if row['disposition'] == 'omit' or row['id'] in issued:
            continue
        requirement = asset_requirements(card, row['id'])
        frames = set(row['participation']['frames']) | set(row['location_and_support']['frames'])
        for part in requirement['parts']:
            frames.update(part['role']['frames'])
            frames.update(part['observed_motion_or_fixed_relation']['frames'])
        for site in requirement['attachment_sites']:
            frames.update(site['location']['frames'])
        visual = list(evidence_sources(packet, frames, evidence_root))
        notes = [note for note in review['findings'] if frames.intersection(note['frames'])]
        path = asset_folder/f'资产_{len(asset_paths)+1:02d}.json'
        dump(path, dict(binding=binding, **requirement, observed_samples=visual, review_notes=notes))
        asset_paths.append(path.name)
        scene.append(f'- [{row["id"]} · {row["name"]}]({path.name})')
    write_markdown(asset_folder/'场景布设.md', scene, evidence_paths)
    dump(asset_folder/'场景布设.json', dict(binding=binding, scene=card['scene'], entities=card['entities'],
        parts=card['parts'], effects=card['effects'], event_work_orders=event_index,
        asset_work_orders=asset_paths, observed_samples=scene_evidence,
        review_notes=review['findings'], scene_setup=setup))
