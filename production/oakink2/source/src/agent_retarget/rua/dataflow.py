"""Host-only data-flow views from actual stage, program and validation evidence.

This observer never calls tools, loads a simulator or returns its graph to an
agent. Declared capabilities are not drawn as executed tools. Failed/partial
programs and unused registered skills remain distinct from successful execution.
"""
from pathlib import Path
import hashlib
import json

from agent_retarget.rgbd.visual_evidence import digest, write


def read(path):
    return json.loads(Path(path).read_text())


class Graph:
    def __init__(self):
        self.nodes = {}; self.edges = []; self.issues = []; self.verified = {}

    def node(self, key, kind, label, **fields):
        identity = 'n' + hashlib.sha256(key.encode()).hexdigest()[:20]
        row = dict(id=identity, kind=kind, label=label, **fields)
        if identity in self.nodes and self.nodes[identity] != row:
            raise ValueError('Ambiguous data-flow evidence identity')
        self.nodes[identity] = row
        return identity

    def verified_digest(self,path):
        path=Path(path).resolve()
        def identity():
            st=path.stat()
            return (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
        key=identity()
        cached=self.verified.get(path)
        if cached is not None and key==cached[0]: return cached[1]
        signature=digest(path)
        if key!=identity(): raise ValueError('Dataflow evidence changed during verification')
        self.verified[path]=(key,signature)
        return signature

    def artifact(self, path, kind='artifact', label=None):
        path = Path(path).resolve()
        if not path.is_file():
            return None
        try:
            signature = self.verified_digest(path)
        except OSError as error:
            return self.issue(path, 'artifact_unreadable', error=error)
        return self._artifact_snapshot(path, signature, kind, label)

    def _artifact_snapshot(self, path, signature, kind='artifact', label=None):
        """Use bytes already read by the host, not another filesystem read."""
        path = Path(path).resolve()
        key = 'file:' + str(path)
        identity = 'n' + hashlib.sha256(key.encode()).hexdigest()[:20]
        if identity in self.nodes:
            row = self.nodes[identity]
            if row['sha256'] != signature:
                raise ValueError('Evidence changed during graph construction')
            if row['kind'] == 'artifact' and kind != 'artifact':
                row.update(kind=kind, label=label or path.name)
            return identity
        return self.node(key, kind, label or path.name, path=str(path), sha256=signature)

    def issue(self, path, reason, *, owner=None, error=None):
        path = str(Path(path).resolve())
        record = dict(path=path, reason=reason, evidence_verified=False,
                      error_type=type(error).__name__ if error else None,
                      error=str(error) if error else None)
        if record not in self.issues:
            self.issues.append(record)
        node = self.node('issue:'+json.dumps(record, sort_keys=True), 'evidence_issue',
                         reason+' / '+Path(path).name, **record)
        self.edge(owner, node, 'missing/unreadable evidence; execution not certified by this record')
        return node

    def edge(self, source, target, relation, **fields):
        if source is None or target is None:
            return
        row = dict(source=source, target=target, relation=relation, **fields)
        if row not in self.edges:
            self.edges.append(row)

    def value(self):
        return dict(schema='dex-rua-evidence-graph-v1', host_only=True,
                    evidence_is_not_task_success=True,
                    evidence_complete=not self.issues, evidence_issues=self.issues,
                    nodes=list(self.nodes.values()), relations=self.edges)


def program_evidence(graph, folder, owner):
    """All saved executor results, including nested procedures and MPC selectors."""
    folder = Path(folder)
    registered = {}
    for path in sorted(folder.glob('programs/*/PROGRAM.json')):
        try:
            row = read(path)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            graph.issue(path, 'program_registration_unreadable', owner=owner, error=error)
            continue
        node = graph.artifact(path, 'registered_program', row['kind'] + ': ' + row['name'])
        registered[row['program_sha256']] = node
        graph.edge(owner, node, 'registered program; execution/benefit not implied')
    producers = {}
    result_paths = set(folder.rglob('RESULT.json'))
    program_paths = set()
    # A program with execution inputs but no receipt is incomplete evidence,
    # unlike a registered program which has never been invoked.
    for source in folder.rglob('program.py'):
        parent = source.parent
        if (any((parent/name).is_file() for name in ('CONTEXT.json', 'EXECUTION_POLICY.json'))
                or ((parent/'OUTPUT_CONTRACT.json').is_file() and not (parent/'PROGRAM.json').is_file())):
            result_paths.add(parent/'RESULT.json')
            program_paths.add(parent/'RESULT.json')
    for path in sorted(result_paths):
        parent = path.parent
        try:
            raw_result = path.read_bytes()
            result = json.loads(raw_result)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            graph.issue(path, 'program_result_unreadable', owner=owner, error=error)
            continue
        # A provider's RESULT.json is not necessarily a program execution.
        required = {'ok', 'program_sha256', 'context_sha256', 'output_contract_sha256', 'tool_calls'}
        if not isinstance(result, dict) or not required <= set(result):
            if path in program_paths:
                graph.issue(path, 'incomplete_program_result', owner=owner)
            continue
        if type(result['ok']) is not bool or not isinstance(result['tool_calls'], list):
            graph.issue(path, 'invalid_program_result', owner=owner)
            continue
        snapshots = {}
        for name, key in (('program.py', 'program_sha256'), ('CONTEXT.json', 'context_sha256'),
                          ('OUTPUT_CONTRACT.json', 'output_contract_sha256')):
            try:
                signature = hashlib.sha256((parent/name).read_bytes()).hexdigest()
            except OSError as error:
                graph.issue(parent/name, 'program_input_unreadable', owner=owner, error=error)
                continue
            if signature != result[key]:
                raise ValueError('Program evidence changed: ' + str(parent / name))
            snapshots[name] = signature
        if len(snapshots) != 3:
            continue
        name = str(parent.relative_to(folder))
        result_signature = hashlib.sha256(raw_result).hexdigest()
        run = graph._artifact_snapshot(path, result_signature, 'program_execution', name + (' / returned' if result['ok'] else ' / error'))
        graph.edge(owner, run, 'executed program')
        graph.edge(registered.get(result['program_sha256']), run, 'executed registered code')
        for filename, kind, relation in (
            ('CONTEXT.json', 'context', 'read-only context'),
            ('TOOLS.json', 'tool_contract', 'allowed tool interfaces'),
            ('OUTPUT_CONTRACT.json', 'output_contract', 'required output type'),
            ('EXECUTION_POLICY.json', 'execution_policy', 'host execution limits')):
            artifact = (graph._artifact_snapshot(parent/filename, snapshots[filename], kind, name+' / '+filename)
                        if filename in snapshots else graph.artifact(parent/filename, kind, name+' / '+filename))
            graph.edge(artifact, run, relation)
        for index, call in enumerate(result['tool_calls']):
            feedback = call['feedback']
            node = graph.node(str(path) + ':call:' + str(index), 'tool_call',
                call['name'] + (' / returned' if feedback['ok'] else ' / error'),
                record=str(path), record_sha256=result_signature, call_index=index,
                tool=call['name'], program_ok=feedback['ok'], wall_s=call.get('wall_s'),
                # These are the existing public RPC values, not private provider files.
                arguments=dict(args=call['args'], kwargs=call['kwargs']), feedback=feedback)
            graph.edge(run, node, 'tool invocation')
            graph.edge(node, run, 'measured tool feedback')
            def handles(value):
                if isinstance(value, dict):
                    for key, child in value.items():
                        if (key == 'handle' or key.endswith('_handle')) and isinstance(child, str):
                            yield child
                        yield from handles(child)
                elif isinstance(value, list):
                    for child in value:
                        yield from handles(child)
            for handle in handles(call['kwargs']):
                graph.edge(producers.get(handle), node, 'consumed artifact handle', handle=handle)
            if feedback['ok']:
                for handle in handles(feedback.get('value')):
                    producers[handle] = node


def contact_archive_edges(graph,receipt,node):
    from agent_retarget.retarget.contact_ipc import indexed_session
    execution=read(receipt)
    binding=execution.get('contact_archive')
    if not binding: return
    target=graph.artifact(receipt,'independent_replay_receipt')
    graph.edge(node,target,'recorded native replay')
    m=Path(receipt).parent/binding['file']
    if execution['input_sha256'][m.name]!=binding['sha256']:
        raise ValueError('Replay and contact index bind different evidence')
    with indexed_session(m,binding['sha256']) as rows:
        meta=rows.metadata()
        manifest=graph._artifact_snapshot(m,binding['sha256'],'contact_endpoint_index')
        graph.edge(target,manifest,'sealed contact endpoints',format=meta['format'],
                   steps=len(rows),time_basis='source_s and sim_s',coordinates=meta['coordinates'])
        for name,sha in meta.get('dependencies',{}).get('inputs',{}).items():
            if Path(name).name!=name or execution['input_sha256'].get(name)!=sha:
                raise ValueError('Contact index was written against different replay inputs')
            graph.edge(graph._artifact_snapshot(m.parent/name,sha),manifest,'bound replay input')
        for item in meta['shards']:
            expected='CONTACTS.'+item['sha256']+'.arrow'
            if item['name']!=expected or Path(expected).name!=expected: raise ValueError('Invalid contact shard')
            shard=m.parent/expected
            if not shard.is_file() or shard.stat().st_size!=item['bytes']:
                graph.issue(shard,'missing_or_incomplete_contact_shard',owner=manifest)
                continue
            graph.edge(manifest,graph._artifact_snapshot(shard,item['sha256'],'contact_shard'),
                       'producer-sealed shard; requested batches verified on read')

def stage_evidence(graph, folder, node):
    folder = Path(folder)
    graph.edge(graph.artifact(folder / 'MODIFICATION_POLICY.json', 'mutation_policy'), node,
               'permitted mutations; separate from context/contract')
    handoff=folder/'INPUT.json'
    if handoff.exists():
        delivered=read(handoff)
        source=Path(delivered['source_receipt']) if delivered.get('source_receipt') else None
        intent=Path(delivered['observation']) if delivered.get('observation') else None
        if intent is not None:
            if delivered.get('input_sha256',{}).get(str(intent))!=digest(intent):
                raise ValueError('Provided source-intent evidence changed')
            kind=delivered.get('source_intent_kind','visual_observation_hypothesis')
            intent_node=graph.artifact(intent,'source_intent',kind)
            graph.edge(graph.artifact(source) if source else None,intent_node,'bound original source authority')
            graph.edge(intent_node,node,'read-only source intent; provided annotations are not model image findings')
    experience = folder / 'EXPERIENCE_INPUT.json'
    if experience.exists():
        row = read(experience)
        bundle = graph.node('bundle:' + row['bundle_sha256'], 'experience_version',
            'Experience / ' + row['bundle_sha256'][:12], bundle_sha256=row['bundle_sha256'])
        selected = graph.artifact(experience, 'role_projection', row['role'] + ' experience projection')
        graph.edge(bundle, selected, 'role-filtered retrieval')
        graph.edge(selected, node, 'read-only experience input')
    program_evidence(graph, folder, node)
    for receipt in sorted(folder.glob('operation_cycle/replays/*/execution/EXECUTION.json')):
        contact_archive_edges(graph,receipt,node)
    prior_path=folder/'PRIOR_EXECUTION.json'
    if prior_path.is_file():
        prior=read(prior_path)
        for name,key in (('binding','binding_sha256'),('public_evidence','public_evidence_sha256')):
            if digest(prior[name])!=prior[key]:
                raise ValueError('Previous execution observation changed')
        if any(digest(p)!=h for p,h in prior['input_sha256'].items()):
            raise ValueError('Previous execution inputs changed')
        observation=graph.artifact(prior_path,'prior_execution_evidence')
        graph.edge(graph.artifact(prior['public_evidence'],'public_runtime_feedback'),observation,
                   'permitted measured failure; no private evaluator feedback')
        graph.edge(observation,node,'read-only earlier attempt; original current initialization retained')
    # Preserve the actual v2 robot-reference chain, independently of whether
    # this task selected a dynamic sampling program. Configuration alone is
    # distinct from numerical consumption and subsequent physical execution.
    consumed=list(folder.glob('candidates/*/RETARGET_CONDITIONING.json'))
    conditioning_paths=set(folder.glob('conditioning/*/CONDITIONING.json'))
    conditioning_paths.update(folder.glob('rounds/*/drafts/*/conditioning/CONDITIONING.json'))
    # Offline residual programs can inherit an immutable earlier recipe.
    # Follow its explicit consumption receipt instead of relying on a local
    # directory name or drawing all historical proposals as executed.
    conditioning_paths.update(Path(read(p)['source_receipt']) for p in consumed)
    for path in sorted(conditioning_paths):
        record=read(path)
        if record.get('schema')!='dex-v2-robot-conditioning-v1':
            raise ValueError('Unknown retarget-conditioning evidence')
        for group in ('input_sha256','output_sha256','primitive_sha256'):
            if any(digest(p)!=h for p,h in record[group].items()):
                raise ValueError('V2 retarget-conditioning evidence changed')
        receipt=graph.artifact(path,'robot_conditioning','V2 robot-reference proposal; unexecuted')
        recipe=graph.artifact(record['recipe_path'],'interaction_recipe')
        reference=graph.artifact(record['reference_path'],'conditioned_robot_reference')
        graph.edge(node,recipe,'agent-selected robot interaction; original objects/clock fixed')
        graph.edge(recipe,reference,'existing v2 grasp-reference primitive')
        graph.edge(reference,receipt,'versioned numerical robot proposal; not human GT')
        for candidate in sorted(consumed):
            used=read(candidate)
            if (Path(used['source_receipt']).resolve()!=path.resolve()
                    or used['source_receipt_sha256']!=digest(path)):
                continue
            assembled=graph.artifact(candidate,'robot_conditioning_consumption')
            graph.edge(receipt,assembled,'consumed by actual solver assembly')
            solver=candidate.parent/'solver'
            for name in ('PROBLEM.json','INHERITED_PROBLEM.json'):
                assembled_path=solver/name
                if assembled_path.exists():
                    numerical=read(assembled_path).get('robot_reference_conditioning')
                    if not numerical or numerical['sha256']!=digest(path):
                        raise ValueError('Numerical solver did not bind the selected robot reference')
                    graph.edge(assembled,graph.artifact(assembled_path,'solver_input'),
                               'robot targets consumed; object targets and stock budget retained')
            execution=candidate.parent/'execution/EXECUTION.json'
            if execution.exists():
                actual=read(execution).get('retarget_conditioning')
                if not actual or actual['receipt_sha256']!=digest(path):
                    raise ValueError('Physical execution did not bind the selected retarget conditioning')
                graph.edge(assembled,graph.artifact(execution,'physical_execution'),
                           'actual full/failed execution; success requires independent evaluation')
    repair_result = folder/'REPAIR_RESULT.json'
    if repair_result.is_file():
        graph.edge(graph.artifact(folder/'provenance/TASK_SNAPSHOT.json', 'task_snapshot'), node,
                   'fixed task, public objective and library')
        graph.edge(node, graph.artifact(folder/'provenance/BUDGET.json','cost'),
                   'all charged repair work, including failed branches')
        result = graph.artifact(repair_result,'offline_repair_result')
        graph.edge(node,result,'offline selection after complete original-state execution')
        for path in sorted(folder.glob('candidates/*/EXPERIENCE.json')):
            row=read(path)
            experience=graph.artifact(path,'task_experience')
            draft=Path(row['draft'])
            program=Path(row['initializer_program'])
            execution=path.parent/'execution/execution.npz'
            if digest(draft)!=row['draft_sha256'] or digest(execution)!=row['execution_sha256']:
                raise ValueError('Offline repair lineage changed')
            graph.edge(graph.artifact(program,'initializer_program'),graph.artifact(draft,'draft_control'),
                       'generated complete robot-control initialization')
            graph.edge(graph.artifact(draft),graph.artifact(execution,'physical_execution'),
                       'full search from original initial state; not failure-state recovery')
            graph.edge(graph.artifact(execution),experience,'actual complete outcome and hypothesis evidence')
            graph.edge(experience,result,'considered by frozen public selection')


def task_view(flow, output):
    output = Path(output).resolve(); graph = Graph(); stages = {}
    cost=graph.artifact(output/'provenance/COST.json','cost','Measured whole-task cost; unknown legacy usage retained')
    for row in flow.get('stages', []):
        key = (row['stage'], row.get('revision', 0), row.get('group'))
        stages[key] = dict(row)
    for (stage, revision, group), row in stages.items():
        folder = row.get('workspace')
        if folder is None:
            if stage in ('reference', 'retarget', 'recovery'):
                candidate = output / 'stages' / stage / f'revision_{revision:02d}'
                if not candidate.exists(): candidate = output / stage
                if candidate.exists(): folder = candidate
            elif stage == 'retarget_continuation':
                candidate = output / 'stages/retarget' / f'after_recovery_{revision:02d}'
                if candidate.exists(): folder = candidate
        node = graph.node('stage:' + stage + ':' + str(revision) + ':' + str(group), 'stage',
            stage + ' / revision ' + str(revision) + (' / ' + group if group else '') +
            (' / ' + row['mode'] if row.get('mode') else '') + ' / ' + row['state'],
            stage=stage, revision=revision, group=group, state=row['state'],
            mode=row.get('mode'), physical_reference_complete=row.get('physical_reference_complete'))
        if folder:
            try:
                stage_evidence(graph, folder, node)
            except OSError as error:
                # The observer must not turn a missing archive into a second
                # task failure or invent successful evidence for that stage.
                graph.issue(error.filename or folder, 'stage_evidence_unreadable', owner=node, error=error)
        graph.edge(node,cost,'Included in whole-task cost; nested durations are not added twice')
        for item in row.get('candidates', []):
            for field in ('metrics', 'peer_metrics', 'video', 'video_source'):
                if item.get(field):
                    graph.edge(node, graph.artifact(item[field]), 'published ' + field)
        row['_graph_node'] = node
    for edge in flow.get('edges', []):
        revision = edge.get('revision', 0)
        src_rev = edge.get('source_revision', revision - 1 if edge['source'] == 'retarget' and edge['destination'] == 'reference' else revision)
        dst_rev = edge.get('destination_revision', revision)
        source = stages.get((edge['source'], src_rev, None), {}).get('_graph_node')
        target = stages.get((edge['destination'], dst_rev, None), {}).get('_graph_node')
        path = Path(edge['artifact'])
        try:
            signature = graph.verified_digest(path)
        except OSError as error:
            graph.issue(path, 'stage_handoff_unreadable', owner=source, error=error)
            continue
        if signature != edge['sha256']:
            raise ValueError('Stage handoff evidence changed')
        artifact = graph._artifact_snapshot(path, signature)
        graph.edge(source, artifact, 'published: ' + edge['payload'])
        graph.edge(artifact, target, 'consumed: ' + edge['payload'])
    return graph.value()


def rsi_view(output):
    output = Path(output).resolve(); graph = Graph()
    inputs = read(output / 'INPUTS.json'); plan = inputs['plan']
    if plan.get('mode') in ('solver_improvement', 'reference_improvement', 'pipeline_improvement'):
        return solver_rsi_view(output, plan)
    base = graph.artifact(plan['base_release'], 'experience_version', 'Frozen base experience')
    session = output / 'session/SESSION.json'
    if session.exists():
        agent = graph.artifact(session, 'rsi_session', 'RSI program revision / ' + read(session)['status'])
        graph.edge(base, agent, 'read-only base programs')
        program_evidence(graph, output / 'session', agent)
    else: agent = None
    bundles = {}
    for path in sorted((output / 'candidates').glob('*/EXPERIENCE.json')):
        node = graph.artifact(path, 'experience_candidate', path.parent.name + ' / merged candidate')
        bundles[path.parent.name] = node
        graph.edge(base, node, 'preserve base; apply named revisions')
        graph.edge(agent, node, 'proposed candidate')
    for path in sorted(output.glob('**/BATCH.json')):
        row = read(path)
        node = graph.artifact(path, 'task_batch', str(path.parent.relative_to(output)))
        graph.edge(node, agent if 'independent_test' not in path.parts else None, 'development/validation feedback')
        selected = next((bundles[p] for p in path.parts if p in bundles), base)
        if 'independent_test' not in path.parts: graph.edge(selected, node, 'execute merged system')
        tasks=[Path(r['task_result']) for r in row.get('rows',[]) if r.get('task_result')]
        if not tasks:tasks=sorted(path.parent.glob('task_*/RESULT.json'))
        for task in tasks:
            result=graph.artifact(task,'task_result')
            graph.edge(node,result,'actual complete/failed task record')
            value=read(task)
            if value.get('task_output'):
                child=Path(value['task_output'])/'provenance/DATAFLOW.json'
                if child.exists():
                    if value.get('input_sha256',{}).get(str(child))!=digest(child):
                        raise ValueError('Archived task data-flow evidence changed')
                    graph.edge(graph.artifact(child,'task_dataflow'),result,'recorded RUA1/RUA2/recovery/evaluation dataflow')
    for path in sorted((output / 'validation').glob('*/VALIDATION.json')):
        node = graph.artifact(path, 'validation', path.parent.name + ' / ' + ('accepted' if read(path)['accepted'] else 'rejected'))
        graph.edge(bundles.get(path.parent.name), node, 'host merged-system comparison')
        for source in read(path).get('input_sha256', {}):
            graph.edge(graph.artifact(source, 'task_result'), node, 'actual validation evidence')
    release = output / 'release/EXPERIENCE.json'
    if release.exists():
        row = read(release); node = graph.artifact(release, 'experience_version', 'Frozen validated release')
        graph.edge(graph.artifact(row['validation'], 'validation'), node, 'host publication after validation')
        test = output / 'independent_test/BATCH.json'
        if test.exists(): graph.edge(node, graph.artifact(test, 'task_batch', 'independent_test'), 'unseen use; no feedback to modifying agent')
    selection=output/'SELECTION.json'
    if selection.exists():
        row=read(selection)
        if digest(row['experience'])!=row['experience_sha256']:
            raise ValueError('Frozen independent-use selection changed')
        node=graph.artifact(selection,'experience_selection',row['kind'])
        graph.edge(graph.artifact(row['experience'],'experience_version'),node,'host freezes selected released experience')
        graph.edge(agent,node,'modification session ended before selection')
        test=output/'independent_test/BATCH.json'
        if test.exists():graph.edge(node,graph.artifact(test,'task_batch','independent_test'),'actual independent use; no modification feedback')
    return graph.value()


def solver_rsi_view(output, plan):
    """Five actual modification sessions, with terminal validation kept private."""
    graph = Graph()
    base = graph.artifact(plan['base_release'], 'experience_version', 'Frozen base experience')
    previous = base
    iteration_path=output/'ITERATIONS.json'
    iterations={r['iteration']:r for r in read(iteration_path).get('iterations',[]) if r.get('kind')=='candidate'} if iteration_path.exists() else {}
    feedback = graph.artifact(output/'baseline/development/BATCH.json', 'task_batch', 'Baseline development')
    graph.edge(base, feedback, 'full development execution')
    for number in range(1, 6):
        folder = output/'rounds'/f'round_{number:02d}'
        path = folder/'session/SESSION.json'
        agent = graph.artifact(path, 'rsi_session', f'Development revision {number}')
        if agent is None:
            continue
        graph.edge(previous, agent, 'read-only evaluated parent programs')
        graph.edge(feedback, agent, 'development feedback only')
        queues = graph.artifact(folder/'QUEUES.json', 'development_queues')
        graph.edge(feedback, queues, 'preserve success and failure tasks')
        graph.edge(queues, agent, 'diagnosis and improvement queues')
        program_evidence(graph, folder/'session', agent)
        candidate = graph.artifact(output/'candidates'/f'candidate_{number:03d}'/'EXPERIENCE.json',
                                   'experience_candidate', f'Candidate {number}; unpromoted')
        graph.edge(previous, candidate, 'inherit unchanged programs')
        graph.edge(agent, candidate, 'named revision')
        current = graph.artifact(output/'development'/f'candidate_{number:03d}'/'BATCH.json',
                                 'task_batch', f'Full development round {number}')
        graph.edge(candidate, current, 'execute complete development set')
        if iterations.get(number,{}).get('adopted_as_next_parent',False):
            previous = candidate
        feedback = current
    merged = graph.artifact(output/'merged_candidate/EXPERIENCE.json', 'experience_candidate', 'Final merged candidate')
    graph.edge(previous, merged, 'merge after five revisions; no release yet')
    recheck = graph.artifact(output/'merged_development/BATCH.json', 'task_batch', 'Full merged-development revalidation')
    graph.edge(merged, recheck, 'fresh complete development execution')
    validation = graph.artifact(output/'validation/merged/VALIDATION.json', 'validation', 'One terminal validation comparison')
    graph.edge(recheck, validation, 'full development non-regression evidence')
    for name, bundle in (('baseline/validation', base), ('validation/merged', merged)):
        batch = graph.artifact(output/name/'BATCH.json', 'task_batch', name)
        graph.edge(bundle, batch, 'fixed independent validation set')
        graph.edge(batch, validation, 'host-only comparison; no modification feedback')
    selection = output/'SELECTION.json'
    if selection.exists():
        value = read(selection)
        if digest(value['experience']) != value['experience_sha256']:
            raise ValueError('Frozen independent-use selection changed')
        selected = graph.artifact(value['experience'], 'experience_version')
        choice = graph.artifact(selection, 'experience_selection', value['kind'])
        graph.edge(validation, choice, 'host selects release or unchanged base')
        graph.edge(selected, choice, 'frozen selected programs')
        test = graph.artifact(output/'independent_test/BATCH.json', 'task_batch', 'Independent test')
        graph.edge(choice, test, 'unseen use; no edge back to revision')
    from .rsi_comparison import publish_comparison
    report = publish_comparison(output, plan)
    comparison = graph.artifact(report, 'development_comparison', 'Raw G0–G5 object GT losses and cost')
    graph.edge(graph.artifact(iteration_path), comparison, 'host-only raw generations; no best-of replacement')
    graph.edge(comparison, graph.artifact(output/'RSI_COMPARISON.html', 'development_comparison_view'),
               'per-case G5 beside G0; pending and failures retained')
    return graph.value()


def render(view, path):
    def quote(value):
        return str(value).replace('&', '&amp;').replace('"', '&quot;').replace('<', '&lt;').replace('>', '&gt;').replace('\n', ' ')
    lines = ['flowchart TB']
    for node in view['nodes']:
        lines.append('  ' + node['id'] + '["' + quote(node['label']) + '"]')
    for edge in view['relations']:
        lines.append('  ' + edge['source'] + ' -->|"' + quote(edge['relation']) + '"| ' + edge['target'])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--task', type=Path); p.add_argument('--rsi', type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    if bool(args.task) == bool(args.rsi): p.error('Choose one actual task or RSI cycle')
    if args.task:
        path = args.task / 'provenance/DATAFLOW.json'
        if not path.exists(): path = args.task / 'DATAFLOW.json'
        value = task_view(read(path), args.task)
    else: value = rsi_view(args.rsi)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'DATAFLOW.json', value); render(value, args.output / 'DATAFLOW.mmd')
