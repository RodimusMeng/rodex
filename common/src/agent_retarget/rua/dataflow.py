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


def task_view(flow, output):
    output = Path(output).resolve(); graph = Graph(); stages = {}
    cost=graph.artifact(output/'provenance/COST.json','cost','Measured whole-task cost; unknown usage retained')
    for row in flow.get('stages', []):
        key = (row['stage'], row.get('revision', 0), row.get('group'))
        stages[key] = dict(row)
    for (stage, revision, group), row in stages.items():
        folder = row.get('workspace')
        if folder is None and stage in ('reference','prelude','kinematic_retarget','native_dynamics'):
            candidate = output / 'stages' / stage
            if stage != 'prelude':
                candidate = candidate / f'revision_{revision:02d}'
            if candidate.exists():
                folder = candidate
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
        row['_graph_node'] = node
    for edge in flow.get('edges', []):
        revision = edge.get('revision', 0)
        src_rev = edge.get('source_revision', revision)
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
    p.add_argument('--task', type=Path, required=True)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    path = args.task / 'provenance/DATAFLOW.json'
    if not path.exists():
        path = args.task / 'DATAFLOW.json'
    value = task_view(read(path), args.task)
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'DATAFLOW.json', value); render(value, args.output / 'DATAFLOW.mmd')
