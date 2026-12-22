"""Read-only, explicitly admitted development teachers, not task answers.

Reuse the case publication seal, existing peer scores and actual stage traces.
This adapter neither evaluates physics nor publishes or invokes a skill.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import re
from types import MappingProxyType

import numpy as np

from .export import case_manifest, file_hash
from .rsi import development_traces


def _public(value):
    if isinstance(value, dict):
        hidden={'input_sha256','output_sha256','image_paths','path','ctrl','controls',
                'qpos','qvel','initial_integration_state','control_seed','answer_controls'}
        return {key:_public(item) for key,item in value.items()
                if key not in hidden and not key.startswith('private_')}
    if isinstance(value, list):
        return [_public(item) for item in value]
    if isinstance(value, str):
        # Keep reusable source code readable while removing host literals.
        # Source identities in the recorded recipe remain attributed examples,
        # never a permitted dispatch condition or an executable teacher answer.
        return re.sub(r'(?<![\w])/(?:data|home|Users|private|tmp)/[^\s\'"<>\]\[{}(),;]+',
                      '[host artifact]', value)
    return value


class DevelopmentExperience:
    def __init__(self, manifest_path, *, forbidden_source_ids):
        self.manifest_path=Path(manifest_path).resolve()
        self._hashes={str(self.manifest_path):file_hash(self.manifest_path)}
        manifest=json.loads(self.manifest_path.read_text())
        if (manifest.get('schema')!='dex-rsi-development-experience-v1'
                or manifest.get('split')!='development'
                or manifest.get('counts_as_independent_source') is not False
                or manifest.get('publishable') is not False):
            raise ValueError('Explicit nonpublishable development teacher manifest required')
        self._declared={str(Path(p).resolve()):h for p,h in manifest['input_sha256'].items()}
        self._trusted={}
        self._rows=[]
        forbidden=set(forbidden_source_ids)
        for source in manifest['rows']:
            if source['source_id'] in forbidden:
                raise ValueError('Development experience overlaps a validation/test source')
            self._rows.append(self._load_pair(source))
        if not self._rows:
            raise ValueError('No explicitly admitted development experiences')
        self.check()

    @property
    def input_sha256(self):
        return MappingProxyType({**self._declared,**self._hashes})

    def check(self):
        for name,signature in {**self._declared,**self._hashes}.items():
            if file_hash(name)!=signature:
                raise ValueError('Frozen development experience changed: '+name)

    def _bind(self, path):
        path=Path(path).resolve();name=str(path)
        expected=self._declared.get(name) or self._trusted.get(name)
        if expected is None or file_hash(path)!=expected:
            raise ValueError('Unbound or changed development teacher dependency: '+name)
        self._hashes[name]=expected
        return path

    def _read(self, path):
        return json.loads(self._bind(path).read_text())

    def _case(self, path):
        case=Path(path).resolve()
        publication=self._bind(case/'provenance/PUBLICATION.json')
        exported=case_manifest(case.parent,case)
        if exported.get('state')!='sealed' or not exported.get('delivery_complete'):
            raise ValueError('A teacher needs a completely sealed real execution')
        for item in exported['files']:
            self._trusted[str((case.parent/item['path']).resolve())]=item['sha256']
        self._trusted[str(publication)]=file_hash(publication)
        result=self._read(case/'metrics/RESULT.json')
        if result.get('infrastructure_or_execution_error') or not result.get('delivery_complete'):
            raise ValueError('Program faults cannot be admitted as successful development teachers')
        entry=result['entries'][result['canonical_execution_entry']]
        if not entry.get('complete') or not entry.get('physical_valid'):
            raise ValueError('Teacher canonical execution is incomplete or physically invalid')
        candidate=(case/entry['metrics']).resolve().parent.parent
        if not candidate.is_relative_to(case):
            raise ValueError('Canonical teacher candidate escapes its case')
        report=self._read(candidate/'execution/EXECUTION.json')
        if (not report.get('full_source_coverage') or not report.get('independently_replayed')
                or report.get('failure') or not report.get('replay',{}).get('verified')):
            raise ValueError('Complete independent replay is required')
        archive=self._bind(candidate/'execution/execution.npz')
        if report.get('execution_sha256')!=file_hash(archive):
            raise ValueError('Teacher execution receipt does not bind its real arrays')
        model=self._bind(candidate/'execution/model.mjb')
        # Prepared models may be a read-only alias outside retarget/. Their
        # expected bytes come from the already sealed executed model, never
        # from trusting the current alias contents or guessing an old path.
        self._trusted[str((candidate/'prepared/model.mjb').resolve())]=file_hash(model)
        if file_hash(model)!=file_hash(self._bind(candidate/'prepared/model.mjb')):
            raise ValueError('Teacher model differs from its original preparation')
        protocol=self._read(candidate/'execution/protocol.json')
        for key in ('maximum_penetration_m','maximum_joint_limit_violation'):
            if report['replay'][key]>protocol['config']['physical_thresholds'][key]:
                raise ValueError('Teacher violates its original physical standard')
        peer=self._read(case/entry['peer_metrics'])
        if (not peer.get('evaluation_complete') or not peer.get('complete_parent')
                or not peer.get('physical_valid') or peer['evaluator_sha256'] is None):
            raise ValueError('Existing full original-reference peer metrics required')
        aligned=self._bind((case/entry['peer_metrics']).parent/'aligned_poses.npz')
        if peer['arrays_sha256']!=file_hash(aligned):
            raise ValueError('Existing peer score arrays changed')
        # Bind all trace dependencies before using the existing read-only view;
        # no broker payload is returned to the authoring agent.
        for artifact in (case/'stages/retarget').rglob('*'):
            if artifact.is_file() and artifact.suffix in ('.json','.py'):
                self._bind(artifact)
        metrics=peer['variants'][peer['primary_variant']]
        return dict(case=case,candidate=candidate,archive=archive,model=model,
            protocol=protocol,peer=peer,metrics=metrics,result=result,report=report,
            traces=development_traces(case,'retarget'))

    def _load_pair(self, source):
        parent=self._case(source['parent_case']);child=self._case(source['candidate_case'])
        pair=self._read(source['paired_result']);human=self._read(source['human_review'])
        if (pair.get('schema')!='dex-rua-paired-attempts-v1'
                or pair['source_id']!=source['source_id']
                or any(side['peer']['source_id']!=source['source_id'] for side in (parent,child))
                or Path(pair['parent']['case']).resolve()!=parent['case']
                or Path(pair['candidate']['case']).resolve()!=child['case']
                or not pair.get('same_initial_state_model_source_and_clock')
                or not pair.get('original_gt_reference_exact')):
            raise ValueError('The teacher is not a bound same-condition original-source pair')
        for key in ('parent_candidate','candidate'):
            if key in source and Path(source[key]).resolve()!=(parent if key=='parent_candidate' else child)['candidate']:
                raise ValueError('Duplicated candidate path differs from the canonical result')
        if (file_hash(parent['model'])!=file_hash(child['model'])
                or parent['protocol']['config']!=child['protocol']['config']
                or parent['protocol']['object_bindings']!=child['protocol']['object_bindings']
                or parent['peer']['evaluator_sha256']!=child['peer']['evaluator_sha256']):
            raise ValueError('Pair model, physics, numerical budget or object scope changed')
        with np.load(parent['archive'],allow_pickle=False) as a,np.load(child['archive'],allow_pickle=False) as b:
            for key in ('initial_integration_state','ticks','source_clock_knots_s','execution_clock_knots_s','reference_source_time_s'):
                if not np.array_equal(a[key],b[key]):
                    raise ValueError('Pair original initial state or complete clock changed')
            for archive,record in ((a,parent),(b,child)):
                if len(archive['ctrl'])!=len(archive['ticks']) or len(archive['ticks'])!=record['peer']['execution_frames']:
                    raise ValueError('Teacher control coverage differs from its score')
        for name in ('reference.npz','INITIALIZATION.npz'):
            with np.load(self._bind(parent['candidate']/'prepared'/name),allow_pickle=False) as a, np.load(self._bind(child['candidate']/'prepared'/name),allow_pickle=False) as b:
                if set(a.files)!=set(b.files) or any(not np.array_equal(a[key],b[key]) for key in a.files):
                    raise ValueError('Pair original whole reference or initialization changed')
        for side,key in ((parent,'parent'),(child,'candidate')):
            if pair[key]['original_gt']!=side['metrics']:
                raise ValueError('Pair claims differ from the existing immutable peer metrics')
        deltas={k:child['metrics'][k]-parent['metrics'][k] for k in ('dexagent_epos_m','dexagent_erot_rad')}
        if (not all(math.isfinite(v) and v<=0 for v in deltas.values())
                or not any(v<0 for v in deltas.values())
                or pair.get('original_gt_tracking_pareto_improved') is not True):
            raise ValueError('Success-improvement teacher needs a real Pareto score improvement')
        if (human.get('schema')!='dex-human-development-review-v1'
                or human.get('reviewer')!='user'
                or human['assessment'].get('functional_goal_achieved') is not True
                or human['assessment'].get('improved_over_parent') is not True):
            raise ValueError('This successful development teacher requires attributed human confirmation')
        for name,signature in human['input_sha256'].items():
            p=Path(name);p=p if p.is_absolute() else child['case']/p
            if not p.resolve().is_relative_to(child['case']) or file_hash(self._bind(p))!=signature:
                raise ValueError('Human review is not bound to this real candidate')
        recipes=[]
        for selection in child['case'].glob('stages/retarget/*/RETARGET_CONDITIONING_SELECTION.json'):
            record=self._read(selection);selected=record['selected'];receipt=self._read(selected['receipt'])
            signature=file_hash(selected['receipt'])
            consumer=self._read(child['candidate']/'execution/RETARGET_CONDITIONING.json')
            if (selected['receipt_sha256']!=signature or consumer['sha256']!=signature
                    or Path(consumer['receipt']).resolve()!=Path(selected['receipt']).resolve()
                    or child['report'].get('retarget_conditioning',{}).get('receipt_sha256')!=signature
                    or self._read(receipt['recipe_path'])!=selected['recipe']):
                raise ValueError('Teacher recipe lacks its actual numerical consumer binding')
            live=sum(event.get('warmstart_mix',0)>0 and event.get('proposal_reachable') is True
                and any(abs(v)>0 for key in ('translation_correction_m','rotation_correction_rad') for v in event[key])
                for window in child['report'].get('windows',[])
                for event in window.get('live_object_relative_grasp_proposals',[]))
            static=False
            if receipt.get('robot_reference_changed'):
                with np.load(self._bind(child['candidate']/'prepared/reference.npz'),allow_pickle=False) as a, np.load(self._bind(receipt['reference_path']),allow_pickle=False) as b:
                    static=not np.array_equal(a['qpos'],b['qpos'])
            if not static and not live:
                raise ValueError('A stored recipe without a real numerical intervention is not this teacher')
            recipes.append(dict(reason=selected['reason'],recipe=selected['recipe'],
                robot_reference_changed=static,live_warmstart_requested=receipt['live_warmstart_requested'],
                actual_live_intervention_windows=live))
        if not recipes:
            raise ValueError('This development teacher needs its actual robot-interaction recipe')
        return dict(summary=dict(index=len(self._rows),name=source['name'],source_id=source['source_id'],
                outcome='human_confirmed_success_with_gt_tracking_improvement',
                parent_metrics=parent['metrics'],candidate_metrics=child['metrics'],delta=deltas,
                cost=pair.get('costs'),human_assessment=human['assessment'],
                original_automatic_review_passed=child['result']['entries'][child['result']['canonical_execution_entry']].get('source_video_review_passed'),
                counts_as_independent_source=False,published_skill=False,
                method='Read-only paired development teacher; retrieve the actual recipe and program by index'),
            detail=dict(source_id=source['source_id'],recipes=recipes,parent_programs=parent['traces'],
                candidate_programs=child['traces'],human_review=human,
                usage='Generalize the mechanism from current hands, stages, geometry and allowed feedback. Never copy source IDs as conditions, read archived solution controls, or treat this teacher as held-out evidence or a published skill.'))

    def summary(self):
        self.check()
        return deepcopy(_public([row['summary'] for row in self._rows]))

    def inspect(self, index):
        self.check()
        if type(index) is not int or not 0<=index<len(self._rows):
            raise ValueError('Unknown explicitly admitted development experience')
        return deepcopy(_public(self._rows[index]['detail']))
