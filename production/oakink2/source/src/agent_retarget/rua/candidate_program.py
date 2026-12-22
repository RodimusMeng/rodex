"""Execute a RUA-written proposal selector at MPC boundaries, without model IO.

Selection programs and interaction programs are different immutable objects.
The former sees optimizer feedback; the latter receives only current model-bound
hand/object observations. Numeric adapters, credentials and evaluators stay out
of both generated Python processes.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

from agent_retarget.rgbd.visual_evidence import write
from agent_retarget.retarget.candidate_program import CandidateMixture, validate_allocation
from .program import execute, ToolFeedbackError
from .program_worker import validate_program
from .observe import obj


COMPONENT = obj(dict(generator=dict(enum=['stock', 'local', 'inherited', 'eigen', 'skill']),
    count=dict(type='integer', minimum=1), scale=dict(type='number', exclusiveMinimum=0, maximum=2),
    skill=dict(type=['string', 'null'])))
ALLOCATION = obj(dict(reason=dict(type='string', minLength=1),
    components=dict(type='array', minItems=1, maxItems=8, items=COMPONENT)))
TARGET = obj(dict(frame_type=dict(enum=['site', 'geom']), frame_name=dict(type='string', minLength=1),
    anchor_object_id=dict(type='string', minLength=1),
    position_object_m=dict(type='array', minItems=3, maxItems=3, items=dict(type='number')),
    quaternion_object_wxyz=dict(type='array', minItems=4, maxItems=4, items=dict(type='number')),
    position_cost=dict(type='number', minimum=0, maximum=200),
    orientation_cost=dict(type='number', minimum=0, maximum=200)))
SKILL_OUTPUT = obj(dict(hand=dict(enum=['left', 'right']),
    targets=dict(type='array', minItems=1, maxItems=8, items=TARGET),
    transition_s=dict(type='number', exclusiveMinimum=0)))


class ProgramLibrary:
    """Task-local candidates, not an automatically promoted RSI release."""
    def __init__(self, output, *, maximum_programs=4):
        self.output = Path(output)
        self.maximum_programs = maximum_programs
        self.records = {}
        self.candidates_created = 0

    def register(self, name, program, explanation, kind, *, inherited=False):
        if kind not in ('selector', 'skill') or not name.strip() or not explanation.strip():
            raise ToolFeedbackError('Name, explanation and program responsibility are required')
        validate_program(program, ())
        signature = hashlib.sha256(program.encode()).hexdigest()
        handle = kind+'_'+signature[:16]
        if handle in self.records:
            return self.public(handle)
        if not inherited and self.candidates_created >= self.maximum_programs:
            raise ToolFeedbackError('The declared program-candidate budget is exhausted')
        row = dict(name=name, program=program, explanation=explanation, kind=kind,
            program_sha256=signature, handle=handle,
            status='frozen_experience_input' if inherited else 'unvalidated_task_local_program',
            transferable_benefit_verified=False)
        folder = self.output/handle
        folder.mkdir(parents=True, exist_ok=False)
        (folder/'program.py').write_text(program)
        write(folder/'PROGRAM.json', row)
        self.records[handle] = row
        if not inherited:
            self.candidates_created += 1
        return self.public(handle)

    def public(self, handle):
        return {k: v for k, v in self.records[handle].items() if k != 'program'}

    def get(self, handle, kind):
        if handle not in self.records or self.records[handle]['kind'] != kind:
            raise ToolFeedbackError('Unknown program handle or wrong responsibility')
        row = self.records[handle]
        if hashlib.sha256(row['program'].encode()).hexdigest() != row['program_sha256']:
            raise RuntimeError('Immutable generated program changed')
        return row


class CandidateProgram:
    def __init__(self, output, library, selector, bindings, intervals, active_hands,
                 *, maximum_pose_solves=64, eigen=None):
        library.get(selector, 'selector')
        self.output, self.library, self.selector = Path(output), library, selector
        self.bindings, self.intervals = deepcopy(bindings), deepcopy(intervals)
        self.active_hands = list(active_hands)
        self.maximum_pose_solves, self.eigen = maximum_pose_solves, eigen
        self.pose_solves = 0
        self.windows = 0
        self.wall_s = 0.
        self.programs_executed = 0

    def begin_window(self, model, data, cfg, seed, start, center, previous):
        import torch
        from agent_retarget.retarget.skill_adapter import context, direction
        began = time.monotonic()
        folder = self.output/f'window_{self.windows:05d}'
        folder.mkdir(parents=True, exist_ok=False)
        source_s = float(seed.source_at(data.time))
        observed = context(model, data, self.bindings, self.active_hands)
        # Only public optimizer diagnostics from the preceding committed window.
        feedback = None if previous is None else {k: previous[k] for k in
            ('source_time_s', 'reward', 'valid_candidate_count', 'invalid_candidate_count',
             'candidate_program') if k in previous}
        available = ['stock', 'local', 'inherited']
        if self.eigen is not None:
            available.append('eigen')
        skills = [self.library.public(h) for h, row in self.library.records.items() if row['kind'] == 'skill']
        if skills:
            available.append('skill')
        public = dict(population=cfg.num_samples, iteration_count=cfg.max_num_iterations,
            horizon_s=cfg.horizon_steps*seed.control_hold_s, source_time_s=source_s,
            source_duration_s=float(seed.source_knots[-1]-seed.source_knots[0]),
            control_step=start, window_index=self.windows,
            intervals=[r for r in self.intervals if r['start_s'] <= source_s <= r['end_s']],
            previous_optimizer_feedback=feedback, physical_observation=observed,
            available_generators=available, skills=skills,
            pose_solves_remaining=self.maximum_pose_solves-self.pose_solves,
            allocation_contract=ALLOCATION)
        selector = self.library.get(self.selector, 'selector')
        selected = execute(selector['program'], public, [], folder/'selector',
            output_schema=ALLOCATION, wall_s=10, cpu_s=5)
        self.programs_executed += 1
        if not selected['ok']:
            raise RuntimeError('Candidate selector program failed; inspect its actual program feedback')
        allocation = selected['value']
        parts = validate_allocation(allocation, cfg.num_samples, available)
        deltas = {}
        for handle in sorted({p['skill'] for p in parts if p['generator'] == 'skill'}):
            if self.pose_solves >= self.maximum_pose_solves:
                raise RuntimeError('Declared numerical skill budget exhausted; no hidden fallback')
            skill = self.library.get(handle, 'skill')
            # No selector history, source IDs, arbitrary paths, evaluator or
            # stored hand-specific joint solution enters a reusable skill.
            skill_context = dict(context(model, data, self.bindings, self.active_hands, surface_geometry=True),
                interaction_intervals=public['intervals'],
                allowed_hands=self.active_hands, output_contract=SKILL_OUTPUT)
            result = execute(skill['program'], skill_context, [], folder/handle/'program',
                output_schema=SKILL_OUTPUT, wall_s=10, cpu_s=5)
            self.programs_executed += 1
            if not result['ok']:
                raise RuntimeError('Interaction skill program failed; inspect its actual feedback')
            self.pose_solves += 1
            delta, report = direction(model, data, self.bindings, self.active_hands,
                result['value'], cfg.horizon_steps, seed.control_hold_s)
            write(folder/handle/'ADAPTATION.json', report)
            deltas[handle] = torch.as_tensor(delta, device=center.device, dtype=center.dtype)
        inherited = torch.as_tensor(seed.window(start, cfg.horizon_steps),
            device=center.device, dtype=center.dtype)
        write(folder/'ALLOCATION.json', dict(program_sha256=selector['program_sha256'],
            actual_allocation=allocation, control_step=start, source_time_s=source_s,
            numerical_skill_calls=self.pose_solves, state_changed=False))
        self.windows += 1
        self.wall_s += time.monotonic()-began
        write(self.output/'COST.json', dict(windows=self.windows, programs_executed=self.programs_executed,
            numerical_skill_calls=self.pose_solves, wall_s=self.wall_s,
            model_calls_inside_physics=0, final_evaluator_access=False))
        return CandidateMixture(cfg.num_samples, allocation, inherited, deltas, self.eigen)
