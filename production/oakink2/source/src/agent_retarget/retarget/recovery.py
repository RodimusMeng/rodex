"""Recover from a replayed physical failure state, retaining the original run.

This is an explicitly labelled offline recovery branch. The prefix is freshly
integrated and compared, never reconstructed by setting object qpos. Numerical
crashes are not manipulation failures and cannot enter this route.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import json
import shutil
import numpy as np

from agent_retarget.rgbd.visual_evidence import digest, write
from .control_schedule import ControlSchedule
from .execution import ControlExecutor, restore_integration_state, integration_state, audit_replay


@dataclass(frozen=True)
class RecoverySchedule(ControlSchedule):
    model_path: Path
    model_sha256: str
    initial_state: np.ndarray
    controls: np.ndarray
    ticks: np.ndarray
    source_knots: np.ndarray
    execution_knots: np.ndarray
    integration_dt_s: float
    control_hold_s: float
    origin: str
    execution_sha256: str
    prefix_controls: int
    parent_source_end_s: float | None = None
    planning_controls: np.ndarray | None = None
    handoff_path: str | None = None
    planning_tail_controls: np.ndarray | None = None

    def __post_init__(self):
        for value in (self.initial_state,self.controls,self.ticks,self.source_knots,self.execution_knots,self.planning_controls,self.planning_tail_controls):
            if value is not None:value.flags.writeable=False

    def window(self,start,count):
        if self.planning_tail_controls is None:return super().window(start,count)
        if type(start) is not int or type(count) is not int or start<0 or count<1:
            raise ValueError('Expected nonnegative start and positive horizon')
        indices=np.minimum(np.arange(start,start+count),len(self.planning_tail_controls)-1)
        return self.planning_tail_controls[indices].copy()

    @property
    def partial(self):
        return bool(self.parent_source_end_s is not None and self.source_knots[-1] < self.parent_source_end_s-1e-7)

    def provenance(self):
        return dict(kind='replayed_failure_state_continuation', origin=self.origin,
            execution_sha256=self.execution_sha256, model_sha256=self.model_sha256,
            prefix_controls=self.prefix_controls, state_reset=False,
            control_frames=len(self.controls), source_start_s=float(self.source_knots[0]),
            source_end_s=float(self.source_knots[-1]), offline_recovery=True,
            parent_source_end_s=self.parent_source_end_s, partial_recovery_segment=self.partial,
            handoff_path=self.handoff_path, optimized_overlap_inherited=self.planning_controls is not None)

    def public(self):
        return {k:v for k,v in self.provenance().items() if k not in ('origin','handoff_path')}


def prepare(seed, failed_execution, control_index, output):
    """Commit one causal fork point, after a control endpoint, before searching."""
    import mujoco
    folder, output = Path(failed_execution).resolve(), Path(output).resolve()
    report = json.loads((folder/'EXECUTION.json').read_text())
    if (report.get('failure') or not report['full_source_coverage']
            or not report['independently_replayed'] or not report['replay']['verified']):
        raise ValueError('Recovery requires a complete numerical execution; errors need infrastructure repair')
    if digest(folder/'model.mjb') != seed.model_sha256:
        raise ValueError('Recovery cannot replace the upstream physical model')
    if report.get('execution_sha256') != digest(folder/'execution.npz'):
        raise ValueError('Original execution changed after replay')
    if json.loads((folder/'protocol.json').read_text())['config'] != json.loads(
            (Path(seed.origin)/'protocol.json').read_text())['config']:
        raise ValueError('Recovery cannot change the original protocol')
    with np.load(folder/'execution.npz', allow_pickle=False) as archive:
        original = {k: archive[k].copy() for k in archive.files}
    count = control_index+1
    if type(control_index) is not int or not 0 < count < len(seed.controls):
        raise ValueError('Recovery needs an actual control endpoint with source time remaining')
    for name, expected in [('initial_integration_state', seed.initial_state),
                           ('ticks', seed.ticks), ('source_clock_knots_s', seed.source_knots),
                           ('execution_clock_knots_s', seed.execution_knots)]:
        if not np.array_equal(original[name], expected):
            raise ValueError('First attempt changed initial state, scope or timing: '+name)
    model = mujoco.MjModel.from_binary_path(str(seed.model_path))
    data = restore_integration_state(model, original['initial_integration_state'])
    executor = ControlExecutor(model, data)
    maximum = 0.
    for i in range(count):
        executor.apply(original['ctrl'][i], int(original['ticks'][i]))
        for name, value in [('qpos', data.qpos), ('qvel', data.qvel), ('time_s', data.time)]:
            maximum = max(maximum, float(np.max(np.abs(value-original[name][i]))))
    if maximum > 1e-7:
        raise ValueError('Actual failure prefix is not reproducible under the existing replay tolerance')
    state = integration_state(model, data)
    mask = seed.execution_knots > data.time
    ek = np.r_[data.time, seed.execution_knots[mask]]
    sk = np.r_[seed.source_at(data.time), seed.source_knots[mask]]
    schedule = RecoverySchedule(seed.model_path, seed.model_sha256, state,
        seed.controls[count:].copy(), seed.ticks[count:].copy(), sk, ek,
        seed.integration_dt_s, seed.control_hold_s, str(folder), digest(folder/'execution.npz'), count,
        parent_source_end_s=float(seed.source_knots[-1]))
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/'failure_state.npz', integration_state=state)
    write(output/'FAILURE_STATE.json', dict(schedule.provenance(),
        full_original_retained=True, prefix_replay_max_error=maximum,
        physical_time_s=float(data.time), source_time_s=float(seed.source_at(data.time)),
        input_sha256={str(folder/name):digest(folder/name) for name in
            ('EXECUTION.json', 'model.mjb', 'execution.npz', 'protocol.json')}))
    return schedule


def bounded(schedule, end_control_index, commit_controls):
    """Reserve a recovery interval, leaving real source time for RUA2.

    The boundary is a planner commit boundary so splitting the remaining task
    does not add or remove a search window. It is chosen before execution.
    """
    count=end_control_index+1-schedule.prefix_controls
    if (type(end_control_index) is not int or not 0<count<len(schedule.controls)
            or type(commit_controls) is not int or commit_controls<1 or count%commit_controls):
        raise ValueError('Recovery handoff must leave a nonempty tail and lie on its fixed planner commit boundary')
    end=float(schedule.execution_knots[0]+schedule.ticks[:count].sum()*schedule.integration_dt_s)
    inside=schedule.execution_knots<end-1e-7
    return replace(schedule,controls=schedule.controls[:count].copy(),ticks=schedule.ticks[:count].copy(),
        execution_knots=np.r_[schedule.execution_knots[inside],end],
        source_knots=np.r_[schedule.source_knots[inside],schedule.source_at(end)],
        planning_tail_controls=schedule.planning_tail_controls if schedule.planning_tail_controls is not None else schedule.controls)


def _segment_arrays(seed, schedule, segment):
    """Validate a fully executed declared interval without pretending it is a task."""
    origin=Path(schedule.origin)
    if digest(origin/'execution.npz')!=schedule.execution_sha256:
        raise ValueError('Original execution was overwritten')
    report=json.loads((segment/'EXECUTION.json').read_text())
    if (report.get('failure') or not report.get('scope_complete',report['full_source_coverage'])
            or not report['independently_replayed'] or not report['replay']['verified']):
        raise ValueError('Incomplete interval cannot be handed off or combined')
    if report.get('execution_sha256') not in (None,digest(segment/'execution.npz')):
        raise ValueError('Segment changed after independent replay')
    with np.load(origin/'execution.npz',allow_pickle=False) as z: original={k:z[k].copy() for k in z.files}
    with np.load(segment/'execution.npz',allow_pickle=False) as z: suffix={k:z[k].copy() for k in z.files}
    for key,expected in [('initial_integration_state',schedule.initial_state),('ticks',schedule.ticks),
                         ('source_clock_knots_s',schedule.source_knots),('execution_clock_knots_s',schedule.execution_knots)]:
        if not np.array_equal(suffix[key],expected):raise ValueError('Executed segment scope/state changed: '+key)
    if len(suffix['ctrl'])!=len(schedule.controls) or len(original['ctrl'])<schedule.prefix_controls:
        raise ValueError('Segment or causal prefix controls are missing')
    arrays={k:np.concatenate((original[k][:schedule.prefix_controls],suffix[k]))
            for k in ('ctrl','ticks','qpos','qvel','time_s','reference_source_time_s')}
    arrays.update(initial_integration_state=seed.initial_state,final_integration_state=suffix['final_integration_state'])
    return original, suffix, arrays, report


def publish_handoff(seed, schedule, segment, output, *, readiness):
    """Publish a real recovery prefix and terminal state, not a task-success flag."""
    import mujoco
    segment,output=Path(segment).resolve(),Path(output).resolve()
    if not schedule.partial or not readiness.strip():raise ValueError('A predeclared recovery interval and purpose are required')
    original,suffix,arrays,report=_segment_arrays(seed,schedule,segment)
    protocol=json.loads((Path(schedule.origin)/'protocol.json').read_text())
    for key in ('maximum_penetration_m','maximum_joint_limit_violation'):
        if not np.isfinite(report['replay'][key]) or report['replay'][key]>protocol['config']['physical_thresholds'][key]:
            raise ValueError('Recovery segment violates original physical limits')
    end=float(suffix['time_s'][-1]);mask=seed.execution_knots<end-1e-7
    arrays.update(source_clock_knots_s=np.r_[seed.source_knots[mask],seed.source_at(end)],
        execution_clock_knots_s=np.r_[seed.execution_knots[mask],end])
    replay=audit_replay(mujoco.MjModel.from_binary_path(str(seed.model_path)),seed.initial_state,arrays,
        protocol['object_bindings'],assemblies=protocol.get('passive_assemblies'))
    contacts=replay.pop('contact_observations')
    if not replay['verified']:raise ValueError('Recovery prefix is not reproducible from original initial state')
    output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(seed.model_path,output/'model.mjb');write(output/'protocol.json',protocol)
    np.savez_compressed(output/'execution.npz',**arrays)
    write(output/'contact_observations.json',contacts)
    first=json.loads((Path(schedule.origin)/'EXECUTION.json').read_text())
    prefix_report=dict(report,status='recovery_handoff',scope_complete=True,full_source_coverage=False,
        control_frames=len(arrays['ctrl']),expected_control_frames=len(seed.controls),
        independently_replayed=True,replay=replay,execution_sha256=digest(output/'execution.npz'),
        executed_microsteps=int(arrays['ticks'].sum()),
        speculative_microsteps=first.get('speculative_microsteps',0)+report['speculative_microsteps'],
        wall_time_s=first.get('wall_time_s',0)+report['wall_time_s'],
        original_first_attempt=str(Path(schedule.origin)),recovery_segment=str(segment),task_success=None)
    write(output/'EXECUTION.json',prefix_report)
    if (segment/'continuation_warmstart.npz').exists():
        shutil.copyfile(segment/'continuation_warmstart.npz',output/'continuation_warmstart.npz')
    files=['model.mjb','protocol.json','execution.npz','EXECUTION.json','contact_observations.json']
    if (output/'continuation_warmstart.npz').exists():files.append('continuation_warmstart.npz')
    record=dict(schema='dex-recovery-handoff-v1',upstream_execution_sha256=seed.execution_sha256,
        upstream_model_sha256=seed.model_sha256,prefix_controls=len(arrays['ctrl']),
        source_time_s=float(seed.source_at(end)),physical_time_s=end,
        original_first_attempt=str(Path(schedule.origin)),readiness_objective=readiness,
        scope='Verified physical continuation state; semantic recovery/task success still requires downstream execution and review',
        task_success=None,source_end_s=float(seed.source_knots[-1]),state_reset=False,
        input_sha256={str(output/n):digest(output/n) for n in files})
    write(output/'HANDOFF.json',record)
    return record


def consume_handoff(seed, handoff):
    """RUA2 resumes the measured recovered state and inherits optimized overlap."""
    import mujoco
    handoff=Path(handoff).resolve();record=json.loads(handoff.read_text());folder=handoff.parent
    if (record.get('schema')!='dex-recovery-handoff-v1' or record.get('state_reset') is not False
            or record['upstream_execution_sha256']!=seed.execution_sha256
            or record['upstream_model_sha256']!=seed.model_sha256):
        raise ValueError('Recovery handoff belongs to another immutable problem')
    expected={str(folder/n) for n in ('model.mjb','protocol.json','execution.npz','EXECUTION.json','contact_observations.json')}
    if (folder/'continuation_warmstart.npz').exists():expected.add(str(folder/'continuation_warmstart.npz'))
    if set(record['input_sha256'])!=expected:raise ValueError('Recovery handoff artifact binding is incomplete')
    for path,signature in record['input_sha256'].items():
        if digest(path)!=signature:raise ValueError('Published recovery artifact changed')
    if digest(folder/'model.mjb')!=seed.model_sha256:raise ValueError('Recovery handoff changed the physical model')
    report=json.loads((folder/'EXECUTION.json').read_text())
    if (report.get('status')!='recovery_handoff' or report.get('failure')
            or report.get('full_source_coverage') is not False or report.get('scope_complete') is not True
            or not report.get('independently_replayed') or report.get('execution_sha256')!=digest(folder/'execution.npz')):
        raise ValueError('Recovery handoff lacks the verified partial-execution contract')
    protocol=json.loads((folder/'protocol.json').read_text())
    seed.require_protocol(protocol['config'])
    with np.load(folder/'execution.npz',allow_pickle=False) as z: arrays={k:z[k].copy() for k in z.files}
    count=record['prefix_controls']
    if type(count) is not int or not 0<count<len(seed.controls) or len(arrays['ctrl'])!=count:
        raise ValueError('Handoff must preserve a real prefix and leave task controls to execute')
    if not np.array_equal(arrays['initial_integration_state'],seed.initial_state) or not np.array_equal(arrays['ticks'],seed.ticks[:count]):
        raise ValueError('Handoff changed the original initial state or clock')
    model=mujoco.MjModel.from_binary_path(str(seed.model_path))
    replay=audit_replay(model,seed.initial_state,arrays,protocol['object_bindings'],assemblies=protocol.get('passive_assemblies'))
    if not replay['verified']:raise ValueError('Recovered state cannot be replayed from actual prefix controls')
    state=arrays['final_integration_state'];data=restore_integration_state(model,state)
    if (abs(data.time-record['physical_time_s'])>1e-7
            or abs(seed.source_at(data.time)-record['source_time_s'])>1e-7
            or record['source_end_s']!=seed.source_knots[-1]):raise ValueError('Handoff clock changed')
    mask=seed.execution_knots>data.time+1e-7
    ek=np.r_[data.time,seed.execution_knots[mask]];sk=np.r_[seed.source_at(data.time),seed.source_knots[mask]]
    planning=None
    warm=folder/'continuation_warmstart.npz'
    if warm.exists():
        with np.load(warm,allow_pickle=False) as z:
            if not np.array_equal(z['integration_state'],state):raise ValueError('Optimized overlap belongs to another state')
            planning=z['controls'].copy()
        horizon=round(protocol['config']['horizon_s']/seed.control_hold_s)
        if planning.shape!=(horizon,model.nu) or not np.isfinite(planning).all():raise ValueError('Invalid optimized overlap')
    return RecoverySchedule(seed.model_path,seed.model_sha256,state,seed.controls[count:].copy(),seed.ticks[count:].copy(),
        sk,ek,seed.integration_dt_s,seed.control_hold_s,str(folder),digest(folder/'execution.npz'),count,
        parent_source_end_s=float(seed.source_knots[-1]),planning_controls=planning,handoff_path=str(handoff))


def combine(seed, schedule, segment, output):
    """Audit prefix + recovered suffix from the original initial integration state."""
    import mujoco
    segment, output = Path(segment).resolve(), Path(output).resolve()
    origin = Path(schedule.origin)
    if schedule.partial:raise ValueError('A partial recovery is a handoff, not a full task')
    original,suffix,arrays,suffix_report=_segment_arrays(seed,schedule,segment)
    if len(arrays['ctrl'])!=len(seed.controls) or not np.array_equal(arrays['ticks'],seed.ticks):
        raise ValueError('Recovered task changed or truncated the original full scope')
    arrays.update(initial_integration_state=seed.initial_state,
        final_integration_state=suffix['final_integration_state'],
        source_clock_knots_s=seed.source_knots, execution_clock_knots_s=seed.execution_knots)
    protocol = json.loads((origin/'protocol.json').read_text())
    model = mujoco.MjModel.from_binary_path(str(seed.model_path))
    replay = audit_replay(model, seed.initial_state, arrays, protocol['object_bindings'],
                          assemblies=protocol.get('passive_assemblies'))
    contacts = replay.pop('contact_observations')
    if not replay['verified']:
        raise ValueError('Recovered whole-source controls failed independent original-state replay')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(seed.model_path, output/'model.mjb')
    write(output/'protocol.json', protocol)
    np.savez_compressed(output/'execution.npz', **arrays)
    write(output/'contact_observations.json', contacts)
    first = json.loads((origin/'EXECUTION.json').read_text())
    report = dict(suffix_report, status='executed', full_source_coverage=True,
        independently_replayed=True, control_frames=len(arrays['ctrl']),
        expected_control_frames=len(seed.controls), replay=replay,
        executed_microsteps=int(arrays['ticks'].sum()),
        speculative_microsteps=first.get('speculative_microsteps', 0)+suffix_report['speculative_microsteps'],
        wall_time_s=first.get('wall_time_s', 0)+suffix_report['wall_time_s'],
        model_sha256=digest(output/'model.mjb'), execution_sha256=digest(output/'execution.npz'),
        recovery=dict(schedule.provenance(), segment=str(segment),
            original_first_attempt=first.get('original_first_attempt',str(origin)), original_first_attempt_scored_separately=True,
            original_full_attempt_cost_included=True, online_recovery_claimed=False),
        windows=suffix_report['windows'])
    write(output/'EXECUTION.json', report)
    return report
