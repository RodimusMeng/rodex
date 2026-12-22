"""Durable control checkpoints and independent evaluation, without planner imports."""
import os, tempfile, time
from pathlib import Path
import numpy as np
from .execution import integration_state, audit_replay
from .evaluator import evaluate


def checkpoint(path, model, executor, initial, *, timing=None):
    """Atomically replace a complete committed prefix, including solver context."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    arrays=executor.arrays()
    arrays.update(initial_integration_state=initial,
                  final_integration_state=executor.completed_integration_state.copy())
    if timing is not None:
        arrays.update(reference_source_time_s=timing.source_at(arrays['time_s']),
            source_clock_knots_s=timing.source_knots,execution_clock_knots_s=timing.execution_knots)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',suffix='.partial',delete=False) as f:
            temporary=Path(f.name);np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
        os.replace(temporary,path)
    finally:
        if temporary is not None and temporary.exists():temporary.unlink()
    return arrays


def audit_and_evaluate(model, execution, reference_qpos, bindings, stages, duration_s, config, point_sets, *, score_clock=None,assemblies=None,reference_object_poses=None,interaction_contract=None,object_geometry=None):
    """Controls are freshly integrated; contact records never come from planner reward."""
    began=time.monotonic()
    replay=audit_replay(model,execution['initial_integration_state'],execution,bindings,assemblies=assemblies)
    contacts=replay.pop('contact_observations')
    metrics=evaluate(model,execution,reference_qpos,bindings,replay,stages,duration_s,
        config['physical_thresholds'],observations=contacts,
        functional_thresholds=config['functional_thresholds'],point_sets=point_sets,score_clock=score_clock,reference_object_poses=reference_object_poses,
        interaction_contract=interaction_contract,object_geometry=object_geometry)
    return metrics,contacts,time.monotonic()-began
