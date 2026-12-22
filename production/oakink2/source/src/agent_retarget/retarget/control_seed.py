"""An executed control solution passed between retarget stages.

Controls initialize the next optimizer. Archived object states are evidence,
never a way to reset or drive passive objects during downstream execution.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from .control_schedule import ControlSchedule


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class ControlSeed(ControlSchedule):
    model_path: Path
    model_sha256: str
    execution_sha256: str
    protocol_sha256: str
    evidence_sha256: str
    initial_state: np.ndarray
    controls: np.ndarray
    ticks: np.ndarray
    source_knots: np.ndarray
    execution_knots: np.ndarray
    integration_dt_s: float
    control_hold_s: float
    origin: str

    @classmethod
    def load(cls, source, replay_evidence):
        """Load a sealed solution and host-produced independent replay witness.

        The host owns the witness. An agent-authored receipt is not admissible.
        Loading does not certify task success or source-video faithfulness.
        """
        import mujoco
        source, replay_evidence = Path(source).resolve(), Path(replay_evidence).resolve()
        evidence = json.loads(replay_evidence.read_text())
        if evidence.get('verified') is not True or evidence.get('full_source_coverage') is not True:
            raise ValueError('A full independently replayed control solution is required')
        if evidence.get('error'):
            raise ValueError('Replay evidence contains an execution error')
        hashes = evidence['input_sha256']
        for name in ('model.mjb', 'execution.npz', 'protocol.json'):
            if digest(source / name) != hashes[name]:
                raise ValueError('Upstream solution changed after replay: ' + name)
        protocol = json.loads((source / 'protocol.json').read_text())
        config = protocol['config']
        thresholds = config['physical_thresholds']
        for key in ('maximum_penetration_m', 'maximum_joint_limit_violation'):
            if not np.isfinite(evidence[key]) or evidence[key] > thresholds[key]:
                raise ValueError('Initial solution violates the fixed physical threshold: ' + key)
        model = mujoco.MjModel.from_binary_path(str(source / 'model.mjb'))
        with np.load(source / 'execution.npz', allow_pickle=False) as archive:
            required = ('initial_integration_state', 'ctrl', 'ticks',
                        'source_clock_knots_s', 'execution_clock_knots_s', 'time_s')
            arrays = {key: np.array(archive[key], copy=True) for key in required}
        initial, controls, ticks, sk, ek, times = (arrays[key] for key in required)
        if any(not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError('Nonfinite initial solution')
        if controls.ndim != 2 or controls.shape != (len(ticks), model.nu) or len(times) != len(ticks) or not len(ticks):
            raise ValueError('Truncated control solution')
        if not np.issubdtype(ticks.dtype, np.integer) or np.any(ticks < 1):
            raise ValueError('Control durations must be positive integral microsteps')
        dt, hold = float(model.opt.timestep), float(config['control_hold_s'])
        nominal = round(hold / dt)
        if abs(dt - config['integration_dt_s']) > 1e-12 or nominal < 1 or abs(nominal * dt - hold) > 1e-12:
            raise ValueError('Model and control clocks differ')
        if np.any(ticks[:-1] != nominal) or ticks[-1] > nominal:
            raise ValueError('Seed must use the fixed control clock, with only a terminal partial hold')
        if sk.ndim != 1 or ek.shape != sk.shape or len(sk) < 2 or np.any(np.diff(sk) <= 0) or np.any(np.diff(ek) <= 0):
            raise ValueError('Invalid complete source/execution clock mapping')
        from .execution import restore_integration_state
        initial_data = restore_integration_state(model, initial)
        elapsed = np.cumsum(ticks) * dt
        if not np.allclose(times, initial_data.time + elapsed, atol=1e-7, rtol=0):
            raise ValueError('Controls are not an uninterrupted execution')
        if abs(initial_data.time - ek[0]) > 1e-7 or not ek[-1]-1e-7 <= times[-1] <= ek[-1]+dt+1e-7:
            raise ValueError('Seed does not cover its entire execution clock')
        if evidence['control_frames'] != len(ticks) or evidence['microsteps'] != int(ticks.sum()):
            raise ValueError('Replay witness covers a different control sequence')
        limited = model.actuator_ctrllimited.astype(bool)
        if np.any(controls[:, limited] < model.actuator_ctrlrange[limited, 0] - 1e-7) or np.any(controls[:, limited] > model.actuator_ctrlrange[limited, 1] + 1e-7):
            raise ValueError('Seed contains out-of-range actuator controls')
        # Read-only arrays prevent an optimizer from mutating its parent solution.
        for value in arrays.values():
            value.flags.writeable = False
        return cls(source/'model.mjb', hashes['model.mjb'], hashes['execution.npz'],
                   hashes['protocol.json'], digest(replay_evidence), initial, controls, ticks, sk, ek, dt, hold,
                   str(source))

    def require_protocol(self, protocol):
        """Bind downstream search to the protocol that the replay witnessed."""
        path = Path(self.origin) / 'protocol.json'
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.protocol_sha256:
            raise ValueError('Upstream protocol changed after independent replay')
        if protocol != json.loads(raw)['config']:
            raise ValueError('Retarget must retain the upstream physical/search protocol')

    def provenance(self):
        return dict(kind='executed_control_seed', origin=self.origin,
                    model_sha256=self.model_sha256, execution_sha256=self.execution_sha256,
                    protocol_sha256=self.protocol_sha256,
                    replay_evidence_sha256=self.evidence_sha256,
                    source_duration_s=float(self.source_knots[-1]-self.source_knots[0]),
                    execution_duration_s=self.duration_s, control_frames=len(self.controls),
                    control_solution_is_ground_truth=False, downstream_object_state_resets=False)
