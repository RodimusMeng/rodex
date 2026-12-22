"""Unverified full-source initialization for RUA1's numerical search.

It is deliberately not a ControlSeed. A kinematic proposal can initialize
search without first executing a known-bad rollout or forging replay evidence.
Only robot commands are provided; object motion remains a tracking objective.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .control_schedule import ControlSchedule
from .control_seed import digest
from .contracts import validate_protocol


@dataclass(frozen=True)
class ControlProposal(ControlSchedule):
    model_path: Path
    model_sha256: str
    reference_sha256: str
    initial_state: np.ndarray
    controls: np.ndarray
    terminal_control: np.ndarray
    ticks: np.ndarray
    source_knots: np.ndarray
    execution_knots: np.ndarray
    integration_dt_s: float
    control_hold_s: float
    origin: str
    maximum_target_clipping: float

    @classmethod
    def from_reference(cls, parent, reference_path, protocol):
        from agent_retarget.scene_init.pipeline import restore
        from .execution import integration_state
        from .reference import resample
        import json
        validate_protocol(protocol)
        parent, reference_path = Path(parent).resolve(), Path(reference_path).resolve()
        model, data = restore(parent)
        dt, hold = float(model.opt.timestep), float(protocol['control_hold_s'])
        nominal = round(hold / dt)
        if abs(dt - protocol['integration_dt_s']) > 1e-12 or nominal < 1 or abs(nominal * dt - hold) > 1e-12:
            raise ValueError('Proposal cannot change the fixed physical/control clocks')
        with np.load(reference_path, allow_pickle=False) as z:
            raw = {key: z[key].copy() for key in z.files}
        bindings = json.loads((parent / 'BINDINGS.json').read_text())
        q, _, clock = resample(model, raw, bindings, hold, 0)
        joints = model.actuator_trnid[:, 0]
        if np.any(model.jnt_type[joints] < 2):
            raise ValueError('Proposal requires scalar robot joint actuators')
        targets = q[:, model.jnt_qposadr[joints]].copy()
        # Match the original SPIDER runner's horizon initialization, not the
        # one-step-ahead diagnostic actuator playback. Clock/tail stay full.
        if not np.isfinite(targets).all():
            raise ValueError('Nonfinite proposed actuator targets')
        limited = model.actuator_ctrllimited.astype(bool)
        excess = np.maximum(np.maximum(model.actuator_ctrlrange[limited, 0] - targets[:, limited],
                            targets[:, limited] - model.actuator_ctrlrange[limited, 1]), 0)
        targets[:, limited] = np.clip(targets[:, limited], model.actuator_ctrlrange[limited, 0],
                                      model.actuator_ctrlrange[limited, 1])
        controls, terminal = targets[:-1].copy(), targets[-1].copy()
        ticks = np.diff(np.ceil(clock / dt - 1e-9).astype(np.int64))
        if np.any(ticks < 1) or np.any(ticks[:-1] != nominal) or ticks[-1] > nominal:
            raise ValueError('Incomplete or inconsistent control-clock proposal')
        initial = integration_state(model, data)
        sk = np.array([clock[0], clock[-1]])
        ek = sk + float(data.time)
        for value in (initial, controls, terminal, ticks, sk, ek):
            value.flags.writeable = False
        return cls(parent / 'model.mjb', digest(parent / 'model.mjb'), digest(reference_path),
                   initial, controls, terminal, ticks, sk, ek, dt, hold, str(reference_path),
                   float(excess.max(initial=0)))

    def window(self, start, count):
        result = super().window(start, count)
        result[np.arange(start, start + count) >= len(self.controls)] = self.terminal_control
        return result

    def provenance(self):
        return dict(kind='unverified_control_proposal', origin=self.origin,
                    model_sha256=self.model_sha256, reference_sha256=self.reference_sha256,
                    source_duration_s=float(self.source_knots[-1] - self.source_knots[0]),
                    execution_duration_s=self.duration_s, control_frames=len(self.controls),
                    maximum_target_clipping=self.maximum_target_clipping,
                    upstream_execution_available=False, reference_solution_published=False,
                    control_solution_is_ground_truth=False, downstream_object_state_resets=False)
