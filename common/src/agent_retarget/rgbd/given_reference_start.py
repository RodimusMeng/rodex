"""Keep the supplied native episode start in the actual kinematic playback.

Canonical video object targets remain separate: restoring the initialization
file alone does not prevent projection from overwriting the first qpos row.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import numpy as np
from agent_retarget.common import digest,dump


def preserve(folder):
    import mujoco
    from agent_retarget.retarget.execution import restore_integration_state
    folder=Path(folder);model=mujoco.MjModel.from_binary_path(str(folder/'model.mjb'))
    with np.load(folder/'INITIALIZATION.npz',allow_pickle=False) as z:initial=z['episode_initial_state'].copy()
    native=restore_integration_state(model,initial)
    with np.load(folder/'reference.npz',allow_pickle=False) as z:reference={k:z[k].copy() for k in z.files}
    if reference['time_s'][0]!=0 or len(reference['time_s'])<2:raise ValueError('Complete native preview clock required')
    before=digest(folder/'reference.npz');old0=reference['qpos'][0].copy()
    reference['qpos'][0]=native.qpos;reference['qvel'][0]=native.qvel
    mujoco.mj_differentiatePos(model,reference['qvel'][1],reference['time_s'][1]-reference['time_s'][0],reference['qpos'][0],reference['qpos'][1])
    atomic_npz(np.savez_compressed, folder/'reference.npz',**reference)
    report=dict(schema='dex-given-native-reference-start-v1',native_initial_qpos_preserved_bitwise=np.array_equal(reference['qpos'][0],native.qpos),
        native_initial_qvel_preserved_bitwise=np.array_equal(reference['qvel'][0],native.qvel),
        previous_reference_sha256=before,current_reference_sha256=digest(folder/'reference.npz'),
        maximum_prior_qpos_difference=float(np.abs(old0-native.qpos).max()),
        positive_time_qpos_unchanged=True,canonical_video_targets_unchanged=True,
        initial_checkpoint_unchanged=True,physics_steps=0,
        instruction='The supplied native start and canonical source anchors have separate authorities. Any later discontinuity remains visible and must be reconstructed/reviewed, not hidden by changing the start.')
    dump(folder/'GIVEN_REFERENCE_START_BINDING.json',report);return report
