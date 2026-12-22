"""Explicit optional EigenDEXplore proposal adapter, without its task runner.

Uses the already audited public adapter/proposal/RMS-normalization components.
No cold-start, physics install, reference replacement or latent policy is used.
The public component currently binds canonical right fingers; every other
coordinate retains native full-space proposals. No guessed left-hand mirroring.
"""
from pathlib import Path
import math

from .control_seed import digest


def load_eigen(spec, model_path, config):
    import mujoco
    import torch
    import yaml
    from action_bench.artifacts import PCAArtifact
    from action_bench.hands import load_hand_layout
    from action_bench.benchmarks.spider.adapter import SpiderEigenProposalAdapter
    from action_bench.benchmarks.spider.proposal import EigenProposal
    from action_bench.benchmarks.spider.sampling import normalize_basis
    from action_bench.benchmarks.spider.rank import retained_rank_from_spectrum
    if set(spec) != {'artifact', 'input_sha256', 'retained_variance', 'host_name_map', 'seed'}:
        raise ValueError('Eigen requires an explicit host-owned artifact and component binding')
    root = Path(spec['artifact']).resolve()
    actual = {str(p.relative_to(root)): digest(p) for p in root.rglob('*') if p.is_file()}
    if not actual or actual != spec['input_sha256']:
        raise ValueError('Eigen artifact contents differ from the frozen provider specification')
    retained = spec['retained_variance']
    if isinstance(retained, bool) or not isinstance(retained, (int, float)) or not math.isfinite(retained) or not 0 < retained <= 1:
        raise ValueError('Explicit retained-variance fraction required')
    if type(spec['seed']) is not int or spec['seed'] < 0:
        raise ValueError('Explicit nonnegative independent proposal seed required')
    manifest = yaml.safe_load((root/'manifest.yaml').read_text())
    layout = load_hand_layout(manifest['canonical_hand_layout'])
    artifact = PCAArtifact.load(root, hand_layout=layout)
    rank = retained_rank_from_spectrum(artifact.explained_variance, retained)
    model = mujoco.MjModel.from_binary_path(str(model_path))
    names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    adapter = SpiderEigenProposalAdapter.from_artifact(root, control_joint_names=names,
        host_name_map=spec['host_name_map'], k=rank, device=config.device, dtype=torch.float32)
    normalized = normalize_basis(adapter, artifact_path=root,
        target_rms=config.joint_noise_scale*config.last_ctrl_noise_scale,
        retained_variance=retained, artifact_layout=layout)
    proposal = EigenProposal(adapter=adapter, device=config.device, seed=spec['seed'])
    return proposal, dict(provider='EigenDEXplore audited optional proposal components',
        artifact_sha256=actual, retained_variance=retained, rank=rank,
        bound_finger_controls=adapter.finger_control_indices.detach().cpu().tolist(),
        normalization=normalized, seed=spec['seed'], canonical_side=layout.side,
        variant='Independent additive innovations about current physical centre; no persistent latent centre',
        official_paper_result_reproduced=False, cold_start_used=False, physics_modified=False)
