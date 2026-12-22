"""Program-selected proposals evaluated by the unchanged SPIDER rollout.

The original full population is drawn once per iteration, including its zero
noise centre. A program allocates that population; it never emits individual
actions or changes scoring, physics, iteration count or population size.
"""
from dataclasses import dataclass
import math


GENERATORS = ('stock', 'local', 'inherited', 'eigen', 'skill')


def validate_allocation(value, population, available):
    if not isinstance(value, dict) or set(value) != {'reason', 'components'}:
        raise ValueError('Candidate program must return reason and components')
    if not isinstance(value['reason'], str) or not value['reason'].strip():
        raise ValueError('Explain the proposal allocation')
    parts = value['components']
    if not isinstance(parts, list) or not 1 <= len(parts) <= 8:
        raise ValueError('One to eight proposal components required')
    total = 0
    stock = 0
    for part in parts:
        if not isinstance(part, dict) or set(part) != {'generator', 'count', 'scale', 'skill'}:
            raise ValueError('Unknown candidate component field')
        generator, count, scale, skill = (part[k] for k in ('generator', 'count', 'scale', 'skill'))
        if generator not in available or generator not in GENERATORS:
            raise ValueError('Requested candidate generator is unavailable')
        if type(count) is not int or count <= 0:
            raise ValueError('Component counts must be positive integers')
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or not 0 < scale <= 2:
            raise ValueError('Candidate scale must be finite and within (0,2]')
        if generator == 'stock':
            stock += count
            if scale != 1:
                raise ValueError('Stock exploration retains its original noise authority')
        if generator == 'skill':
            if not isinstance(skill, str) or not skill:
                raise ValueError('Skill proposals require a registered program handle')
        elif skill is not None:
            raise ValueError('Only skill proposals may select a skill')
        total += count
    if total != population or stock < 2:
        raise ValueError('Retain the complete population and both centre and full-space noisy exploration')
    # Stock owns row zero and at least one unchanged noisy draw. This is an
    # allocation detail, not a semantic rule about an object or failure type.
    return sorted(parts, key=lambda p: p['generator'] != 'stock')


@dataclass
class CandidateMixture:
    population: int
    allocation: dict
    inherited: object
    skill_deltas: dict
    eigen: object = None

    def __post_init__(self):
        self.available = ['stock', 'local', 'inherited']
        if self.eigen is not None:
            self.available.append('eigen')
        if self.skill_deltas:
            self.available.append('skill')
        self.parts = validate_allocation(self.allocation, self.population, self.available)
        for part in self.parts:
            if part['generator'] == 'skill' and part['skill'] not in self.skill_deltas:
                raise ValueError('Candidate program selected an unbound skill')
        self.history = []

    def sample(self, config, center, stock, params, iteration):
        import torch
        if stock.shape != (self.population, *center.shape) or self.inherited.shape != center.shape:
            raise ValueError('Proposal population or inherited horizon differs from the frozen plan')
        result = stock.clone()
        eigen = None
        start = 0
        for part in self.parts:
            end = start + part['count']
            kind, scale = part['generator'], part['scale']
            if kind == 'local':
                result[start:end] = center + scale * (stock[start:end] - center)
            elif kind == 'inherited':
                result[start:end] += scale * (self.inherited - center)
            elif kind == 'skill':
                delta = self.skill_deltas[part['skill']]
                if delta.shape != center.shape or not torch.isfinite(delta).all():
                    raise ValueError('Invalid bound skill proposal')
                result[start:end] += scale * delta
            elif kind == 'eigen':
                if eigen is None:
                    # Independent Eigen noise never advances the native stream.
                    eigen = self.eigen(config, center, stock, params).eigen_delta
                result[start:end] += scale * eigen[start:end]
            start = end
        if not torch.isfinite(result).all() or not torch.equal(result[0], stock[0]):
            raise ValueError('Proposal program changed the stock centre or emitted nonfinite controls')
        self.iteration = iteration
        return result

    def observe(self, rewards, valid):
        """Public optimizer feedback; no final task scorer or GT is consulted."""
        start = 0
        rows = []
        for part in self.parts:
            end = start + part['count']
            scores = rewards[start:end][valid[start:end]]
            rows.append(dict(**part, valid_count=int(valid[start:end].sum().item()),
                best_reward=float(scores.max().item()) if len(scores) else None,
                mean_reward=float(scores.mean().item()) if len(scores) else None))
            start = end
        self.history.append(dict(iteration=self.iteration, components=rows))

    def report(self):
        return dict(policy='program_selected_population', reason=self.allocation['reason'],
            components=self.parts, iterations=self.history,
            stock_rng_preserved=True, individual_actions_generated_by_agent=False)
