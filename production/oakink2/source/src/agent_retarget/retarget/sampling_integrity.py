"""Exclude invalid speculative worlds; never install a speculative state.

Reward finiteness alone is insufficient: a simulator may produce a nonfinite
trajectory even if individual reward callbacks sanitize their output.
"""


class PlanningFailure(FloatingPointError):
    def __init__(self,message,*,speculative_microsteps=0,iterations=0):
        super().__init__(message)
        self.speculative_microsteps=speculative_microsteps
        self.iterations=iterations


def valid_candidates(controls,rewards,trace,*,clock_column=None,hold_s=None):
    import torch
    if controls.ndim!=3 or trace.ndim!=3 or len(controls)!=len(rewards) or len(trace)!=len(rewards):
        raise ValueError('Candidate controls and complete physical traces required')
    valid=torch.isfinite(rewards)&torch.isfinite(controls).all(dim=(1,2))&torch.isfinite(trace).all(dim=(1,2))
    if clock_column is not None:
        if hold_s is None or hold_s<=0:raise ValueError('Positive physical control hold required')
        widths=trace[:,1:,clock_column]-trace[:,:-1,clock_column]
        valid &= torch.all(torch.abs(widths-hold_s)<=max(1e-5,hold_s*.01),dim=1)
    return valid


def selection(controls,rewards,valid,temperature,*,best=False):
    """Pinned SPIDER softmax formula applied only to valid candidates."""
    import torch
    from spider.optimizers.sampling import _compute_weights_impl
    if not valid.any():raise PlanningFailure('Every speculative candidate has invalid controls, physical states or clock')
    indices=torch.nonzero(valid).flatten();scores=rewards[indices]
    if best:
        index=int(indices[scores.argmax()].item());return controls[index].clone(),index
    if len(scores)<20:
        # Top ten percent has one member; unbiased std would be NaN.
        index=int(indices[scores.argmax()].item());return controls[index].clone(),None
    weights,_=_compute_weights_impl(scores,len(scores),temperature)
    result=(weights[:,None,None]*controls[indices]).sum(dim=0)
    if not torch.isfinite(result).all():raise PlanningFailure('Non-finite sampled control mean')
    return result,None
