"""Bounded, mask-supported hand and object translation on the source clock."""
import numpy as np
from scipy.optimize import least_squares


def fit_offsets(summaries, times, owners, limit_m):
    """Fit two offsets at the middle of a window, with fixed end poses."""
    times = np.asarray(times, dtype=float)
    if (len(times) < 3 or len(summaries) != len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or not 0 < limit_m <= .25):
        raise ValueError('Use at least three increasing source times and bounded translation')
    if owners not in ('hand', 'object', 'both'):
        raise ValueError('Choose the hand, object, or both as the repair owner')
    weights = np.sin(np.pi * (times-times[0])/(times[-1]-times[0]))**2
    weights[[0,-1]] = 0.
    interior = [(row, weight) for row,weight in zip(summaries,weights,strict=True) if weight > 0]
    if any(row['state'] != 'measured' for row,_ in interior):
        raise ValueError('Both visible surfaces need depth and mesh ray support at each interior frame')
    axes = [i for i,kind in enumerate(('hand','object')) if owners in (kind,'both')]

    def residual(offset):
        change = np.zeros(2)
        change[axes] = offset
        errors = []
        for row, weight in interior:
            surface = [row['surfaces'][name]['median_signed_residual_m'] for name in ('hand','object')]
            adjusted = np.asarray(surface) + weight*change
            gap = row['signed_gap_residual_m'] + weight*(change[0]-change[1])
            errors.extend((*adjusted, gap))
        return np.r_[errors,.15*offset]

    fit = least_squares(residual, np.zeros(len(axes)), bounds=(-limit_m,limit_m),
                        loss='soft_l1',f_scale=.015)
    if not fit.success:
        raise ValueError('Relative depth fit did not converge')
    result = np.zeros(2)
    result[axes] = fit.x
    return weights[:,None]*result


def ray_translation(points, offset):
    """Translate along the viewing ray through the estimated surface centre."""
    centre = np.median(points,axis=0)
    if not np.isfinite(centre).all() or centre[2] <= 0:
        raise ValueError('Mesh surface must be in front of the source camera')
    return centre * (offset/centre[2])


def check_comparison(comparisons):
    """Require retained ray support and improvements on the original depth evidence."""
    gaps = []
    for row in comparisons:
        pre, post = row['before'], row['after']
        if pre['state'] != 'measured' or post['state'] != 'measured':
            raise ValueError('The revision lost comparable visible-surface evidence')
        for name in ('hand','object'):
            previous = row['original_coverage_before'][name]['matched']
            if row['common_samples'][name] < .9*previous:
                raise ValueError('The revision lost too much of the original visible surface')
            a,b = [item['surfaces'][name]['p90_abs_residual_m'] for item in (pre,post)]
            if b > a+.005:
                raise ValueError('The revision worsened a visible surface residual')
        a,b = [abs(item['signed_gap_residual_m']) for item in (pre,post)]
        if b > a+.005:
            raise ValueError('The revision worsened the hand–object gap at an observed frame')
        gaps.append((a,b))
    before,after = np.mean(gaps,axis=0)
    if before-after < .001:
        raise ValueError('The revision did not materially improve the common-ray hand–object gap')
    return dict(mean_abs_gap_before_m=float(before),mean_abs_gap_after_m=float(after))
