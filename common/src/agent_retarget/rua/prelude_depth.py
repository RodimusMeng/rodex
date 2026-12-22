"""Reconcile agreeing estimates of the same RGB observation in a selected region."""
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, maximum_filter, minimum_filter

from agent_retarget.common import dump
from agent_retarget.rgbd.monocular_geometry import assert_same_rgb
from agent_retarget.rgbd.rgbd_contract import intrinsics_at, load_manifest, read_frame


def reconcile_pixels(current, first, second, region, *, agreement_m=.008, max_change_m=.04,
                     min_change_m=None):
    """Use agreement on the interior of a permitted region; retain boundaries and holes."""
    target = (first+second)/2
    valid = np.isfinite(target) & (first > 0) & (second > 0) & np.isfinite(current) & (current > 0)
    stable = (maximum_filter(target, size=3)-minimum_filter(target, size=3)) <= max_change_m
    stable &= (maximum_filter(current, size=3)-minimum_filter(current, size=3)) <= max_change_m
    delta = np.abs(target-current)
    minimum = agreement_m if min_change_m is None else min_change_m
    mask = (binary_erosion(valid & region, iterations=1) & stable
            & (np.abs(first-second) <= agreement_m) & (delta > minimum) & (delta <= max_change_m))
    corrected = current.copy()
    corrected[mask] = target[mask]
    return corrected, mask


def revise(original, alternates, index, box, output, export, *, agreement_m=.008, max_change_m=.04):
    """Copy an input and revise only valid, interior pixels from two matching repeats."""
    base = load_manifest(original)
    current_frame = base['frames'][index]
    if current_frame['depth_source'] != 'estimated':
        raise ValueError('Supplied measured depth is authoritative')
    if len(set(alternates)) != 2:
        raise ValueError('Use two separate repetitions with the same original RGB and geometry')
    K = intrinsics_at(base, index)
    predictions = []
    for alternate in alternates:
        other = load_manifest(alternate)
        assert_same_rgb(original, alternate)
        if (other['camera']['T_world_camera'] != base['camera']['T_world_camera']
                or not np.array_equal(intrinsics_at(other, index), K)
                or other['frames'][index]['depth_source'] != 'estimated'):
            raise ValueError('Repeat depth must preserve this RGB frame, calibration and estimate authority')
        predictions.append(read_frame(alternate, other, index)[1])
    return revise_from_same_observation(original,index,box,output,export,predictions,
                                        agreement_m=agreement_m,max_change_m=max_change_m)


def revise_from_same_observation(original,index,box,output,export,predictions,*,agreement_m=.008,max_change_m=.04):
    base=load_manifest(original)
    current_frame=base['frames'][index]
    if current_frame['depth_source']!='estimated':
        raise ValueError('Supplied measured depth is authoritative')
    _,current=read_frame(original,base,index)
    if len(predictions)!=2 or any(image.shape!=current.shape for image in predictions):
        raise ValueError('Both repeats must share the source RGB/depth grid')
    h, w = current.shape
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError('Choose a nonempty region on the original RGB grid')
    region = np.zeros(current.shape, dtype=bool)
    region[int(y0*h):int(np.ceil(y1*h)), int(x0*w):int(np.ceil(x1*w))] = True
    corrected, mask = reconcile_pixels(current, *predictions, region,
                                       agreement_m=agreement_m, max_change_m=max_change_m)
    if not mask.any():
        raise ValueError('No bounded, supported depth correction in this region')
    target_dir = export(output)
    depth = target_dir/'prelude_depth_revision.npy'
    np.save(depth, corrected/base['camera']['depth_scale_m_per_unit'])
    np.save(output/'CHANGED_PIXELS.npy', mask)
    current_frame['depth'] = depth.name
    derived = target_dir/'INPUT.json'
    dump(derived, base)
    load_manifest(derived)
    assert_same_rgb(original, derived)
    receipt = dict(frame_index=index, source_time_s=current_frame['source_time_s'],
                   corrected_pixels=int(mask.sum()), p95_change_m=float(np.quantile(np.abs(corrected-current)[mask], .95)),
                   same_observation_only=True, blended_across_time=False, support_model_recomputed=False)
    dump(output/'RESULT.json', receipt)
    return derived, receipt
