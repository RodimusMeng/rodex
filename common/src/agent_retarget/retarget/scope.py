"""Explicit whole-parent or official-operation prefix, never a success window.

An operation prefix starts at the parent's original initial state, keeps every
object and prerequisite operation, and cannot count as whole-parent success.
"""
import numpy as np
from .reference_truth import official_stages


def source_scope(context,frame_ids,through_segment=None,fps=120.):
    frames=np.asarray(frame_ids)
    if frames.ndim!=1 or len(frames)<2 or np.any(np.diff(frames)!=1):
        raise ValueError('Contiguous complete original source frames required')
    stages=official_stages(context,int(frames[0]),fps)
    duration=float((frames[-1]-frames[0])/fps)
    if through_segment is None:
        return dict(kind='complete_parent',start_s=0.,end_s=duration,parent_duration_s=duration,
            segment_ids=[s['segment_id'] for s in stages],through_segment=None,
            whole_parent=True,all_objects_preserved=True,source_reset_count=0)
    selected=[s for s in stages if s['segment_id']==through_segment]
    if len(selected)!=1:raise ValueError('Exact official operation identity required')
    end=float(selected[0]['source_end_s'])
    if end>duration+1/fps+1e-8 or end<=0:raise ValueError('Operation endpoint outside original parent')
    end=min(end,duration)
    included=[]
    for stage in stages:
        if stage['source_start_s']>=end-1e-9:continue
        if stage['source_end_s']>end+1e-8:
            raise ValueError('Official prefix would truncate a prerequisite or overlapping operation')
        included.append(stage['segment_id'])
    if through_segment not in included:raise ValueError('Operation absent from prefix')
    return dict(kind='official_operation_prefix',start_s=0.,end_s=end,parent_duration_s=duration,
        segment_ids=included,through_segment=through_segment,whole_parent=False,
        all_objects_preserved=True,source_reset_count=0,
        interpretation='Independent task-prefix evaluation, starting at original parent initial state and preserving all objects and preceding operations. Never counted in whole-parent success rate.')


def scoped_stages(context,frame_ids,scope):
    expected=source_scope(context,frame_ids,scope.get('through_segment'))
    if scope!=expected:raise ValueError('Changed official execution scope')
    allowed=set(scope['segment_ids'])
    return [s for s in official_stages(context,int(frame_ids[0])) if s['segment_id'] in allowed]


def label_coverage(metrics,scope):
    """A successful prefix retains a different denominator than a full parent."""
    if scope['whole_parent']:
        return dict(metrics,execution_scope=scope,operation_prefix_success=None)
    complete=bool(metrics.get('full_source_coverage'))
    functional=metrics.get('functional_success')
    return dict(metrics,execution_scope=scope,complete_declared_scope=complete,
        full_source_coverage=False,functional_success=None,
        operation_prefix_success=functional if complete else False,
        parent_functional_success=None,parent_duration_s=scope['parent_duration_s'])
