"""Resolve source-time requests onto an unchanged native clock, with witnesses."""
import numpy as np

def resolve(clock,anchor_times_s,transition_s):
    t=np.asarray(clock,float);anchors=np.asarray(anchor_times_s,float);transition=np.asarray(transition_s,float)
    if (t.ndim!=1 or len(t)<4 or np.any(np.diff(t)<=0) or transition.shape!=(4,)
            or len(anchors)<2 or np.any(np.diff(anchors)<=0) or np.any(np.diff(transition)<=0)
            or not np.isfinite(np.r_[anchors,transition]).all()
            or not t[0]<transition[0]<transition[-1]<t[-1]
            or anchors[0]<transition[0] or anchors[-1]>transition[-1]):
        raise ValueError('Choose increasing observed anchor times within four strictly increasing interior transition times; original clock endpoints stay unchanged')
    def samples(values):
        ids=np.array([int(np.argmin(abs(t-x))) for x in values]);actual=t[ids]
        if np.any(np.diff(ids)<=0):raise ValueError('Requested distinct times collapse onto one native sample; choose a wider supported interval')
        return ids,actual
    _,a=samples(anchors);_,b=samples(transition)
    joined=np.unique(np.r_[b[0],a,b[-1]])
    return joined.tolist(),b.tolist(),dict(requested_anchor_times_s=anchors.tolist(),requested_transition_s=transition.tolist(),
        actual_native_anchor_times_s=joined.tolist(),actual_native_transition_s=b.tolist(),
        maximum_anchor_sampling_error_s=float(np.max(abs(a-anchors))),
        endpoint_anchors='Existing current native poses at the transition endpoints, not new human observations',
        source_or_native_clock_resampled=False,source_arrays_modified=False)
