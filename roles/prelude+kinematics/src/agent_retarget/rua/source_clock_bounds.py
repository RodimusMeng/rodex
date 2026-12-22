'''Resolve only small presentation-rounding errors on the exact bound scene clock.'''
import numpy as np
def tolerance(clock):
    dt=np.diff(np.asarray(clock,dtype=float));dt=dt[dt>0]
    return max(.010000001,min(.020000001,float(np.median(dt))+1e-9)) if len(dt) else .010000001
def snap(t,lo,hi,margin):
    return float(lo) if lo-margin<=t<lo else float(hi) if hi<t<=hi+margin else float(t)
def window(values,lo,hi,end,clock):
    a,b=map(float,values);m=tolerance(clock)
    return [snap(a,lo,hi,m),snap(b,lo,end,m)]
def image_groups(groups,clock,indices,interval):
    available=np.asarray(clock)[indices]
    valid=[];adjusted=[];missing=[]
    if not len(available):
        return valid,adjusted,[dict(name=g['name'],requested_time_s=g['time_s'],status='no_source_phase_sample') for g in groups]
    lo,hi=float(available[0]),float(available[-1])
    margin=tolerance(clock)
    for g in groups:
        asked=float(g['time_s']);t=snap(asked,lo,hi,margin)
        if not lo<=t<=hi:
            missing.append(dict(name=g['name'],requested_time_s=asked,available_time_s=[lo,hi],
                nearest_available_time_s=float(available[np.argmin(abs(available-asked))]),
                status='outside_bound_observation',next='Choose an available time or a separately retained execution that covers the requested time.'))
            continue
        if t!=asked:adjusted.append(dict(name=g['name'],requested_time_s=asked,resolved_time_s=t,reason='small clock boundary rounding'))
        valid.append(dict(g,time_s=t))
    return valid,adjusted,missing
