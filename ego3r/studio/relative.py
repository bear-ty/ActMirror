"""Object motion relative to a carrier. A sliding item may legitimately move.
Return review windows only. Caller selects reference, axes and expected driver.
"""
import numpy as np

def relative_track(data, parent, payload):
    a=data[parent+'_R'].transpose(0,2,1)
    rel=(a@(data[payload+'_T']-data[parent+'_T'])[:,:,None])[:,:,0]
    ok=data[parent+'_show'] & data[payload+'_show']
    return rel,a@data[payload+'_R'],ok

def lift_before_touch(data,parent,payload,axis,driver_near,interval,excursion_mm):
    """Inspect one proposed rest interval. Frames zero-based inclusive.
    Missing evidence is reported as unknown. Reset across any invalid or near sample.
    A mark says the payload moved along a local axis without its proposed driver.
    """
    x,_,ok=relative_track(data,parent,payload)
    v=np.asarray(axis,dtype=float)
    if v.shape!=(3,) or not np.all(np.isfinite(v)) or np.linalg.norm(v)<1.e-8:raise ValueError('expected a local direction')
    if not np.isfinite(excursion_mm) or excursion_mm<=0:raise ValueError('expected a positive margin')
    a,b=interval
    if not 0<=a<=b<len(ok):raise ValueError('interval not in clip')
    near=np.asarray(driver_near,dtype=float)
    if near.shape!=(len(ok),):raise ValueError('one driver flag (0, 1, unknown) per frame')
    height=x@(v/np.linalg.norm(v))*1000
    origin=None
    alerts=[];missing=[];peak=0.
    for t in range(a,b+1):
        if not ok[t] or not np.isfinite(height[t]) or near[t] not in (0.,1.):
            origin=None;missing.append(t);continue
        if near[t]:
            origin=None;continue
        if origin is None:origin=t
        change=float(height[t]-height[origin]);peak=max(peak,change)
        if change>=excursion_mm:
            if alerts and alerts[-1]['end']==t-1:alerts[-1]['end']=t
            else:alerts.append(dict(reference=origin,start=t,end=t))
    return dict(parent=parent,payload=payload,range=[a,b],unobserved=missing,threshold_mm=excursion_mm,
                peak_rise_mm=peak,review=alerts)
