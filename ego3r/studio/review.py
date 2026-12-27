"""Global risk triage on an unprompted episode. No plan, fault locations or scene IDs."""
import numpy as np
from pathlib import Path
from ego3r.task_rules import intervals
def runs(values):
    return [[i-1,j-1] for i,j in intervals(values)]


def local_turns(rotations,t_ns,valid=None):
    """Angular speed per local joint in degrees/s, indexed by interval end.

    T x J x 3 x 3 relative rotations (root excluded). Works with any rig.
    Invalid intervals are NaN, never differenced across a gap. Pass a
    T or T x J mask. A short fast motion is a review cue, not an error.
    """
    R=np.asarray(rotations,dtype=float)
    t=np.asarray(t_ns,dtype=np.int64)
    if R.ndim!=4 or R.shape[2:]!=(3,3) or t.shape!=(len(R),) or np.any(np.diff(t)<=0):
        raise ValueError('aligned local rotation matrices and increasing t_ns required')
    ok=np.isfinite(R).all(axis=(2,3))
    if valid is not None:
        mask=np.asarray(valid)
        if mask.shape not in ((len(R),),R.shape[:2]) or mask.dtype!=bool:
            raise ValueError('expected boolean T or T x joints availability')
        ok &= mask[:,None] if mask.ndim==1 else mask
    good=ok[1:] & ok[:-1]
    a,b=R[1:][good],R[:-1][good]
    d=a@b.transpose(0,2,1)
    # atan2 is stable near identity as well as a half turn.
    skew=(d-d.transpose(0,2,1))[:,[2,0,1],[1,2,0]]
    angle=np.arctan2(np.linalg.norm(skew,axis=1),np.trace(d,axis1=1,axis2=2)-1)
    speed=np.full(ok.shape,np.nan)
    i,j=np.nonzero(good)
    speed[i+1,j]=np.rad2deg(angle)/(np.diff(t)[i]*1e-9)
    return speed


def screen(m,contact=None,mid=None,*,finger_alert_deg_s=540.):
    n=len(m['t_ns']);events=[];coverage={}
    def trigger(k,kind,flag,score=None,side=None):
        for a,b in runs(flag):
            section=np.arange(a,b+1)
            cut=int(section[np.argmax(score[section])]) if score is not None else (a+b)//2
            events.append(dict(target=k,kind=kind,side=side,start=a,end=b,inspect=cut,peak=None if score is None else round(float(score[cut]),3)))
    def trace(k,x,visible,rot=None):
        speed=np.r_[0,np.linalg.norm(np.diff(x,axis=0),axis=1)*1000]
        good=np.r_[False,visible[1:]&visible[:-1]]
        dt=np.r_[1.,np.diff(m['t_ns'])*1.e-9]
        step=speed*.033333/np.maximum(dt,.001)
        trigger(k,'jump',good&(step>45),step)
        if rot is not None:
            theta=np.r_[0,np.rad2deg(np.arccos(np.clip((((rot[1:]*rot[:-1]).sum((1,2))-1)*.5),-1,1)))]
            eq=theta/(30*dt)
            trigger(k,'turn_jump',good&(eq>22),eq)
        for a,b in runs(~visible):
            if a and b<n-1 and b-a<4:events.append(dict(target=k,kind='blink',side=None,start=a,end=b,inspect=a,peak=None))
        coverage[k]=dict(frames=int(visible.sum()),unknown=runs(~visible),max_step_30hz_mm=round(float(step[good].max()),2) if good.any() else None)
    trace('camera',m['C'][:,:3,3],np.ones(n,bool),m['C'][:,:3,:3])
    from .wrist import frames,dynamics
    for h,key in enumerate('RL'):
        T,ok,source=frames(m,h,key)
        ok &= m['mask'][:,h]
        T[~ok]=np.nan
        origin=T[:,:3,3].copy()
        position=ok.copy()
        if 'J' in m and m['J'].shape==(n,2,21,3):
            j=m['J'][:,h,0]
            use=~ok & m['mask'][:,h] & np.isfinite(j).all(1)
            origin[use]=j[use]
            position |= use
        trace(key,origin,position,T[:,:3,:3])
        q=dynamics(T,ok,m['t_ns'])
        rev=q['reversal_deg_s']
        trigger(key,'wrist_reversal',rev>240,rev)
        w=q['angular_deg_s']
        depth=(m['C'][:,:3,2]*(origin-m['C'][:,:3,3])).sum(1)
        change=np.r_[0,np.abs(np.diff(depth))*1000/(30*np.diff(m['t_ns'])*1e-9)]
        trigger(key,'camera_depth_jump',np.r_[False,position[1:]&position[:-1]] & (change>35),change)
        coverage[key].update(orientation=source,rotation_frames=int(ok.sum()),
                             rotation_missing=runs(m['mask'][:,h]&~ok),
                             max_deg_s=round(float(np.nanmax(w)),2) if np.isfinite(w).any() else None)
        if 'mano_rotmat' in m:
            # MANO's rotation order differs from the 21-point landmark order.
            visible=m['mask'][:,h] & m.get('valid',m['mask'])[:,h]
            rate=local_turns(m['mano_rotmat'][:,h,1:],m['t_ns'],visible)
            active=np.isfinite(rate).any(1)
            rate=np.where(np.isfinite(rate),rate,-np.inf)
            peak=rate.max(axis=1)
            coverage[key]['fingers']=dict(intervals=int(active.sum()),alert_deg_s=float(finger_alert_deg_s),
                max_deg_s=round(float(peak.max()),2) if active.any() else None)
            first=len(events)
            trigger(key,'finger_turn',active & (peak>finger_alert_deg_s),peak,key)
            for row in events[first:]:
                i=row['inspect']
                j=int(rate[i].argmax())
                row.update(mano_joint=j+1,finger=('index','middle','little','ring','thumb')[j//3],
                           unit='deg/s',step_deg=round(float(peak[i]*(m['t_ns'][i]-m['t_ns'][i-1])*1e-9),3))
        else:
            coverage[key]['fingers']=None
    for key in [k[:-5] for k in m if k.endswith('_show')]:
        trace(key,m[key+'_T'],m[key+'_show'],m[key+'_R'])
        if key+'_observed' in m:coverage[key]['lost_measurement']=runs(~m[key+'_observed'])
    if contact is not None:
        for j,k in enumerate(contact['roots'].tolist()):
            gap=contact['gap'][:,:,j];cr=contact['cross'][:,:,j]
            visible=m[k+'_show'];near=np.zeros((n,2),bool)
            for h,s in enumerate('RL'):
                valid=visible&m['mask'][:,h]&(gap[:,h].min(1)>=0)
                touch=(gap[:,h,:5]<=5).sum(1)
                trigger(k,'intersect',cr[:,h]>0,cr[:,h],s)
                near[:,h]=valid&(gap[:,h].min(1)<9)
                trigger(k,'possible_hold',near[:,h],touch,s)
                trigger(k,'weak_support',valid&(touch==1)&(cr[:,h]==0),None,s)
                changed=np.r_[False,near[1:,h]!=near[:-1,h]]&valid&np.r_[False,valid[:-1]]
                trigger(k,'approach',changed&near[:,h],None,s)
                trigger(k,'release',changed&~near[:,h],None,s)
            trigger(k,'handover_window',near.all(1))
            # Raised, moving and away from both hands. A tray or tool may explain apparent floating.
            clearance=contact['minz'][:,j]
            motion=np.r_[False,np.linalg.norm(np.diff(m[k+'_T'],axis=0),axis=1)>.0015]
            trigger(k,'unsupported_risk',visible&motion&(clearance>12)&m['mask'].all(1)&~near.any(1),clearance)
            for r,key in enumerate(contact['obstacles'].tolist()):
                if key==k or (key in contact['roots'] and key<k):continue
                trigger(k,'object_intersection',contact['other'][:,j,r]>0,contact['other'][:,j,r],key)
            if mid is not None and k in mid['names']:
                idx=list(mid['names']).index(k)
                for h,s in enumerate('RL'):
                    hits=mid['sweep'][:,h,idx]
                    extra=(hits>0)&(cr[:-1,h]==0)&(cr[1:,h]==0)
                    trigger(k,'midpoint_only',extra,hits,s)
    if mid is not None:trigger('hands','hand_pair_midpoint',mid['hands']>0,mid['hands'])
    return dict(frames=n,zero_based=True,coverage=coverage,events=events)
def triage(report,limit=12):
    # First and last, timeline coverage, each manipulated instance, largest per failure class.
    n=report['frames'];frames=[0,n-1];todo=report['events']
    def add(t):
        if min(abs(t-x) for x in frames)>2 and len(frames)<limit:frames.append(int(t))
    def best(events):
        if events:add(max(events,key=lambda a:(a['peak'] or a['end']-a['start']+1))['inspect'])
    for k in report['coverage']:
        if k in ('camera','R','L'):continue
        best([a for a in todo if a['target']==k and a['kind'] in ('possible_hold','intersect','unsupported_risk')])
    for kind in ['midpoint_only','blink','release','handover_window','unsupported_risk','finger_turn','jump','turn_jump','wrist_reversal','camera_depth_jump','approach','object_intersection','weak_support']:
        best([a for a in todo if a['kind']==kind])
    for j in np.linspace(0,n-1,limit+2,dtype=int):add(j)
    return sorted(frames)
