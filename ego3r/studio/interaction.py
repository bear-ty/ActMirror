"""Per-frame evidence for a proposed grip, handover or moving support.

The agent can name arbitrary parts, choose the relevant intervals, or supply an
independent assessment with the same output structure for non-grasp tasks.
"""
from pathlib import Path
import numpy as np

from ego3r.task import binding,read,sha
from ego3r.task_rules import intervals,POLICY

def predicate(stream,part,side='RL',require_thumb=False):
    roots=list(stream['roots'])
    root=roots.index(part.split('.')[0])
    x=(stream['sub'][:,:,list(stream['regions']).index(part)] if '.' in part
       else stream['gap'][:,:,root])
    good=(x[:,:,:5]>=0)&(x[:,:,:5]<=POLICY['near_mm'])
    known=(stream['cross'][:,:,root]>=0)&np.all(np.isfinite(x)&(x>=0),axis=-1)
    enough=good.sum(-1)>=POLICY['near_min_digits']
    if require_thumb:enough&=good[:,:,0]
    present=known&enough&(stream['cross'][:,:,root]==0)
    ids=['RL'.index(h) for h in side]
    if not ids:raise ValueError('empty set of hands')
    return present[:,ids].any(1),known[:,ids].any(1)

def continuous(stream,holds):
    """Inclusive, one-based frame ranges. RL means either hand. Use two rows for both."""
    rows=[]
    for h in holds:
        a,b=h['frames'];side=h.get('any_of','RL')
        good,known=predicate(stream,h['part'],side,h.get('require_thumb',False))
        if not 1<=a<=b<=len(good):raise ValueError('invalid support window')
        window=(np.arange(1,len(good)+1)>=a)&(np.arange(1,len(good)+1)<=b)
        rows.append(dict(**h,missing=intervals(window&~known),
                         broken=intervals(window&known&~good),valid_frames=int((good&window).sum()),
                         passed=bool(good[window].all())))
    return rows

def assess(folder,stream,holds,geometry,visual):
    """Check the actual version including cross-hand and subframe issues from a mesh audit."""
    folder=Path(folder)
    task=read(folder/'task.json');source=binding(folder)
    if task['source']!=source:raise ValueError('changed candidate')
    n=read(folder/'scene.json')['clock']['frames'] if task.get('schema') else task['timeline']['frames']
    if len(stream['cross'])!=n or geometry['samples']!=(n-1)*geometry['subframes']+1:
        raise ValueError('incomplete playback')
    if geometry.get('source')!=source:raise ValueError('stale mesh audit')
    if geometry['subframes']<2:raise ValueError('missing between-frame evidence')
    rows=continuous(stream,holds)
    unresolved=[q['part'] for q in rows if not q['passed']]
    if geometry['events']:unresolved.append('mesh contact or fold')
    if geometry.get('object_hits') or task.get('measurement',{}).get('flagged_intersections'):unresolved.append('task geometry conflict')
    if task['goal']['verdict']!='pass':unresolved.append('task incomplete')
    if not rows:raise ValueError('supply a domain-specific assessment for a non-grasp episode')
    return dict(source=source,task_sha256=sha(folder/'task.json'),frames=n,
                holds=rows,subframes=geometry['subframes'],unresolved=unresolved,visual=visual,
                verdict='repair' if unresolved else 'pass',
                scope='measured proximity, mesh crossings and observed use, no force claim')
