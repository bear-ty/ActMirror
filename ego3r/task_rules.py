"""Small, closed set of three-valued predicates on measured geometry. No label or simulation access."""
import numpy as np

DIGITS=('thumb','index','middle','ring','little','palm')
POLICY=dict(near_mm=5,near_min_digits=2,clear_mm=10,band_mm=1.5,support_mm=3,
            support_min_sectors_of_8=3,tilt_deg=10,step_mm=2,rotation_step_deg=2,contact_min_frames=2)
OPS={'near':('hand','target'),'clear':('hand','target'),'no_overlap':('hand','target'),
     'raised':('target','mm'),'moved':('target','from_frame','mm'),
     'on':('target','support'),'settled':('target','support')}
def require(cond,what):
    if not cond:raise ValueError(what)
def intervals(mask):
    mask=np.asarray(mask,bool)
    edge=np.diff(np.r_[False,mask,False].astype(int))
    return [[int(a)+1,int(b)] for a,b in zip(np.flatnonzero(edge==1),np.flatnonzero(edge==-1))]
def pred(op,*args):
    require(op in OPS and len(args)==len(OPS[op]),'unknown predicate or arity')
    return dict(op=op,**dict(zip(OPS[op],args)))
def test(term,w,p,obs):
    op=term['op'];target=term['target'];root=target.split('.')[0]
    j=list(obs['roots']).index(root);T=len(w['t_ns'])
    valid=w[root+'_show'].astype(bool).copy()
    if op in ('near','clear','no_overlap'):
        h='RL'.index(term['hand']);valid&=w['mask'][:,h].astype(bool)
        g=obs['gap'][:,h,j];c=obs['cross'][:,h,j]
        if '.' in target:g=obs['sub'][:,h,list(obs['regions']).index(target)]
        valid&=(c>=0)&np.isfinite(g).all(1)&(g>=0).all(1)
        val=(c==0)
        if op=='near':val&=(g[:,:5]<=POLICY['near_mm']).sum(1)>=POLICY['near_min_digits']
        if op=='clear':val&=g.min(1)>=POLICY['clear_mm']
    elif op=='moved':
        v=w[target+'_T'];u=term['from_frame']-1
        valid&=valid[u]&np.isfinite(v[u]).all()&np.isfinite(v).all(1)
        val=np.linalg.norm(v-v[u],axis=1)*1000>=term['mm']
    elif op=='raised':
        z=obs['minz'][:,j];valid&=np.isfinite(z);val=z>=term['mm']
    elif op in ('on','settled'):
        support=term['support'];ref=support.split('.')[0]
        u=p['supports'].index([target,support]);a=obs['surface'][:,u]
        if ref!='table':valid&=w[ref+'_show'].astype(bool)
        valid&=np.isfinite(a).all(1)
        val=(a[:,1]>=-.15)&(a[:,1]<=POLICY['support_mm'])&(a[:,2]>=POLICY['support_min_sectors_of_8'])&(a[:,3]==0)
        if op=='settled':
            require(ref=='table','settled predicate requires a fixed table')
            q=w[target+'_R'];v=w[target+'_T']
            valid[1:]&=w[target+'_show'][:-1].astype(bool);valid[0]=False
            val&=q[:,2,2]>=np.cos(np.radians(POLICY['tilt_deg']))
            angle=np.arccos(np.clip(((q[1:]*q[:-1]).sum((1,2))-1)*.5,-1,1))
            val[1:]&=(np.linalg.norm(np.diff(v,axis=0),axis=1)*1000<=POLICY['step_mm'])&(angle<=np.radians(POLICY['rotation_step_deg']))
    else:raise ValueError('unsupported predicate')
    require(valid.shape==val.shape==(T,),'bad stream')
    return np.where(valid,val.astype(int),-1)
def check(record,w,p,obs):
    name,start,end,need,atoms=record
    terms=[pred(*x) for x in atoms]
    a=np.stack([test(t,w,p,obs)[start-1:end] for t in terms])
    # A known false dominates an unknown in a conjunction.
    b=np.where((a==0).any(0),0,np.where((a<0).any(0),-1,1))
    def spans(v):return [[s+start-1,e+start-1]for s,e in intervals(v)]
    true=spans(b==1);possible=spans(b!=0)
    long=lambda blocks:any(e-s+1>=need for s,e in blocks)
    verdict='pass' if long(true) else 'unknown' if long(possible) else 'fail'
    return dict(label=name,window=[start,end],consecutive=need,all_of=terms,truth=true,missing=spans(b<0),verdict=verdict)
def evaluate(w,p,obs):
    rows=[check(r,w,p,obs) for r in p['checks']]
    values={q['verdict']for q in rows}
    return dict(scope='reconstructed_episode_only',verdict='fail' if 'fail'in values else 'unknown' if 'unknown'in values else 'pass',checks=rows)
def contacts(w,obs):
    out=[]
    for j,key in enumerate(obs['regions']):
        key=str(key);root=key.split('.')[0];k=list(obs['roots']).index(root)
        for h,side in enumerate('RL'):
            g=obs['sub'][:,h,j]
            visible=w[root+'_show'].astype(bool)&w['mask'][:,h].astype(bool)
            active=(g>=0)&(g<=POLICY['near_mm'])&visible[:,None]&(obs['cross'][:,h,k,None]==0)
            for first,last in intervals(active.any(1)):
                if last-first+1<POLICY['contact_min_frames']:continue
                sl=slice(first-1,last)
                per_digit={name:[[u+first-1,v+first-1] for u,v in intervals(active[sl,d])]for d,name in enumerate(DIGITS) if active[sl,d].any()}
                anchors=[]
                for d,digit in enumerate(DIGITS):
                    if digit not in per_digit:continue
                    times=np.flatnonzero(active[sl,d])+first-1
                    t=int(times[len(times)//2])
                    vertex=int(obs['vertex'][t,h,j,d]);require(vertex>=0,'missing contact anchor')
                    xyz=obs['point'][t,h,j,d].astype(float)
                    q=w[root+'_R'][t]@xyz+1000*w[root+'_T'][t]
                    require(abs(np.linalg.norm(q-w['V'][t,h,vertex]*1e3)-g[t,d])<.04,'anchor is inconsistent with motion')
                    anchors.append(dict(digit=digit,frame=t+1,vertex=vertex,gap_mm=round(float(g[t,d]),3),
                                        local_m=np.round(xyz/1000.,6).tolist()))
                out.append(dict(hand=side,part=key,frames=[first,last],digits=per_digit,samples=anchors))
    return sorted(out,key=lambda x:(x['frames'][0],x['hand'],x['part']))
