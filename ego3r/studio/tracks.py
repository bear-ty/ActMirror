"""One optional RGB-track lifter. Agents can provide their own world tracks instead."""
from .frames import *
from scipy.ndimage import binary_closing
def observe(d,z,k):
    n=len(d['t']);box=np.full((n,4),np.nan);axis=np.zeros((n,2));dep=np.zeros(n);q=np.zeros(n)
    stream=z[k];score=z[k+'_score']
    for t in range(n):
        mask=np.unpackbits(stream[t],axis=1)
        if mask.sum()<35 or score[t]<-1:continue
        comps,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
        best=np.argmax(stats[1:,4])+1
        y,x=np.where(labels==best)
        if len(y)<35:continue
        lo,hi=np.percentile(np.c_[x,y],[1,99],axis=0)
        if min(hi-lo)<3:continue
        box[t]=np.r_[(hi+lo)*.5,hi-lo]
        pix=d['depth'][t,y[::4]//2,x[::4]//2];pix=pix[(pix>100)&(pix<2200)]
        if len(pix)>5:dep[t]=np.percentile(pix,43)*.001
        val,v=np.linalg.eigh(np.cov([x,y]));axis[t]=v[:,1];q[t]=val[1]/max(1,val[0])
    ok=np.isfinite(box[:,0]);b=fill(box,ok)
    return dict(box=b,axis=axis,ratio=q,valid=ok,z=dep)
def interp(n,keys):
    a=np.array(keys,dtype=float)
    return np.stack([np.interp(np.arange(n),a[:,0],v) for v in a[:,1:].T],1)
def intervals(n,spans):
    y=np.zeros(n,bool)
    for a,b in spans:
        if not (0<=a<=b<n):raise ValueError('interval outside source')
        y[a:b+1]=True
    return y
def rot(keys,n):
    if not keys:return np.tile(np.eye(3),(n,1,1))
    return Rotation.from_euler('xyz',interp(n,keys),degrees=True).as_matrix()
def corners(s):
    return (np.indices((2,2,2)).reshape(3,-1).T-.5)*np.asarray(s)
def initial(d,w,obs,s):
    k=s['key'];n=len(w['C']);K=w['K'];C=w['C'];size=np.array(s['size'])
    b=obs['box'];ok=obs['valid'];pixel=b[:,:2].copy()
    if 'offset' in s:pixel+=interp(n,s['offset'])
    # Resolve monocular front-surface bias with size and nearby hand depth, in metres.
    ray=np.einsum('nij,nj->ni',np.linalg.inv(K),np.c_[pixel,np.ones(n)])
    z=obs['z'];radius=min(size[:2])/2
    if not (z>0).any():raise ValueError('no depth observations for '+k)
    z=fill(z,z>0)+radius*.65
    V=w['V'];hc=np.stack([view(V[:,h],C).mean(1) for h in range(2)],1)
    hp=hc@K.transpose(0,2,1);hp=hp[:,:,:2]/np.maximum(hp[:,:,2:],.01)
    dist=np.linalg.norm(hp-pixel[:,None],axis=-1)
    conf=np.exp(-(dist/75)**2)*w['mask']*(abs(hc[:,:,2]-z[:,None])<.18)
    zn=(hc[:,:,2]*conf).sum(1)/np.maximum(conf.sum(1),.001)
    alpha=np.clip(conf.sum(1)*.8,0,.77)
    z=median_filter(z*(1-alpha)+zn*alpha,5,mode='nearest')+s.get('bias',0)
    R=rot(s.get('angles'),n)
    centre=world((ray*z[:,None])[:,None],C)[:,0]
    h=-np.einsum('tj,kj->tk',R[:,2],corners(size)).min(1)
    if s.get('round'):
        h=(np.linalg.norm(R[:,2,:2],axis=1)*radius+abs(R[:,2,2])*size[2]*.5)
    centre=fill(centre,ok)
    centre=filt(median_filter(centre,(5,1),mode='nearest'),1.65)
    if s.get('above',True):centre[:,2]=np.maximum(centre[:,2],h)
    rest=intervals(n,s.get('rest',[]))
    for l,r in s.get('rest',[]):
        part=slice(l,r+1);ids=np.flatnonzero(rest&ok&(np.arange(n)>=l)&(np.arange(n)<=r))
        if len(ids)==0:continue
        ray_w=np.einsum('nij,nj->ni',C[ids,:3,:3],ray[ids])
        height=h[ids];scale=(height-C[ids,2,3])/np.minimum(-.01,ray_w[:,2])
        guess=C[ids,:3,3]+scale[:,None]*ray_w
        valid=(scale>.1)&(scale<1.8)&(np.linalg.norm(guess-centre[ids],axis=1)<.16)
        anchor=np.median(guess[valid] if valid.any() else centre[ids],axis=0)
        # Blend onto/off the resting state. No carry-through at a regrasp.
        mix=np.clip(1-np.maximum(l-np.arange(n),np.arange(n)-r)/9,0,1)
        centre=(1-mix[:,None])*centre+mix[:,None]*anchor
        centre[part,2]=h[part]
    shown=distance_transform_edt(~ok)<=6
    if s.get('rest'):shown|=rest
    if 'show' in s:shown=intervals(n,s['show'])
    return {k+'_T':centre,k+'_R':R,k+'_show':shown,k+'_lock':rest,k+'_observed':ok.copy()}
def attach(w,obj):
    for s in obj:
        if 'parent' not in s:continue
        k=s['key'];p=s['parent']
        w[k+'_T']=w[p+'_T']+w[p+'_R']@np.array(s['relative'])
        w[k+'_R']=w[p+'_R'].copy()
def prepare(data,plan):
    d=load_data(data);a,s,w,fit=motion(d,plan)
    obs={}
    with np.load(data/'tracks.npz',allow_pickle=False) as z:
        for obj in plan['objects']:
            k=obj['key'];obs[k]=observe(d,z,k);w.update(initial(d,w,obs[k],obj))
    attach(w,plan['objects'])
    return d,a,s,w,fit,obs
