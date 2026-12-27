"""Optional coupled contact candidate generator; all public distances in metres.
Primitive proxies are only a search aid. Export quality is measured on the actual meshes.
"""
from .tracks import *
def clip(x,r):
    return x*np.minimum(1,r/np.maximum(1e-9,np.linalg.norm(x,axis=-1,keepdims=True)))
def dist(x,shape,size,origin):
    v=x-np.asarray(origin);b=np.asarray(size)*.5
    if shape=='box':
        q=abs(v)-b;axis=q.argmax(-1)
        normal=np.eye(3)[axis]*np.where(v>=0,1,-1)
        outside=np.sign(v)*q.clip(0)
        return np.linalg.norm(outside,axis=-1)+np.minimum(0,q.max(-1)),np.where((q.max(-1)>0)[...,None],unit(outside),normal)
    r=np.linalg.norm(v[...,:2],axis=-1)
    dr=r-b[0];sgn=np.ones_like(r);cap=v[...,2]
    if shape=='wall':
        sgn=np.where(dr<-.002,-1,1);dr=abs(dr+.002)-.002
    side=np.stack([v[...,0]/np.maximum(r,1e-7)*sgn,v[...,1]/np.maximum(r,1e-7)*sgn,np.zeros_like(dr)],-1)
    top=np.zeros_like(side);top[...,2]=np.sign(cap)
    dz=abs(cap)-b[2]
    q=np.maximum(dr,dz);g=np.hypot(dr.clip(0),dz.clip(0))+np.minimum(0,q)
    normal=np.where((dr>dz)[...,None],side,top)
    both=(dr>0)&(dz>0)
    normal[both]=unit(side[both]*dr[both,None]+top[both]*dz[both,None])
    return g,normal
def sdf(x,shapes):
    best,norm=dist(x,*shapes[0])
    for shape in shapes[1:]:
        g,n=dist(x,*shape);active=g<best;best[active]=g[active];norm[active]=n[active]
    return best,norm
def proxy(s):
    return s.get('proxy',[['cyl' if s.get('round') else 'box',s['size'],[0,0,0]]])
def evaluate(w,s,h,index):
    k=s['key'];T=w[k+'_T'];A=w[k+'_R']
    x=w['V'][:,h,index]
    center=x.mean(1)
    valid=w['mask'][:,h]&w[k+'_show']&(np.linalg.norm(center-T,axis=1)<.26+np.linalg.norm(s['size'])*.6)
    ids=np.flatnonzero(valid)
    if not len(ids):return ids,None,None
    g,n=sdf((x[ids]-T[ids,None])@A[ids],proxy(s))
    return ids,g,n@A[ids].transpose(0,2,1)
def masks(n,spans):
    a=np.zeros((n,2),bool)
    for l,r,sides in spans:
        for side in sides:a[l:r+1,'RL'.index(side)]=True
    return a
def labels():
    from .regions import mano_regions
    return mano_regions()
def score(w,objects,step=3):
    idx=np.arange(0,778,step);n=len(w['C']);out={};total=np.zeros(n);lab=labels()
    for s in objects:
        k=s['key'];gap=np.full((n,2,6),.3);depth=np.zeros((n,2))
        for h in range(2):
            ids,g,_=evaluate(w,s,h,idx)
            if g is None:continue
            for j in range(6):
                a=g[:,lab[h,idx]==j];gap[ids,h,j]=abs(a).min(1)
            depth[ids,h]=np.maximum(0,-g.min(1))*1000
        near=((gap[:,:,:5]<.005).sum(2)>=2)
        total+=np.sum(depth,axis=1)
        out[k]=dict(peak_mm=round(float(depth.max()),3),deep_hand_frames=int((depth>5).sum()),
                  near_two_digits=int(near.sum()),deepest_frame=int(depth.max(1).argmax()))
    return total,out
def candidate(initial,objects,visual=False,iters=4):
    n=len(initial['C']);lab=labels();idx=np.arange(0,778,4)
    w={k:v.copy() for k,v in initial.items()}
    for it in range(iters):
        hand=np.zeros((n,2,3));turn=np.zeros_like(hand);digit=np.zeros((n,2,5,3));count=np.zeros((n,2,1))
        for s in objects:
            k=s['key'];T=w[k+'_T'];A=w[k+'_R'];move=np.zeros_like(T);spin=np.zeros_like(T);weights=np.zeros((n,1))
            contacts=masks(n,s.get('hold',[])) if visual else None
            for h in range(2):
                ids,g,nm=evaluate(w,s,h,idx)
                if g is None:continue
                sel=lab[h,idx];jj=w['J'][ids,h]
                # One deepest or nearest sample on each digital chain, plus the palm.
                keep=np.array([np.flatnonzero(sel==j)[g[:,sel==j].argmin(1)] for j in range(6)]).T
                ti=np.arange(len(ids))[:,None]
                a=g[ti,keep];normal=nm[ti,keep]
                pt=w['V'][ids[:,None],h,idx[keep]]
                approaching=contacts[ids,h] if visual else (a.min(1)<.006)
                target=np.where(a<.0006,.0012-a,0.)
                touch=(a>.004)&(a<(.042 if visual else .016))&approaching[:,None]
                touch[:,5]=False
                target[touch]=-.45*(a[touch]-.003)
                delta=normal*target.clip(-.012,.018)[...,None]
                norm=np.maximum(1,(abs(target)>0).sum(1))[:,None]
                correction=delta.sum(1)/norm
                free=(~w[k+'_lock'][ids])&('parent' not in s)
                share=np.where(free,.39,0.)[:,None]
                hand[ids,h]+=correction*(1-share)
                count[ids,h]+=np.any(abs(target)>0,axis=1)[:,None]
                move[ids]-=correction*share
                weights[ids]+=np.any(abs(target)>0,axis=1)[:,None]
                arm=pt-T[ids,None]
                spin[ids]-=np.cross(arm,delta).sum(1)*share/(norm*.007)
                turn[ids,h]+=np.cross(pt-jj[:,:1],delta).sum(1)*.28/(norm*.009)
                arm=pt[:,:5]-jj[:,1::4]
                digit[ids,h]+=np.cross(arm,delta[:,:5])*.45/np.maximum(.0015,(arm*arm).sum(-1,keepdims=True))
            if 'parent' not in s:
                free=~w[k+'_lock'];step=clip(filt(move/np.maximum(weights,1),1.9),.005)*free[:,None]
                T+=step
                if s.get('above',True):
                    h0=np.minimum(initial[k+'_T'][:,2],s['size'][2]*.5)
                    T[:,2]=np.maximum(T[:,2],h0)
                w[k+'_R']=Rotation.from_rotvec(clip(filt(spin,2),.029)*free[:,None]).as_matrix()@A
        attach(w,objects)
        for h in range(2):
            valid=w['mask'][:,h,None]
            shift=clip(filt(hand[:,h]/np.maximum(count[:,h],1),1.75),.006)*valid
            twist=Rotation.from_rotvec(clip(filt(turn[:,h],1.9),.027)*valid).as_matrix()
            bend=Rotation.from_rotvec((clip(filt(digit[:,h],1.7),.049)*valid[:,None]).reshape(-1,3)).as_matrix().reshape(n,5,3,3)
            x=w['V'][:,h];j=w['J'][:,h]
            for f in range(5):
                o=j[:,1+4*f:2+4*f];R=bend[:,f].transpose(0,2,1)
                ix=lab[h]==f
                u=x[:,ix]-o
                # Fade rotation near the knuckle into the palm.
                blend=np.clip((np.linalg.norm(u,axis=-1,keepdims=True)-.009)/.023,0,1)
                x[:,ix]+=blend*(u@R-u)
                m=slice(2+4*f,5+4*f);j[:,m]=(j[:,m]-o)@R+o
            pivot=j[:,:1].copy()
            for v in [x,j]:v[:]=(v-pivot)@twist.transpose(0,2,1)+pivot+shift[:,None]
    return w
