"""Fit a native articulated grasp sequence to a field defined by the current asset author.
Coordinates in millimetres, columns are axes. No reference motion or evaluation labels.
"""
import os,sys,numpy as np,torch,torch.nn.functional as F,json
from pathlib import Path
from smplx.lbs import lbs,batch_rodrigues
import smplx
device='cuda' if torch.cuda.is_available() else 'cpu'

def T(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
def npy(x):return x.detach().cpu().numpy()
def rot(x):return batch_rodrigues(x.reshape(-1,3)).reshape(*x.shape[:-1],3,3)
def apply(V,A):return V@A.transpose(-1,-2)
def sq(x):return (x*x).sum(-1)
def norm(x):return torch.sqrt(sq(x)+1.e-6)
class Hand:
    def __init__(self,h,params,mano_dir):
        self.h=h
        path=Path(mano_dir)/('MANO_'+('RIGHT' if h==0 else 'LEFT')+'.pkl')
        self.m=m=smplx.create(str(path),'mano',is_rhand=h==0,use_pca=False,flat_hand_mean=True).to(device)
        for p in m.parameters():p.requires_grad_(False)
        self.digits=[13,1,4,10,7];self.tips=[744,320,443,554,671]
        self.ids=[0]+sum(([j,j+1,j+2,16+i] for i,j in enumerate(self.digits)),[])
        # A native pose replay on predicted vertices catches mirroring or topology mistakes.
        idx=np.where(params['valid'][:,h])[0][::15];E=[]
        test=(0,1) if h==1 else (0,)
        for flip in test:
            if flip:m.shapedirs[:,0]*=-1
            v=self(T(params['rot'][idx,h]),T(params['shape'][idx,h]))[0]*.001 + T(params['trans'][idx,h])[:,None]
            E.append(float((v-T(params['V'][idx,h])).abs().max()))
        if h and E[0]<=E[1]:m.shapedirs[:,0]*=-1
        print('native check',h,E,flush=True)
        assert min(E)<.00025,E
        self.weights=m.lbs_weights
        self.pads=[torch.where(self.weights[:,j+2]>.22)[0] for j in self.digits]
    def __call__(self,r,b):
        m=self.m
        V,J=lbs(b,r,m.v_template,m.shapedirs,m.posedirs,m.J_regressor,m.parents,m.lbs_weights,pose2rot=False)
        J=torch.cat([J[:,:16],V[:,self.tips]],1)[:,self.ids]
        return V*1000,J*1000
    def posed(self,r,b,w):
        v,j=self(r,b);shift=w[:,None]-j[:,:1]
        return v+shift,j+shift

import math,time
class Field:
    def __init__(self,src):
        f=np.load(src);self.g=T(f['g'])[None,None];self.lo=T(f['lo']);self.w=T(f['spacing']*(np.array(f['g'].shape)-1))
    def __call__(self,x):
        q=x-self.lo;b=q.clamp_min(0);b=torch.minimum(b,self.w)
        d=norm(q-b);z=(2*b/self.w-1).flip(-1).reshape(1,1,1,-1,3)
        g=F.grid_sample(self.g,z,mode='bilinear',align_corners=True,padding_mode='border').reshape(x.shape[:-1])
        return torch.where(d>.01,torch.sqrt(g.square()+d.square()+1.e-5),g)
def solve(base,args,field,mano_dir,*,iters=440,extra=None,elbow=None,bend_weight=4.,
          interhand=None,skin_margin=None):
    """Optional bimanual optimizer for a local asset frame.

    base has t,mask,rot,shape,trans,V for MANO calibration. args supplies t_ns,
    C (OpenCV c2w in m), K, position in mm, axes, beta, rotation [N,2,16,3,3],
    wrists, mask, control [N,2,5], tips [N,2,5,4] (xyz,w), uv, evidence,
    optional landmarks [N,2,21,3] (u,v,w). Hand order R,L. Thumb first.
    field accepts an arbitrary tensor of local points in mm and returns
    signed clearance in mm, or None for direct hand-to-hand motion.
    extra(state) returns any differentiable scalar. When specified,
    interhand(V, two_hand_mask) replaces generic interhand avoidance, and
    skin_margin(h, margin_mm) customizes the self-contact barrier per patch.
    All durations, anchor choices and task semantics belong to the caller.
    """
    tic=time.time()
    if len(base['t'])<3 or iters<1: raise ValueError('insufficient trajectory or steps')
    a=dict(base);a['valid']=a['mask']
    hd=[Hand(h,a,mano_dir) for h in (0,1)]
    assert np.array_equal(args['t_ns'],a['t'])
    B=len(a['t']);m=T(args['mask']);r=T(args['rotation']);W=T(args['wrists']);beta=T(args['beta'])
    C=T(args['C']);K=T(args['K']);O=T(args['position']);Q=T(args['axes']);uv=T(args['uv'])
    control=T(args['control']);conf=T(args['evidence']);pin=T(args['tips'])
    valid=m[...,None];two=m[:,0]*m[:,1];pairs=m[1:]*m[:-1];three=m[2:]*m[1:-1]*m[:-2]
    def localpose(rotations,wrists):
        z=[hand.posed(rotations[:,h],beta[:,h],wrists[:,h]) for h,hand in enumerate(hd)]
        return torch.stack([a[0] for a in z],1),torch.stack([a[1] for a in z],1)
    def proj(x):
        p=(x-1000*C[:,None,None,:3,3])@C[:,None,:3,:3]@K[:,None].transpose(-2,-1)
        return p[...,:2]/p[...,2:].clamp_min(100)
    def world(x,q,o):return x@q[:,None].transpose(-2,-1)+o[:,None,None,:]
    V0,J0=localpose(r,W);J0=J0.detach()
    dq=torch.zeros((B,2,16,3),device=device,requires_grad=True)
    dt=torch.zeros((B,2,3),device=device,requires_grad=True)
    ob=torch.zeros((B,3),device=device,requires_grad=True)
    ang=torch.zeros((B,3),device=device,requires_grad=True)
    optim=torch.optim.Adam([dq,dt,ob,ang],lr=.041)
    fingers=[torch.stack([g[:52] for g in hand.pads]) for hand in hd]
    tri=[torch.as_tensor(hand.m.faces.astype('i8'),device=device) for hand in hd]
    samples=T([[.5,.5,0],[.5,0,.5],[0,.5,.5],[.33333,.33333,.33334]])
    def mean(x):return x.sum()/B
    def robust(x):return 2*(torch.sqrt(1+x.square())-1)
    def sqnorm(x):return (x*x).sum(-1)
    def acc(x):return x[2:]+x[:-2]-2*x[1:-1]
    def repeat(x):return x[:,None,None,:]
    def loss_contact(v,S):
        g=torch.stack([S[:,h,fingers[h]].amin(-1) for h in range(2)],1)
        attract=mean((control*robust((g-1.55)/2.3))*valid)
        return attract,g
    snap=torch.arange(B,device=device)[:,None]
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    barriers=[];rest=[];edges=[]
    for hand in hd:
        e=hand.m.faces;e=np.unique(np.sort(np.vstack([e[:,[0,1]],e[:,[1,2]],e[:,[0,2]]]),axis=1),axis=0)
        v=npy(hand.m.v_template)*1000
        with torch.no_grad():
            rest.append(hand(torch.eye(3,device=device).expand(1,16,3,3),beta[:1,hand.h])[0][0])
        edges.append(torch.as_tensor(e.astype('i8'),device=device))
        geod=dijkstra(csr_matrix((np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1),e.T),shape=(778,778)),directed=False)
        skin=T(np.clip((geod-12)*.48,0,5.8))
        barriers.append(skin if skin_margin is None else skin_margin(hand,skin))
    gap=torch.stack(barriers)
    rest=torch.stack(rest);edges=torch.stack(edges)
    tri=torch.stack(tri)
    def metric(x):
        t=torch.arange(2,device=device)[:,None]
        a=x[:,t,edges[:,:,0]];b=x[:,t,edges[:,:,1]]
        p=x[:,t,tri[:,:,0]];q=x[:,t,tri[:,:,1]];r=x[:,t,tri[:,:,2]]
        area=torch.cross(p-q,p-r,dim=-1)
        return norm(a-b),norm(area),area
    e0,ar0,c0=metric(rest[None])
    parent=[int(w) for w in hd[0].m.parents]
    weights=torch.stack([hand.weights for hand in hd])
    blend=weights[torch.arange(2,device=device)[:,None,None],tri].mean(-2)
    nearest=None;nearface=None;nonlocal_ids=None
    segments=torch.arange(5,device=device).repeat_interleave(7)
    radii=T([8.9,9.,8.8,8.4,8.0,6.8,4.5])[None,:]*T([1.08,1.,1.,.97,.91])[:,None]
    rsum=radii.flatten()[:,None]+radii.flatten()[None,:]
    rsum=rsum.masked_fill(segments[:,None]==segments[None,:],0)
    frame=torch.arange(B,device=device)[:,None,None]; side=torch.arange(2,device=device)[None,:,None]
    if elbow is not None:elbow=T(elbow)
    def absolute_angle(x,y):
        dot=(F.normalize(x,dim=-1)*F.normalize(y,dim=-1)).sum(-1)
        return (0.65-dot).clamp_min(0)
    landmarks=T(args['landmarks']) if 'landmarks' in args else None
    if field is None and torch.any(control):
        raise ValueError('asset contacts require a field')
    for it in range(iters):
        u=it/max(iters-1,1)
        optim.param_groups[0]['lr']=.00015+.028*.5*(1+math.cos(math.pi*u))
        pose=rot(dq*.22)@r;wr=W+20*dt
        V,J=localpose(pose,wr)
        A=rot(ang*.095)@Q;T0=O+ob*12
        globalJ=world(J,A,T0)
        if field is not None:
            sd=field(V)
            con,fg=loss_contact(V,sd)
            penetration=(1.12-sd).clamp_min(0)
            collision=mean((penetration.square().mean(2)*9+penetration.amax(2).square()*.75)*m)
        else:
            con=collision=V.new_zeros(())
            sd=fg=None
        tip=J[:,:,4::4]
        pins=mean(robust((tip-pin[...,:3])/9).sum(-1)*pin[...,3]*valid)
        visual=mean(robust((proj(globalJ)-uv)/16).mean((-1,-2))*conf*m)
        preserve=mean(sqnorm((J-J0)/24).mean(2)*m)
        small=mean((dq.square().mean((-1,-2))*2.6+.62*dt.square().mean(-1))*m)+mean((ob.square().mean(-1)+ang.square().mean(-1))*.95)
        smooth=mean(robust(acc(globalJ)/3.).mean((-1,-2))*three)+mean(robust(acc(J)/3.7).mean((-1,-2))*three)
        stable=mean(robust((J[1:]-J[:-1])/3).mean((-1,-2))*pairs*(control[1:].sum(-1)>=2)*(control[:-1].sum(-1)>=2))
        obj=mean(robust(acc(T0)/3.8).mean(-1))+mean(robust(acc(A)/.02).mean((-1,-2)))
        loss=con*1.7+pins*.66+visual*1.08+preserve*.44+small*.39+smooth*1.55+stable*1.45+obj*.47+collision*(.32+u*1.38)
        # Test the actual triangles closest to the surface. Vertex-only tests miss thin edges.
        if field is not None and it>=int(.18*iters):
            if nearface is None or it%7==0:
                nearface=[torch.topk(sd.detach()[:,h,tri[h]].amin(-1),120,largest=False).indices for h in range(2)]
            interior=torch.stack([V[:,h][snap[:,:,None],tri[h][nearface[h]]] for h in range(2)],1)
            inside=field((samples@interior).reshape(B,2,-1,3))
            loss=loss+mean((.91-inside.amin(2)).clamp_min(0).square()*m)*(.5+u)
        if interhand is not None:
            loss+=interhand(V,two)
        elif it>=10:
            if nearest is None or it%4==0:
                with torch.no_grad():
                    vv=V.detach();ij=torch.cdist(vv[:,0,::2],vv[:,1,::2])
                    nearest=ij.flatten(1).topk(110,largest=False).indices
            count=V[:,0,::2].shape[1]
            left=V[:,1,::2][snap,nearest%count];right=V[:,0,::2][snap,nearest//count]
            clearance=(7.4-norm(left-right)).clamp_min(0)
            loss+=mean((clearance.square().mean(-1)*4+clearance.amax(-1).square()*.23)*two)
        # Prevent digit crossings both at the bones and at nonlocal skin patches.
        x=J[:,:,1:].reshape(B,2,5,4,3)
        s=torch.stack([x[:,:,:,:-1],(x[:,:,:,:-1]+x[:,:,:,1:])*.5],4).flatten(3,4)
        bones=torch.cat([s,x[:,:,:,-1:]],3).flatten(2,3)
        d=(rsum+0.55-torch.cdist(bones,bones,compute_mode='donot_use_mm_for_euclid_dist')).clamp_min(0)
        loss+=mean((d.square().sum((-1,-2))*.012+d.amax((-1,-2)).square()*.18)*m)
        if nonlocal_ids is None or it%6==0:
            with torch.no_grad():
                ids=[]
                for h in range(2):
                    q=gap[h]-torch.cdist(V[:,h],V[:,h])
                    ids.append(q.flatten(1).topk(168,largest=True).indices)
                nonlocal_ids=torch.stack(ids,1)
        i=nonlocal_ids//778;j=nonlocal_ids%778
        delta=V[frame,side,i]-V[frame,side,j]
        penetration=(gap[side,i,j]-norm(delta)).clamp_min(0)
        loss+=mean((penetration.square().sum(-1)*.016+penetration.amax(-1).square()*.065)*m)*(.6+.8*u)
        e1,ar1,c1=metric(V)
        with torch.no_grad():
            l=[pose.detach()[:,:,0]]
            for f in range(1,16):l.append(l[parent[f]]@pose.detach()[:,:,f])
            heading=(blend@torch.stack(l,2).flatten(3)).reshape(B,2,-1,3,3)
            normal=(heading@c0[...,None]).squeeze(-1)
            normal=normal/norm(normal)[...,None]
        signed=(normal*c1).sum(-1)/ar0.clamp_min(1)
        strain=(e1/e0.clamp_min(1)-1).abs()
        fold=(.26-signed).clamp_min(0)
        loss+=mean(((strain-.35).clamp_min(0).square().sum(2)*.47+fold.square().sum(2)*.38)*m)
        if elbow is not None:
            bent=absolute_angle(globalJ[:,:,0]-globalJ[:,:,[5,9,13,17]].mean(2),elbow-globalJ[:,:,0])
            loss+=mean(bent.square()*m)*bend_weight
        if extra is not None:
            loss+=extra(dict(step=it,progress=u,V=V,J=J,pose=pose,wrist=wr,axes=A,
                             position=T0,world_joints=globalJ,project=proj,field=field,
                             distances=sd,mask=m,mean=mean,robust=robust))
        # Interpolate the *world-space* mesh and rigid transforms as in the target player.
        # Inspect the relative sweep even when both end poses are clean.
        if field is not None:
            rate=1.0+u*3.4
            for t in (.25,.5,.75):
                frameQ=A[:-1]*(1-t)+A[1:]*t
                # Differentiate the relative rotation, including motion of the surface itself.
                frameQ=frameQ@(1.5*torch.eye(3,device=device)-.5*frameQ.transpose(-2,-1)@frameQ)
                x=V[:-1]@((A[:-1].transpose(-2,-1)@frameQ)*(1-t))[:,None]+V[1:]@((A[1:].transpose(-2,-1)@frameQ)*t)[:,None]
                d=field(x)
                pen=(1.4-d.amin(2)).clamp_min(0)
                loss+=mean((pen.square()*.32+(1.2-d).clamp_min(0).square().mean(-1)*2)*pairs)*rate
                if t==.5:
                    interior=torch.stack([x[:,h][snap[:-1,:,None],tri[h][torch.topk(d.detach()[:,h,tri[h]].amin(-1),128,largest=False).indices]] for h in range(2)],1)
                    center=field((samples@interior).reshape(B-1,2,-1,3))
                    loss+=mean((1.16-center.amin(2)).clamp_min(0).square()*pairs)*rate*.55
        if landmarks is not None:
            signed_dist=proj(globalJ)-landmarks[:,:,:,:2]
            loss+=mean((robust(signed_dist/13).sum(-1)*landmarks[:,:,:,2]))*.39
            # Keep the change in hand pose from being paid for by a large drift of the object.
            loss+=mean(ob.square().sum(1))*.59+mean(ang.square().sum(1))*.22
        if it%80==0 or it+1==iters:
            stats=[] if field is None else ['contact',round(con.item(),2),'min',round((sd+(1-valid)*999).min().item(),2),'support',int(((fg<5).sum(-1)>=2).logical_and(m>0).sum().item())]
            print(it,round(time.time()-tic,2),'loss',round(loss.item(),3),*stats,'px',round(visual.item(),3),flush=True)
        if it+1<iters:
            optim.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_([dq,dt,ob,ang],200)
            optim.step()
    out=dict(V=npy(V),J=npy(J),rot=npy(pose),beta=npy(beta),pos=npy(T0),axes=npy(A),mask=npy(m)>0,time=time.time()-tic)
    if field is not None:out.update(sd=npy(sd),pad=npy(fg))
    return out
