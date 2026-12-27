"""Reusable geometry and track estimates. Pixel convention is OpenCV, metres, frame zero."""
from pathlib import Path
import numpy as np,cv2,zipfile,json,hashlib
from scipy.ndimage import gaussian_filter1d,median_filter,distance_transform_edt
from scipy.spatial.transform import Rotation
def save(f,x):
    f.parent.mkdir(parents=True,exist_ok=True)
    f.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def read(f):return json.loads(f.read_text(encoding='utf8'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def unit(x):return x/np.maximum(1e-9,np.linalg.norm(x,axis=-1,keepdims=True))
def filt(x,s):return gaussian_filter1d(x,s,axis=0,mode='nearest') if s>0 else x.copy()
def proper(x):
    u,_,v=np.linalg.svd(x);u[...,:,2]*=np.sign(np.linalg.det(u@v))[...,None]
    return u@v
def fill(x,ok):
    if not np.any(ok):raise ValueError('no observations to interpolate')
    r=x.reshape(len(ok),-1);t=np.arange(len(ok))
    return np.stack([np.interp(t,t[ok],c[ok]) for c in r.T],axis=1).reshape(x.shape)
def smooth(x,ok,s):
    y=filt(fill(x,ok),s)
    return np.where(ok.reshape([-1]+[1]*(x.ndim-1)),y,x)
def project(x,c,k):
    y=(x-c[:3,3])@c[:3,:3]@k.T
    return y[...,:2]/np.maximum(y[...,2:3],.01)
def world(x,C):
    return (x@C[:,:3,:3].transpose(0,2,1))+C[:,None,:3,3]
def view(x,C):return (x-C[:,None,:3,3])@C[:,:3,:3]
def load_data(data):
    rec=read(data/'base.json')
    for k,h in rec['files'].items():
        if sha(data/k)!=h:raise ValueError('changed observation '+k)
    with np.load(data/'base.npz',allow_pickle=False) as f:d=dict(f)
    assert len(d['t'])==rec['frames'] and np.all(np.diff(d['t'])>0)
    return d
def rgb(data,ids):
    with zipfile.ZipFile(data/'rgb.zip') as z:
        return [cv2.imdecode(np.frombuffer(z.read('%03d.jpg'%t),np.uint8),1) for t in ids]
def plane(d,anchor,poly):
    K=d['K'][anchor];Z=d['depth'][anchor]*.001
    m=cv2.fillPoly(np.zeros_like(Z,'u1'),[np.int32(np.array(poly)/2)],1)
    y,x=np.where((m>0)&(Z>.12)&(Z<2.5));assert len(y)>88,'supply visible support patch'
    p=np.stack([2*x+1,2*y+1,np.ones_like(x)],-1)@np.linalg.inv(K).T*Z[y,x,None]
    rng=np.random.default_rng(82)
    a,b,c=p[rng.integers(len(p),size=(3,440))]
    n=unit(np.cross(a-b,b-c))
    vote=(np.abs(p[rng.integers(len(p),size=2500)]@n.T-(n*a).sum(1))<.012).sum(0)
    ix=np.argmax(vote*(np.linalg.norm(n,axis=1)>.9));n=n[ix];o=a[ix]
    for r in [.025,.018,.013]:
        inlier=p[np.abs((p-o)@n)<r];o=inlier.mean(0);n=np.linalg.eigh(np.cov(inlier.T))[1][:,0]
    if n@o>0:n=-n
    x=unit(np.cross([0,-1,0],n));y=np.cross(n,x)
    M=np.eye(4);M[:3,:3]=np.stack([x,y,n]);M[:3,3]=-M[:3,:3]@o
    return M@np.linalg.inv(d['C'][anchor]),dict(inliers=len(inlier),samples=len(p),normal=n.tolist(),height_m=float(-n@o))
def motion(d,plan):
    G,fit=plane(d,*plan['surface'])
    C=G@d['C'];n=len(C);m=d['mask'].copy()
    a=dict(C=C.copy(),K=d['K'].copy(),t_ns=d['t'].copy(),mask=m,faces=d['faces'])
    for k in ('V','J'):
        x=d[k].astype(float);x=world(x.reshape(n,-1,3),C).reshape(x.shape);x[~m]=0;a[k]=x
    b={k:v.copy() for k,v in a.items()}
    for h in range(2):
        if m[:,h].any():
            u=a['V'][:,h].mean(1);shift=smooth(u,m[:,h],1.)-u
            for k in ('V','J'):b[k][:,h]+=shift[:,None]
    w={k:v.copy() for k,v in a.items()}
    w['C'][:,:3,:3]=proper(filt(C[:,:3,:3],1.2));w['C'][:,:3,3]=filt(C[:,:3,3],1.3)
    w['K'][:,0,0]=w['K'][:,1,1]=filt(a['K'][:,0,0],1.2)
    for h in range(2):
        if not m[:,h].any():continue
        ok=m[:,h];cent=a['V'][:,h].mean(1)
        # Only bridge short, mutually consistent detector dropouts. Retain measured mask as provenance.
        ids=np.flatnonzero(ok);out=ok.copy()
        for l,r in zip(ids[:-1],ids[1:]):
            if 1<r-l<=5 and np.linalg.norm(cent[l]-cent[r])<.12:out[l:r]=True
        w['mask'][:,h]=out
        for k in ('J','V'):
            x=a[k][:,h];q=fill(x,ok);u=fill(cent,ok)
            y=filt(q-u[:,None],.87)+filt(u,1.3)[:,None];y[~out]=0
            w[k][:,h]=y
    w['observed']=m.copy()
    return a,b,w,fit
