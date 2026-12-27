"""Optional multi-frame RGB projection onto editable UV surfaces.

An atlas is a grid of 3D locations and normals in one local frame, row zero at
image top. A caller supplies poses, source images and any visible-region masks.
No implicit filling of unseen texels. Output colours keep input channel order.
"""
from dataclasses import dataclass
import cv2
import numpy as np


def plane(origin, right, down, shape, *, reverse=False):
    """Origin is the top-left corner. Normal points toward down cross right."""
    h,w=shape
    u,v=np.meshgrid((np.arange(w)+.5)/w,(np.arange(h)+.5)/h)
    xyz=np.asarray(origin)+u[...,None]*np.asarray(right)+v[...,None]*np.asarray(down)
    n=np.cross(down,right)
    if not np.linalg.norm(n)>0:raise ValueError("degenerate plane")
    n=n/np.linalg.norm(n)
    return xyz, np.broadcast_to(-n if reverse else n,xyz.shape)


def cylinder(radius, bottom, top, shape, *, start=-np.pi, end=np.pi):
    """Side of a local +Z cylinder. Columns follow increasing azimuth by default."""
    if not (radius>0 and top>bottom):raise ValueError("invalid cylinder")
    h,w=shape
    a,z=np.meshgrid(start+(end-start)*(np.arange(w)+.5)/w,top-(top-bottom)*(np.arange(h)+.5)/h)
    n=np.stack([np.cos(a),np.sin(a),np.zeros_like(z)],-1)
    xyz=n*radius
    xyz[...,2]=z
    return xyz,n


def mesh_depth(shape, vertices, faces, C, K):
    """Nearest Z on camera rays at integer OpenCV pixel centres, inf off mesh.

    Double sided. Geometry must be in front of the eye. No near-plane clipping.
    This sparse CPU rasterizer is intended for a few hands or props at keyframes.
    """
    h,w=shape
    p=(np.asarray(vertices)-C[:3,3])@C[:3,:3]@K.T
    if not np.isfinite(p).all() or np.any(p[:,2]<=1.e-7):
        raise ValueError("clip mesh to positive camera depth first")
    depth=np.full(shape,np.inf,np.float32)
    tri=(p[:,:2]/p[:,2:])[faces]
    lo=np.maximum(np.ceil(tri.min(1)),0).astype(int)
    hi=np.minimum(np.floor(tri.max(1)),[w-1,h-1]).astype(int)
    inv=1/p[:,2][faces]
    a,b,c=tri[:,0],tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
    det=b[:,0]*c[:,1]-b[:,1]*c[:,0]
    for j in np.flatnonzero(((hi>=lo).all(1)) & (np.abs(det)>1.e-9)):
        x0,y0=lo[j]
        x1,y1=hi[j]+1
        dx=np.arange(x0,x1)-a[j,0]
        dy=np.arange(y0,y1)[:,None]-a[j,1]
        f=(dx*c[j,1]-dy*c[j,0])/det[j]
        g=(dy*b[j,0]-dx*b[j,1])/det[j]
        ok=(f>=-1.e-7)&(g>=-1.e-7)&(f+g<=1.0000001)
        z=inv[j,0]+(inv[j,1]-inv[j,0])*f+(inv[j,2]-inv[j,0])*g
        tile=depth[y0:y1,x0:x1]
        np.minimum(tile,1/np.maximum(z,1.e-15),out=tile,where=ok)
    return depth


def skin_mask(shape, vertices, faces, C, K, *, expand=0):
    """Conservative excluded pixels. Camera is OpenCV c2w, mesh is world-space.

    Silhouettes include hands behind the target. Supply the depth argument in observe() or
    a subset of triangles when these remove too many valid observations.
    """
    mask=np.zeros(shape,np.uint8)
    p=(np.asarray(vertices)-C[:3,3])@C[:3,:3]@K.T
    positive=p[:,2]>1.e-7
    pix=np.rint(p[:,:2]/np.maximum(1.e-7,p[:,2:])).clip(-1e6,1e6).astype(np.int32)
    for tri in pix[faces[positive[faces].all(1)]]:
        cv2.fillConvexPoly(mask,tri,255)
    if expand:
        k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*expand+1,2*expand+1))
        mask=cv2.dilate(mask,k)
    return mask>0


@dataclass
class Sample:
    image: np.ndarray
    weight: np.ndarray
    frame: int


def observe(surface, image, C, K, *, frame, R=None, T=None, exclude=None,
            quality=1., cosine=.15, edge=1, depth=None, margin=0.):
    """Project an image onto the surface. Use internally consistent length units.

    exclude marks occlusions, invalid pixels or unwanted foreground. No built-in
    scene-specific segmentation. With concave meshes supply self-occlusion masks.
    depth is optional nearest occluder Z from mesh_depth (inf outside).
    margin expands occlusion toward the camera-facing side of the target.
    """
    xyz,n=surface
    if not (xyz.ndim==3 and xyz.shape[-1]==3 and xyz.shape==n.shape):
        raise ValueError("expected H,W,3 surface")
    if image.ndim!=3 or image.shape[-1]!=3 or image.dtype!=np.uint8:
        raise ValueError("use three channel uint8 source")
    rot=C[:3,:3] if R is None else R.T@C[:3,:3]
    t=((np.zeros(3) if T is None else T)-C[:3,3])@C[:3,:3]
    p=xyz@rot+t
    uv=p@K.T
    z=uv[...,2]
    coords=(uv[...,:2]/np.maximum(z[...,None],1.e-7)).astype('f')
    front=-np.sum((n@rot)*p,axis=-1)/np.maximum(1.e-7,np.linalg.norm(p,axis=-1))
    h,w=image.shape[:2]
    active=(z>1.e-7)&(front>cosine)&np.isfinite(coords).all(-1)
    active&=(coords[...,0]>=edge)&(coords[...,0]<w-1-edge)&(coords[...,1]>=edge)&(coords[...,1]<h-1-edge)
    if exclude is not None:
        if exclude.shape!=(h,w):raise ValueError("source mask dimensions")
        reject=cv2.remap(np.asarray(exclude,bool).astype('f'),coords,None,cv2.INTER_LINEAR)
        active&=reject<.001
    if depth is not None:
        if depth.shape!=(h,w):raise ValueError("occlusion depth dimensions")
        nearest=cv2.remap(np.asarray(depth,np.float32),coords,None,cv2.INTER_NEAREST)
        active&=nearest>z+margin
    rgb=cv2.remap(image,coords,None,cv2.INTER_LINEAR)
    # Foreshortening and source resolution proxy. Use a distance free of
    # arbitrary world unit scaling after normalization in combine().
    weight=np.where(active,np.maximum(front,0.)**1.5,0)
    weight=weight*(K[0,0]*K[1,1])/np.maximum(z,1.e-7)**2*quality
    if not np.isfinite(weight).all() or (weight<0).any():raise ValueError("invalid evidence weight")
    return Sample(rgb,weight.astype('f'),int(frame))


def register(sample, reference, *, region=None, max_shift=5., max_deg=4., correlation=.65):
    """Optional residual UV alignment to a sharp reference on the same surface.

    Returns (aligned sample or None, fit info). A bounded in-plane rigid fit
    cannot explain a wrong object, view-dependent highlights or a moving label.
    The transform maps reference pixels to original sample pixels. A failed fit
    is explicit, and no tracking/poses or existing masks are mutated.
    """
    if sample.weight.shape!=reference.weight.shape:raise ValueError("atlas size mismatch")
    h,w=sample.weight.shape
    ref=cv2.cvtColor(reference.image,cv2.COLOR_BGR2GRAY)
    raw=cv2.cvtColor(sample.image,cv2.COLOR_BGR2GRAY)
    ok=(sample.weight>0)&(reference.weight>0)
    if region is not None:ok &= np.asarray(region,bool)
    mask=cv2.erode(np.uint8(ok),np.ones((5,5),np.uint8))
    if mask.sum()<25:return None,dict(reason="coverage")
    M=np.eye(2,3,dtype=np.float32)
    try:
        score,M=cv2.findTransformECC(ref,raw,M,cv2.MOTION_EUCLIDEAN,
             (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,50,.0001),mask,3)
    except cv2.error:
        return None,dict(reason="alignment failed")
    center=np.array([w-1,h-1])*.5
    shift=np.linalg.norm(M@np.r_[center,1.]-center)
    angle=np.degrees(np.arctan2(M[1,0],M[0,0]))
    if not np.isfinite([score,shift,angle]).all():return None,dict(reason="nonfinite")
    info=dict(matrix=M.tolist(),score=float(score),degrees=float(angle),shift=float(shift))
    if score<correlation or shift>max_shift or abs(angle)>max_deg:
        return None,dict(reason="bounds",**info)
    def warp(x):
        return cv2.warpAffine(x,M,(w,h),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
    weight=warp(sample.weight)
    weight[warp(np.float32(sample.weight>0))<.999]=0
    return Sample(warp(sample.image),weight,sample.frame),info


@dataclass
class Atlas:
    rgb: np.ndarray
    support: np.ndarray
    best_frame: np.ndarray
    dispersion: np.ndarray


def combine(samples, *, minimum=2, threshold=27., rows=32):
    """Per-texel temporal consensus. Outliers are rejected around a robust centre.

    A zero support count means unknown. best_frame indexes the strongest
    contributing input. dispersion is mean channel-maximum absolute residual.
    The caller owns any completion, seams and material/lighting choices.
    """
    import warnings
    samples=list(samples)
    if not samples or rows<1 or minimum<1 or threshold<=0:
        raise ValueError("invalid aggregation parameters")
    h,w,c=samples[0].image.shape
    ids=np.array([s.frame for s in samples],np.int64)
    if len(set(ids))!=len(ids):raise ValueError("duplicate source frames")
    if any(x.image.shape!=(h,w,3) or x.weight.shape!=(h,w) for x in samples):
        raise ValueError("inconsistent samples")
    out=Atlas(np.zeros((h,w,3),np.uint8),np.zeros((h,w),np.int32),
              np.full((h,w),-1,np.int64),np.zeros((h,w),'f'))
    for a in range(0,h,rows):
        sl=slice(a,a+rows)
        rgb=np.stack([s.image[sl] for s in samples]).astype('f')
        wgt=np.stack([s.weight[sl] for s in samples]).astype('f')
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore","All-NaN slice encountered")
            center=np.nanmedian(np.where(wgt[...,None]>0,rgb,np.nan),axis=0)
        err=np.abs(rgb-np.nan_to_num(center)).max(-1)
        wgt*=np.maximum(0.,1-(err/threshold)**2)**2
        cnt=(wgt>0).sum(0)
        seen=cnt>=minimum
        wgt/=np.maximum(wgt.sum(0),np.finfo('f').tiny)
        out.rgb[sl][seen]=np.rint((rgb*wgt[...,None]).sum(0)[seen]).clip(0,255)
        out.support[sl][seen]=cnt[seen]
        out.best_frame[sl][seen]=ids[wgt.argmax(0)[seen]]
        out.dispersion[sl][seen]=(wgt*err).sum(0)[seen]
    return out
