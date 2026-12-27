"""A convex patch for shared modelling, fitting and collision geometry.
Units and frame are the caller's. Use several shells for a concave asset.
A hull spanning a cutout, rim or handle will seal the opening.
"""
import numpy as np


def envelope(points, samples=128, extra=(), margin=0.):
    """Construct a compact circumscribed mesh and its identical halfspaces.

    Returns (vertices, outward triangles, planes). Plane rows (n,d) have
    unit normals, and x is inside iff n.x+d <= 0 for every row. Supply
    extra face normals to protect small features and tilted flats.
    """
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    cloud=np.asarray(points,dtype=float)
    if cloud.ndim!=2 or cloud.shape[1]!=3 or not np.isfinite(cloud).all() or len(cloud)<4:
        raise ValueError('expected finite Nx3 input')
    center=cloud.mean(0)
    if np.linalg.matrix_rank(cloud-center)!=3:
        raise ValueError('a shell needs volume')
    i=np.arange(samples)
    z=(2*i+1)/max(samples,1)-1
    a=i*(np.pi*(3-np.sqrt(5)))
    r=np.sqrt(1-z*z)
    n=np.concatenate([np.eye(3),-np.eye(3),np.c_[r*np.cos(a),r*np.sin(a),z],
                      np.array(extra,float).reshape(-1,3)])
    length=np.linalg.norm(n,axis=1,keepdims=True)
    if not np.all(np.isfinite(length)&(length>0)) or not np.isfinite(margin) or margin<0:
        raise ValueError('positive normal length and nonnegative margin required')
    n=n/length
    n=n[np.unique(np.round(n,10),axis=0,return_index=True)[1]]
    planes=np.c_[n,-(cloud@n.T).max(0)-margin]
    v=HalfspaceIntersection(planes,center).intersections
    # Coincident support directions at sharp vertices can generate duplicates.
    v=v[np.unique(np.round((v-center)/np.ptp(cloud,axis=0).max(),10),axis=0,return_index=True)[1]]
    hull=ConvexHull(v)
    f=hull.simplices.copy()
    p,q,s=v[f].transpose(1,0,2)
    flip=(np.cross(q-p,s-p)*hull.equations[:,:3]).sum(1)<0
    f[flip]=f[flip,::-1]
    indices,faces=np.unique(f,return_inverse=True)
    return v[indices],faces.reshape(-1,3).astype(np.int32),planes


def gap(points, planes, *, chunk=8192, with_index=False):
    """Largest signed plane residual. Exact for interior depth, conservative
    for exterior distance near edges. The index is a plane, not a surface
    correspondence. Check triangles separately, including between frames.
    """
    x=np.asarray(points)
    p=np.asarray(planes)
    out=np.empty(x.shape[:-1],dtype=np.result_type(x,p,np.float32))
    ix=np.empty_like(out,dtype=np.int64)
    flat=x.reshape(-1,3)
    for i in range(0,len(flat),chunk):
        w=flat[i:i+chunk]@p[:,:3].T+p[:,3]
        out.flat[i:i+len(w)]=w.max(-1)
        if with_index:ix.flat[i:i+len(w)]=w.argmax(-1)
    return (out,ix) if with_index else out


def torch_gap(points, planes, *, chunk=65536):
    """Torch version with bounded workspace and sparse subgradient.
    Tensors must have matching device and precision. For a compound solid
    take the minimum across pieces. Work in the moving part's local frame.
    """
    import torch
    x=points.reshape(-1,3)
    with torch.no_grad():
        n=planes[:,:3].T.contiguous()
        ids=[torch.addmm(planes[:,3],p,n).argmax(1) for p in x.split(chunk)]
    selected=planes.index_select(0,torch.cat(ids))
    return ((x*selected[:,:3]).sum(1)+selected[:,3]).reshape(points.shape[:-1])
