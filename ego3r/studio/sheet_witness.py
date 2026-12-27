"""Finite contact correspondences on two opposing sides of a thin sheet.
Run under Blender. Probe positions must be inside the usable footprint.
The corresponding locations are barycentric points on skin triangles. A failed
sample is inconclusive for the continuous surface. This does not test force.
"""
import numpy as np

def through_sheet(vertices,faces,first,second,sites,thickness,max_gap,*,previous=None):
    """Top z=0. Bottom z=-thickness. Sites shape (n,2), in the same units.
    first and second are face indices belonging to distinct skin patches.
    Return matched upper and lower skin sites for a common transverse ray.
    """
    from mathutils.bvhtree import BVHTree
    if thickness<=0 or max_gap<=0:raise ValueError('positive thickness and search range needed')
    v=np.asarray(vertices);f=np.asarray(faces)
    groups=[np.asarray(first),np.asarray(second)]
    if not all(len(g) for g in groups):return None
    front,back=[BVHTree.FromPolygons(v.tolist(),f[g].tolist(),all_triangles=True)for g in groups]
    best=None;cost=float('inf')
    for x,y in sites:
        a,n,i,d=front.ray_cast((x,y,0.),(0.,0.,1.),max_gap)
        if a is None:continue
        b,m,j,e=back.ray_cast((x,y,-thickness),(0.,0.,-1.),max_gap)
        if b is None:continue
        value=max(d,e)+.16*(d+e)
        if previous is not None:value+=.012*np.hypot(x-previous[0],y-previous[1])
        if value<cost:
            cost=value;best=(x,y,a,b,n,m,i,j,d,e)
    if best is None:return None
    x,y,a,b,n,m,i,j,d,e=best
    idx=np.array([first[i],second[j]])
    tris=v[f[idx]]
    bary=[]
    for tri,p in zip(tris,[a,b]):
        c=np.linalg.lstsq((tri[1:]-tri[0]).T,np.array(p)-tri[0],rcond=None)[0]
        bary.append(np.r_[1.-c.sum(),c])
    return dict(xy=np.array([x,y]),faces=idx,gaps=np.array([d,e]),bary=np.asarray(bary),normals=np.array([list(n),list(m)]))
