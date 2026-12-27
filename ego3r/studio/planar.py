"""Optional tracking helpers for a rigid textured plane (table, drawer front, label).
Provide a mask on a chosen reference frame. Feed successive greyscale images to
step, or start again at the reference in reverse temporal order. A seed may be a
warp from another tracker or a hand-estimated pose. No implicit filling on failure.
"""
import numpy as np
import cv2

def apply_homography(H,points):
    return cv2.perspectiveTransform(np.asarray(points,np.float64).reshape(1,-1,2),H)[0]

def _flow(a,b,points,guess,win,levels):
    u=np.float32(points);v=np.float32(guess).copy()
    def lk(x,y,p,q):
        return cv2.calcOpticalFlowPyrLK(x,y,p,q.copy(),winSize=(win,win),maxLevel=levels,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    f,s,r=lk(a,b,u,v)
    good=s[:,0].astype(bool)
    f[~good]=v[~good]
    g,w,_=lk(b,a,f,u)
    return f,good&w[:,0].astype(bool),r[:,0],np.linalg.norm(u-g,axis=1)

class PlanarTracker:
    def __init__(self,reference,mask=None,*,points=None,count=500,min_dist=9,win=17,levels=2,
                 pixel_limit=2.,fb=1.2,brightness=30.,minimum=10):
        self.reference=np.ascontiguousarray(reference)
        if points is None:
            points=cv2.goodFeaturesToTrack(reference,count,.003,min_dist,mask=mask,blockSize=7)
        if points is None or len(points)<minimum or minimum<4:
            raise ValueError('insufficient features on the reference')
        self.points=np.float32(points).reshape(-1,2)
        self.win=win;self.levels=levels;self.minimum=minimum
        self.fb=fb;self.pixel_limit=pixel_limit;self.brightness=brightness
        self.reset()
    def reset(self):
        self.prev=self.reference;self.H=np.eye(3)
    def _estimate(self,a,b,start,guess):
        f,v,r,c=_flow(a,b,start,guess,self.win,self.levels)
        use=v&(c<=self.fb)&(r<=self.brightness)
        if use.sum()<self.minimum:return None
        h,valid=cv2.findHomography(self.points[use],f[use],cv2.RANSAC,self.pixel_limit,maxIters=500)
        if h is None or valid.sum()<self.minimum or not np.isfinite(h).all():return None
        use[use]=valid[:,0].astype(bool)
        return h,f,use
    def step(self,image,seed=None):
        """Return reference-to-image homography, observations and inliers, or None.
        Direct registration to the reference arrests drift. Propagation is an initializer only.
        """
        if seed is None:
            last=apply_homography(self.H,self.points)
            proposal=self._estimate(self.prev,image,last,last)
            seed=self.H if proposal is None else proposal[0]
        # Remove predicted scale and rotation before the direct photometric match.
        # Rectify just the support of the reference points, avoiding large warps elsewhere.
        w,h=self.reference.shape[1],self.reference.shape[0]
        lo=np.maximum(np.floor(self.points.min(0)).astype(int)-2*self.win,0)
        hi=np.minimum(np.ceil(self.points.max(0)).astype(int)+2*self.win,[w,h])
        offset=np.array([[1.,0,lo[0]],[0,1.,lo[1]],[0,0,1]])
        rect=cv2.warpPerspective(image,seed@offset,tuple((hi-lo).tolist()),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        ref=self.reference[lo[1]:hi[1],lo[0]:hi[0]]
        f,ok,r,c=_flow(ref,rect,self.points-lo,self.points-lo,self.win,self.levels)
        obs=apply_homography(seed,f+lo)
        use=ok&(c<=self.fb)&(r<=self.brightness)
        if use.sum()<self.minimum:return None
        H,inliers=cv2.findHomography(self.points[use],obs[use],cv2.RANSAC,self.pixel_limit,maxIters=500)
        if H is None or inliers.sum()<self.minimum or not np.isfinite(H).all():return None
        use[use]=inliers[:,0].astype(bool)
        result=(H,obs,use)
        if result is None:return None
        self.H=result[0];self.prev=image
        return result

def hit_plane(pixel,K,c2w,origin,normal):
    """Ray-plane intersections in world units. OpenCV camera. Invalid intersections give NaN."""
    pixel=np.asarray(pixel,float)
    ray=np.concatenate((pixel,np.ones_like(pixel[...,:1])),axis=-1)
    ray=(np.asarray(c2w)[...,:3,:3]@np.linalg.solve(np.asarray(K,float),ray[...,None]))[...,0]
    eye=np.asarray(c2w)[...,:3,3]
    den=(ray*normal).sum(axis=-1)
    t=((np.asarray(origin)-eye)*normal).sum(axis=-1)/np.where(np.abs(den)>1.e-10,den,np.nan)
    return eye+ray*np.where(t>0,t,np.nan)[...,None]
