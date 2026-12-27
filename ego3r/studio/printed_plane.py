"""Refine the pose of a textured rectangular plane from masked reference images and a local seed."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass
class PlaneFit:
    rotation: np.ndarray
    translation: np.ndarray
    reference: int | None
    inliers: int
    median_px: float
    area_fraction: float

    @property
    def observed(self):
        return self.reference is not None


def _gray(a):
    if a.ndim != 2 or a.dtype != np.uint8:
        raise ValueError("use grayscale uint8 images and masks")
    return a


class PrintedPlane:
    """Fit xy-plane object-to-camera poses in caller units, using undistorted pixels.

    xyz is TL,TR,BR,BL on a rectangle in z=0. refs contains
    (gray image, four pixel corners, optional uint8 mask with 255 on reliable regions).
    Use multiple references for different lighting / magnification. A bad seed,
    repeated pattern or non-rigid patch can defeat tracking. Recheck the projected
    contour independently. Fallback returns the seed with observed=False.
    """
    def __init__(self, xyz, refs, K, side=420):
        self.xyz = np.asarray(xyz, float)
        self.K = np.asarray(K, float)
        if self.xyz.shape != (4,3) or not np.isfinite(self.xyz).all() or not np.allclose(self.xyz[:,2],0):
            raise ValueError("need four finite corners at z=0")
        if (self.K.shape != (3,3) or not np.isfinite(self.K).all()
                or min(self.K[0,0],self.K[1,1]) <= 0):
            raise ValueError("invalid camera")
        w,h = np.linalg.norm(self.xyz[[1,3]]-self.xyz[0],axis=1)
        if min(w,h)<=0 or not np.allclose(self.xyz[1]+self.xyz[3], self.xyz[0]+self.xyz[2]):
            raise ValueError("invalid rectangle")
        side = int(side)
        rows = int(side*h/w)
        if min(side,rows)<48 or max(side,rows)>4096 or abs((self.xyz[1]-self.xyz[0])@(self.xyz[3]-self.xyz[0])) > w*h*1e-4:
            raise ValueError("invalid dimensions or non-rectangular plane")
        self.shape = (side+32, rows+32)
        self.rect = np.float32([[16,16],[side+16,16],[side+16,rows+16],[16,rows+16]])
        to_xy = cv2.getPerspectiveTransform(self.rect, np.float32(self.xyz[:,:2]))
        self.templates = []
        for img,c,mask in refs:
            q = self.rectify(img,c)
            keep = np.zeros_like(q)
            keep[21:-21,21:-21] = 255
            if mask is not None:
                if mask.shape != img.shape:
                    raise ValueError("image and mask must share a pixel frame")
                keep[self.rectify(mask,c)<200] = 0
            points = []
            # Sample by cell, so one high-contrast logo cannot dominate the pose.
            for i in range(4):
                for j in range(4):
                    tile = np.zeros_like(q)
                    r = np.s_[i*q.shape[0]//4:(i+1)*q.shape[0]//4,
                              j*q.shape[1]//4:(j+1)*q.shape[1]//4]
                    tile[r] = keep[r]
                    pts = cv2.goodFeaturesToTrack(q,16,.001,7,mask=tile,blockSize=5)
                    if pts is not None:
                        points.extend(pts[:,0])
            p = np.float32(points).reshape(-1,2)
            self.templates.append((q,p,cv2.perspectiveTransform(p[None],to_xy)[0] if len(p) else p))

    def rectify(self,img,c):
        src = np.float32(c)
        if (src.shape!=(4,2) or not np.isfinite(src).all() or not cv2.isContourConvex(src)
                or abs(cv2.contourArea(src))<1.):
            raise ValueError("invalid visible quadrilateral")
        return cv2.warpPerspective(_gray(img),cv2.getPerspectiveTransform(src,self.rect),self.shape)

    def fit(self,img,rotation,translation,*,indices=None,rounds=2,noise_px=3.,min_inliers=9,
            min_area=.04,max_drift_px=42.,max_median_px=3.):
        """Try references separately. Spatial coverage and residuals are per-image evidence."""
        _gray(img)
        R = np.asarray(rotation,float)
        t = np.asarray(translation,float).reshape(3)
        if (R.shape!=(3,3) or not np.isfinite(t).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-4)
                or np.linalg.det(R)<0 or np.min((self.xyz@R.T+t)[:,2])<=0):
            raise ValueError("seed must be a visible forward-facing pose")
        if noise_px<=0 or min_inliers<4 or rounds<1:
            raise ValueError("invalid fit settings")
        best = PlaneFit(R.copy(),t.copy(),None,0,np.nan,0.)
        xy = self.xyz[:,:2]
        def uv(z,X):
            v = (X@cv2.Rodrigues(z[:3])[0][:,:2].T + z[3:]) @ self.K.T
            return v[:,:2]/np.maximum(v[:,2:],1e-10)
        def flow(a,b,p):
            return cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(19,19),maxLevel=2)
        z0 = np.r_[cv2.Rodrigues(R)[0].ravel(),t]
        seed = uv(z0,xy)
        if abs(cv2.contourArea(np.float32(seed)))<1:
            return best
        score = 0.
        for idx in range(len(self.templates)) if indices is None else indices:
            ref,p,points = self.templates[idx]
            if len(p)<min_inliers:
                continue
            z = z0
            for _ in range(rounds):
                corner = uv(z,xy)
                plane = self.rectify(img,corner)
                M = cv2.getPerspectiveTransform(self.rect,np.float32(corner))
                b,u,err = flow(ref,plane,p)
                q,v,_ = flow(plane,ref,b)
                ok = ((u[:,0]>0)&(v[:,0]>0)&(err[:,0]<30)
                      &(np.linalg.norm(q-p,axis=1)<1.5)&(np.linalg.norm(b-p,axis=1)<28))
                if ok.sum()<min_inliers:
                    break
                observed = cv2.perspectiveTransform(b[ok][None],M)[0]
                def cost(y):
                    return np.r_[(uv(y,points[ok])-observed).ravel(), ((uv(y,xy)-seed)/noise_px).ravel()]
                z = least_squares(cost,z,loss='soft_l1',f_scale=1.5,max_nfev=10).x
                rot = cv2.Rodrigues(z[:3])[0]
                if (np.min((self.xyz@rot.T+z[3:])[:,2])<=0 or
                        np.max(np.linalg.norm(uv(z,xy)-seed,axis=1))>max_drift_px):
                    break
                error = np.linalg.norm(uv(z,points[ok])-observed,axis=1)
                inside = error<3
                n = int(inside.sum())
                median = float(np.median(error))
                if n<min_inliers or median>max_median_px:
                    break
                area = cv2.contourArea(cv2.convexHull(p[ok][inside]))/cv2.contourArea(self.rect)
                quality = area*np.sqrt(n)/(1+median)
                if area>=min_area and quality>score:
                    best = PlaneFit(rot,z[3:].copy(),int(idx),n,median,area)
                    score = quality
        return best
