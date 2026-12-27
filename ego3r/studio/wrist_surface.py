"""Optional appearance extension. Leaves the underlying MANO surface and its seam vertices intact."""
import numpy as np
def unit(a):
 return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
def ring(faces):
 edges={(a,b) for f in faces.tolist() for a,b in zip(f,f[1:]+f[:1])}
 rim={a:b for a,b in edges if (b,a) not in edges}
 if not rim:raise ValueError('open mesh expected')
 loop=[min(rim)]
 while len(loop)<len(rim):loop.append(rim[loop[-1]])
 if rim[loop[-1]]!=loop[0] or len(set(loop))!=len(rim):raise ValueError('one open wrist loop expected')
 return loop
def extend(v,faces,joints,elbow,*,profile=None,floor=None):
 """MANO open wrist, world mm. Supply a per-frame elbow *direction target*.
 Optional profile rows give length from seam, width scale, fraction of turn
 toward the target. A floor height supports the added skin only. Inspect
 wrist folds, crossings and inferred sleeve motion on the resulting mesh.
 """
 if profile is None:
  profile=[(15,1.,.08),(32,1.04,.3),(64,1.12,.7),(101,1.23,1.),(156,1.44,1.),(215,1.58,1.)]
 if len(profile)<1 or np.any(np.diff([0]+[k[0] for k in profile])<=0):
  raise ValueError("profile must have increasing positive lengths")
 # Same winding as existing open wrist. Smoothly turn the forearm, do not rotate the hand.
 c=v[:,ring(faces),:];n=c.shape[1];center=c.mean(axis=1)
 d=c-center[:,None]
 a=unit(np.cross(d,np.roll(d,-1,axis=1)).sum(1))
 toward=unit(center-joints[:,[5,9,13,17]].mean(1))
 a=np.where((toward*a).sum(-1,keepdims=True)<0,-a,a)
 destination=unit(elbow-center)
 path=[c];fs=[];tangent=a
 p=center.copy()
 d-=a[:,None]*(d*a[:,None]).sum(-1,keepdims=True)
 old=0
 for i,(t,r,alpha) in enumerate(profile):
  direction=unit(a*(1-alpha)+destination*alpha)
  p=p+unit(direction+tangent)*(t-old)
  if (np.linalg.norm(direction+tangent,axis=1)<1e-5).any():raise ValueError('reverse elbow direction')
  axis=np.cross(tangent,direction)[:,None]
  d=d+np.cross(axis,d)+np.cross(axis,np.cross(axis,d))/(1+(tangent*direction).sum(-1))[:,None,None]
  # Convex softening away from the seam, retaining its elliptical cross-section.
  d=.79*d+.114*(np.roll(d,1,1)+np.roll(d,-1,1))
  if floor is not None:p[:,2]=np.maximum(p[:,2],floor-(d[...,2]*r).min(1))
  path.append(p[:,None]+d*r)
  for k in range(n):
   x=i*n+k;y=i*n+(k+1)%n
   fs.append([y,x,x+n,y+n])
  old=t;tangent=direction
 fs.append(list(range(len(path)*n-1,(len(path)-1)*n-1,-1)))
 return np.concatenate(path,axis=1),fs
