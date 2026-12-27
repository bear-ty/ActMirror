"""Re-express a chosen moving group without changing its internal pose.

Input is the in-memory motion stream (world metres, frames first, MANO or
rigid objects). Caller determines group membership and supplies a world-space
rotation and translation per frame. Always re-check intermediate frames,
unmoved geometry, occlusions, physical contacts and the clip boundaries.
"""
import numpy as np

def move_group(motion, rotation, translation, *, objects=(), hands=()):
    count=len(motion['t_ns'])
    a=np.asarray(rotation,dtype=float)
    b=np.asarray(translation,dtype=float)
    if a.shape!=(count,3,3) or b.shape!=(count,3):
        raise ValueError('expected one transform per timestamp')
    if not np.isfinite(b).all() or not np.allclose(a@a.swapaxes(1,2),np.eye(3),atol=1e-5) or not np.allclose(np.linalg.det(a),1.,atol=1e-5):
        raise ValueError('finite translations and proper rotations required')
    m=dict(motion)
    def transform(x):
        return (a@x[:,:,None])[...,0]+b if x.ndim==2 else x@a.swapaxes(1,2)+b[:,None]
    for key in set(objects):
        m[key+'_T']=transform(motion[key+'_T'])
        m[key+'_R']=a@motion[key+'_R']
    if hands:
        for key in ('V','J','mano_rotmat','mano_transl'):
            m[key]=motion[key].copy()
        for h in set(hands):
            valid=np.asarray(motion['valid'][:,h],dtype=bool)
            # MANO rotates about its posed wrist. Applying (A,t) to the
            # saved translation alone loses the shape-dependent rest pivot.
            pivot=motion['J'][:,h,0]-motion['mano_transl'][:,h]
            for key in ('V','J'):
                m[key][valid,h]=transform(motion[key][:,h])[valid]
            m['mano_rotmat'][valid,h,0]=a[valid]@motion['mano_rotmat'][valid,h,0]
            m['mano_transl'][valid,h]=m['J'][valid,h,0]-pivot[valid]
    return m
