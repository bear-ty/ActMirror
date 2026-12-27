"""Optional Blender bake of a sampled deforming mesh. Millimetres in, metres in scene.
Topology and winding are owned by the caller. No dependency on a particular solver.
"""
import numpy as np


def bake(parts,name,xyz,faces,material,*,start=1,parent=None,smooth=True):
    """One linear absolute key per sample. First key is the basis at frame start.
    Subframes interpolate the actual surface, not joint parameters. Recheck
    fast turns and contacts on evaluated Blender geometry after saving.
    """
    v=np.asarray(xyz)
    if v.ndim!=3 or v.shape[2]!=3 or not v.size or not np.isfinite(v).all():
        raise ValueError("expected finite nonempty [frames, vertices, 3]")
    obj=parts.mesh(name,v[0],faces,material,parent,smooth)
    if len(v)==1:return obj
    obj.shape_key_add(name="Start",from_mix=False)
    keys=obj.data.shape_keys
    keys.use_relative=False
    keys.key_blocks[0].interpolation='KEY_LINEAR'
    for i,x in enumerate(v[1:],start+1):
        block=obj.shape_key_add(name='Sample %05d'%i,from_mix=False)
        block.interpolation='KEY_LINEAR'
        block.data.foreach_set('co',(x*.001).astype('f').ravel())
    times=np.asarray([k.frame for k in keys.key_blocks])
    if not np.all(np.diff(times)>0):
        raise ValueError("irregular Blender key spacing")
    for i in range(len(times)):
        keys.eval_time=float(times[i])
        if abs(keys.eval_time-times[i])>1e-3:raise ValueError("animation exceeds Blender key range")
        keys.keyframe_insert(data_path="eval_time",frame=start+i)
    for f in keys.animation_data.action.fcurves:
        for p in f.keyframe_points:p.interpolation='LINEAR'
    keys.eval_time=0.
    return obj
