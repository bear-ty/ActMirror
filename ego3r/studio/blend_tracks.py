"""Read evaluated world transforms from Blender. No writes to existing episodes.

read_rigid accepts any list of distinct object names. A rigid world matrix is
returned once per rendered integer frame, including inherited parent motion.
The result is a measurement. Updating an episode, contacts and proofs after an
edit requires an explicit new candidate. In particular a rigid trajectory says
nothing about edited child meshes, deformations or camera intrinsics.
"""
from pathlib import Path
import json
import numpy as np


def read_rigid(blend, roots):
    """Return dict[name] -> T x 4 x 4 (metres), fps and direct parent names."""
    import tempfile
    from .episode_audit import run_blender
    from .delivery import sha
    blend=Path(blend).resolve()
    names=list(roots)
    if not names or not all(isinstance(n,str) and n for n in names) or len(set(names))!=len(names):
        raise ValueError("select distinct root names")
    digest=sha(blend)
    with tempfile.TemporaryDirectory() as path:
        tmp=Path(path)
        (tmp/'roots.json').write_text(json.dumps(names),encoding='utf8')
        run_blender("blend_tracks.py",blend,tmp)
        data=np.load(tmp/'world.npy',allow_pickle=False)
        info=json.loads((tmp/'info.json').read_text(encoding='utf8'))
    if digest!=sha(blend):raise ValueError("blend changed during measurement")
    return dict(zip(names,data)),info['fps'],info['parents']


def _run(blend,tmp):
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(blend),load_ui=False,use_scripts=False)
    scene=bpy.context.scene
    if scene.frame_start!=1 or scene.unit_settings.scale_length!=1:
        raise ValueError("expected one-based timeline in metres")
    obs=[scene.objects[name] for name in json.loads((tmp/'roots.json').read_text(encoding='utf8'))]
    parents={o.name:o.parent.name if o.parent else None for o in obs}
    world=np.empty((len(obs),scene.frame_end,4,4))
    for i in range(scene.frame_end):
        scene.frame_set(i+1)
        dg=bpy.context.evaluated_depsgraph_get()
        for j,ob in enumerate(obs):
            world[j,i]=np.array(ob.evaluated_get(dg).matrix_world)
    r=world[:,:,:3,:3]
    invalid=(np.max(abs(np.swapaxes(r,-1,-2)@r-np.eye(3)),axis=(-1,-2))>1.e-5)|(np.linalg.det(r)<=0)
    if invalid.any():
        k,t=np.argwhere(invalid)[0]
        raise ValueError("nonrigid transform: %s frame %d"%(obs[k].name,t+1))
    if not np.isfinite(world).all():raise ValueError("nonfinite transform")
    np.save(str(tmp/'world.npy'),world,allow_pickle=False)
    (tmp/'info.json').write_text(json.dumps(dict(fps=scene.render.fps/scene.render.fps_base,parents=parents)),encoding='utf8')


if __name__=='__main__':
    import sys
    _run(*map(Path,sys.argv[-2:]))
