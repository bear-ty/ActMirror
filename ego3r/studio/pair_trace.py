"""Bidirectional vertex-to-face witnesses on final rigid Episode geometry.

Blender -b -Y -P pair_trace.py -- episode out.npz tool target1 target2 ...
Integer samples only. Use mesh_replay or a dedicated sweep for intersections.
Positive gaps are upper bounds, not proof of separation. Edge-edge minima
can be missed. Surface proximity does not determine applied force.
"""
from pathlib import Path
import sys
import hashlib
import numpy as np


def trace(folder, out, source, targets):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import bpy
    from blend_geometry import init, mat

    folder=Path(folder)
    def signature():
        return [hashlib.sha256((folder/name).read_bytes()).hexdigest()
                for name in ('scene.blend','scene.json')]
    initial=signature()
    scene,rigid,_,data=init(folder/'scene.blend')
    ids=data['object_ids'].tolist()
    keys=[source]+list(targets)
    if len(keys)<2 or len(set(keys))!=len(keys) or not set(keys)<=set(ids):
        raise ValueError('unknown or repeated object')
    ip=[ids.index(k) for k in keys]
    names=[data['names'][i] for i in ip]
    frames=range(1,scene.frame_end+1)
    shape=(len(frames),len(targets))
    points=np.full(shape+(2,3),np.nan)
    gap=np.full(shape,np.nan)
    cross=np.full(shape,-1,dtype=int)
    witness=np.full(shape+(3,),-1,dtype=int)
    def one_way(i,j,xf):
        # A labelled rigid root may own several parts. Refuse partial visibility.
        a,b=xf[i],xf[j]
        w=(data['v%d'%ip[i]]@a[:3,:3].T+a[:3,3]-b[:3,3])@b[:3,:3]
        tree=rigid[names[j]][0]
        p=[tree.find_nearest(q) for q in w.tolist()]
        k=int(np.argmin([v[3] for v in p]))
        near,_,face,dist=p[k]
        return dist,(np.asarray([w[k],list(near)])@b[:3,:3].T+b[:3,3]),(k,face),w
    from blend_geometry import tree
    for t,frame in enumerate(frames):
        scene.frame_set(frame)
        xf=[mat(scene.objects[k]) for k in names]
        ok=[]
        for k in names:
            vis=[not ob.hide_render for ob in rigid[k][3]]
            if any(vis) and not all(vis):
                raise ValueError('partially hidden rigid group needs a custom reader')
            ok.append(all(vis) and not scene.objects[k].hide_render)
        for i in range(1,len(keys)):
            if not ok[0] or not ok[i]:
                continue
            a=one_way(0,i,xf)
            b=one_way(i,0,xf)
            cross[t,i-1]=len(tree(a[3],data['f%d'%ip[0]]).overlap(rigid[names[i]][0]))
            reverse=int(b[0]<a[0])
            g,p,ref,_=b if reverse else a
            gap[t,i-1]=g
            points[t,i-1]=p[::-1] if reverse else p
            witness[t,i-1]=[reverse,*ref]
    if signature()!=initial:
        raise ValueError("source changed during measurement")
    with Path(out).open("xb") as stream:
        np.savez_compressed(stream,source=source,targets=targets,frame=list(frames),
                            gap_mm=gap,points_world_m=points*.001,triangle_hits=cross,
                            witness_reverse_vertex_face=witness,blend_scene_sha256=initial)


if __name__=='__main__':
    folder,out,key,*others=sys.argv[sys.argv.index('--')+1:]
    trace(folder,out,key,others)
