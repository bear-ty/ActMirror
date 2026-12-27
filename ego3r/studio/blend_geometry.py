"""Evaluated Blender geometry in mm. Supports named rigid roots and MANO skin.

Legacy scenes group by pass_index. Versioned scenes group by the nearest
declared object root, not the highest parent (e.g. a hinged lid has its own ID).
"""
from collections import defaultdict
from pathlib import Path
import json
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from regions import mano_regions

def mesh(ob,dg):
    e=ob.evaluated_get(dg); g=e.to_mesh()
    try:
        g.calc_loop_triangles()
        v=np.empty(len(g.vertices)*3,'f');g.vertices.foreach_get('co',v)
        a=np.array(e.matrix_world)
        return (v.reshape(-1,3)@a[:3,:3].T+a[:3,3])*1e3,np.array([tuple(t.vertices) for t in g.loop_triangles],'i')
    finally:e.to_mesh_clear()
def tree(v,f):return BVHTree.FromPolygons(v.tolist(),f.tolist(),all_triangles=True,epsilon=0.)
def mat(o):
    a=np.array(o.matrix_world);a[:3,3]*=1000
    return a
def local(v,a):return (v-a[:3,3])@a[:3,:3]

def init(path,allow_unlabelled=False):
    bpy.ops.wm.open_mainfile(filepath=str(path.resolve()),load_ui=False,use_scripts=False)
    sc=bpy.context.scene
    sc.frame_set(sc.frame_start)
    dg=bpy.context.evaluated_depsgraph_get()
    if sc.unit_settings.scale_length!=1 or sc.frame_start!=1:
        raise ValueError("metric scene and one-based timeline required")
    manifest=path.with_name("scene.json")
    scene=json.loads(manifest.read_text(encoding="utf8")) if manifest.exists() else {}
    current=scene.get("schema")=="ego3r.episode/1"
    roots={}
    if current:

        roots={o["root"]:o["id"] for o in scene["objects"]}
        hs=scene["human"]
        hands=[sc.objects[hs["meshes"][hs["order"].index(k)]] for k in "RL"]
    else:
        hands=[sc.objects["Hand."+s] for s in "RL"]
    parts=defaultdict(list)
    for o in sc.objects:
        if o.type!="MESH" or o in hands or o.name.startswith("Sleeve."):
            continue
        if current:
            p=o
            while p and p.name not in roots:
                p=p.parent
            if p is None:
                continue
        else:
            if o.pass_index<1 or not o.parent:
                continue
            p=o.parent
            while p.parent:
                p=p.parent
            if p.type!="EMPTY":
                continue
        if o.data.shape_keys or any(m.type=="ARMATURE" for m in o.modifiers):
            raise ValueError("deformable asset needs a custom mesh reader "+o.name)
        ch=o
        while ch!=p:
            if ch.animation_data and ch.animation_data.action and any(
                fc.data_path not in ("hide_render","hide_viewport") for fc in ch.animation_data.action.fcurves):
                raise ValueError("independently moving child needs its own root "+ch.name)
            ch=ch.parent
        parts[p.name].append(o)
    if not parts or (current and set(roots)!=set(parts)):
        raise ValueError("missing rigid geometry "+str(set(roots)-set(parts)))
    rigid={};out={}
    for j,k in enumerate(sorted(parts)):
        a=mat(sc.objects[k]);vs=[];fs=[];n=0
        for o in parts[k]:
            v,f=mesh(o,dg);vs.append(local(v,a));fs.append(f+n);n+=len(v)
        v=np.vstack(vs);f=np.vstack(fs);out["v%d"%j]=v;out["f%d"%j]=f
        out["vertex_stops%d"%j]=np.cumsum([len(x) for x in vs])
        out["face_stops%d"%j]=np.cumsum([len(x) for x in fs])
        rigid[k]=(tree(v,f),v.min(0),v.max(0),parts[k])
    out["names"]=np.array(list(rigid));out["fps"]=sc.render.fps/sc.render.fps_base
    out["object_ids"]=np.array([roots.get(k,k) for k in rigid])
    labels=mano_regions()
    topology=[mesh(o,dg) for o in hands]
    if current and scene["representation"]!="MANO":
        # Stable topology only. Explicit R/L labels supplied by the rig author:
        # thumb,index,middle,ring,little,palm,other = 0..6.
        adapter=hs.get("vertex_regions")
        if adapter is None and allow_unlabelled:
            labels=[np.full(len(v),6,int) for v,f in topology]
            out["unlabelled"]=True
        elif not isinstance(adapter,dict) or set(adapter)!={"R","L"}:
            raise ValueError("provide human.vertex_regions by hand for this mesh")
        else:labels=[np.asarray(adapter[h]) for h in "RL"]
    out["lab"]=[]
    for x,(v,f) in zip(labels,topology):
        if x.ndim!=1 or x.dtype.kind not in "iu" or len(v)<len(x) or (not out.get("unlabelled") and not set(range(6))<=set(x.tolist())<=set(range(7))):
            raise ValueError("invalid digit/palm labels for evaluated mesh")
        out["lab"].append(np.pad(x,(0,len(v)-len(x)),constant_values=6))
    out["F"]=[f for v,f in topology]
    out["region"]=[np.array([np.bincount(ids[f]).argmax() for f in fs]) for fs,ids in zip(out["F"],out["lab"])]
    if len(out["lab"][0])==len(out["lab"][1]):
        out["lab"]=np.stack(out["lab"])
    if len(out["F"][0])==len(out["F"][1]):
        out["F"]=np.stack(out["F"]);out["region"]=np.stack(out["region"])
    return sc,rigid,hands,out
