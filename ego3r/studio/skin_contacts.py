"""Optional MANO-region to rigid-part correspondences from the saved Blender scene.

capture() takes an Episode with final transforms, an existing matching .blend
and a list of (object_id, array_prefix) pairs. Returns a NEW Episode. It never
rewrites an existing delivery. A mask indicates proximity only. Users can
choose their own skin regions and filter or replace the channels afterwards.
"""
from pathlib import Path
import sys
import numpy as np


def capture(ep, blend, targets, *, radius_mm, regions=None):
    """regions is {label: {'R': indices, 'L': indices}}. Default: whole MANO digits. Native hands need matching V and explicit indices.

    Requires both hand sides in the declared order, even if partially unavailable.
    Rigid child topology must be constant. Recompute after pose or geometry edits.
    """
    import tempfile
    from dataclasses import replace
    from .delivery import _dump, require, sha
    from .episode_audit import run_blender
    from .regions import mano_regions
    ep.validate()
    surface=ep.motion.get("V")
    require(surface is not None and surface.ndim==4 and surface.shape[-1]==3,"evaluated skin is required")
    require(ep.scene["representation"]=="MANO" or regions is not None,
            "provide explicit anatomical regions for other mesh layouts")
    if regions is None:
        lab=mano_regions()
        regions={name:{h:np.flatnonzero(lab[j]==i) for j,h in enumerate("RL")}
                 for i,name in enumerate(("thumb","index","middle","ring","little"))}
    require(regions and np.isfinite(radius_mm) and radius_mm>0,"regions and search distance")
    blend_path=Path(blend).resolve()
    signature=sha(blend_path)
    order=ep.scene["human"]["order"]
    ids=[]
    for name,hands in regions.items():
        pair=[]
        for h in order:
            v=np.asarray(hands[h])
            require(v.ndim==1 and v.dtype.kind in "iu" and v.size and v.min()>=0 and v.max()<surface.shape[2],"skin indices")
            pair.append(v.tolist())
        ids.append(pair)
    inputs={"valid":ep.motion["valid"] & ep.motion.get("shown",True)}
    channels=[]
    reserved=set(ep.motion)
    for k,(key,p) in enumerate(targets):
        require(p and p.isidentifier() and not any(n.startswith(p+"_") for n in reserved),"duplicate prefix")
        o=ep.objects[key]
        ch=dict(object_id=key,prefix=p,regions=list(regions),active=p+"_near",
                interpretation="nearest sampled skin within radius, no force or intent implied",
                radius_mm=float(radius_mm))
        x,ok=ep.track(key)
        if o.get("shown"):ok=ok & ep.motion[o["shown"]]
        inputs[str(k)]=ok
        channels.append(ch)
        reserved.add(ch["active"])
    require(channels,"empty contact request")
    with tempfile.TemporaryDirectory() as temp:
        d=Path(temp)
        _dump(d/"sites.json",dict(indices=ids,channels=channels,scene=ep.scene))
        np.savez(d/"masks.npz",**inputs)
        run_blender(Path(__file__).name,blend_path,d)
        with np.load(d/"contacts.npz",allow_pickle=False) as arr:
            out=dict(arr)
    require(sha(blend_path)==signature and not set(out).intersection(ep.motion),"dirty inputs")
    new=replace(ep,scene=dict(ep.scene,contacts=ep.scene.get("contacts",[])+channels),
                motion={**ep.motion,**out})
    new.validate()
    return new


def _capture(path,tmp):
    """Blender side. Read only evaluated geometry. No dependency on a sibling manifest."""
    import bpy,json
    from mathutils.bvhtree import BVHTree
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from blend_geometry import mesh,local,mat
    spec=json.loads((tmp/"sites.json").read_text(encoding="utf-8"))
    desc=spec["scene"]
    human=desc["human"]
    with np.load(str(tmp/"masks.npz")) as d:
        valid=dict(d)
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    sc=bpy.context.scene
    sc.frame_set(1)
    n=desc["clock"]["frames"]
    if sc.frame_start!=1 or sc.frame_end!=n or sc.unit_settings.scale_length!=1:
        raise ValueError("scene timeline or units")
    dg=bpy.context.evaluated_depsgraph_get()
    roots={o["id"]:sc.objects[o["root"]] for o in desc["objects"]}
    def owned(o):
        if o.type=="MESH":yield o
        for child in o.children:
            if child not in roots.values():yield from owned(child)
    queries=[]
    shape=(n,2,len(spec["indices"]))
    out={}
    for k,ch in enumerate(spec["channels"]):
        root=roots[ch["object_id"]]
        names=[];part=[];tri=[];local_ids=[]
        children=[]
        root_inverse=np.linalg.inv(mat(root))
        for ob in owned(root):
            if ob.data.shape_keys or any(m.type=="ARMATURE" for m in ob.modifiers):
                raise ValueError("use a dynamic surface adapter for "+ob.name)
            if ob.hide_render:continue
            children.append((ob,root_inverse@mat(ob)))
            xyz,f=mesh(ob,dg)
            tri.append(local(xyz,mat(root))[f])
            part.extend([len(names)]*len(f));names.append(ob.name)
            local_ids.extend(range(len(f)))
        if not tri:raise ValueError("no rigid faces for "+root.name)
        tri=np.vstack(tri)
        tree=BVHTree.FromPolygons(tri.reshape(-1,3).tolist(),np.arange(len(tri)*3).reshape(-1,3).tolist(),all_triangles=True)
        data=dict(near=np.zeros(shape,bool),gap_mm=np.full(shape,np.inf,'f'),
                  vertex=np.full(shape,-1,'i'),part=np.full(shape,"",dtype="U%d"%max(map(len,names))),
                  loop_triangle=np.full(shape,-1,'i'),bary=np.zeros(shape+(3,),'f'),
                  triangle_m=np.zeros(shape+(3,3),'f'),surface_m=np.zeros(shape+(3,),'f'))
        out.update({ch["prefix"]+"_"+key:value for key,value in data.items()})
        queries.append((root,tree,tri,part,names,local_ids,ch,data,children))
    for i in range(n):
        sc.frame_set(i+1)
        for root,_,_,_,_,_,_,_,children in queries:
            inv=np.linalg.inv(mat(root))
            for ob,basis in children:
                if ob.hide_render or not np.allclose(inv@mat(ob),basis,rtol=1e-5,atol=.001):
                    raise ValueError("moving or hidden part needs its own root or adapter: "+ob.name)
        for h,hand in enumerate(human["meshes"]):
            if not valid["valid"][i,h] or sc.objects[hand].hide_render:continue
            world=mesh(sc.objects[hand],dg)[0]
            for k,(root,tree,tri,part,names,ids,ch,data,_) in enumerate(queries):
                if not valid[str(k)][i] or root.hide_render:continue
                v=local(world,mat(root))
                for j,pair in enumerate(spec["indices"]):
                    best=ch["radius_mm"]
                    found=None
                    for vertex in pair[h]:
                        p,normal,b,g=tree.find_nearest(v[vertex].tolist(),best+.00001)
                        if p is not None and g<=best:
                            best=g;found=(vertex,b,np.array(p))
                    if found is None:continue
                    vertex,b,p=found
                    a=tri[b]
                    u=np.linalg.lstsq((a[1:]-a[0]).T,p-a[0],rcond=None)[0]
                    w=np.maximum(0.,np.r_[1-u.sum(),u]);w/=w.sum()
                    p=w@a
                    gap=np.linalg.norm(v[vertex]-p)
                    if gap>ch["radius_mm"]:continue
                    idx=(i,h,j)
                    for name,z in dict(near=True,gap_mm=gap,vertex=vertex,part=names[part[b]],
                                       loop_triangle=ids[b],bary=w,triangle_m=a*.001,surface_m=p*.001).items():
                        data[name][idx]=z
    np.savez_compressed(str(tmp/"contacts.npz"),**out)


if __name__=="__main__":
    _capture(*map(Path,sys.argv[-2:]))
