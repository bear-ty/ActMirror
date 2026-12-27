"""Blender-only subprocess. Inspect the saved scene. Never run embedded Python."""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

def distance(point, triangles):
    """Double precision closest point, including degenerate triangles and edges."""
    a = triangles
    d = np.roll(a, -1, axis=1) - a
    p = point - a
    dot = lambda x,y: np.sum(x*y,axis=-1)
    u = np.clip(dot(p,d)/np.maximum(dot(d,d),1e-24),0,1)
    residual = p - d*u[:,:,None]
    best = dot(residual,residual).min()
    normal = np.cross(d[:,0],d[:,1])
    den = dot(normal,normal)
    inside = (dot(np.cross(d,p),normal[:,None]) >= 0).all(axis=1) & (den>1e-24)
    if inside.any():
        height = dot(normal[inside],p[inside,0])
        best = min(best, (height**2/den[inside]).min())
    return np.sqrt(best)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def open_scene(path):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    return bpy.context.scene


def vertices(ob, dg):
    ev = ob.evaluated_get(dg)
    part = ev.to_mesh()
    try:
        raw = np.empty(len(part.vertices)*3, dtype="f")
        part.vertices.foreach_get("co", raw)
        mat = np.array(ev.matrix_world)
        return raw.reshape(-1,3) @ mat[:3,:3].T + mat[:3,3]
    finally:
        ev.to_mesh_clear()


def scan(folder, tmp):
    desc = json.loads((tmp/"spec.json").read_text(encoding="utf8"))
    with np.load(str(tmp/"verify.npz"), allow_pickle=False) as z:
        m = dict(z)
    sc = open_scene(folder/"scene.blend")
    dg = bpy.context.evaluated_depsgraph_get()
    n = len(m["t_ns"])
    require(sc.frame_start==1 and sc.frame_end==n and sc.unit_settings.scale_length==1,"frame range or units")
    times = np.arange(n)*sc.render.fps_base/sc.render.fps
    clock = np.max(abs(times-(m["t_ns"]-m["t_ns"][0])*1e-9))
    require(clock<.002, "Blender and sample clocks disagree "+str(clock))
    sc.frame_set(1)
    cam=sc.objects[desc["camera"]["root"]]
    hands=[sc.objects[k] for k in desc["human"]["meshes"]]
    roots=[sc.objects[o["root"]] for o in desc["objects"]]
    def owned(root):
        for ch in root.children:
            if ch in roots:
                continue
            if ch.type=="MESH":
                yield ch
            yield from owned(ch)
    static={}
    meshes=[]
    for ob,row in zip(roots,desc["objects"]):
        parts=([ob] if ob.type=="MESH" else [])+list(owned(ob))
        require(parts and all(len(x.data.vertices) for x in parts), "empty object "+ob.name)
        meshes.append(parts)
        if row["static"]:
            static[row["id"]]=np.array(ob.matrix_world)
    peak=np.zeros(6)
    worst=[0]*len(peak)
    def update(k, val):
        d=float(np.max(np.abs(val)))
        require(np.isfinite(d), "nonfinite evaluated geometry")
        if d>peak[k]:
            peak[k]=d
            worst[k]=i+1
    hit=0
    visible=np.zeros(len(roots),int)
    wh=m["source_wh"].astype(float)
    for i in range(n):
        sc.frame_set(i+1)
        update(0,np.array(cam.matrix_world) @ np.diag([1,-1,-1,1]) - m["C"][i])
        # Compute the projection for the native image size, not for the preview resolution.
        proj=np.array(cam.calc_matrix_camera(dg,x=int(wh[0]),y=int(wh[1]),
                      scale_x=sc.render.pixel_aspect_x,scale_y=sc.render.pixel_aspect_y))
        K=np.array([[proj[0,0]*wh[0]/2,0,(1-proj[0,2])*wh[0]/2],
                    [0,proj[1,1]*wh[1]/2,(1+proj[1,2])*wh[1]/2],[0,0,1]])
        update(1,K-m["K"][i])
        for h,hand in enumerate(hands):
            require(bool(m["shown"][i,h])== (not hand.hide_render),"hand render visibility "+str((i+1,h)))
            if m["valid"][i,h] and "V" in m:
                v=vertices(hand,dg)
                x=m["V"][i,h]
                require(len(v)>=len(x), "short hand mesh "+hand.name)
                update(2,v[:len(x)]-x)
        for j,(ob,row) in enumerate(zip(roots,desc["objects"])):
            a=np.array(ob.matrix_world)
            pose=row["pose"]
            valid=m["ok"][i,j]
            actual=any(not x.hide_render for x in meshes[j])
            require(bool(m["show_objects"][i,j])==actual,
                    "object visibility "+str((ob.name,i+1,actual)))
            visible[j]+=int(actual)
            if pose is not None and valid:
                target=m["world"][i,j]
            elif row["static"]:
                target=static[row["id"]]
            else:
                continue
            update(3,a[:3,3]-target[:3,3])
            update(4,a[:3,:3]-target[:3,:3])
        trees={}
        for item in desc["witnesses"].get(str(i+1),[]):
            part,point,obj=item
            if part not in trees:
                child=sc.objects[part]
                require(child in meshes[obj] and not child.hide_render, "contact part identity "+part)
                # Use Blender's actual loop triangulation in millimetres.
                # FromObject may choose a different diagonal on a curved quad.
                ev=child.evaluated_get(dg)
                part_mesh=ev.to_mesh()
                try:
                    part_mesh.calc_loop_triangles()
                    raw=np.empty(len(part_mesh.vertices)*3,"f")
                    part_mesh.vertices.foreach_get("co",raw)
                    mat=np.array(ev.matrix_world)
                    xyz=(raw.reshape(-1,3) @ mat[:3,:3].T+mat[:3,3])*1000
                    tri=[tuple(t.vertices) for t in part_mesh.loop_triangles]
                    trees[part]=xyz[np.asarray(tri)]
                finally:
                    ev.to_mesh_clear()
            update(5,distance(np.asarray(point)*1000,trees[part])/1000)
            hit+=1
    names=["camera_matrix","intrinsics_px","skin_m","object_m","rotation_entry","contact_surface_m"]
    metrics=dict(zip(names,peak.tolist()))
    require((peak<np.array([1e-5,.005,1e-5,1e-5,1e-5,1e-5])).all(),
            str((metrics,dict(zip(names,worst)))))
    # Exercise a physical Blender hierarchy, including nested moving parts
    # on *moving* housings. A semantic relationship alone does not imply
    # Blender parenting (a loose item can leave its container).
    moving=[r for r,o in zip(roots,desc["objects"]) if not o["static"]]
    main=next((ob for ob in moving if not ob.parent),None)
    affected=[]
    for candidate in moving+[r for r in roots if r not in moving]:
        if candidate.parent:continue
        for ob in moving:
            owner=ob.parent
            while owner is not None and owner!=candidate:owner=owner.parent
            if owner==candidate:affected.append(ob.name)
        if affected:
            main=candidate
            break
    require(main is not None,"supply an edit probe for this rig")
    key=main.name
    step=np.array([.011,-.008,.004])
    test=sorted(set([1,1+n//2,n]))
    before=[]
    for f in test:
        sc.frame_set(f)
        before.append({k:np.array(sc.objects[k].matrix_world) for k in [key]+affected})
    main.delta_location=np.array(main.delta_location)+step
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp/"edited.blend"),compress=False)
    sc=open_scene(tmp/"edited.blend")
    for f,base in zip(test,before):
        sc.frame_set(f)
        for name,mat in base.items():
            check=mat.copy()
            check[:3,3]+=step
            require(np.max(abs(np.array(sc.objects[name].matrix_world)-check))<1e-5,
                    "edit did not survive reopen for "+name+" at "+str(f))
    report=dict(frames=n,clock_max_s=float(clock),peak=metrics,worst_frames=dict(zip(names,worst)),
                edit=dict(root=key,frames=test,propagated=affected),static={k:v.tolist() for k,v in static.items()},
                visible_frames=dict(zip([o["id"] for o in desc["objects"]],visible.tolist())),
                skin_compared="V" in m,contact_points=hit)
    (tmp/"report.json").write_text(json.dumps(report),encoding="utf8")


if __name__=="__main__":
    scan(*map(Path,sys.argv[-2:]))
