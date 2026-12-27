"""Blender 2.91 helper for reanimate.py. Explicitly scoped to baked free roots."""
from pathlib import Path
import json
import sys
import bpy
import numpy as np
from mathutils import Matrix


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def open_scene(path):
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    bpy.context.preferences.filepaths.save_version=0
    scene=bpy.context.scene
    scene.frame_set(1)
    return scene


def curves(ob, name, time, values):
    if not ob.animation_data:
        ob.animation_data_create()
    if not ob.animation_data.action:
        ob.animation_data.action=bpy.data.actions.new(ob.name+" | reconstruction")
    for j,v in enumerate(np.array(values).reshape(len(time),-1).T):
        fc=ob.animation_data.action.fcurves.new(name,index=j)
        fc.keyframe_points.add(len(v))
        fc.keyframe_points.foreach_set("co",np.column_stack((time,v)).astype("f").ravel())
        for k in fc.keyframe_points:
            k.interpolation="LINEAR"
        fc.update()


def quats(R):
    q=np.array([tuple(Matrix(r.tolist()).to_quaternion()) for r in R])
    for i in range(1,len(q)):
        if q[i-1] @ q[i]<0:
            q[i]*=-1
    return q


def carried(parent, child, rate=8):
    """Reconstruct in-between positions on a turn; release when local offset changes."""
    R=parent[:,:3,:3]
    delta=child[:,:3,3]-parent[:,:3,3]
    rel=np.einsum("nji,nj->ni",R,delta)
    locked=np.linalg.norm(np.diff(rel,axis=0),axis=1)<1e-8
    q=quats(R)
    frames=[]; T=[]; worst=0.
    from mathutils import Quaternion
    for i in range(len(child)):
        frames.append(i+1)
        T.append(child[i,:3,3])
        if i==len(child)-1 or not locked[i]:
            continue
        for u in np.arange(1,rate)/float(rate):
            qq=Quaternion((q[i]*(1-u)+q[i+1]*u).tolist()).normalized()
            r=np.array(qq.to_matrix())
            t=parent[i,:3,3]*(1-u)+parent[i+1,:3,3]*u+r@rel[i]
            linear=child[i,:3,3]*(1-u)+child[i+1,:3,3]*u
            worst=max(worst,float(np.linalg.norm(t-linear)))
            frames.append(i+1+u)
            T.append(t)
    return frames,T,dict(stable_intervals=int(locked.sum()),added_keys=len(frames)-len(child),
                         linear_error_max_mm=worst*1000)


def extract(sc):
    tails={}
    for k in spec["roots"]+[spec["camera"]]:
        ob=sc.objects[k]
        require(not ob.constraints and not ob.parent and np.allclose(ob.scale,[1]*3)
                and np.allclose(ob.delta_location,[0]*3), "requires free root "+k)
        ob.animation_data_clear()
        ob.matrix_world=Matrix.Identity(4)
    cam=sc.objects[spec["camera"]]
    require(not cam.data.animation_data, "requires a fixed lens")
    for h,k in enumerate(spec["hands"]):
        ob=sc.objects[k]
        keys=ob.data.shape_keys
        require(not ob.parent and not ob.constraints and not ob.animation_data
                and np.allclose(ob.matrix_world,np.eye(4)), "requires world-space skin")
        require(keys and not keys.use_relative and len(keys.key_blocks)==sc.frame_end
                and not ob.modifiers,"requires one absolute shape key per frame")
        count=len(ob.data.vertices)
        frames=[]
        for j,key in enumerate(keys.key_blocks):
            raw=np.empty(count*3,"f")
            key.data.foreach_get("co",raw)
            xyz=raw.reshape(count,3)
            frames.append(xyz[778:].copy())
        tails[str(h)]=np.stack(frames)
        ob.shape_key_clear()
    np.savez_compressed(str(out/"cosmetic.npz"),**tails)
    sc.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(out/"rig.blend"),compress=True)


def animate(sc):
    with np.load(str(out/"take.npz"),allow_pickle=False) as z:
        m=dict(z)
    with np.load(str(out/"cosmetic.npz"),allow_pickle=False) as z:
        tails=dict(z)
    time=np.arange(1,1+len(m["C"]))
    require(sc.frame_end==len(time),"rig clock")
    stats={}
    for i,k in enumerate(spec["roots"]+[spec["camera"]]):
        ob=sc.objects[k]
        require(not ob.animation_data,"unexpected retained animation "+k)
        ob.rotation_mode="QUATERNION"
        if k==spec["camera"]:
            x=m["C"]@np.diag([1,-1,-1,1])
            K=m["K"][0];w,h=m["source_wh"]
            require(np.allclose(m["K"],K) and w>=h and abs(K[0,0]-K[1,1])<1e-5
                    and abs(K[0,1])<1e-6,"use a custom camera adapter")
            ob.data.sensor_fit="HORIZONTAL"
            ob.data.lens=ob.data.sensor_width*K[0,0]/w
            ob.data.shift_x=(w/2-K[0,2])/w
            ob.data.shift_y=(K[1,2]-h/2)/w
        else:
            x=m["world"][i]
        q=quats(x[:,:3,:3])
        curves(ob,"rotation_quaternion",time,q)
        if str(i) in spec["carry"]:
            times,xyz,report=carried(m["world"][spec["carry"][str(i)]],x)
            stats[k]=report
            curves(ob,"location",times,xyz)
        else:
            curves(ob,"location",time,x[:,:3,3])
    for h,k in enumerate(spec["hands"]):
        ob=sc.objects[k]
        require(not ob.data.shape_keys, "unexpected retained hand pose")
        topology=np.asarray([tuple(f.vertices) for f in ob.data.polygons[:len(m["faces"][h])]])
        require(np.array_equal(topology,m["faces"][h]), "MANO face order")
        skin=np.concatenate((m["V"][:,h],tails[str(h)]),axis=1).astype("f")
        ob.data.vertices.foreach_set("co",skin[0].ravel())
        ticks=[]
        for j,v in enumerate(skin):
            key=ob.shape_key_add(name="Pose %04d"%(j+1),from_mix=False)
            key.interpolation="KEY_LINEAR"
            ob.data.shape_keys.use_relative=False
            key.data.foreach_set("co",v.ravel())
            ticks.append(key.frame)
        curves(ob.data.shape_keys,"eval_time",time,ticks)
    sc.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(out/"scene.blend"),compress=True)
    (out/"carrier.json").write_text(json.dumps(stats),encoding="utf8")


def samples(sc):
    dg=bpy.context.evaluated_depsgraph_get()
    for step in range((sc.frame_end-1)*2+1):
        sc.frame_set(step//2+1,subframe=(step%2)*.5)
        matrices=np.stack([np.asarray(sc.objects[k].matrix_world) for k in spec["roots"]+[spec["camera"]]])
        points=[]
        for name in spec["hands"]:
            ob=sc.objects[name].evaluated_get(dg)
            mesh=ob.to_mesh()
            try:
                v=np.empty(len(mesh.vertices)*3,"f")
                mesh.vertices.foreach_get("co",v)
                points.append(v.reshape(-1,3))
            finally:
                ob.to_mesh_clear()
        yield matrices,np.concatenate(points)


def compare(sc):
    old=list(samples(sc))
    new=open_scene(out/"scene.blend")
    delta=np.zeros(3)
    count=0
    for (a,x),(b,y) in zip(old,samples(new)):
        err=np.array([np.max(abs(a[:,:3,:3]-b[:,:3,:3])),
                      np.max(np.linalg.norm(a[:,:3,3]-b[:,:3,3],axis=-1)),
                      np.max(np.linalg.norm(x-y,axis=-1))])
        delta=np.maximum(delta,err)
        count+=1
    result=dict(samples=count,rotation_entry=delta[0],translation_mm=delta[1]*1e3,
                all_hand_and_forearm_mm=delta[2]*1e3,carrier=json.loads((out/"carrier.json").read_text()))
    (out/"comparison.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    require(count==len(old)==new.frame_end*2-1 and np.max(delta)<1e-5,str(result))


if __name__=="__main__":
    mode,folder,path=sys.argv[-3:]
    out=Path(folder)
    spec=json.loads((out/"rig.json").read_text(encoding="utf8"))
    dict(extract=extract,animate=animate,compare=compare)[mode](open_scene(path))
