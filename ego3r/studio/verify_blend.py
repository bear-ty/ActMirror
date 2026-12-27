"""Reopen the delivered scene, translate its main object in a copy and replay all frames."""
from pathlib import Path
import numpy as np,bpy,sys,json
folder,dest=map(Path,sys.argv[-2:])
task=json.loads((folder/'task.json').read_text(encoding='utf8'))
with np.load(str(folder/'motion.npz'),allow_pickle=False) as f:m=dict(f)
def load(f):
    bpy.ops.wm.open_mainfile(filepath=str(f),load_ui=False,use_scripts=False)
    return bpy.context.scene
sc=load(folder/'scene.blend');n=len(m['t_ns']);assert sc.frame_start==1 and sc.frame_end==n
keys=[s[:-2] for s in m if s.endswith('_T') and s[:-2]+'_show' in m]
main=next(k for k in task['entities'] if k in keys)
delta=np.array([.011,-.008,.004]);obj=sc.objects[main]
obj.delta_location=delta
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(dest.with_suffix('.blend')),compress=False)
sc=load(dest.with_suffix('.blend'));dg=bpy.context.evaluated_depsgraph_get()
peak=np.zeros(5);visible=np.zeros(len(keys),int)
assert abs((n-1)*sc.render.fps_base/sc.render.fps-(m['t_ns'][-1]-m['t_ns'][0])*1e-9)<.002
for t in range(n):
    sc.frame_set(t+1)
    for j,k in enumerate(keys):
        a=sc.objects[k];M=np.array(a.matrix_world);target=m[k+'_T'][t]+(delta if k==main else 0)
        parts=[o for o in a.children if o.type=='MESH'];assert parts and all(len(o.data.vertices) for o in parts)
        assert (not a.hide_render)==bool(m[k+'_show'][t])
        assert all((not o.hide_render)==bool(m[k+'_show'][t]) for o in parts)
        visible[j]+=not a.hide_render
        peak[0]=max(peak[0],np.max(abs(M[:3,3]-target)))
        peak[1]=max(peak[1],np.max(abs(M[:3,:3]-m[k+'_R'][t])))
    cam=sc.camera
    peak[2]=max(peak[2],np.max(abs(np.array(cam.matrix_world)@np.diag([1,-1,-1,1])-m['C'][t])))
    focal=512*cam.data.lens/cam.data.sensor_width
    K=np.array([[focal,0,256-512*cam.data.shift_x],[0,focal,256+512*cam.data.shift_y],[0,0,1.]])
    peak[3]=max(peak[3],np.max(abs(K-m['K'][t])))
    for h,s in enumerate('RL'):
        hand=sc.objects['Hand.'+s];assert (not hand.hide_render)==bool(m['mask'][t,h])
        if hand.hide_render:continue
        evaluated=hand.evaluated_get(dg)
        mesh=evaluated.to_mesh()
        v=np.empty(len(mesh.vertices)*3,'f');mesh.vertices.foreach_get('co',v)
        L=np.asarray(evaluated.matrix_world)
        x=v.reshape(-1,3)@L[:3,:3].T+L[:3,3]
        peak[4]=max(peak[4],np.max(abs(x-m['V'][t,h])))
        evaluated.to_mesh_clear()
assert (peak<np.array([1e-5,1e-5,1e-5,.005,1e-5])).all(),peak
exits=0
for h,s in enumerate('RL'):
    for t in np.flatnonzero(m['mask'][:-1,h]&~m['mask'][1:,h]):
        sc.frame_set(int(t)+1,subframe=.5)
        hand=sc.objects['Hand.'+s]
        if hand.hide_render:continue
        evaluated=hand.evaluated_get(dg)
        mesh=evaluated.to_mesh()
        v=np.array([tuple(evaluated.matrix_world@pt.co) for pt in mesh.vertices])
        evaluated.to_mesh_clear()
        span=np.linalg.norm(np.ptp(v,axis=0))/np.linalg.norm(np.ptp(m['V'][t,h],axis=0))
        assert .85<span<1.15,('hand scale at disappearance',s,int(t)+1.5,span)
        exits+=1
dest.write_text(json.dumps(dict(frames=n,seconds=(int(m['t_ns'][-1])-int(m['t_ns'][0]))/1e9,
    edited=main,visibility_exits_checked=exits,observed_mesh_frames=dict(zip(keys,visible.tolist())),max_object_m=peak[0],max_rotation_entry=peak[1],
    max_camera_entry=peak[2],max_intrinsics_px=peak[3],max_hand_m=peak[4])))
