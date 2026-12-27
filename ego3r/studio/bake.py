from pathlib import Path
import bpy,numpy as np,sys,math,json,bmesh
from mathutils import Matrix,Vector,Quaternion
import runpy,json
def color(h):
    q=np.array([int(h[i:i+2],16) for i in range(0,6,2)])/255
    return (*np.where(q<.04045,q/12.92,((q+.055)/1.055)**2.4),1.)
def add(name,data,group):
    if group not in groups:
        groups[group]=bpy.data.collections.new(group)
        sc.collection.children.link(groups[group])
    ob=bpy.data.objects.new(name,data);groups[group].objects.link(ob)
    return ob
def material(name,hex):
    m=bpy.data.materials.new(name);m.diffuse_color=color(hex);m.use_nodes=True
    n=m.node_tree.nodes.get('Principled BSDF');n.inputs['Base Color'].default_value=m.diffuse_color
    n.inputs['Roughness'].default_value=.49
    return m
def mesh(name,verts,faces,group,mat,smooth=False):
    me=bpy.data.meshes.new(name+'.geo')
    me.from_pydata(verts,[],faces);me.update()
    ob=add(name,me,group);ob.data.materials.append(mats[mat])
    if smooth:
        for f in me.polygons:f.use_smooth=True
    return ob
def lines(id,kind='LINEAR'):
    if id.animation_data and id.animation_data.action:
        for fc in id.animation_data.action.fcurves:
            for p in fc.keyframe_points:
                p.interpolation='CONSTANT' if fc.data_path in ['hide_render','hide_viewport'] else kind
def fcurve(ob,attr,values,group='Motion'):
    if not ob.animation_data:ob.animation_data_create()
    if not ob.animation_data.action:ob.animation_data.action=bpy.data.actions.new(ob.name+' | keys')
    act=ob.animation_data.action
    if values.ndim==1:values=values[:,None]
    for i,x in enumerate(values.T):
        curve=act.fcurves.new(data_path=attr,index=i,action_group=group)
        curve.keyframe_points.add(len(x))
        curve.keyframe_points.foreach_set('co',np.column_stack((np.arange(len(x))+1,x)).astype('f').ravel())
        for pt in curve.keyframe_points:pt.interpolation='LINEAR'
        curve.update()
def hand(j):
    tag='RL'[j];face=d['faces'][j].tolist()
    v=d['V'][:,j].astype('f').copy()
    edges={(x,y) for f in face for x,y in zip(f,f[1:]+f[:1])}
    boundary={y:x for x,y in edges if (y,x) not in edges}
    loop=[min(boundary)]
    while boundary[loop[-1]]!=loop[0]:
        loop.append(boundary[loop[-1]]);assert len(loop)<=len(boundary)
    assert len(loop)==len(boundary)
    extended=scene.get('wrist')=='forearm_extension'
    ob=mesh('Hand.'+tag,v[0].tolist(),face if extended else face+[loop],'10 Hands',tag,True)
    if extended:
        ob['wrist']='Boundary continued by the modeled forearm. Original 778 positions untouched.'
    else:
        ob.data.materials.append(mats['key']);ob.data.polygons[-1].material_index=1;ob.data.polygons[-1].use_smooth=False
        ob['wrist']='Display-only cap on the existing boundary. Original 778 positions untouched.'
    if False:
        layer=ob.data.vertex_colors.new(name='ID')
        layer.data.foreach_set('color',np.tile(np.array(mats[tag].diffuse_color,dtype='f'),len(ob.data.loops)))
    ob['slot']=j;ob['source']='World-space hand geometry; see motion.npz and provenance'
    ob['visible_frames']=int(d['mask'][:,j].sum())
    key=ob.shape_key_add(name='Source 0000',from_mix=False)
    keys=ob.data.shape_keys;keys.use_relative=False
    key.interpolation='KEY_LINEAR'
    ev=[key.frame]
    for t in range(1,N):
        key=ob.shape_key_add(name='Source %04d'%t,from_mix=False)
        key.interpolation='KEY_LINEAR'
        key.data.foreach_set('co',v[t].ravel());ev.append(key.frame)
    assert np.all(np.diff(ev)>0),ev[:4]
    fcurve(keys,'eval_time',np.array(ev),'Frame correspondence')
    # A masked sample may store zeros. Until visibility switches off, keep
    # the last observed shape instead of morphing the mesh into the origin.
    visible=d['mask'][:,j]
    curve=keys.animation_data.action.fcurves.find('eval_time')
    for t in np.flatnonzero(visible[:-1] & ~visible[1:]):
        curve.keyframe_points[int(t)].interpolation='CONSTANT'
    curve.update()
    for i,shown in enumerate(d['mask'][:,j]):
        if i==0 or d['mask'][i-1,j]!=shown:
            ob.hide_viewport=ob.hide_render=not shown
            for attr in ['hide_render','hide_viewport']:ob.keyframe_insert(attr,frame=i+1)
    lines(ob)
    return ob
def camera(name,C,f,width=36):
    cam=bpy.data.cameras.new(name);ob=add(name,cam,'20 Cameras')
    cam.sensor_width=width;cam.sensor_fit='HORIZONTAL';cam.clip_start=.008;cam.clip_end=150;cam.display_size=.04
    ob.rotation_mode='QUATERNION'
    rot=[]
    for c in C:
        q=np.array(Matrix(c[:3,:3].tolist()).to_quaternion())
        if rot and np.dot(rot[-1],q)<0:q=-q
        rot.append(q)
    fcurve(ob,'location',C[:,:3,3]);fcurve(ob,'rotation_quaternion',np.stack(rot))
    if np.isscalar(f):cam.lens=f
    else:fcurve(cam,'lens',f)
    ob.hide_set(True)
    return ob
def look(at,eye):
    mats=[]
    for pt,org in zip(at,eye):
        m=(Vector(pt)-Vector(org)).to_track_quat('-Z','Y').to_matrix().to_4x4();m.translation=Vector(org);mats.append(np.array(m))
    return np.stack(mats)
def part(n,v,f,paint,p=(0,0,0),angles=(0,0,0),edge=0.,soft=False,parent=None):
    if paint not in mats:mats[paint]=material('Finish '+paint,paint)
    ob=mesh(key+' | '+n,[list(x) for x in v],f,group,paint,soft)
    ob.parent=parent or ctrl;ob.location=tuple(p);ob.rotation_euler=tuple(angles)
    ob.pass_index=identifier
    if edge:
        mod=ob.modifiers.new('Fillet','BEVEL');mod.width=edge;mod.segments=3
        if hasattr(ob.data,'use_auto_smooth'):ob.data.use_auto_smooth=True
        ob.modifiers.new('Normals','WEIGHTED_NORMAL')
    return ob
def box(n,p,sz,col,r=0.,a=(0,0,0),parent=None):
    x,y,z=np.array(sz)/2
    v=[(i*x,j*y,k*z) for k in [-1,1] for j in [-1,1] for i in [-1,1]]
    return part(n,v,[[0,2,3,1],[4,5,7,6],[0,1,5,4],[2,6,7,3],[0,4,6,2],[1,3,7,5]],col,p,a,min(r,min(sz)/3),parent=parent)
def lathe(n,p,profile,col,sides=40,a=(0,0,0),soft=True,parent=None):
    v=[];f=[]
    for r,h in profile:
        v.extend([(r*math.cos(2*math.pi*(i+.5)/sides),r*math.sin(2*math.pi*(i+.5)/sides),h) for i in range(sides)])
    for k in range(len(profile)-1):
        for i in range(sides):
            u=k*sides+i;b=k*sides+(i+1)%sides;f.append((u,b,b+sides,u+sides))
    f.append(tuple(range(sides-1,-1,-1)));f.append(tuple(range(len(v)-sides,len(v))))
    ob=part(n,v,f,col,p,a,soft=soft,parent=parent)
    ob.data.polygons[-1].use_smooth=False;ob.data.polygons[-2].use_smooth=False
    return ob
def cyl(n,p,r,h,col,a=(0,0,0),sides=36,parent=None):
    return lathe(n,p,[(r,-h*.5),(r,h*.5)],col,sides,a,sides>12,parent=parent)
def pose(ob,p,rot,show):
    ob.rotation_mode='QUATERNION';q=[]
    for r in rot:
        u=np.array(Matrix(r.tolist()).to_quaternion())
        if q and u@q[-1]<0:u=-u
        q.append(u)
    fcurve(ob,'location',p);fcurve(ob,'rotation_quaternion',np.stack(q))
    for t,val in enumerate(show):
        if t==0 or show[t-1]!=val:
            ob.hide_viewport=ob.hide_render=not bool(val)
            for k in ('hide_render','hide_viewport'):ob.keyframe_insert(k,frame=t+1)
    lines(ob)
def root(tag,cat,idx):
    global key,group,ctrl,identifier
    key=tag;group=cat;identifier=idx
    ctrl=add(tag,None,group);ctrl.empty_display_size=.014
    ctrl['instance_id']=idx
    return ctrl
def build(out,script):
    global d,N,groups,sc,mats,scene,key,group,ctrl,identifier
    scene=json.loads((out/'scene.json').read_text(encoding='utf8'))
    d=dict(np.load(str(out/'motion.npz')));N=len(d['C']);bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene;groups={};sc.name='Ego3R | Studio'
    sc.unit_settings.system='METRIC';sc.render.fps=30;sc.frame_start=1;sc.frame_end=N
    sc.render.resolution_x=sc.render.resolution_y=768;sc.render.resolution_percentage=100
    sc.render.image_settings.file_format='PNG'
    sc.world=bpy.data.worlds.new('Studio');sc.world.use_nodes=True
    n=sc.world.node_tree.nodes['Background'];n.inputs[0].default_value=(.83,.90,1,1);n.inputs[1].default_value=.62
    sc.world.color=(.28,.34,.41)
    light=bpy.data.lights.new('Softbox',type='AREA');light.energy=31;light.shape='DISK';light.size=1.6
    l=add('Softbox',light,'40 Light');l.location=(-.32,-.35,1.55);l.hide_set(True)
    sc.view_settings.view_transform='Standard';sc.render.filepath='//render/f_'
    mats={k:material(k,col) for k,col in [('R','eab087'),('L','d69270'),('key','434b57')]}
    cc=d['C']@np.diag([1,-1,-1,1])
    sc.camera=camera(scene.get('camera_name','Ego.Camera'),cc,d['K'][:,0,0]*36/512)
    fcurve(sc.camera.data,'shift_x',(256-d['K'][:,0,2])/512)
    fcurve(sc.camera.data,'shift_y',(d['K'][:,1,2]-256)/512)
    hand(0);hand(1)

    fps=float((N-1)*1e9/(d['t_ns'][-1]-d['t_ns'][0]))
    sc.render.fps=round(fps);sc.render.fps_base=round(fps)/fps
    api={k:v for k,v in globals().items() if not k.startswith('__')}
    helper=runpy.run_path(str(Path(__file__).with_name('kit.py')),init_globals=api)
    model=runpy.run_path(str(script),init_globals={k:v for k,v in helper.items() if not k.startswith('__')})
    if 'environment' in model:model['environment'](scene)
    else:
        root('Table','01 Support',0)
        box('Surface',[0,0,-.015],[.98,.73,.03],'c99160',.003)
    for index,s in enumerate(scene['objects']):
        k=s['key'];root(k,'03 Instances',index+1)
        pose(ctrl,d[k+'_T'],d[k+'_R'],d[k+'_show'])
        ctrl['label']=s.get('label',k);ctrl['estimated_dimensions_m']=s['size']
        model['model'](s,ctrl)
        children=[x for x in ctrl.children if x.type=='MESH']
        if not children:raise ValueError('missing direct mesh for '+k)
        show=d[k+'_show']
        for ob in children:
            ob.pass_index=index+1
            if not show.all():
                for t in np.flatnonzero(np.r_[True,show[1:]!=show[:-1]]):
                    ob.hide_render=ob.hide_viewport=not bool(show[t])
                    for attr in ('hide_render','hide_viewport'):ob.keyframe_insert(attr,frame=int(t+1))
                lines(ob)
    if 'finish' in model:model['finish'](scene,d)
    sc.frame_set(1);bpy.context.view_layer.update()
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type!='VIEW_3D':continue
            sp=area.spaces.active;sp.clip_start=.006;sp.clip_end=100;sp.camera=sc.camera
            sp.overlay.show_overlays=False;sp.shading.type='SOLID';sp.shading.color_type=scene.get('solid_color_type','MATERIAL')
            sp.shading.show_cavity=True;sp.shading.cavity_type='WORLD';sp.shading.show_shadows=True
            sp.shading.show_specular_highlight=True;sp.shading.background_type='WORLD'
            rv=sp.region_3d;rv.view_perspective='CAMERA';rv.view_camera_zoom=8;rv.view_distance=1.42;rv.view_location=(0.,0.,.14)
    sc['index']='Blender frame 1 = source 0. True clock in t_ns.'
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'scene.blend'),compress=True)
if __name__=='__main__':build(Path(sys.argv[-2]),Path(sys.argv[-1]))
