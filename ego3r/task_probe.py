"""Blender-side measurement for the optional task.json exporter. Read-only. World and local distances in mm."""
import sys,json,re
from pathlib import Path
import bpy,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'studio'))
from blend_geometry import init,tree,mat,local,mesh
from mathutils import Vector

def geometry(objects,dg,frame):
    v=[];f=[];offset=0
    for ob in objects:
        x,p=mesh(ob,dg)
        v.append(local(x,frame));f.append(p+offset);offset+=len(x)
    return np.vstack(v),np.vstack(f)

def landmarks(sc,rigid,plan,dg):
    out={};refs={};meta={}
    for part,record in plan['regions'].items():
        parent=part.split('.')[0]
        labels=record[0]
        children=rigid[parent][3]
        def suffix(ob):
            return re.sub(r'\.\d{3}$','',ob.name.split('|')[-1].strip())
        if labels==['*']:chosen=children
        else:
            chosen=[x for x in children if suffix(x) in labels]
            if set(suffix(x) for x in chosen)!=set(labels):raise ValueError('unknown part family '+part)
        v,f=geometry(chosen,dg,mat(sc.objects[parent]));ref=tree(v,f)
        refs[part]=(ref,v,f,parent)
        meta[part]=dict(meshes=sorted(x.name for x in chosen),local_bounds_m=(np.stack([v.min(0),v.max(0)])*.001).round(6).tolist())
    return meta,refs

def support(v,faces,patch):
    # Bottom band is near the surface in the support frame. Verify actual triangles underneath
    # the load in several angular sectors, including the holes between the blade ribs.
    ref,verts,_,_=patch
    low=float(v[:,2].min());top=float(verts[:,2].max())
    base=v[v[:,2]<=low+1.5];center=(base[:,:2].min(0)+base[:,:2].max(0))*.5
    sectors=set();gaps=[]
    if abs(low-top)<12:
        for point in base:
            pos,_,_,dist=ref.ray_cast(Vector((point[0],point[1],top+12.)),Vector((0.,0.,-1.)),30.)
            if pos is None:continue
            gap=float(point[2]-pos.z);gaps.append(gap)
            if -.15<=gap<=3:
                x,y=point[:2]-center
                sectors.add(int((np.arctan2(y,x)+np.pi)*8/(2*np.pi))%8)
    cross=False
    if low<=top+.01 and v[:,2].max()>=verts[:,2].min():
        cross=bool(tree(v,faces).overlap(ref))
    return [low-top,min(gaps) if gaps else 1000,len(sectors),int(cross)]

def probe(folder,plan,dest):
    sc,rigid,hands,d=init(folder/'scene.blend');dg=bpy.context.evaluated_depsgraph_get()
    with np.load(str(folder/'motion.npz'),allow_pickle=False) as z:
        m={k:z[k] for k in z.files if k in ('t_ns','mask','V','C','K') or k.endswith(('_T','_R','_show'))}
    T=len(m['t_ns'])
    assert T==sc.frame_end and np.all(np.diff(m['t_ns'])>0)
    parts,refs=landmarks(sc,rigid,plan,dg)
    roots=[k for k in plan['entities'] if k!='table']
    assert set(roots)<=set(rigid)
    if 'table' in plan['entities']:
        # Measure the named supporting surface, e.g. the mat on top of a desk.
        spec=folder/'scene.json'
        table_name=json.loads(spec.read_text(encoding='utf8')).get('support_mesh','Table | Surface') if spec.exists() else 'Table | Surface'
        ob=sc.objects[table_name];assert not ob.hide_render
        v,f=mesh(ob,dg);refs['table']=tree(v,f),v,f,'table'
    tabs=plan.get('supports',[])
    a=dict(parts=np.array(json.dumps(parts,ensure_ascii=False)),roots=np.array(roots),regions=np.array(list(parts)))
    # Negative = unavailable. Capped measured distances beyond 30 mm are represented by 31.
    a['gap']=np.full((T,2,len(roots),6),-1.,'f');a['cross']=np.full((T,2,len(roots)),-1,'i')
    a['sub']=np.full((T,2,len(parts),6),-1.,'f')
    a['point']=np.zeros((T,2,len(parts),6,3),'f');a['vertex']=np.full((T,2,len(parts),6),-1,'i')
    a['obstacles']=np.array(list(rigid))
    a['other']=np.full((T,len(roots),len(rigid)),-1,'i')
    a['surface']=np.full((T,len(tabs),4),np.nan);a['minz']=np.full((T,len(roots)),np.nan)
    def distances(ref,v,lab):
        out=np.full(6,31.);p=np.zeros((6,3));idx=np.full(6,-1)
        for n,q in enumerate(v.tolist()):
            pos,_,_,gap=ref.find_nearest(q,30)
            if pos is not None and gap<out[lab[n]]:
                k=lab[n];out[k]=gap;p[k]=pos;idx[k]=n
        return out,p,idx
    for t in range(T):
        sc.frame_set(t+1);dg=bpy.context.evaluated_depsgraph_get()
        active={};A={'table':np.eye(4)}
        if 'table' in refs:
            table=sc.objects[table_name]
            assert not table.hide_render and np.max(np.abs(mesh(table,dg)[0]-refs['table'][1]))<.001
        cam=sc.camera
        camera=mat(cam)@np.diag([1,-1,-1,1]);camera[:3,3]*=.001
        assert np.max(abs(camera-m['C'][t]))<.00001
        focal=512*cam.data.lens/cam.data.sensor_width
        K=np.array([[focal,0,256-512*cam.data.shift_x],[0,focal,256+512*cam.data.shift_y],[0,0,1]])
        assert np.max(abs(K-m['K'][t]))<.005
        for h,obj in enumerate(hands):
            assert (not obj.hide_render)==bool(m['mask'][t,h])
            if obj.hide_render:continue
            v,_=mesh(obj,dg);assert np.max(abs(v-1e3*m['V'][t,h]))<.01
            active[h]=v
        for k,key in enumerate(roots):
            ref,lo,hi,obs=rigid[key];parent=sc.objects[key]
            visible=not (parent.hide_render or obs[0].hide_render)
            assert visible==bool(m[key+'_show'][t]) and len(set(o.hide_render for o in obs))==1
            if not visible:continue
            M=mat(parent)
            assert np.max(abs(M[:3,:3]-m[key+'_R'][t]))<1e-5 and np.max(abs(M[:3,3]-1e3*m[key+'_T'][t]))<.01
            A[key]=M;j=list(rigid).index(key)
            a['minz'][t,k]=np.min(d['v%d'%j]@M[2,:3])+M[2,3]
            V=d['v%d'%j]@M[:3,:3].T+M[:3,3]
            for n,(obj,(b,l,u,pieces)) in enumerate(rigid.items()):
                if j==n or sc.objects[obj].hide_render or pieces[0].hide_render:continue
                x2=local(V,mat(sc.objects[obj]))
                a['other'][t,k,n]=0
                if (x2.min(0)>u).any() or (x2.max(0)<l).any():continue
                a['other'][t,k,n]=len(tree(x2,d['f%d'%j]).overlap(b))
            for h,v in active.items():
                x=local(v,M);lab=d['lab'][h]
                a['cross'][t,h,k]=0;a['gap'][t,h,k]=31.
                skip=(x.min(0)>hi+31).any() or (x.max(0)<lo-31).any()
                if not skip:
                    a['cross'][t,h,k]=len(tree(x,d['F'][h]).overlap(ref))
                    a['gap'][t,h,k]=distances(ref,x,lab)[0]
                for l,part in enumerate(parts):
                    if refs[part][3]!=key:continue
                    a['sub'][t,h,l]=31.
                    if skip:continue
                    gap,p,ids=distances(refs[part][0],x,lab)
                    a['sub'][t,h,l]=gap;a['point'][t,h,l]=p;a['vertex'][t,h,l]=ids
        for k,(key,patch) in enumerate(tabs):
            parent=refs[patch][3]
            if key not in A or parent not in A:continue
            j=list(rigid).index(key)
            v=local(d['v%d'%j]@A[key][:3,:3].T+A[key][:3,3],A[parent])
            a['surface'][t,k]=support(v,d['f%d'%j],refs[patch])
    np.savez_compressed(str(dest),**a)
    print('Measured',folder,T,len(parts),len(tabs),flush=True)
if __name__=='__main__':
    folder,spec,out=map(Path,sys.argv[-3:])
    probe(folder,json.loads(spec.read_text(encoding='utf8')),out)
