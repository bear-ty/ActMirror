"""Independent validation from evaluated Blender triangles at specified subframes."""
import bpy,numpy as np,sys,json,hashlib
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blend_geometry import tree,mat,local,mesh,init
from separation import boundary_plane
def scan(folder,out,rate):
    assert rate>=2
    def source():
        return {f:hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in ['scene.blend','motion.npz']}
    signature=source()
    s,rigid,hands,data=init(folder/'scene.blend',allow_unlabelled=True)
    dg=bpy.context.evaluated_depsgraph_get()
    probes={i:o for i,o in enumerate(hands+[s.objects.get('Sleeve.R'),s.objects.get('Sleeve.L')]) if o is not None}
    def pieces(o):
        if o.type=='MESH':yield o
        for child in o.children:
            yield from pieces(child)
    moving={i:list(pieces(o)) if i>=2 else [o] for i,o in probes.items()}
    dynamic_names={o.name for group in moving.values() for o in group}
    def evaluated(group):
        vs=[];fs=[];offset=0
        for ob in group:
            if ob.hide_render:continue
            v,f=mesh(ob,dg)
            vs.append(v);fs.append(f+offset);offset+=len(v)
        if vs:return np.concatenate(vs),np.concatenate(fs)
    dynamic_names.update(ob.name for entry in rigid.values() for ob in entry[3])
    aux=[];skipped=[];visible_cache={}
    for o in s.objects:
        if o.name in dynamic_names:continue
        if o.type=='MESH':
            if o.data.shape_keys or o.animation_data or o.constraints or o.parent and o.parent.animation_data:
                skipped.append(o.name)
                continue
            v,f=mesh(o,dg)
            if not len(v) or o.hide_render:continue
            aux.append((o.name,tree(v,f),v.min(0),v.max(0)))
    def visible_tree(ix,key,combined,children):
        # Hidden collision proxies must not affect nearest distances either.
        show=tuple(not p.hide_render for p in children)
        if not any(show):return None
        if all(show):return combined
        cached=visible_cache.get(key)
        if cached is None or cached[0]!=show:
            faces=data['f%d'%ix]
            keep=np.repeat(show,np.diff(np.r_[0,data['face_stops%d'%ix]]))
            visible_cache[key]=(show,tree(data['v%d'%ix],faces[keep]))
        return visible_cache[key][1]
    events=[];cnt=Counter()
    desc=folder/'scene.json'
    info=json.loads(desc.read_text(encoding="utf8")) if desc.is_file() else {}
    moving_roots={o["root"] for o in info["objects"] if not o["static"]} if info.get("schema")=="ego3r.episode/1" else set()
    object_hits=[];boundary_hits=[]
    gap=np.full(((s.frame_end-1)*rate+1,2,len(rigid),6),-1.,dtype='f')
    cross=np.full(gap.shape[:3],-1)
    for step in range((s.frame_end-1)*rate+1):
        s.frame_set(1+step//rate,subframe=step%rate/rate)
        t=step//rate;ht={}
        def event(a,b,count):
            if count:
                events.append([step,a,b,count]);cnt[a+' '+b]+=1
        for i,obj in probes.items():
            if obj.hide_render:continue
            sample=evaluated(moving[i])
            if sample is None:continue
            name=obj.name;v,f=sample;j=tree(v,f);ht[i]=j
            if i<2:
                pairs=j.overlap(j)
                event(name,'self',sum(1 for u,b in pairs if u<b and not set(f[u]).intersection(f[b])))
            low=v.min(0);high=v.max(0)
            for part,q,lo,hi in aux:
                if (high<lo).any() or (low>hi).any():continue
                event(name,part,len(j.overlap(q)))
            for ix,(key,(r,lo,hi,children)) in enumerate(rigid.items()):
                ctrl=s.objects[key]
                if ctrl.hide_render:continue
                r=visible_tree(ix,key,r,children)
                if r is None:continue
                w=local(v,mat(ctrl))
                if (w.max(0)<lo).any() or (w.min(0)>hi).any():hits=0
                else:hits=len(tree(w,f).overlap(r))
                if i<2:
                    if data.get('unlabelled'):pass
                    elif step%rate:
                        d=np.array([r.find_nearest(p,6.)[3] for p in w.tolist()],dtype='f')
                        d[~np.isfinite(d)]=7.
                    else:d=np.array([r.find_nearest(p)[3] for p in w.tolist()])
                    if not data.get('unlabelled'):
                        gap[step,i,ix]=[d[data['lab'][i]==digit].min() for digit in range(6)]
                    cross[step,i,ix]=hits
                event(name,key,hits)
        # Only an actual moving root can change its relationship to a static one.
        # Keep these raw pairs separate from hand hits, including contacts at rest.
        for j,key in enumerate(rigid):
            if key not in moving_roots or s.objects[key].hide_render or not any(not o.hide_render for o in rigid[key][3]):
                continue
            a=mat(s.objects[key])
            xyz=data["v%d"%j]@a[:3,:3].T+a[:3,3]
            low,high=xyz.min(0),xyz.max(0)
            obstacle_tree=None
            for part,q,lower,upper in aux:
                if (high<lower).any() or (low>upper).any():continue
                if obstacle_tree is None:
                    show=[not p.hide_render for p in rigid[key][3]]
                    keep=np.repeat(show,np.diff(np.r_[0,data['face_stops%d'%j]]))
                    obstacle_tree=tree(xyz,data['f%d'%j][keep])
                event(key,part,len(obstacle_tree.overlap(q)))
            for k,(bvh,lo,hi,parts) in rigid.items():
                if k==key or (k in moving_roots and k<key) or s.objects[k].hide_render or not any(not o.hide_render for o in parts):
                    continue
                pts=local(xyz,mat(s.objects[k]))
                if (pts.max(0)<lo).any() or (pts.min(0)>hi).any():
                    continue
                overlaps=tree(pts,data["f%d"%j]).overlap(bvh)
                if not overlaps:
                    continue
                # Resolve hits by child meshes. A prop high on the table
                # does not raise the table's contact plane.
                other=list(rigid).index(k)
                ii,jj=np.asarray(overlaps).T
                ia=np.searchsorted(data["face_stops%d"%j],ii,side="right")
                ib=np.searchsorted(data["face_stops%d"%other],jj,side="right")
                basis=mat(s.objects[k])[:3,:3]
                directions=np.vstack((np.eye(3),basis,a[:3,:3].T@basis))
                def subset(v,index,part):
                    stops=data["vertex_stops%d"%index]
                    return v[stops[part-1] if part else 0:stops[part]]
                for (u,v),count in Counter(zip(ia.tolist(),ib.tolist())).items():
                    ca,cb=rigid[key][3][u],parts[v]
                    if ca.hide_render or cb.hide_render:
                        continue
                    left=subset(pts,j,u)
                    right=subset(data["v%d"%other],other,v)
                    normal,margin=boundary_plane(left,right,directions)
                    # Bound round-off in millimetres for cached float32
                    # Blender transforms; never absorb more than 0.1 micron.
                    scale=max(float(abs(left).max()),float(abs(right).max()),1.)
                    eps=min(1e-4,4*np.finfo(np.float32).eps*scale)
                    record=[step,key,k,count,margin,(basis@normal).tolist(),ca.name,cb.name,float(eps)]
                    if margin>=-eps:
                        boundary_hits.append(record)
                    else:
                        object_hits.append(record)
        for i in ht:
            for z in ht:
                if z<=i or i%2==z%2:continue
                event(['Hand.R','Hand.L','Sleeve.R','Sleeve.L'][i],['Hand.R','Hand.L','Sleeve.R','Sleeve.L'][z],len(ht[i].overlap(ht[z])))
    out.mkdir(exist_ok=True,parents=True)
    assert signature==source()
    np.savez_compressed(str(out/'swept.npz'),gap=gap,cross=cross,roots=data['names'],object_ids=data['object_ids'],subframes=rate)
    summary=dict(source=signature,
                 blender_version=bpy.app.version_string,
                 static_obstacles=[a[0] for a in aux],untracked_nonrigid_or_animated=skipped,
                 digit_labels=not data.get('unlabelled',False),
                 swept_sha256=hashlib.sha256((out/'swept.npz').read_bytes()).hexdigest(),
                 scene_sha256=hashlib.sha256(desc.read_bytes()).hexdigest() if desc.exists() else None,
                 pair_fields=["step","root_a","root_b","raw_pairs","projected_gap_mm","axis_world","part_a","part_b","roundoff_bound_mm"],object_hits=object_hits,boundary_hits=boundary_hits,object_ids=data['object_ids'].tolist(),roots=data['names'].tolist(),scope='evaluated hands against themselves, each other, labeled rigid meshes and static scenery. Optional sleeves against opposite side and assets. Distances above 6 mm capped at 7 between keys.',subframes=rate,samples=step+1,frame='Blender = 1 + step/subframes',counts=dict(cnt),events=events)
    print(str(folder),'counts',cnt,'samples',step+1,flush=True)
    (out/('hits%d.json'%rate)).write_text(json.dumps(summary))
if __name__=='__main__':
    folder,dest,rate=sys.argv[-3:]
    scan(Path(folder).resolve(),Path(dest).resolve(),int(rate))
