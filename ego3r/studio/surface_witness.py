"""Optional evidence generator for baked MANO meshes and rigid multipart objects.
Usage from Blender in background: -- episode_dir output.json
The task supplies surface_queries: object key, hand R/L, digits, inclusive range.
Only nearest skin samples. No threshold here decides intent, grasp, load, or success.
"""
import sys,hashlib,json
from pathlib import Path
import bpy,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blend_geometry import init,mesh,tree,mat,local

def weights(tri,pt):
    a,b,c=tri
    x=np.linalg.lstsq(np.stack([b-a,c-a],axis=1),pt-a,rcond=None)[0]
    w=np.r_[1-x.sum(),x];assert np.linalg.norm(w@tri-pt)<.003
    return w
def evidence(folder,out):
    def digest():
        return {k:hashlib.sha256((folder/k).read_bytes()).hexdigest() for k in ('scene.blend','motion.npz','scene.json')}
    sha=digest()
    task=json.loads((folder/'task.json').read_text(encoding='utf8'))
    scene=json.loads((folder/'scene.json').read_text(encoding='utf8'))
    if scene['representation']!='MANO':raise ValueError('supply region/mesh adapter for this representation')
    queries=task['surface_queries']
    wanted={q['object'] for q in queries}
    plans={o.get('root',o.get('key')):o for o in scene['objects']}
    keys={o['id']:o['root'] for o in scene['objects'] if 'id' in o and 'root' in o}
    queries=[dict(q,object=keys.get(q['object'],q['object'])) for q in queries]
    wanted={q['object'] for q in queries}
    s,rigid,hands,data=init(folder/'scene.blend')
    dg=bpy.context.evaluated_depsgraph_get()
    groups={};records=[]
    with np.load(str(folder/'motion.npz')) as raw:
        J=raw['J']*1000;C=raw['C'];valid=raw['valid']
    tags=['thumb','index','middle','ring','little','palm']
    for k in wanted:
        origin=mat(s.objects[k])
        verts=[];faces=[];part=[];n=0;allowed=plans[k].get('contact_parts',[])
        for ob in sorted(rigid[k][-1],key=lambda o:o.name):
            if allowed and ob.name.split(' | ')[-1] not in allowed:continue
            v,f=mesh(ob,dg)
            verts.extend(local(v,origin));faces.extend(f+n);n+=len(v)
            part.extend([(ob.name,i) for i in range(len(f))])
        assert n>0
        groups[k]=tree(np.asarray(verts),np.asarray(faces)),np.array(verts)[np.asarray(faces)],part
    for t in range(s.frame_end):
        s.frame_set(t+1)
        cache={}
        for q in queries:
            l,r=q['range'];k=q['object'];h='RL'.index(q['hand'])
            if not l<=t<=r or not valid[t,h] or s.objects[k].hide_render or hands[h].hide_render:continue
            if h not in cache:cache[h]=mesh(hands[h],dg)[0]
            world=cache[h];m=mat(s.objects[k]);v=local(world,m);bvh,tri,parts=groups[k]
            for digit in q['digits']:
                i=tags.index(digit);skin=np.flatnonzero(data['lab'][h]==i)
                if i<5 and q.get('distal_mm'):
                    skin=skin[np.linalg.norm(world[skin]-J[t,h,4*(i+1)],axis=-1)<=q['distal_mm']]
                if not len(skin):continue
                sample=[bvh.find_nearest(tuple(v[j])) for j in skin]
                idx=int(np.argmin([x[3] for x in sample]));j=int(skin[idx])
                p,n,a,d=sample[idx];p=np.array(p);n=np.array(n)
                w=weights(tri[a],p);part,index=parts[a]
                rel=v[j]-p
                records.append(dict(t=t,hand=q['hand'],digit=digit,skin_vertex=j,object=k,part=part,loop_triangle=index,barycentric=w.round(6).tolist(),object_mm=p.round(4).tolist(),skin_mm=v[j].round(4).tolist(),normal=n.round(5).tolist(),gap_mm=round(d,5),skin_minus_object_depth_mm=round(float(C[t,:3,2]@m[:3,:3]@rel),4)))
    assert digest()==sha
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(dict(source=sha,queries=queries,units='mm, coordinates relative to object root. Zero-based frame and evaluated child loop_triangle. +depth away from camera.',interpretation='Per-frame nearest estimated surface witnesses. Skin sites can switch. Recompute after any change. No force measurement.',records=records)),encoding='utf8')
    print('witnesses',len(records))
if __name__=='__main__':evidence(*map(lambda p:Path(p).resolve(),sys.argv[-2:]))
