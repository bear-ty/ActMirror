"""Compile a visual agent's task proposal against a saved Blender episode."""
from pathlib import Path
import os,sys,subprocess,json,hashlib,re,tempfile,shutil,argparse
import numpy as np
from .task_rules import OPS,POLICY,require,intervals,pred,evaluate,contacts

BLENDER=os.getenv("EGO_BLENDER") or shutil.which("blender") or "blender"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text(encoding='utf8'))
def data(f):
    with np.load(f,allow_pickle=False) as f:return dict(f)
def encode(obj):return (json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf8')
def binding(folder):
    return {k:sha(folder/k) for k in ('scene.blend','motion.npz')}
def authored(folder,plan):
    require(binding(folder)==plan['source'],'plan was authored for different assets')
    scene=folder/'scene.json'
    if scene.exists():require(read(scene)['clip']==plan['clip'],'clip mismatch')
def validate(p,w):
    require(set(p)=={'source','clip','title','instruction','entities','regions','phases','limits','supports','checks'},'missing or extra proposal fields')
    require(all(isinstance(p[k],str) and p[k].strip() for k in ('clip','title','instruction')),'empty task')
    require(p['entities'] and p['regions'] and p['checks'] and p['phases'],'empty draft')
    require(isinstance(p['limits'],list) and all(isinstance(x,str) and x for x in p['limits']),'invalid limits')
    T=len(w['t_ns']);mask=w['mask']
    def frame(t):return type(t)==int and 1<=t<=T
    require(T>1 and w['t_ns'].dtype==np.int64 and np.all(np.diff(w['t_ns'])>0),'clock')
    require(mask.dtype==np.bool_ and mask.shape==(T,2),'mask')
    for name,count in [('V',778),('J',21)]:
        require(w[name].shape==(T,2,count,3) and np.isfinite(w[name][mask]).all(),name)
    for k,(name,role) in p['entities'].items():
        require(re.fullmatch('[a-zA-Z0-9_-]+',k) and name and role in ('target','tool','payload','support','obstacle'),'entity '+k)
        if k=='table':continue
        v=w[k+'_T'];rot=w[k+'_R'];vis=w[k+'_show']
        require(vis.shape==(T,) and vis.dtype==np.bool_ and v.shape==(T,3) and rot.shape==(T,3,3) and np.isfinite(v[vis]).all(),'motion '+k)
        require(np.allclose(rot[vis].transpose(0,2,1)@rot[vis],np.eye(3),atol=1e-4) and np.allclose(np.linalg.det(rot[vis]),1,atol=1e-4),'bad rotation')
    for key,(group,name,verb) in p['regions'].items():
        require(key.count('.')==1 and key.split('.')[0] in p['entities'] and name and group and verb in ('grasp','support','steady','avoid','unverified'),'part '+key)
    require(len(p['supports'])==len(set(map(tuple,p['supports']))),'duplicate support pair')
    for root,part in p['supports']:
        require(root in p['entities'] and (part=='table' and 'table'in p['entities'] or part in p['regions'] and p['regions'][part][2]=='support') and root!=part.split('.')[0],'support')
    end=0
    for a,b,verb,sides,part,t in p['phases']:
        require(frame(a) and frame(b) and frame(t) and a<=t<=b and a>end and sides in ('R','L','LR') and verb and (part in p['regions'] or part in p['entities']),'phase or keyframe')
        require(w[part.split('.')[0]+'_show'][t-1] and all(mask[t-1,'RL'.index(s)] for s in sides),'phase evidence not present')
        end=b
    for label,a,b,n,atoms in p['checks']:
        require(label and frame(a) and frame(b) and type(n)==int and 1<=n<=b-a+1 and atoms,'bad check window')
        for values in atoms:
            term=pred(*values);k=term['target'];op=term['op']
            require((k in p['entities'] and k!='table') or op=='near' and k in p['regions'],'unknown target or wrong type')
            if k in p['regions']:require(p['regions'][k][2] not in ('unverified','avoid'),'unverified affordance')
            if 'hand' in term:require(term['hand'] in ('L','R'),'invalid side')
            if 'support' in term:require([k,term['support']] in p['supports'],'unknown support')
            if 'mm' in term:require(type(term['mm']) in (int,float) and 0<term['mm']<=10000,'invalid threshold')
            if op=='moved':require(frame(term['from_frame']) and term['from_frame']<=a,'invalid reference')
def probe(folder,p,blender=BLENDER):
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'proposal.json';f.write_bytes(encode(p));q=f.with_suffix('.npz')
        args=[blender,'-b','--factory-startup','-Y','-t','2','--python-exit-code','10','--python',
              str(Path(__file__).with_name('task_probe.py')),'--',str(folder.resolve()),str(f),str(q)]
        proc=subprocess.run(args,env={**os.environ,'PYTHONPATH':''},stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if proc.returncode:raise RuntimeError(proc.stdout.decode('utf8','replace')[-1200:])
        return data(q)
def compile_task(folder,p,blender=BLENDER):
    authored(folder,p);w=data(folder/'motion.npz');validate(p,w)
    a=probe(folder,p,blender);authored(folder,p)
    meta=json.loads(str(a['parts']));parts={}
    for k,(group,name,use) in p['regions'].items():
        parent=k.split('.')[0]
        parts[k]=dict(parent=parent,label=name,proposed_use=use,families=group,**meta[k])
    ents={k:dict(label=name,role=role,blender_root=k if k!='table' else 'Table | Surface',representation='rigid') for k,(name,role) in p['entities'].items()}
    if 'table' in ents and (folder/'scene.json').is_file():
        ents['table']['blender_root']=read(folder/'scene.json').get('support_mesh','Table | Surface')
    phases=[dict(frames=[s,e],action=v,hands=h,target=k,evidence_frame=f) for s,e,v,h,k,f in p['phases']]
    info=dict(frames=len(w['t_ns']),frame_origin=1,end_inclusive=True,hand_order='RL',length_unit='m',clock='motion.npz/t_ns',
              coordinates='world, Z up, OpenCV camera to world C. Each sample is on the parent mesh. world = R @ local_m + T at frame-1.',
              hand_visible={s:intervals(w['mask'][:,j])for j,s in enumerate('RL')},
              object_visible={str(k):intervals(w[str(k)+'_show']) for k in a['roots']})
    supports=[]
    for k,(target,part) in enumerate(p['supports']):
        from .task_rules import test
        signal=test(pred('on',target,part),w,p,a)
        mask=signal==1;g=a['surface'][mask,k,1]
        supports.append(dict(target=target,surface=part,consistent=intervals(mask),unknown=intervals(signal<0),
                             minimum_gap_range_mm=np.round([g.min(),g.max()],3).tolist() if len(g) else None))
    conflicts=[]
    for k,obj in enumerate(a['roots']):
        for j,other in enumerate(a['obstacles']):
            if other in a['roots'] and other<obj:continue
            ticks=intervals(a['other'][:,k,j]>0)
            if ticks:conflicts.append([str(obj),str(other),ticks])
        for h,hand in enumerate('RL'):
            ticks=intervals(a['cross'][:,h,k]>0)
            if ticks:conflicts.append([hand,str(obj),ticks])
    return dict(format='ego3r.task.v1',clip=p['clip'],source=p['source'],
                task=dict(title=p['title'],instruction=p['instruction'],basis='agent_interpretation_of_rgb',phases=phases),
                timeline=info,entities=ents,parts=parts,
                measurement=dict(basis='integer-frame reconstructed mesh proximity, not force',thresholds=POLICY,
                                 flagged_intersections=conflicts),
                contacts=contacts(w,a),support=supports,goal=evaluate(w,p,a),limits=p['limits'])
def proposal(d):
    p=d['task']
    return dict(clip=d['clip'],source=d['source'],title=p['title'],instruction=p['instruction'],
        entities={k:[x['label'],x['role']] for k,x in d['entities'].items()},
        regions={k:[x['families'],x['label'],x['proposed_use']]for k,x in d['parts'].items()},
        phases=[[*x['frames'],x['action'],x['hands'],x['target'],x['evidence_frame']]for x in p['phases']],
        limits=d['limits'],supports=[[x['target'],x['surface']]for x in d['support']],
        checks=[[x['label'],*x['window'],x['consecutive'],[[v['op']]+[v[k] for k in OPS[v['op']]] for v in x['all_of']]] for x in d['goal']['checks']])
def export(folder,p,out,blender=BLENDER):
    require(not out.exists(),'output already exists')
    d=compile_task(folder,p,blender)
    out.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'delivery';stage.mkdir()
        for k in d['source']:shutil.copyfile(folder/k,stage/k)
        require(binding(stage)==d['source'],'changed while copying')
        (stage/'task.json').write_bytes(encode(d));stage.rename(out)
    return d
def verify(folder,blender=BLENDER):
    doc=read(folder/'task.json')
    require(doc['format']=='ego3r.task.v1','format')
    p=proposal(doc)
    rebuilt=compile_task(folder,p,blender)
    require(doc==rebuilt,'stored report differs from measured replay')
    return doc
def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='op',required=True)
    for name in ('build','verify','inspect'):
        cmd=sub.add_parser(name);cmd.add_argument('folder',type=Path);cmd.add_argument('--blender',default=BLENDER)
        if name=='build':cmd.add_argument('--plan',type=Path,required=True);cmd.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    if a.op=='inspect':print(json.dumps(binding(a.folder),indent=2));return
    if a.op=='build':d=export(a.folder,read(a.plan),a.out,a.blender)
    else:d=verify(a.folder,a.blender)
    print(d['clip'],d['goal']['verdict'],len(d['contacts']),'proximity episodes')
if __name__=='__main__':main()
