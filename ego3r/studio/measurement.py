"""Bind evaluated mesh sweeps to immutable episode inputs. No visual verdict here."""
from pathlib import Path
import hashlib
import tempfile

from .delivery import read,require,sha,_dump
from . import episode_screen as scan

TOOLS=('mesh_replay','blend_geometry','regions','separation')
COUNTS=('hand_object_pair_frames','midpoint_only_pair_times','subframe_only_pair_times','whole_frame_hit_times')
HITS=('self','object_intersection','mesh_conflict','hand_pair_midpoint')
FIELDS=('frames','midpoints','subframes','samples','measured_objects','unscanned',*COUNTS)


def identity(folder):
    import numpy as np
    with np.load(folder/'motion.npz',allow_pickle=False) as m:
        clock=hashlib.sha256(m['t_ns'].astype('<i8').tobytes()).hexdigest()
    return dict(inputs={k:sha(folder/k) for k in ('scene.blend','motion.npz','scene.json')},
                clock_sha256=clock,tools={k:sha(Path(__file__).with_name(k+'.py')) for k in TOOLS},
                mode='evaluated triangles, integer and uniform fractional frames v2')


def receipt(out,rate,key):
    name='hits%d.json'%rate
    hits=read(out/name)
    return dict(**key,subframes=rate,blender=hits.get('blender_version'),
                mapping=list(map(list,zip(hits['object_ids'],hits['roots']))),
                raw={k:sha(out/k) for k in (name,'swept.npz')})


def acquire(work,folder,rate=2):
    """Highest intact matching scan at or above requested rate, else remeasure."""
    work,folder=Path(work),Path(folder)
    require(type(rate)==int and rate>=2 and not rate%2,'even sample rate >=2 needed for midpoints')
    key=identity(folder)
    store=work/'measurements'/key['inputs']['scene.json']
    store.mkdir(parents=True,exist_ok=True)
    usable=[]
    for meta in store.glob('*/receipt.json'):
        try:
            info=read(meta)
            k=info['subframes']
            if (type(k)==int and k>=rate and k%2==0 and all(info.get(i)==v for i,v in key.items())
                    and info==receipt(meta.parent,k,key)):
                usable.append((k,meta.parent,info))
        except (OSError,ValueError,KeyError,TypeError):
            continue
    if usable:
        rate,out,info=max(usable,key=lambda t:t[0])
    else:
        out=Path(tempfile.mkdtemp(prefix='x%d-'%rate,dir=store))
        scan.measure(folder,out,rate=rate)
        require(identity(folder)==key,'episode changed while scanning')
        info=receipt(out,rate,key)
        _dump(out/'receipt.json',info)
    q=scan.report(folder,out,rate=rate)
    q['samples']=rate*(q['frames']-1)+1
    q['raw_scan']=info['raw']
    proof=dict(**info,objective={k:q[k] for k in FIELDS},
               conflicts=sum(e['kind'] in HITS for e in q['events']),
               scope=q.get('mesh_scope',{}),wrist={s:q['coverage'][s] for s in 'RL'})
    return q,proof,out


def compare(g,proof,folder):
    """Portable comparison against the archived measurement, not a new Blender run."""
    for name in ('scene.blend','motion.npz','scene.json'):
        require(proof['inputs'][name]==sha(folder/name),'different measured input '+name)
    q=proof['objective']
    require(proof['subframes']==q['subframes'] and q['samples']==(q['frames']-1)*q['subframes']+1,
            'inconsistent measured sample count')
    require(not proof['conflicts'] and not any(q[k] for k in COUNTS) and not q['unscanned'],
            'objective mesh conflict or gap, inspect raw sweep')
    for k in FIELDS:
        if k not in g and k in ('samples','subframe_only_pair_times','whole_frame_hit_times'):continue
        equal=sorted(g.get(k,[]))==sorted(q[k]) if k in ('measured_objects','unscanned') else g.get(k)==q[k]
        require(equal,'global.json differs from measured '+k+'; review the new sweep')
    if 'raw_scan' in g:require(g['raw_scan']==proof['raw'],'different raw sweep digest')


def reconcile(work,folder,*,global_path=None,minimum=2):
    """Do not overwrite agent evidence, drop subframes, or promote a failed scan."""
    p=global_path or work/'evidence/global.json'
    g=read(p) if p.exists() else None
    rate=minimum
    if g is not None:
        declared=g.get('subframes')
        require(type(declared)==int and declared>=2 and not declared%2,'invalid declared sampling rate')
        rate=max(rate,declared)
    q,proof,out=acquire(work,folder,rate)
    if g is None:
        _dump(p,q)
        g=q
    _dump(out/'diagnostics.json',q)
    compare(g,proof,folder)
    return proof


def main():
    import argparse
    p=argparse.ArgumentParser(description='Create a cached whole-episode sweep. Writes global.json only when absent.')
    p.add_argument('job',type=Path);p.add_argument('result',type=Path)
    p.add_argument('--rate',type=int,default=2)
    a=p.parse_args()
    dest=a.job/'evidence/global.json'
    dest.parent.mkdir(exist_ok=True,parents=True)
    declared=read(dest).get('subframes',2) if dest.exists() else 2
    q,_,out=acquire(a.job,a.result,max(a.rate,declared))
    _dump(out/'diagnostics.json',q)
    if not dest.exists():_dump(dest,q)
    else:print('Kept existing global.json. Inspect and archive it before replacing with current diagnostics.')
    print(out,q['samples'],q['event_counts'],q['unscanned'])


if __name__=='__main__':main()
