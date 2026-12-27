"""Global inspection and a small review queue. The numerical pass always spans all frames."""
from .review import screen,triage
from .delivery import read,sha,_dump
from pathlib import Path
from collections import Counter
import json,subprocess,os,sys,tempfile
from ego3r.task import BLENDER,proposal,probe,binding
import numpy as np
def measure(folder,out):
    out.mkdir(parents=True,exist_ok=True)
    a=read(folder/'task.json')
    if a.get('schema'):
        from .episode_screen import measure as scan
        return scan(folder,out)
    assert a['source']==binding(folder)
    sig=probe(folder,proposal(a))
    np.savez_compressed(out/'stream.npz',**sig)
    subprocess.run([BLENDER,'-b','--factory-startup','-Y','-t','2','--python-exit-code','15','--python',str(Path(__file__).with_name('midpoints.py')),'--',str(folder.resolve()),str((out/'half.npz').resolve())],check=True,env={**os.environ,'PYTHONPATH':''})
def report(folder,streams):
    if read(folder/'task.json').get('schema'):
        from .episode_screen import report as summarize
        return summarize(folder,streams)
    with np.load(folder/'motion.npz') as m,np.load(streams/'stream.npz') as c,np.load(streams/'half.npz') as half:
        task=read(folder/'task.json')
        assert task['source']==binding(folder)
        assert len(half['sweep'])==len(m['t_ns'])-1 and len(c['cross'])==len(m['t_ns'])
        rep=screen(dict(m),dict(c),dict(half))
        events=rep['events']
        from .support import departures
        rep['support_alerts']=departures(m,c)
        rep['source']=task['source'];rep['midpoints']=len(half['sweep'])
        rep['checks']=[dict(label=a['label'],window=a['window'],status=a['verdict']) for a in task['goal']['checks']]
        rep['event_counts']=dict(Counter(e['kind'] for e in events))
        rep['measured_objects']=list(c['roots'].tolist());rep['unscanned']=[x for x in half['names'].tolist() if x not in rep['measured_objects']]
        lifts=[(x['start']+x['end'])//2 for x in rep['support_alerts']]
        rep['attention']=sorted(set([0,rep['frames']-1]+triage(rep)+lifts+[x['evidence_frame']-1 for x in task['task']['phases']]))
        rep['task_sha256']=sha(folder/'task.json')
        rep['hand_object_pair_frames']=int((c['cross']>0).sum())
        rep['midpoint_only_pair_times']=sum(q['end']-q['start']+1 for q in events if q['kind']=='midpoint_only')
        rep['whole_frame_hit_times']=int((c['cross']>0).any((1,2)).sum())
        rep['status']='needs_review' if (rep['hand_object_pair_frames'] or rep['midpoint_only_pair_times'] or task['goal']['verdict']!='pass' or rep['unscanned'] or events) else 'pending_visual_review'
        return rep
if __name__=='__main__':
    folder=Path(sys.argv[1]);dst=Path(sys.argv[2])
    with tempfile.TemporaryDirectory() as d:
        measure(folder,Path(d));rep=report(folder,Path(d))
        dst.parent.mkdir(exist_ok=True,parents=True)
        _dump(dst,rep);print(rep['status'],rep['event_counts'],rep['attention'])
