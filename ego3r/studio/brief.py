"""Read-only orientation for a saved candidate. No rendering, observation or approval."""
from collections import Counter
from pathlib import Path

from . import bundle
from .delivery import load, read, require
from .gate import judgement


def snapshot(ep):
    """Capture file identity at observation time. Never rebind findings after an edit."""
    h=ep.quality['hashes']
    return dict(source={k:h[k] for k in ('scene.blend','motion.npz')},
                task_sha256=h['task.json'],frames=ep.n,
                videos={k:h[k] for k in ('preview.mp4','details.mp4') if k in h})


def describe(folder,job=None):
    """Small phase and gap index. Explicit JOB overrides any archived observations."""
    folder=Path(folder)
    ep=load(folder)
    require(not ep.legacy,'use inspect or normalize for a legacy episode')
    task=ep.task
    where=folder/'review' if job is None else Path(job)
    evidence=where/'evidence'
    out=dict(candidate=str(folder),title=task['title'],representation=ep.scene['representation'],
             frames=ep.n,frame_origin=1,objects=list(ep.objects),
             phases=[[p['start'],p['end'],p['description']] for p in task['phases']],
             unresolved=ep.quality.get('unresolved',[]),evidence=str(evidence),
             scope='Navigation only. Review source and saved scene. No new measurement or certification.')
    if job is None:
        summary,result=bundle._review_details(folder,ep)
        out['attached_review']=summary['status']
        if result is None:return out
    else:
        manifest=read(where/'source.json')
        require(ep.scene['source']['sha256'] in manifest['files'].values(),'different input in JOB')
        result=judgement(where,folder)
        out['job_notes']='Working records only. Run audit and pack separately.'
        if all((evidence/name).is_file() for name in bundle.DOCS):
            bundle._evidence(evidence,ep.quality['hashes'])
    cov=result['coverage']
    out.update(issues=result['issues'],missing=result['missing'],risk_groups=cov['risk_groups'])
    out['missing_documents']=[name for name in bundle.DOCS if not (evidence/name).is_file()]
    if (evidence/'review.json').is_file():
        review=read(evidence/'review.json')
        if review.get('task_sha256')==cov['task_sha256']:
            changes=review.get('before_after')
            if isinstance(changes,list) and changes:
                last=changes[-1]
                if isinstance(last,dict):last=last.get('finding') or last.get('step')
                if isinstance(last,str):out['last_change']=last if len(last)<=280 else last[:280]+'… (review.json)'
    # Do not count an old task's views even if the mesh is unchanged.
    if (evidence/'views.json').is_file():
        views=read(evidence/'views.json')
        if views.get('task_sha256')==cov['task_sha256'] and views.get('frames')==ep.n:
            vision=cov['visual']
            out['declared_visual_frames']={k:len(vision[k]) for k in ('source_and_primary','alternate','rechecked')}
            out['unseen_phases']=[[a+1,b+1] for row in cov['phases'] if not row['inspected']
                                   for a,b in [row['interval']]]
    if (evidence/'global.json').is_file():
        g=read(evidence/'global.json')
        if g.get('task_sha256')==cov['task_sha256'] and g.get('frames')==ep.n:
            counts=Counter(ev['kind'] for ev in g.get('events',[]))
            out['recorded_scan']=dict(frames=g['frames'],samples=g.get('samples'),events=dict(counts))
            if g.get('zero_based') is True:
                indices=list(g.get('attention',[]))+[ev.get('inspect') for ev in g.get('events',[])]
                out['revisit_frames']=sorted({i+1 for i in indices if type(i)==int and 0<=i<ep.n})
    return out
