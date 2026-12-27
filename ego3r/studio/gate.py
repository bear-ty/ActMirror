"""Separate structural checks, global risk evidence, and the operator's delivery decision."""
from pathlib import Path
from .delivery import read,sha,goal_check_status
from ego3r.task import binding
from .coverage import inspect
from collections import Counter


def contradicted(value):
    """A positive summary cannot conceal an explicitly failed subcheck."""
    if isinstance(value,list):return any(map(contradicted,value))
    if not isinstance(value,dict):return False
    for k,v in value.items():
        if k in ('verdict','status') and str(v).lower() in ('fail','failed','rejected','unknown','repair_required','unresolved'):
            return True
        if k in ('passed','met','success','ok') and v is False:return True
        if k=='unresolved' and v:return True
        if contradicted(v):return True
    return False


def judgement(w,folder):
    src=binding(folder);e=w/'evidence';missing=[]
    def doc(k):
        f=e/(k+'.json')
        if not f.exists():missing.append(k);return {}
        val=read(f)
        if val.get('source')!=src:raise ValueError('stale evidence '+k)
        return val
    check=doc('global');review=doc('review');video=doc('views')
    issues=list(review.get('unresolved',[]))
    # Optional episode-specific predicates are authored by the running agent.
    # A failed insertion, release, etc. must survive a passing generic proximity check.
    task=read(folder/'task.json')
    if 'source' not in task:missing.append('normalize legacy assets before review')
    if task.get('scene_sha256'):
        if not (folder/'scene.json').is_file() or sha(folder/'scene.json')!=task['scene_sha256']:
            missing.append('task and diagnostics for current scene metadata')
    if 'schema' in task:
        rate=check.get('subframes')
        n=check.get('frames',0)
        if (type(rate)!=int or rate<2 or rate%2 or type(n)!=int or n<2
                or check.get('midpoints')!=n-1
                or ('samples' in check and (type(check['samples'])!=int or check['samples']!=rate*(n-1)+1))):
            missing.append('inconsistent sample rate, midpoints or sample count')
        labels=lambda a:Counter(str(row.get('label','')) for row in a if isinstance(row,dict))
        if labels(task.get('goal',{}).get('checks',[]))!=labels(check.get('checks',[])):
            missing.append('complete current task checks by label including duplicates')
        if task.get('goal',{}).get('verdict')!='pass':
            issues.append('episode task has not passed')
        if any(goal_check_status(row)!='pass' for row in task.get('goal',{}).get('checks',[])):
            issues.append('episode goal contains an unmet or unknown condition')
        if isinstance(task.get('checks'),dict) and any(v is False for v in task['checks'].values()):
            issues.append('unsatisfied episode check')
        if any(row.get('met') is False for row in task.get('geometric_checks',[])):
            issues.append('unsatisfied geometric condition')
    extra=task.get('interaction',{}).get('checks',[])
    for item in extra:
        if item.get('passed') is not True:
            issues.append('episode check failed or undetermined: '+str(item.get('label','untitled')))
    if not review.get('rationale'):missing.append('review decision')
    if not (check.get('frames',0)>1 and video.get('frames')==check.get('frames')):missing.append('full timeline')
    # Actual source, primary, alternate, endpoint and phase samples are
    # checked by coverage.inspect. Render/decode IDs never attest to viewing.
    if check.get('unscanned'):missing.append('objects outside measurement')
    if any(check.get(k,0) for k in ('hand_object_pair_frames','midpoint_only_pair_times',
                                     'subframe_only_pair_times','whole_frame_hit_times')):
        issues.append('residual mesh intersections')
    if any(e.get('kind') in ('hand_pair_midpoint','object_intersection','self','mesh_conflict') for e in check.get('events',[])):
        issues.append('unresolved hand or object conflict')
    if any(goal_check_status(t)!='pass' for t in check.get('checks',[])):issues.append('unmet or unknown task conditions')
    if not review.get('before_after'):missing.append('repair history or explanation of unchanged baseline')
    coverage=inspect(folder,check,video)
    if 'schema' in task:
        rechecked=coverage['visual']['rechecked']
        unchanged=review.get('modified') is False and str(review.get('unchanged_reason') or '').strip()
        if not rechecked and not unchanged:
            missing.append('post-repair visual recheck or explicit unchanged_reason with modified=false')
        for span in review.get('repair_windows',[]):
            if (not isinstance(span,list) or len(span)!=2 or not all(type(i)==int for i in span)
                or not 1<=span[0]<=span[1]<=coverage['frames'] or not any(span[0]<=i+1<=span[1] for i in rechecked)):
                missing.append('review each declared repair window on the final reconstruction')
                break
    missing.extend(coverage['pending'])
    if review.get('decision')!='verified':issues.append('agent did not certify this result')
    else:
        proof=doc('interaction')
        if proof.get('task_sha256')!=coverage['task_sha256'] or proof.get('frames')!=check.get('frames'):
            missing.append('interaction assessment for the current episode')
        if proof.get('verdict')!='pass' or proof.get('unresolved')!=[]:
            issues.append('interaction assessment needs repair')
        if contradicted(proof.get('alternative_evidence')):
            issues.append('failed or unresolved alternative interaction evidence')
        if not proof.get('visual') or not (proof.get('holds') or proof.get('alternative_evidence')):
            missing.append('evidence of sustained support or task-specific interaction')
        if any(q.get('passed') is not True or q.get('missing') or q.get('broken') for q in proof.get('holds',[])):
            issues.append('lost hand or broken support within a declared hold')
        # Check detailed evidence even when the operator's summary says "pass".
        # Other episode types may provide their own interaction evidence.
        for q in proof.get('holds',[]):
            if 'valid_frames' in q:
                span=q.get('frames',[])
                if (len(span)!=2 or not 1<=span[0]<=span[1]<=check.get('frames',0)
                        or q['valid_frames']!=span[1]-span[0]+1):
                    issues.append('incomplete hold coverage')
                    break
        if 'swept' in proof:
            sweep=proof['swept']
            if sweep.get('bad_steps_1based') or sweep.get('valid')!=sweep.get('samples'):
                issues.append('missing support between frames')
            if 'mesh' in sweep:
                mesh=sweep['mesh']
                rate=mesh.get('subframes',0)
                if (mesh.get('source')!=src or rate<2 or mesh.get('samples')!=sweep.get('samples')
                        or mesh.get('samples')!=(check.get('frames',0)-1)*rate+1):
                    missing.append('complete subframe mesh audit for this file')
                if mesh.get('events'):
                    issues.append('subframe mesh conflict')
        # Reasons are free-form. Require evidence of a whole-episode decision, not a tool sequence.
        if check.get('task_sha256')!=coverage['task_sha256']:missing.append('rerun diagnostics for current task')
        if review.get('task_sha256')!=coverage['task_sha256']:missing.append('review for current task description')
        if task.get('goal',{}).get('verdict')!='pass':issues.append('current task has not passed')
        if not str(review.get('episode_review') or '').strip():missing.append('source inventory and action review')
        if coverage['risk_groups'] and not str(review.get('risk_review') or '').strip():
            missing.append('explain residual alerts: '+', '.join(coverage['risk_groups']))
        if 'unresolved' not in review:missing.append('explicit unresolved list')
        if not check.get('checks'):missing.append('no task evaluation')
        if not all(k in check for k in ('events','hand_object_pair_frames','midpoint_only_pair_times')):
            missing.append('missing absolute diagnostics')
    return dict(status='repair_required' if issues or missing else 'reviewed',issues=issues,missing=missing,
                coverage=coverage,scope='reconstruction quality only; no simulation certification')
