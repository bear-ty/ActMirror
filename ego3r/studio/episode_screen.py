"""Adapt an actual mesh sweep to the shared visual review queue.

A generic scan cannot decide which grasp should exist or how an item is
supported. The episode's agent supplies task-specific checks separately.
"""
from collections import Counter
from pathlib import Path
import numpy as np

from .delivery import load, read, require, sha, goal_check_status
from .episode_audit import run_blender
from .review import screen, triage, runs


def measure(folder, out, *, rate=2):
    require(type(rate)==int and rate>=2,"at least two samples per interval")
    out.mkdir(exist_ok=True,parents=True)
    run_blender("mesh_replay.py",folder.resolve(),out.resolve(),rate)


def report(folder, out, *, rate=2):
    require(type(rate)==int and rate>=2,"at least two samples per interval")
    ep=load(folder)
    hits=read(Path(out)/f"hits{rate}.json")
    samples=rate*(ep.n-1)+1
    require(hits["source"]==ep.task["source"] and hits["subframes"]==rate
            and hits["samples"]==samples,"stale or incomplete sweep")
    require(sha(folder/"scene.json")==hits["scene_sha256"] and sha(Path(out)/"swept.npz")==hits["swept_sha256"],
            "stale mesh record")
    obj=dict(zip(hits["roots"],hits["object_ids"]))
    require(obj=={o["root"]:o["id"] for o in ep.objects.values()},"sweep object mapping")
    m=ep.solver_view()
    q=screen(m)
    q['samples']=samples
    q['mesh_scope']={k:hits.get(k) for k in ('static_obstacles','untracked_nonrigid_or_animated','digit_labels')}
    events=q["events"]
    with np.load(Path(out)/"swept.npz",allow_pickle=False) as d:
        require(d["object_ids"].tolist()==hits["object_ids"] and d["roots"].tolist()==hits["roots"]
                and d["cross"].shape==(samples,2,len(obj)) and d['gap'].shape==(samples,2,len(obj),6),
                "sweep timeline or objects")
        require(int(d["subframes"])==rate,"mesh sample rate mismatch")
        cross=d["cross"]
        gaps=d["gap"]
    unknown=[]
    for j,key in enumerate(hits["object_ids"]):
        shown=ep.objects[key].get('shown')
        valid=m[key+"_show"] & (ep.motion[shown] if shown else True)
        for h,side in enumerate("RL"):
            expected=valid & m["valid"][:,h] & ep.motion.get('shown',ep.motion['valid'])[:,ep.scene['human']['order'].index(side)]
            if np.any(expected & (cross[::rate,h,j]<0)):
                unknown.append(key+" / "+side)
            for step in range(1,rate):
                if np.any(expected[1:] & expected[:-1] & (cross[step::rate,h,j]<0)):
                    unknown.append(key+" / "+side+" subframe")
                    break
            dist=gaps[::rate,h,j,:5]
            close=expected & (dist.min(1)>=0) & (dist.min(1)<9)
            if not ep.objects[key]["static"]:
                for a,b in runs(close):
                    events.append(dict(kind="possible_hold",target=key,side=side,start=a,end=b,
                                       inspect=(a+b)//2,peak=None))
    for step,a,b,count in hits["events"]:
        k="self" if b=="self" else "mesh_conflict"
        events.append(dict(target=a,side=obj.get(b,b),kind=k,start=step//rate,end=(step+rate-1)//rate,
                           inspect=step//rate,peak=count,substep=step))
    # Adjacent faces and intended supports can produce hits. Do not grant a
    # pass from an overlap count: inspect the actual pair and explain or repair.
    grouped={}
    for step,a,b,count,*_ in hits["object_hits"]:
        values=grouped.setdefault((a,b),np.zeros(samples,int))
        values[step]=count
    for (a,b),values in grouped.items():
        for lo,hi in runs(values>0):
            idx=int(lo+np.argmax(values[lo:hi+1]))
            events.append(dict(target=obj[a],side=obj[b],kind="object_intersection",
                               start=lo//rate,end=(hi+rate-1)//rate,inspect=idx//rate,substep=idx,peak=int(values[idx])))
    # Keep the plane certificates in the raw sweep and expose counts in the queue.
    bounds=hits.get("boundary_hits",[])
    q["shared_boundary_part_times"]=len(bounds)
    q["worst_boundary_gap_mm"]=min((row[4] for row in bounds),default=None)
    q["boundary_scope"]="Separating plane on both complete child meshes within float32 precision. No force conclusion."
    checks=ep.task["goal"].get("checks",[])
    checks=[dict(label=row["label"],status=goal_check_status(row)) for row in checks]
    if not checks:
        checks=[dict(label="task-specific evaluation required",status="unknown")]
    integer=cross[::rate]
    isolated=(integer[:-1]==0)&(integer[1:]==0)
    counts=[int(((cross[t::rate]>0)&isolated).sum()) for t in range(1,rate)]
    # Preserve the legacy midpoint metric, and expose all other actual samples.
    midpoint=counts[rate//2-1] if rate%2==0 else 0
    q.update(source=hits["source"],task_sha256=sha(folder/"task.json"),
             measured_objects=list(obj.values()),unscanned=sorted(set(unknown)),midpoints=ep.n-1 if rate%2==0 else 0,
             subframes=rate,subframe_only_pair_times=sum(counts),
             event_counts=dict(Counter(e["kind"] for e in events)),
             midpoint_only_pair_times=midpoint,hand_object_pair_frames=int((cross[::rate]>0).sum()),
             whole_frame_hit_times=int((cross[::rate]>0).any((1,2)).sum()),checks=checks,
             scope="Positive surface annotations and mesh crossings do not decide hold or support. Review task evidence.",
             status="needs_review")
    q["attention"]=sorted(set(triage(q)+[x["start"]-1 for x in ep.task["phases"]]
                              +[x["end"]-1 for x in ep.task["phases"]]))
    return q
