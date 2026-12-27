"""Read-only import of the four unversioned MANO layouts. No episode IDs,
frame numbers or contact answers in this adapter. Unknown layouts fail closed.
"""
import numpy as np
from .delivery import SCHEMA, DIGITS, Episode, pose_fields, require


def adapt(scene, task, arrays, quality):
    m=dict(arrays)
    family=scene.get("objects",[])
    require(family and "phases" in task and "valid" in m and "task_contact" in m
            and scene.get("representation",scene.get("human",{}).get("type"))=="MANO",
            "unrecognized legacy bundle")
    n=len(m["t_ns"])
    objects=[]
    aliases={}

    def duplicate(alias, key):
        require(alias in m and key in m and np.array_equal(m[alias],m[key]),
                "missing or conflicting legacy alias "+alias+" / "+key)
        aliases[alias]=key
        del m[alias]

    for old in family:
        o=dict(old)
        if "key" in o:
            o["id"]=o.pop("key")
        o.setdefault("root",o["id"])
        raw=o.pop("pose", None) or o.pop("motion", None) or o.pop("track", None)
        if isinstance(raw,str):
            raw=[x.strip() for x in raw.split(",")]
        o["static"]=o.get("static",raw is None)
        o["pose_space"]="world"
        o["pose"]=None
        if raw:
            r,tr=raw
            key=r[:-2]
            require(r==key+"_R" and tr==key+"_T" and r in m and tr in m,"bad legacy pose")
            o["pose"]=pose_fields(key,key+"_valid" if key+"_valid" in m else None)
            alias=o.pop("alias",None)
            if alias:
                duplicate(alias+"_R",r)
                duplicate(alias+"_T",tr)
        objects.append(o)
    for name in scene.get("static",[]):
        objects.append(dict(id=name,root=name,pose=None,pose_space="world",static=True))
    if "joint" in scene:
        j=scene["joint"]
        for o in objects:
            if o["id"]==j["child"]:
                o.setdefault("parent",j["parent"])
    if "door_deg" in m and "door_R" in m and "lid_R" in m:
        duplicate("lid_R","door_R")
        duplicate("lid_T","door_T")
        if "theta" in m:
            duplicate("theta","door_deg")
    if "K_native" in m:
        require(np.array_equal(np.broadcast_to(m["K_native"],m["K"].shape),m["K"]), "conflicting K_native")
        del m["K_native"]
        aliases["K_native"]="K[0]"
    order=m["hands"].tolist()
    flags=np.full((n,2),-1,dtype=np.int8)
    if "inferred_root" in m:
        flags[:]=m["inferred_root"]
    if "right_inferred" in m:
        h=order.index("R")
        flags[:,h]=np.maximum(flags[:,h],m["right_inferred"].astype(np.int8))
    m["hand_inference"]=flags
    channels=[dict(prefix="pad",active="task_contact",regions=list(DIGITS))]
    if "pad_object" not in m:
        # Encode only the two documented old numbering schemes.
        require("pad_target_link" in m, "missing contact target")
        links=m["pad_target_link"]
        mapping={"base":0,"lid":1,"chip":2}
        targets={mapping[o["pose"]["rotation"][:-2]]:o["id"] for o in objects if not o["static"]}
        require(set(np.unique(links))<=set(targets)|{-1}, "unknown link ID")
        names=np.full(links.shape,"",dtype="U"+str(max(map(len,targets.values()))))
        for code,name in targets.items():
            names[links==code]=name
        m["pad_object"]=names
    if "press_contact" in m:
        cap,=[o["id"] for o in objects if o["pose"] and o["pose"]["rotation"]=="lid_R"]
        channels.append(dict(prefix="press",active="press_contact",hand="R",object_id=cap,
                             regions=["index_base","middle_base","ring_base"]))
    src=dict(scene["source"])
    if "mp4_sha256" in src:
        src["sha256"]=src.pop("mp4_sha256")
    notes={k:v for k,v in scene.items() if k not in ("objects","source","static","representation","clock")}
    fps=scene.get("clock",{}).get("fps") or round(1e9/np.median(np.diff(m["t_ns"])),5)
    s=dict(schema=SCHEMA, name=scene.get("name",task["title"]),source=src,length_unit="m",
           clock=dict(first_frame=1,frames=n,fps=float(fps),time="t_ns"),
           camera=dict(root="Head camera",model="opencv_c2w",intrinsics="K",extrinsics="C"),
           representation="MANO", human=dict(type="MANO",order=order,meshes=["Hand."+x for x in order],
           left_shapedirs_x_flip=True,flat_hand_mean=True,skin_vertices=778),
           objects=objects,contacts=channels, legacy_notes=notes,
           scale=scene.get("scale") or (scene["coordinates"].get("scale") if isinstance(scene["coordinates"],dict) else None))
    phases=[]
    for ph in task["phases"]:
        if isinstance(ph,dict):
            ph=dict(ph)
            a,b=ph.pop("frames")
            phases.append(dict(start=a,end=b,**ph))
        else:
            a,b,desc=ph
            phases.append(dict(start=a,end=b,description=desc))
    interactions=[]
    for row in task.get("interactions",task.get("contacts",[])):
        e=dict(row)
        a,b=e.pop("range",None) or e.pop("frames",None) or (e.pop("start"),e.pop("end"))
        target=e.pop("body",None) or e.pop("object",None)
        if target is None:
            sl=(slice(a-1,b), order.index(e["hand"]))
            ids=sorted(set(m["pad_object"][sl][m["task_contact"][sl]].tolist()))
        else:
            ids=[target]
        desc=e.pop("action",None) or e.pop("description")
        interactions.append(dict(start=a,end=b,object_ids=ids,description=desc,
                            target_basis="declared" if target else "active pad witnesses",**e))
    t={k:v for k,v in task.items() if k not in ("phases","contacts","interactions","instruction","source","test")}
    t.update(schema=SCHEMA,phases=phases,interactions=interactions,
             description=task.get("description") or task.get("instruction"),
             goal={"verdict":"unscored"})
    q=dict(status="development_candidate",reviewed=False,legacy_aliases=aliases,
           unresolved=next((quality[k] for k in ("unresolved","residuals","limitations") if k in quality),[]),
           prior_evidence=quality)
    return Episode(s,t,m,q,legacy=True)
