"""Connect an Episode to the Blender reader and to the studio recorder."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from .delivery import SCHEMA, load, pose_fields, read, require, save, sha


def blender():
    return (os.environ.get("EGO_BLENDER") or shutil.which("blender")
            or "blender")


def run_blender(module, *args):
    script=Path(__file__).with_name(module)
    proc=subprocess.run([blender(),"-b","--factory-startup","--disable-autoexec","-t","3",
                         "--python-exit-code","16","-P",str(script),"--",*map(str,args)],
                        env={**os.environ,"PYTHONPATH":""},stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if proc.returncode:
        raise ValueError(proc.stdout.decode("utf8","replace")[-2200:])


def verify(folder, episode):
    folder=Path(folder).resolve()
    m=episode.motion
    with tempfile.TemporaryDirectory() as name:
        tmp=Path(name)
        objects=list(episode.objects)
        targets={}
        for c in episode.contacts():
            targets.setdefault(c["frame"],[]).append([c["part"],c["world_m"],objects.index(c["object_id"])])
        spec=dict(episode.scene,witnesses=targets)
        (tmp/"spec.json").write_text(json.dumps(spec),encoding="utf8")
        arrays={k:m[k] for k in ("C","K","source_wh","t_ns","V","valid") if k in m}
        world=[]; ok=[]; show=[]
        for k,o in episode.objects.items():
            x,valid=episode.track(k)
            world.append(x)
            ok.append(valid)
            show.append(m[o["shown"]] if o.get("shown") else (valid if o["pose"] else np.ones(episode.n,bool)))
        np.savez(tmp/"verify.npz",**arrays,shown=m.get("shown",m["valid"]),
                 world=np.stack(world,1),ok=np.stack(ok,1),show_objects=np.stack(show,1))
        run_blender("blend_episode.py",folder,tmp)
        return read(tmp/"report.json")


def normalize(folder, dest):
    folder=Path(folder).resolve()
    if Path(dest).exists():
        raise FileExistsError(dest)
    ep=load(folder)
    require(ep.legacy,"already versioned; edit an Episode and save a new candidate instead")
    before=read(folder/"quality.json")["hashes"]
    report=verify(folder,ep)
    for index,(key,row) in enumerate(ep.objects.items()):
        if row["pose"] is None:
            matrix=np.array(report["static"][key])
            pose=pose_fields(f"fixed_{index}")
            row["pose"]=pose
            row["pose_origin"]="saved Blender root, constant over all frames"
            ep.motion[pose["rotation"]]=matrix[:3,:3]
            ep.motion[pose["translation"]]=matrix[:3,3]
    ep.legacy=False
    ep.quality.update(import_review=report,import_quality_sha256=sha(folder/"quality.json"))
    from .delivery import check_hashes
    check_hashes(folder,before)
    details=folder/"details.mp4"
    return save(dest,ep,blend=folder/"scene.blend",preview=folder/"preview.mp4",
                details=details if details.is_file() else None)


def audit_episode(folder, work=None):
    manifest=sha(folder/"quality.json")
    ep=load(folder)
    if work is not None:
        meta=read(work/"source.json")
        requested=meta.get("episode",{}).get("representation")
        require(not requested or requested==ep.scene["representation"],"requested and delivered motion differ")
        require(ep.scene["source"]["sha256"] in meta.get("files",{}).values(),
                "input RGB digest is not in this workspace")
        path=Path(meta["path"])
        if path.is_dir() and (path/"base.npz").is_file():
            with np.load(path/"base.npz",allow_pickle=False) as src:
                require(np.array_equal(src["t"],ep.motion["t_ns"]), "source clock mismatch")
    result=verify(folder,ep)
    from .delivery import check_hashes
    require(sha(folder/"quality.json")==manifest, "manifest changed during verification")
    check_hashes(folder,read(folder/"quality.json")["hashes"])
    result.pop("static")
    result.update(schema=SCHEMA, adapted=ep.legacy, structural_only=True,
                  goal=ep.task["goal"]["verdict"], **{k:v for k,v in ep.validate().items() if k!="frames"})
    return result
