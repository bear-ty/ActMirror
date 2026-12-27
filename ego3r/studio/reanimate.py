"""Optional round-trip for independent rigid roots and absolute MANO shape keys.

Prepare a rig without the task animation. Rebuild its primary camera, moving
objects and skin from a delivered motion stream. Secondary shot cameras, mesh
topology and any cosmetic forearm extension are presentation assets. Use another
adapter for a constrained rig, deformations or an edited skeleton.
"""
from pathlib import Path
import argparse
import json

import numpy as np

from .delivery import load, require, sha
from .episode_audit import run_blender


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--skin",type=Path,help="independent mano.py output; default uses the saved V")
    p.add_argument("--carry",action="append",nargs=2,metavar=("PARENT","PAYLOAD"),default=[],
                   help="subdivide a constant local offset through carrier turns")
    args=p.parse_args()
    folder=args.episode.resolve()
    ep=load(folder)
    s,m=ep.scene,ep.motion
    require(not ep.legacy and s["representation"]=="MANO","requires a normalized MANO episode")
    require(m["valid"].all() and m.get("shown",m["valid"]).all(),
            "use an adapter with explicit visibility keys for missing hands")
    v=m["V"]
    if args.skin:
        with np.load(args.skin,allow_pickle=False) as z:
            require(str(z["motion_sha256"])==sha(folder/"motion.npz")
                    and all(np.array_equal(m[k],z[k]) for k in ("hands","t_ns","faces","valid")),
                    "wrong replay source, topology or clock")
            v=z["V"]
            require(v.shape==m["V"].shape and np.max(np.abs(v-m["V"]))<1e-5,"wrong skin")
    moving=[k for k,o in ep.objects.items() if not o["static"]]
    require(all(ep.track(k)[1].all() and not ep.objects[k].get("shown") for k in moving),
            "independent visible rigid roots only")
    require(all(a!=b and a in moving and b in moving for a,b in args.carry)
            and len(set(b for a,b in args.carry))==len(args.carry),"carrier selection")
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    spec=dict(roots=[ep.objects[k]["root"] for k in moving],hands=s["human"]["meshes"],
              camera=s["camera"]["root"],carry={moving.index(b):moving.index(a) for a,b in args.carry},
              source=ep.quality["hashes"]["scene.blend"],motion_sha256=sha(folder/"motion.npz"),
              skin_sha256=sha(args.skin) if args.skin else None)
    (out/"rig.json").write_text(json.dumps(spec,indent=2),encoding="utf8")
    np.savez_compressed(out/"take.npz",world=np.stack([ep.track(k)[0] for k in moving]),
                        V=v,faces=m["faces"],C=m["C"],K=m["K"],source_wh=m["source_wh"])
    run_blender("blend_animate.py","extract",out,folder/"scene.blend")
    # A fresh process, only the rig and independent take are provided here.
    run_blender("blend_animate.py","animate",out,out/"rig.blend")
    run_blender("blend_animate.py","compare",out,folder/"scene.blend")
    print((out/"comparison.json").read_text(encoding="utf8"))


if __name__=="__main__":
    main()
