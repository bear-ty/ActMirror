"""Portable episode boundary. NumPy only. Public frame numbers are 1-based.

Object poses are world transforms, including those of articulated children.
Do not compose a child twice. Task contacts are positive annotations, never
a force measurement. Raw arrays may contain placeholders; track() masks them.
"""
from dataclasses import dataclass
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import shutil
from uuid import uuid4

import numpy as np

SCHEMA = "ego3r.episode/1"
CORE = ("scene.blend", "motion.npz", "scene.json", "task.json", "preview.mp4")
DIGITS = ("thumb", "index", "middle", "ring", "little")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def goal_check_status(row):
    """Interpret an individual task.goal.checks item without trusting the overall result."""
    if not isinstance(row, dict):
        return "unknown"
    states = []
    for key in ("verdict", "status"):
        if key in row:
            states.append(row[key] if row[key] in ("pass", "fail") else "unknown")
    if "passed" in row:
        flag = row["passed"]
        states.append("pass" if flag is True else "fail" if flag is False else "unknown")
    if "fail" in states:
        return "fail"
    return "pass" if states and all(s == "pass" for s in states) else "unknown"


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def _dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf8")


def check_hashes(folder, hashes):
    names = set(CORE)
    if (folder / "details.mp4").exists():
        names.add("details.mp4")
    require(names <= hashes.keys(), "incomplete asset hashes")
    for name, expected in hashes.items():
        require(name in names, "unexpected asset path " + name)
        path = folder / name
        require(path.is_file() and not path.is_symlink() and sha(path) == expected,
                "stale or missing asset " + name)


def _proper(rot, label):
    require(np.isfinite(rot).all()
            and np.allclose(rot.swapaxes(-1, -2) @ rot, np.eye(3), atol=1e-4)
            and np.allclose(np.linalg.det(rot), 1, atol=1e-4),
            "invalid rotation " + label)


def pose_fields(prefix, valid=None):
    """Array references, never inferred from the display name or parent."""
    return dict(rotation=prefix + "_R", translation=prefix + "_T", valid=valid)


@dataclass
class Episode:
    scene: dict
    task: dict
    motion: dict
    quality: dict
    legacy: bool = False

    @property
    def objects(self):
        return {o["id"]: o for o in self.scene["objects"]}

    @property
    def n(self):
        return len(self.motion["t_ns"])

    def index(self, frame):
        if isinstance(frame, (bool, np.bool_)) or not isinstance(frame, (int, np.integer)) or not 1 <= frame <= self.n:
            raise IndexError(f"frame must be in 1..{self.n}")
        return int(frame) - 1

    def frame_at(self, t_ns):
        """Nearest acquired timestamp. Reject extrapolation."""
        ts = self.motion["t_ns"]
        if not ts[0] <= t_ns <= ts[-1]:
            raise IndexError("timestamp outside episode")
        j = int(np.searchsorted(ts, t_ns))
        return j if j and t_ns-ts[j-1] <= ts[j]-t_ns else j + 1

    def phase_at(self, frame):
        self.index(frame)
        return next(p for p in self.task["phases"] if p["start"] <= frame <= p["end"])

    def track(self, object_id, *, relative_to=None):
        """Object to world (default), camera, or another object. Missing = NaN.

        As in wrist_track, ('object', id) disambiguates reserved names.
        """
        item = self.objects[object_id]
        p, m = item["pose"], self.motion
        out = np.full((self.n, 4, 4), np.nan)
        valid = np.zeros(self.n, dtype=bool)
        if p is not None:
            valid[:] = True if p["valid"] is None else m[p["valid"]]
            out[valid] = np.eye(4)
            out[valid, :3, :3] = np.broadcast_to(m[p["rotation"]], (self.n, 3, 3))[valid]
            out[valid, :3, 3] = np.broadcast_to(m[p["translation"]], (self.n, 3))[valid]
        if relative_to not in (None, 'world'):
            if relative_to == 'camera':
                ref = m['C']
            else:
                if isinstance(relative_to, tuple):
                    if len(relative_to) != 2 or relative_to[0] != 'object':
                        raise ValueError("expected ('object', id)")
                    relative_to = relative_to[1]
                ref, ok = self.track(relative_to)
                valid &= ok
            out[~valid] = np.nan
            out[valid] = np.linalg.solve(ref[valid], out[valid])
        return out, valid

    def pose(self, object_id, frame, *, relative_to=None):
        i = self.index(frame)
        track, valid = self.track(object_id, relative_to=relative_to)
        return track[i] if valid[i] else None

    def wrist_track(self, side, *, relative_to="world", axes="palm", part_to_object=None):
        """Wrist-centred T, validity and evidence. MANO transl is NOT the wrist."""
        from .wrist import track
        return track(self,side,relative_to=relative_to,axes=axes,part_to_object=part_to_object)

    def hand(self, side, frame):
        """Available pose, provenance flags and optional world skin / joint data."""
        i = self.index(frame)
        h = self.scene["human"]["order"].index(side)
        m = self.motion
        if not m["valid"][i, h]:
            return None
        flag = int(m["hand_inference"][i, h]) if "hand_inference" in m else -1
        return dict(inference_flag=None if flag < 0 else bool(flag),
                    scores={k[:-6]:float(v[i,h]) if np.isfinite(v[i,h]) else None
                            for k,v in m.items() if k.endswith("_score") and v.shape==(self.n,2)
                            and v.dtype.kind in "iuf"},
                    observations={k[:-9]: bool(v[i,h]) for k,v in m.items()
                                  if k.endswith("_observed") and v.shape == (self.n,2)},
                    **{k: m[k][i,h] for k in ("J","V","mano_rotmat","mano_transl","mano_betas") if k in m})

    def contacts(self, frame=None):
        """Yield task surface correspondences with world and object-local points."""
        m = self.motion
        rows = []
        metadata={c["prefix"]+"_":c for c in self.scene.get("contacts",[])}
        for channel in self.scene.get("contacts", []):
            key = channel["prefix"] + "_"
            use = m[channel["active"]]
            if frame is None:
                indices = np.argwhere(use)
            else:
                i = self.index(frame)
                indices = [(i, *z) for z in np.argwhere(use[i])]
            for idx in indices:
                idx = tuple(idx)
                i, j = int(idx[0]), int(idx[-1])
                h = int(idx[1]) if len(idx)==3 else self.scene["human"]["order"].index(channel["hand"])
                obj = channel.get("object_id") or str(m[key+"object"][idx])
                rows.append((i, h, j, idx, key, obj, channel["regions"][j]))
        tracks = {obj: self.track(obj) for obj in {r[5] for r in rows}}
        for i,h,j,idx,key,obj,region in sorted(rows, key=lambda r:r[:3]):
            poses, ok = tracks[obj]
            v = int(m[key+"vertex"][idx])
            require(ok[i] and m["valid"][i,h] and 0 <= v < m["V"].shape[2],
                    f"invalid active contact {obj} at frame {i+1}")
            local = m[key+"surface_m"][idx]
            world = poses[i,:3,:3] @ local + poses[i,:3,3]
            skin = m["V"][i,h,v]
            gap = float(m[key+"gap_mm"][idx])
            require(0 <= gap and abs(np.linalg.norm(world-skin)*1000 - gap) < .01,
                    f"stale contact {obj} at frame {i+1}")
            ch=metadata[key]
            evidence={name:m[key+name][idx].tolist()
                      for name in ("loop_triangle","bary","triangle_m") if key+name in m}
            yield dict(channel=ch["prefix"],radius_mm=ch.get("radius_mm"),
                       interpretation=ch.get("interpretation"),**evidence,frame=i+1, t_ns=int(m["t_ns"][i]), hand=self.scene["human"]["order"][h],
                       region=region, object_id=obj, part=str(m[key+"part"][idx]),
                       vertex=v, local_m=local.tolist(), world_m=world.tolist(),
                       skin_m=skin.tolist(), gap_mm=gap)

    def solver_view(self):
        """Ephemeral view for relative_track, move_group or review.screen.

        Keys use semantic object IDs. No duplicate tracks on disk. The view is
        deliberately detached: after edits refit contacts and create a new episode.
        """
        order=self.scene["human"]["order"]
        ids=[order.index(k) for k in "RL"]
        out={k:self.motion[k].copy() for k in ("C","K","t_ns","frame","source_wh")}
        for key in ("J","V","valid","mano_rotmat","mano_betas","mano_transl","palm_world","palm_valid"):
            if key in self.motion:
                out[key]=self.motion[key][:,ids].copy()
        out["mask"]=self.motion.get("shown",self.motion["valid"])[:,ids].copy()
        for k in self.objects:
            x,ok=self.track(k)
            out[k+"_R"]=x[:,:3,:3]
            out[k+"_T"]=x[:,:3,3]
            out[k+"_show"]=ok
        return out

    def pair_samples(self, frame, *, source=None, max_mm=None):
        """Optional directed rigid surface samples. Geometry alone cannot label a push.
        Missing observations have NaN gaps and points. The two world points
        are in source, target order. Distances are sampled upper bounds.
        """
        i=self.index(frame)
        for row in self.scene.get("pair_traces",[]):
            a=row["source"]
            if source is not None and source!=a:
                continue
            for j,b in enumerate(row["targets"]):
                d=float(self.motion[row["gap_mm"]][i,j])
                if not np.isfinite(d) or (max_mm is not None and d>max_mm):
                    continue
                points=self.motion[row["points_m"]][i,j]
                yield dict(source=a,target=b,gap_mm=d,points_world_m=points.tolist())

    def sample(self, frame):
        i = self.index(frame)
        poses = {}
        for k in self.objects:
            p = self.pose(k, frame)
            poses[k] = p.tolist() if p is not None else None
        hands = {}
        for side in self.scene["human"]["order"]:
            state = self.hand(side, frame)
            hands[side] = None if state is None else {k: state[k] for k in ("inference_flag","observations","scores")}
        return dict(frame=int(frame), t_ns=int(self.motion["t_ns"][i]), phase=self.phase_at(frame),
                    hands=hands, objects=poses, C=self.motion["C"][i].tolist(),
                    K=self.motion["K"][i].tolist(), contacts=list(self.contacts(frame)),
                    **({"pair_samples":list(self.pair_samples(frame))} if self.scene.get("pair_traces") else {}),
                    interactions=[e for e in self.task["interactions"] if e["start"]<=frame<=e["end"]])

    def validate(self):
        s, m, t, n = self.scene, self.motion, self.task, self.n
        require(s["schema"]==t["schema"]==SCHEMA, "unsupported schema")
        require(s.get("source",{}).get("sha256") and len(s["source"]["sha256"])==64
                and all(x in "0123456789abcdef" for x in s["source"]["sha256"]), "input SHA256")
        require(n>=1 and s["clock"]["frames"]==n and s["clock"]["first_frame"]==1
                and s["clock"]["fps"]>0 and np.isfinite(s["clock"]["fps"]), "clock")
        require(m["t_ns"].dtype==np.int64 and m["t_ns"].shape==(n,) and np.all(np.diff(m["t_ns"])>0)
                and np.array_equal(m["frame"], np.arange(1,n+1)), "timestamps or frames")
        require(m["source_wh"].shape==(2,) and np.all(m["source_wh"]>0), "source resolution")
        require(s["camera"]["model"]=="opencv_c2w" and s["length_unit"]=="m", "coordinate convention")
        C,K = m["C"],m["K"]
        require(C.shape==(n,4,4) and K.shape==(n,3,3) and np.isfinite(C).all()
                and np.isfinite(K).all() and np.all(K[:,[0,1],[0,1]]>0)
                and np.allclose(C[:,3],[0,0,0,1]) and np.allclose(K[:,2],[0,0,1]), "camera")
        _proper(C[:,:3,:3],"camera")
        human=s["human"]
        require(s["representation"]==human["type"] and sorted(human["order"])==["L","R"]
                and m["hands"].tolist()==human["order"] and len(set(human["meshes"]))==2, "hand identity")
        valid=m["valid"]
        require(valid.shape==(n,2) and valid.dtype==bool and valid.any(),"hand availability")
        if "palm_valid" in m:
            v=m["palm_valid"]
            require("palm_world" in m and v.shape==(n,2) and v.dtype==bool and not np.any(v & ~valid),"palm availability")
        if "palm_world" in m:
            T=m["palm_world"]
            require(T.shape==(n,2,4,4),"palm_world")
            palms=T[m.get("palm_valid",valid)]
            require(np.isfinite(palms).all() and np.allclose(palms[:,3],[0,0,0,1]),"palm frame")
            if len(palms):_proper(palms[:,:3,:3],"palm rotation")
            if "J" in m and m["J"].shape==(n,2,21,3):
                require(np.allclose(palms[:,:3,3],m["J"][m.get("palm_valid",valid)][:,0],atol=.0001),"conflicting wrist origins")
        if "hand_inference" in m:
            flags=m["hand_inference"]
            require(flags.shape==(n,2) and np.isin(flags,[-1,0,1]).all(), "hand inference flags")
        if "shown" in m:
            require(m["shown"].shape==(n,2) and m["shown"].dtype==bool
                    and not np.any(m["shown"] & ~valid), "invalid hand visibility")
        if s["representation"]=="MANO":
            require(type(human.get("left_shapedirs_x_flip"))==bool and human.get("flat_hand_mean") is True,
                    "MANO convention")
            for key,tail in (("V",(778,3)),("J",(21,3)),("mano_rotmat",(16,3,3)),
                             ("mano_betas",(10,)),("mano_transl",(3,))):
                require(m[key].shape==(n,2)+tail and np.isfinite(m[key][valid]).all(),key)
            _proper(m["mano_rotmat"][valid],"MANO")
            F=m["faces"]
            require(F.shape==(2,1538,3) and F.dtype.kind in "iu" and F.min()>=0 and F.max()<778, "hand topology")
        if s["representation"]=="BLENDER":
            require(not s.get("contacts") or "V" in m, "native contact channels need evaluated skin")
            if "V" in m:
                v=m["V"]
                require(v.ndim==4 and v.shape[:2]==(n,2) and v.shape[2]>0 and v.shape[-1]==3
                        and np.isfinite(v[valid]).all(), "evaluated world skin")
        objects=self.objects
        require(len(objects)==len(s["objects"])>0 and len({o["root"] for o in objects.values()})==len(objects),
                "missing or duplicate object ID/root")
        refs=set()
        for k,o in objects.items():
            require(isinstance(k,str) and k.strip() and o["root"] and isinstance(o["static"], bool), "object identity")
            seen=set()
            parent=k
            while parent is not None:
                require(parent in objects and parent not in seen, "unknown parent or cycle at "+k)
                seen.add(parent)
                parent=objects[parent].get("parent")
            p=o["pose"]
            if p is None:
                require(o["static"] and self.legacy, "undeclared pose "+k)
                continue
            if o.get("shown"):
                shown=m[o["shown"]]
                require(shown.shape==(n,) and shown.dtype==bool, "object visibility "+k)
                if p["valid"] is not None:
                    require(not np.any(shown & ~m[p["valid"]]), "visible missing pose "+k)
            require(o["pose_space"]=="world", "non-world pose "+k)
            refs.add(p["rotation"])
            lead=() if o["static"] else (n,)
            if p["valid"] is not None:
                flag=m[p["valid"]]
                require(flag.shape==(n,) and flag.dtype==bool,"object validity "+k)
            require(m[p["rotation"]].shape==lead+(3,3) and m[p["translation"]].shape==lead+(3,),
                    "track shape "+k)
            x,ok=self.track(k)
            require(ok.any() and np.isfinite(x[ok]).all(),"no valid finite pose "+k)
            _proper(x[ok,:3,:3],k)
        for name in m:
            require(m[name].dtype.kind!="O", "unsafe object array "+name)
            if name.endswith("_R") and name[:-2]+"_T" in m and name not in refs:
                raise ValueError("undeclared pose pair "+name)
        require(t.get("title") and t.get("description") and t.get("goal",{}).get("verdict")
                in ("pass","fail","unknown","unscored"), "title, task description and goal verdict required")
        end=0
        for ph in t["phases"]:
            a,b=ph["start"],ph["end"]
            require(type(a)==type(b)==int and a==end+1 and a<=b<=n and ph["description"].strip(),
                    "phase gap, overlap or invalid description")
            end=b
        require(end==n,"uncovered timeline")
        for e in t["interactions"]:
            require(type(e["start"])==type(e["end"])==int and 1<=e["start"]<=e["end"]<=n
                    and e["hand"] in (*human["order"],None) and set(e["object_ids"])<=objects.keys()
                    and e["description"].strip(),"interaction bounds or identity")
        for row in s.get("pair_traces",[]):
            keys=[row["source"],*row["targets"]]
            require(len(keys)>1 and len(set(keys))==len(keys) and set(keys)<=objects.keys(),
                    "unknown or repeated surface pair")
            d=m[row["gap_mm"]]
            p=m[row["points_m"]]
            require(d.shape==(n,len(keys)-1) and p.shape==d.shape+(2,3),"surface pair dimensions")
            live=np.isfinite(d)
            require(np.isnan(d[~live]).all() and np.isnan(p[~live]).all() and np.isfinite(p[live]).all()
                    and (d[live]>=0).all(), "invalid or partial surface pair")
            require(np.allclose(np.linalg.norm(p[live][:,0]-p[live][:,1],axis=-1)*1000,
                                d[live],atol=.002,rtol=1e-5), "inconsistent surface pair distance")
            for j,k in enumerate(keys):
                needed=live.any(axis=1) if not j else live[:,j-1]
                o=objects[k]
                require(not np.any(needed & ~self.track(k)[1]), "pair measured without pose")
                if o.get("shown"):
                    require(not np.any(needed & ~m[o["shown"]]), "hidden surface pair")
            if "blend_sha256" in row and "hashes" in self.quality:
                require(row["blend_sha256"]==self.quality["hashes"]["scene.blend"],
                        "recompute surface pairs after editing Blender geometry or motion")
        for ch in s.get("contacts",[]):
            key=ch["prefix"]+"_"
            shape=(n,)+( () if "hand" in ch else (2,) )+(len(ch["regions"]),)
            require(m[ch["active"]].shape==shape and m[ch["active"]].dtype==bool,"contact mask")
            for name in ("part","vertex","gap_mm","surface_m"):
                require(m[key+name].shape==shape+((3,) if name=="surface_m" else ()),key+name)
            require(m[key+"vertex"].dtype.kind in "iu","skin vertex type")
            if key+"bary" in m:
                u=m[ch["active"]]
                b=m[key+"bary"][u]
                tri=m[key+"triangle_m"][u]
                require(b.shape==(int(u.sum()),3) and tri.shape==(int(u.sum()),3,3)
                        and np.all(b>=-1e-4) and np.allclose(b.sum(1),1.,atol=1e-5)
                        and np.allclose((b[:,:,None]*tri).sum(1),m[key+"surface_m"][u],atol=1e-6),
                        "stale barycentric correspondence")
            if "object_id" not in ch:
                require(m[key+"object"].shape==shape,"contact targets")
                require(set(m[key+"object"][m[ch["active"]]].tolist())<=objects.keys(),"unknown active contact target")
            else:
                require(ch["object_id"] in objects, "unknown contact object")
        return dict(frames=n, objects=len(objects), phases=len(t["phases"]),
                    interactions=len(t["interactions"]), contacts=sum(1 for _ in self.contacts()))


def mano_episode(*, source, motion, objects, task, fps, coordinates, scale,
                 contacts=(), quality=None, camera="Head camera", meshes=None,
                 flip_left_x=True):
    """Build a candidate from new site-authored data; no imported template needed.

    Callers own the geometry, modeling decisions and task checks. Only the final
    pose arrays need references. Extra per-task arrays and annotations survive.
    """
    return _episode("MANO",source,motion,objects,task,fps,coordinates,scale,contacts,quality,
                    camera,meshes,flat_hand_mean=True,left_shapedirs_x_flip=flip_left_x,
                    skin_vertices=778)


def blender_episode(*, source, motion, objects, task, fps, coordinates, scale,
                 contacts=(), quality=None, camera="Head camera", meshes=None):
    """Native Blender hands. Optional V caches the evaluated world-space skin.

    No conversion to a parametric rig. V is required for per-vertex contacts.
    """
    v=motion.get("V")
    require(v is None or v.ndim==4, "expected (T,2,N,3) skin")
    return _episode("BLENDER",source,motion,objects,task,fps,coordinates,scale,contacts,quality,
                    camera,meshes,animation="scene.blend",skin_vertices=v.shape[2] if v is not None else None)


def _episode(kind,source,motion,objects,task,fps,coordinates,scale,contacts,quality,camera,meshes,**extra):
    m=dict(motion)
    n=len(m["t_ns"])
    m.setdefault("frame",np.arange(1,n+1,dtype=np.int64))
    order=m["hands"].tolist()
    s=dict(schema=SCHEMA,source=dict(file=Path(source).name,sha256=sha(source)),
           length_unit="m",coordinates=coordinates,scale=scale,representation=kind,
           clock=dict(first_frame=1,frames=n,fps=float(fps),time="t_ns"),
           camera=dict(model="opencv_c2w",root=camera,intrinsics="K",extrinsics="C"),
           human=dict(type=kind,order=order,meshes=meshes or ["Hand."+h for h in order],**extra),
           objects=[dict({"static":False,"pose_space":"world","root":x["id"]},**x) for x in objects],
           contacts=list(contacts))
    t=dict(task,schema=SCHEMA)
    t.setdefault("interactions",[])
    t.setdefault("goal",{"verdict":"unscored"})
    ep=Episode(s,t,m,dict(quality or {}))
    ep.validate()
    return ep


def load(folder):
    """Read and verify an episode. Legacy adaptation never changes the input."""
    folder=Path(folder)
    s,t,q=(read(folder/(name+".json")) for name in ("scene","task","quality"))
    check_hashes(folder,q["hashes"])
    with np.load(folder/"motion.npz", allow_pickle=False) as data:
        m=dict(data)
    if "schema" not in s:
        from .legacy_episode import adapt
        ep=adapt(s,t,m,q)
    else:
        require(s["schema"]==SCHEMA and q["schema"]==SCHEMA,"unknown delivery version")
        require(t["source"]=={k:q["hashes"][k] for k in ("scene.blend","motion.npz")}
                and t["scene_sha256"]==q["hashes"]["scene.json"],"stale task binding")
        ep=Episode(s,t,m,q)
    ep.validate()
    return ep


@contextmanager
def _stage(parent):
    """Rename a complete sibling. Do not inherit a private Windows temp ACL."""
    root = parent / (".episode-" + uuid4().hex)
    # Python's 0700 temp directories on Windows grant the creating identity
    # access. The desktop user and the authoring sandbox can be different.
    # A normal sibling inherits the permissions of the selected destination.
    root.mkdir(mode=0o777 if os.name == "nt" else 0o700)
    try:
        yield root
    except BaseException:
        # Only files written by save, never recursively clean caller paths.
        if root.is_dir() and not root.is_symlink() and root.resolve().parent == parent.resolve():
            for name in (*CORE, "quality.json", "details.mp4"):
                (root/name).unlink(missing_ok=True)
            root.rmdir()
        raise


def save(dest, episode, *, blend, preview, details=None):
    """Write into a new directory. This records a candidate, never a visual pass."""
    dest=Path(dest).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with _stage(dest.parent) as root:
        for name,src in (("scene.blend",blend),("preview.mp4",preview),("details.mp4",details)):
            if name=="details.mp4" and src is None:
                continue
            require(Path(src).stat().st_size>0, "empty "+name)
            shutil.copyfile(src,root/name)
        np.savez_compressed(root/"motion.npz",**episode.motion)
        _dump(root/"scene.json",episode.scene)
        _dump(root/"task.json",dict(episode.task, scene_sha256=sha(root/"scene.json"),
              source={k:sha(root/k) for k in ("scene.blend","motion.npz")}))
        hashes={p.name:sha(p) for p in root.iterdir()}
        _dump(root/"quality.json",dict(episode.quality, schema=SCHEMA, hashes=hashes,
              status="development_candidate", reviewed=False))
        load(root)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        root.rename(dest)
    return dest
