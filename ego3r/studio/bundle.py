"""Portable post-review evidence for an immutable Episode. Offline reading needs only NumPy."""
from pathlib import Path, PureWindowsPath
import re
import shutil
import tempfile
import zipfile

from .delivery import load, read, require, sha, _dump
from .episode_audit import audit_episode
from .gate import judgement
from .measurement import reconcile,compare

SCHEMA = "ego3r.review/1"
DOCS = ("global.json", "review.json", "views.json", "interaction.json")


def _asset(root, rel):
    # A view can name nested local evidence. Never collect a workspace or follow links.
    require(isinstance(rel, str) and rel and "\\" not in rel and ":" not in rel
            and not PureWindowsPath(rel).drive, "bad evidence path")
    p = root
    for part in rel.split("/"):
        require(part not in ("", ".", "..") and part == part.rstrip(" ."),
                "unsafe evidence path " + rel)
        p = p / part
        require(not p.is_symlink(), "linked evidence " + rel)
    require(p.is_file() and p.resolve().is_relative_to(root.resolve()) and p.stat().st_size,
            "missing evidence " + rel)
    return p


def _evidence(e, hashes):
    """Keep only files actually cited. Verify attachments AND any linked movie."""
    require(e.is_dir() and not e.is_symlink(), "missing review evidence directory")
    files = {name: sha(_asset(e, name)) for name in DOCS}
    views = read(e / "views.json")
    linked = set()
    for key, info in views.get("videos", {}).items():
        name = key if key.endswith(".mp4") else key + ".mp4"
        if name not in ("preview.mp4", "details.mp4"):
            continue
        expected = info.get("sha256") if isinstance(info, dict) else info
        require(expected and expected == hashes.get(name), "stale movie " + name)
        linked.add(name)
    for row in views["observations"]:
        media, rel = row.get("media"), row.get("evidence")
        if media:
            require(media in linked, "missing reviewed movie digest " + media)
        if rel:
            require(Path(rel).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".mp4"),
                    "use an image or video observation")
            actual = sha(_asset(e, rel))
            require(actual == row.get("sha256"), "stale observation " + rel)
            files[rel] = actual
        require(rel or media, "observation needs an attachment or a bound movie")
    require(len(set(k.casefold() for k in files)) == len(files), "ambiguous evidence names")
    return files


def _decision(folder):
    result = judgement(folder / "review", folder)
    require(result["status"] == "reviewed",
            "review not complete: " + str(result["issues"] + result["missing"]))
    return result


def _summary(ep, result, review, purpose):
    cov = result["coverage"]
    limits = []
    for src in (review, ep.quality):
        for k in ("limitations", "remaining_assumptions"):
            items = src.get(k) or []
            for s in items if isinstance(items, list) else [items]:
                if s not in limits:
                    limits.append(s)
    return dict(status=result["status"], generation=ep.quality.get("status"),
                recommended_use=purpose, rationale=review["rationale"], limitations=limits,
                observed_frames={k:len(v) for k,v in cov["visual"]["observed"].items()},
                geometry_frames=cov["program"]["geometry_frames"],
                midpoints=cov["program"]["midpoints"], scope=result["scope"])


def _guide(ep, s, digest):
    lines = [ep.task["title"], "", "Extract the whole directory. Watch preview.mp4 and open scene.blend.",
             "Save edits to a copy. Review applies only to the supplied files.",
             "", "Reviewed for " + s["recommended_use"],
             "quality.json records candidate creation. See review/manifest.json for the attached decision.",
             "Review covers the reconstruction. Force, robot execution and real task success remain unverified.",
             "", "Decision", str(s["rationale"]), "", "Limitations"]
    lines += ["- " + str(x) for x in s["limitations"]] or ["See review/evidence/review.json."]
    lines += ["", "Frames observed per view, including thumbnails",
              ", ".join("%s %d" % row for row in sorted(s["observed_frames"].items())),
              "Geometry scan covered %d frames and %d midpoints." % (s["geometry_frames"],s["midpoints"]),
              "See review/evidence/{global,views,interaction}.json for sampling, images and judgments.",
              "Use the extracted folder in place of RESULT in the commands below.",
              "python -m ego3r.studio inspect RESULT",
              "python -m ego3r.studio.read_episode RESULT --contacts contacts.csv",
              "Watch the motion as well as checking file integrity.",
              "review/manifest.json SHA256 " + digest]
    return "\n".join(lines) + "\n"


# Match the exact guide shipped with older, already reviewed archives.
def _legacy_guide(ep, s, digest):
    lines = [ep.task["title"], "", "解压整个文件夹。先看 preview.mp4，再用 Blender 打开 scene.blend。",
             "空格播放，中键旋转。修改时请另存副本，原复核只对应本包内的文件。",
             "", "保存后已通过重建复核（reviewed）。建议用途为 " + s["recommended_use"],
             "quality.json 保留候选生成时的标记。当前结论见 review/manifest.json。",
             "本包保留审阅者的观察记录和工程回读结果。未认证真实受力、机器人执行或真实任务成功。",
             "", "复核意见", str(s["rationale"]), "", "已知局限"]
    lines += ["- " + str(x) for x in s["limitations"]] or ["未单列，请查看 review/evidence/review.json。"]
    lines += ["", "按视角实际观察帧数（可含缩略图）",
              "，".join("%s %d 帧" % row for row in sorted(s["observed_frames"].items())),
              "几何扫描覆盖 %d 帧，含 %d 个帧间中点。更多采样见 review/evidence/global.json。" % (s["geometry_frames"],s["midpoints"]),
              "逐项判断与图像见 review/evidence/views.json，交互判定见 review/evidence/interaction.json。",
              "使用 Studio 在解压后运行 python -m ego3r.studio inspect RESULT，RESULT 为此目录。",
              "读取运动和接触可运行 python read_episode.py RESULT --contacts contacts.csv",
              "检查会校验文件一致性和复核条件，不能代替重新观看。",
              "review/manifest.json SHA256 " + digest]
    return "\n".join(lines) + "\n"


def review_status(folder):
    """Recheck a distributed review offline. Bare candidates have no attached review.

    Integrity and reproducibility checks, not authentication of the reviewer.
    """
    folder = Path(folder)
    return _review_details(folder,load(folder))[0]


def _review_details(folder,ep):
    """Use the Episode just verified by load in this call. Never cache across edits."""
    r = folder / "review"
    if not r.exists() and not r.is_symlink():
        # An executor may supply ordinary playback notes with a bare Episode.
        # A package guide that refers to the review must still fail when stripped.
        note = folder / "READ_ME.txt"
        if note.exists() or note.is_symlink():
            text = _asset(folder, "READ_ME.txt").read_bytes().decode("utf-8-sig", "replace")
            text = text.casefold().replace("\\", "/")
            # Match the review directory and manifest name, not preview/ or a template suffix.
            link = re.search(r"(?<![\w.-])review/(?:evidence/|manifest\.json(?![\w-]|\.[\w-]))",
                             text, re.ASCII)
            require(not link and "保存后已通过重建复核" not in text
                    and "原复核只对应本包内的文件" not in text, "missing attached review")
            return dict(status="no_attached_review", generation=ep.quality.get("status"),
                        unverified_note="READ_ME.txt"),None
        return dict(status="no_attached_review", generation=ep.quality.get("status")),None
    require(r.is_dir() and not r.is_symlink(), "invalid review folder")
    # Older jobs may supply a standalone review/assessment.json. Reading
    # their motion stays possible, but no portable verdict can be inferred.
    if ((r / "assessment.json").is_file() and not (r / "manifest.json").exists()
            and not (r / "manifest.json").is_symlink()
            and not (r / "evidence").exists() and not (folder / "READ_ME.txt").exists()):
        return dict(status="unverified_legacy_review", generation=ep.quality.get("status")),None
    manifest = read(_asset(r, "manifest.json"))
    require(manifest.get("schema") == SCHEMA, "unknown review version")
    require(manifest["quality_sha256"] == sha(_asset(folder, "quality.json")),
            "changed generation record")
    files = _evidence(r / "evidence", ep.quality["hashes"])
    require(manifest["evidence"] == files, "review files changed")
    if "measurement" in manifest:
        compare(read(r/"evidence/global.json"),manifest["measurement"],folder)
    result = _decision(folder)
    require(result == manifest["decision"], "recheck disagrees with stored review")
    require(manifest["blender"]["frames"] == ep.n and manifest["blender"]["edit"]["frames"],
            "no archived Blender replay")
    purpose = manifest["recommended_use"]
    s = _summary(ep, result, read(r / "evidence/review.json"), purpose)
    require(s == manifest["summary"] and _asset(folder,"READ_ME.txt").read_bytes()
            in {fn(ep,s,sha(r/"manifest.json")).encode("utf8") for fn in (_guide, _legacy_guide)},
            "review summary changed")
    return s,result


def pack(work, folder, dest, recommended_use):
    """Create a new user ZIP. Preserve candidate bytes. Rerun the actual Blender audit."""
    w, folder, dest = map(Path, (work, folder, dest))
    require(dest.suffix.lower() == ".zip" and recommended_use.strip(), "supply a zip and intended use")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    ep = load(folder)
    require(not ep.legacy, "normalize and review legacy scenes first")
    require(not ep.quality.get("unresolved"), "resolve or explicitly reassess candidate issues first")
    evidence = _evidence(w / "evidence", ep.quality["hashes"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "episode"
        r = stage / "review"
        e = r / "evidence"
        e.mkdir(parents=True)
        for name in [*ep.quality["hashes"], "quality.json"]:
            shutil.copyfile(_asset(folder,name), stage/name)
        for name in evidence:
            (e/name).parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(_asset(w/"evidence", name), e/name)
        decision = _decision(stage)
        blender = audit_episode(stage.resolve(), w.resolve())
        measurement=reconcile(w,stage,global_path=e/"global.json")
        summary = _summary(ep,decision,read(e/"review.json"),recommended_use)
        _dump(r/"manifest.json", dict(schema=SCHEMA, recommended_use=recommended_use,
              quality_sha256=sha(stage/"quality.json"), evidence=evidence,
              decision=decision, blender=blender, measurement=measurement, summary=summary))
        (stage/"READ_ME.txt").write_bytes(_guide(ep,summary,sha(r/"manifest.json")).encode("utf8"))
        review_status(stage)
        packed = Path(temp)/"packed.zip"
        with zipfile.ZipFile(packed, "x", compression=zipfile.ZIP_DEFLATED) as z:
            for file in sorted(stage.rglob("*")):
                if file.is_file():
                    z.write(file, file.relative_to(stage).as_posix())
        with packed.open("rb") as src, dest.open("xb") as target:
            shutil.copyfileobj(src,target)
    return summary
