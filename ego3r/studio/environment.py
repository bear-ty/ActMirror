"""Lightweight, offline resource checks and discovery. No model is loaded."""
import ast
import importlib.util
import os
from pathlib import Path
import platform
import shutil
import sys


TOPICS = {
    'wrist palm rotation depth 手腕 掌面 转腕 腕深': 'wrist wrist_fit wrist_surface rotation_motion fah_fit',
    'finger grasp support handover 接触 手指 抓持 换手 承托': 'pad_contact opposed_sheet support_bridge skin_contacts surface_witness wrist_surface',
    'collision penetration 穿模 薄壁 碰撞': 'separation triangle_box triangle_cylinder shell_witness mesh_replay measurement',
    'occlusion tracking 遮挡 跟踪 补全 光流': 'patch_flow temporal_fit transport relative fah_video wilor_video',
    'button switch 按键 按钮 按压': 'plunger pad_contact',
    'articulated hinge joint 铰链 关节 开合': 'articulated hinge_trace blender_hinge aperture',
    'audit review evidence 审核 复核 证据': 'measurement gate coverage episode_screen bundle',
    'texture appearance scene 纹理 场景': 'blend_assets surface_fusion surface_transfer printed_plane',
}

def _matching(query):
    from ._guides import GUIDES
    words=query.casefold().split()
    for title,tags,modules,*notes in GUIDES:
        haystack=' '.join((title,tags,modules)).casefold()
        if all(word in haystack for word in words):
            yield title,modules.split(),notes


def guide(query=""):
    """Short use examples for recurring problems. The full AST index stays open."""
    rows=list(_matching(query))
    if not query.strip():
        return dict(topics=[name for name,_,_ in rows])
    if not rows:
        return dict(guides=[],tools=discover(query))
    return dict(guides=[dict(topic=name,modules=modules,when=when,example=code,limits=limits,
                             see='.agents/skills/ego3r-reconstruct/references/'+ref)
                        for name,modules,(when,code,limits,ref) in rows[:3]])


def discover(query=""):
    """List public entry points without importing bpy, Torch or the experts."""
    rows=[]
    suggested={mod for _,modules,_ in _matching(query) for mod in modules} if query.strip() else set()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        if path.name.startswith(("_","test_")):
            continue
        node=ast.parse(path.read_text(encoding="utf8"))
        desc=(ast.get_docstring(node) or "").split("\n")[0]
        api=[n.name for n in node.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))
             and not n.name.startswith("_")]
        tags=[t for t,mods in TOPICS.items() if path.stem in mods.split()]
        haystack=" ".join([path.stem,desc,*api,*tags]).casefold()
        if path.stem in suggested or all(word.casefold() in haystack for word in query.split()):
            rows.append(dict(module=path.stem,purpose=desc,api=api))
    rows.sort(key=lambda row:row['module'] not in suggested)
    return rows


def doctor():
    mods={name:importlib.util.find_spec(name) is not None
          for name in ("numpy","scipy","cv2","av","torch","smplx","fah","wilor_mini")}
    resources={}
    for var,suffixes in {
            "EGO_MANO":["MANO_LEFT.pkl","MANO_RIGHT.pkl"],
            "EGO_FAH":["shared/detector.pt","shared/mesh_fitter.pt",
                       "shared/video_refiner.pt","fah/config.json","fah/model.pt","fah/contact.pt","fah/contact_video.pt"],
            "EGO_SAM3D":["model_config.yaml","assets/mhr_model.pt"],
            "EGO_WILOR":["pretrained_models/wilor_final.ckpt"]}.items():
        root=os.getenv(var)
        resources[var]=[p for p in suffixes if not root or not (Path(root)/p).is_file() or not (Path(root)/p).stat().st_size]
    if not os.getenv("EGO_MANO") or not (Path(os.environ["EGO_MANO"])/"mano_mean_params.npz").is_file():
        resources["EGO_WILOR"].append("EGO_MANO/mano_mean_params.npz")
    if mods["numpy"]:
        from .episode_audit import blender
        exe=blender()
    else:
        exe=os.getenv("EGO_BLENDER","blender")
    available=shutil.which(exe)
    fah=Path(os.environ["EGO_FAH"]) if os.getenv("EGO_FAH") else None
    small=bool(fah and all((fah/'fah-s'/k).is_file() for k in
                           ('config.json','model.pt','contact.pt','contact_video.pt')))
    from . import __version__
    return dict(version=__version__,package=str(Path(__file__).resolve().parent),
                python=platform.python_version(),interpreter=sys.executable,modules=mods,
                default_hand_model="fah (FAH-L)", fah_large_files=not resources["EGO_FAH"],
                optional_small_files=small, blender=available,ffmpeg=shutil.which("ffmpeg"),
                optional_missing_files=resources, core_read=mods["numpy"],
                structural_replay=bool(available and mods["numpy"]),
                scope="Discovery only. File presence does not verify model, CUDA or Blender compatibility.")
