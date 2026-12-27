"""Render saved cameras. Blender -b -Y -P blend_views.py -- FILE OUT View,Other 50 saved [1 30 50]"""
from pathlib import Path
import sys
import time


def render(file,out,views,scale=50,engine="saved",frames=None):
    """Sample one or more camera objects into a new evidence folder, without saving edits."""
    import bpy
    out=Path(out).resolve()
    if out.exists():raise FileExistsError("select fresh output for each saved version")
    bpy.ops.wm.open_mainfile(filepath=str(Path(file).resolve()),load_ui=False,use_scripts=False)
    s=bpy.context.scene
    if engine=="eevee":s.render.engine="BLENDER_EEVEE"
    elif engine=="fast":s.render.engine="BLENDER_WORKBENCH"
    elif engine!="saved":raise ValueError(engine)
    if not 1<=int(scale)<=100:raise ValueError("resolution percentage")
    frames=list(map(int,frames)) if frames else list(range(s.frame_start,s.frame_end+1))
    if not frames or min(frames)<s.frame_start or max(frames)>s.frame_end:
        raise ValueError("frame outside scene")
    names=views.split(",") if isinstance(views,str) else list(views)
    if not names or len(set(names))!=len(names):raise ValueError("select distinct cameras")
    for view in names:
        if not view or any(c in view for c in "/\\:") or (out/view).resolve().parent!=out:
            raise ValueError("select a camera with a file-safe name")
        if s.objects[view].type!="CAMERA":raise ValueError("not a camera: "+view)
    s.render.image_settings.file_format='JPEG'
    s.render.image_settings.quality=96
    s.render.resolution_percentage=int(scale)
    s.display.render_aa='FXAA'
    out.mkdir(parents=True)
    tic=time.time()
    for view in names:
        dst=out/view
        dst.mkdir()
        for frame in frames:
            s.frame_set(frame)
            s.camera=s.objects[view]
            s.render.filepath=str(dst/('%04d.jpg'%frame))
            bpy.ops.render.render(write_still=True)
        print('view',view,round(time.time()-tic,3),flush=True)


if __name__=="__main__":
    file,out,views,scale,engine,*frames=sys.argv[sys.argv.index('--')+1:]
    render(file,out,views,scale,engine,frames)
