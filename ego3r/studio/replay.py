"""Render selected source indices from an existing Blender delivery on a trusted machine."""
import sys,bpy,json,time
from pathlib import Path
folder,out,ids=sys.argv[-3:];out=Path(out);out.mkdir(exist_ok=True,parents=True)
bpy.ops.wm.open_mainfile(filepath=str(Path(folder).resolve()/'scene.blend'),load_ui=False,use_scripts=False)
s=bpy.context.scene;s.render.engine='BLENDER_WORKBENCH';s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB'
manifest=Path(folder)/"scene.json"
meta=json.loads(manifest.read_text(encoding="utf8")) if manifest.exists() else {}
versioned=meta.get("schema")=="ego3r.episode/1"
if versioned:
    # Respect the authoring camera and aspect ratio. Active camera may be a side shot.
    s.camera=s.objects[meta["camera"]["root"]]
    if out.name=="side":
        alt=next((s.objects.get(name) for name in ("Outside","Side","Back")
                  if s.objects.get(name) and s.objects[name].type=="CAMERA" and s.objects[name]!=s.camera),None)
        if alt:s.camera=alt
    s.render.resolution_percentage=max(1,min(100,round(72000/s.render.resolution_x)))
else:
    s.render.image_settings.compression=8;s.render.resolution_x=s.render.resolution_y=512;s.render.resolution_percentage=100
    q=s.display.shading;q.light='STUDIO';q.color_type='MATERIAL';q.show_shadows=True;q.show_cavity=True;q.cavity_type='WORLD'
    q.show_object_outline=False;q.show_specular_highlight=True;q.background_type='WORLD'
    s.display.render_aa='FXAA';s.view_settings.exposure=.3;s.world.color=(.16,.195,.23)
if out.name=='side' and (not versioned or not alt):
    from mathutils import Vector
    import numpy as np
    with np.load(str(Path(folder)/'motion.npz')) as z:
        tracks=[z[k][z[k[:-2]+'_show']] for k in z.files if k.endswith('_T') and k[:-2]+'_show' in z.files]
        if versioned:
            for o in meta["objects"]:
                if o["static"]:continue
                p=o["pose"];x=z[p["translation"]]
                tracks.append(x if not p["valid"] else x[z[p["valid"]]])
        points=np.concatenate(tracks+[z['J'][z['valid' if versioned else 'mask']].mean(1)])
        lo,hi=np.percentile(points,[2,98],axis=0)
        mid=(hi+lo)*.5;span=max(.72,float(np.linalg.norm(hi-lo))*1.32+.19)
    camera=s.camera.copy();camera.animation_data_clear();camera.data=s.camera.data.copy();camera.data.animation_data_clear()
    s.collection.objects.link(camera);camera.data.type='ORTHO';camera.data.ortho_scale=span
    camera.location=Vector(mid)+Vector((1.2,-.84,.61));camera.rotation_mode='QUATERNION'
    camera.rotation_quaternion=(Vector(mid)-camera.location).to_track_quat('-Z','Y');s.camera=camera
    s.render.resolution_x=s.render.resolution_y=328
if ids.startswith('stride='):chosen=list(range(0,s.frame_end,int(ids[7:])))
else:chosen=json.loads(ids)
for j in chosen:
    assert 0<=j<s.frame_end
    dest=out/('%05d.png'%j)
    if dest.exists() and not versioned:continue
    s.frame_set(j+1);s.render.filepath=str(dest.resolve());bpy.ops.render.render(write_still=True)
