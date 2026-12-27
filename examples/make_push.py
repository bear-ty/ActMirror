"""Optional regeneration of the original, synthetic push example. No input assets."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

W, H, N, FPS = 576, 360, 36, 18
FIRST, LAST = 9, 27
TRAVEL = .080


def ease(x):
    t = min(1., max(0., x))
    return t * t * (3 - 2 * t)


def build(folder):
    """Called inside a clean Blender process. All dimensions are metres."""
    import bpy
    from mathutils import Vector
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'
    sc.frame_start, sc.frame_end = 1, N
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.fps = FPS
    sc.render.resolution_percentage = 100
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = 12
    sc.cycles.max_bounces = 3
    sc.render.image_settings.file_format = 'PNG'
    sc.render.filepath = '//frames/'
    sc.world = bpy.data.worlds.new('Studio')
    sc.world.use_nodes = True
    sc.world.node_tree.nodes.get('Background').inputs['Color'].default_value = (.55, .62, .72, 1)

    def material(name, rgb, metallic=0):
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*rgb, 1)
        mat.use_nodes = True
        shader = mat.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Base Color'].default_value = mat.diffuse_color
        shader.inputs['Metallic'].default_value = metallic
        shader.inputs['Roughness'].default_value = .38
        return mat

    cream = material('Limestone', (.70, .65, .53))
    ink = material('Blue graphite', (.028, .068, .095), .28)
    brass = material('Satin brass', (.88, .46, .08), .42)
    red = material('Vermilion', (.94, .115, .025))
    teal = material('Deep teal glove', (.018, .19, .225))

    def box(name, center, size, mat, edge, parent=None):
        bpy.ops.mesh.primitive_cube_add(size=1)
        obj = bpy.context.object
        obj.name, obj.dimensions = name, size
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        obj.parent, obj.location = parent, center
        obj.data.materials.append(mat)
        bevel = obj.modifiers.new('Edge radius', 'BEVEL')
        bevel.width, bevel.segments = edge, 4
        return obj

    table = box('Table', (0, 0, -.02), (1.4, 1.4, .04), cream, .009)
    base = box('Rail', (0, .039, .003), (.126, .162, .006), ink, .002)
    for s in (-1, 1):
        box('Guide', (.046*s, 0, .008), (.010, .162, .010), brass, .0015, base)
        for i in range(9):
            box('Graduation', (s*.057, i*.01-.039, .0031),
                (.008 if i % 4 == 0 else .004, .001, .0002), cream, .00008, base)
    box('Stop', (0, .071, .011), (.082, .012, .016), brass, .001, base)
    slider = box('Slider', (0, 0, .026), (.080, .048, .040), red, .0035)
    box('Index mark', (0, 0, .0201), (.064, .0025, .0002), cream, .00009, slider)

    # A stylised glove constructed from elliptical cross-sections. The fingertip
    # is a real mesh vertex. This example deliberately needs no MANO files.
    verts, faces = [], []

    def tube(sections):
        rings, count = [], 16
        for x,y,z,rx,rz in sections:
            ring = []
            for k in range(count if rx else 1):
                a = 2 * math.pi * k / count
                ring.append(len(verts))
                verts.append((x+rx*math.cos(a), y, z+rz*math.sin(a)))
            rings.append(ring)
        for a,b in zip(rings, rings[1:]):
            for k in range(count):
                quad = (a[k%len(a)], b[k%len(b)], b[(k+1)%len(b)], a[(k+1)%len(a)])
                faces.append(tuple(dict.fromkeys(quad)))

    tube([(0,-.24,0,0,0),(0,-.239,0,.038,.022),(0,-.045,0,.032,.019),
          (0,.008,0,.032,.018),(0,.042,.003,.044,.020),
          (0,.078,.004,.042,.016),(0,.089,.004,.035,.012),(0,.094,.004,0,0)])
    tube([(0,-.055,0,0,0),(0,-.054,0,.035,.022),(0,-.015,0,.034,.021),
          (0,-.014,0,0,0)])
    tube([(0,-.025,0,0,0),(0,-.024,0,.0345,.0215),(0,-.022,0,.0345,.0215),
          (0,-.021,0,0,0)])
    tube([(-.019,.007,0,0,0),(-.033,.032,0,.015,.014),(-.050,.057,-.003,.011,.012),
          (-.054,.072,-.004,.010,.010),(-.053,.078,-.004,.008,.007),(-.052,.082,-.003,0,0)])
    for x, length in [(-.007,.124),(.014,.119),(.033,.108)]:
        tube([(x,.060,0,0,0),(x,.073,.003,.011,.014),(x,.089,.003,.010,.012),
              (x,length-.013,-.003,.009,.012),(x,length-.005,-.007,.008,.010),
              (x,length-.001,-.008,.005,.006),(x,length,-.008,0,0)])
    tube([(-.025,.059,0,0,0),(-.027,.073,.003,.012,.014),
                (-.028,.090,.003,.010,.012),(-.028,.126,-.005,.009,.010),
                (-.028,.15,-.011,.0085,.009),(-.028,.164,-.012,.008,.008),
                (-.028,.168,-.012,.006,.006),(-.028,.170,-.012,0,0)])
    mesh = bpy.data.meshes.new('Proxy')
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for mat in (teal, ink, brass):
        mesh.materials.append(mat)
    hand = bpy.data.objects.new('Hand.R', mesh)
    sc.collection.objects.link(hand)
    # Fuse the sections before storing the skin. Otherwise seams between
    # the fingers and palm read as self-crossings in a triangle sweep.
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = hand
    hand.select_set(True)
    mesh.remesh_voxel_size = .0045
    bpy.ops.object.voxel_remesh()
    for kind in ('SMOOTH','DECIMATE'):
        mod = hand.modifiers.new(kind,kind)
        if kind == 'SMOOTH':
            mod.iterations, mod.factor = 3, .55
        else:
            mod.ratio = .32
        bpy.ops.object.modifier_apply(modifier=mod.name)
    mesh = hand.data
    tip = max(range(len(mesh.vertices)), key=lambda i: mesh.vertices[i].co.y)
    shift = Vector((-.028,.170,-.012)) - mesh.vertices[tip].co
    for vertex in mesh.vertices:
        vertex.co += shift
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
        y = poly.center.y
        poly.material_index = 2 if -.026 < y < -.022 else int(-.055 < y < -.014)
    verts = [list(v.co) for v in mesh.vertices]
    # The optional mesh scanner reads both topology slots before visibility.
    # The absent side shares geometry only and is always hidden and invalid.
    left = bpy.data.objects.new('Hand.L', mesh)
    sc.collection.objects.link(left)
    left.hide_render = left.hide_viewport = True

    def aim(o, at):
        o.rotation_euler = (Vector(at) - o.location).to_track_quat('-Z', 'Y').to_euler()

    bpy.ops.object.camera_add(location=(-.245,-.285,.435))
    cam = bpy.context.object
    sc.camera = cam
    cam.name = 'Camera'
    aim(cam, (.006,-.041,0))
    cam.data.lens, cam.data.sensor_width, cam.data.sensor_fit = 39, 36, 'HORIZONTAL'
    cam.data.clip_start = .015
    for loc, power, size in [((-.35,.17,.58), 9., .55), ((.32,-.2,.4), 4., .34)]:
        bpy.ops.object.light_add(type='AREA', location=loc)
        lamp = bpy.context.object
        lamp.data.energy, lamp.data.size = power, size
        aim(lamp, (0,0,0))
    bpy.context.view_layer.update()
    values = []
    for f in range(1,N+1):
        y = TRAVEL * ease((f-FIRST)/(LAST-FIRST))
        gap = .055 * (1-ease((f-1)/(FIRST-1))) + .064 * ease((f-LAST)/(N-LAST))
        slider.location = (0, y, .026)
        hand.location = (.028, y-.194-gap, .038+.12*gap)
        for ob in (hand, slider):
            ob.keyframe_insert(data_path='location', frame=f)
        values.append((list(hand.location),list(slider.location)))
    for ob in (hand,slider):
        for curve in ob.animation_data.action.fcurves:
            for key in curve.keyframe_points:
                key.interpolation = 'LINEAR'
    sc.frame_set(1)
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = slider
    slider.select_set(True)
    for area in bpy.context.screen.areas if bpy.context.screen else []:
        if area.type == 'VIEW_3D':
            space = area.spaces.active
            space.region_3d.view_perspective = 'CAMERA'
            space.overlay.show_overlays = False
            space.shading.color_type = 'MATERIAL'
    np.savez(str(folder/'raw.npz'), path=values, tip=tip, verts=verts,
             rail_T=list(base.location), table_T=list(table.location),
             camera=np.array(cam.matrix_world) @ np.diag([1,-1,-1,1]))
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == 'FILE_BROWSER' and space.params:
                    space.params.directory = b'//'
    bpy.ops.wm.save_as_mainfile(filepath=str(folder/'scene.blend'), copy=True, compress=False)
    sc.render.filepath = str(folder/'take-')
    bpy.ops.render.render(animation=True)


def export(dest):
    import cv2
    from ego3r.studio import delivery, view_grid
    from ego3r.studio.episode_audit import blender
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        subprocess.run([blender(), '-b','--factory-startup','--disable-autoexec','-t','4',
                        '--python-exit-code','10','-P',str(Path(__file__).resolve()),'--',tmp],
                       cwd=tmp, env={**os.environ, 'PYTHONPATH':'', 'HOME':'.', 'USERPROFILE':'.',
                                    'XDG_CONFIG_HOME':'./.config', 'XDG_CACHE_HOME':'./.cache'}, check=True)
        with np.load(d/'raw.npz', allow_pickle=False) as arrays:
            raw = dict(arrays)
        preview = d/'preview.mp4'
        images = (cv2.imread(str(d/f'take-{f:04d}.png')) for f in range(1,N+1))
        view_grid.encode(preview, images, FPS, backend='pyav')
        blend = d/'scene.blend'
        # Blender may embed the absolute save name in the FileGlobal record.
        # Limit the change to this asset-free example and keep field width.
        blob = blend.read_bytes()
        literal = os.fsencode(blend)
        if blob.count(literal) == 1:
            blend.write_bytes(blob.replace(literal, b'scene.blend'.ljust(len(literal), b'\0')))
        hand, slide = raw['path'].transpose(1,0,2)
        valid = np.tile([True,False], (N,1))
        palm = np.tile(np.eye(4), (N,2,1,1))
        palm[:,0,:3,:3] = np.diag([-1,1,-1])
        palm[:,0,:3,3] = hand
        skin = np.zeros((N,2,len(raw['verts']),3), dtype='f')
        skin[:,0] = raw['verts'] + hand[:,None,:]
        f = np.arange(1,N+1)
        K = [[39/36*W,0,W/2],[0,39/36*W,H/2],[0,0,1]]
        m = dict(t_ns=np.rint((f-1)*1e9/FPS).astype('int64'), source_wh=np.array([W,H]),
                 hands=np.array(['R','L']), valid=valid, V=skin, palm_world=palm, palm_valid=valid,
                 C=np.tile(raw['camera'], (N,1,1)), K=np.tile(K, (N,1,1)),
                 slide_R=np.tile(np.eye(3),(N,1,1)), slide_T=slide, rail_R=np.eye(3),
                 rail_T=raw['rail_T'],table_R=np.eye(3),table_T=raw['table_T'],
                 touch=((f>=FIRST)&(f<=LAST))[:,None], pad_vertex=np.full((N,1), int(raw['tip'])),
                 pad_surface_m=np.tile([0.,-.024,0.], (N,1,1)),
                 pad_gap_mm=np.zeros((N,1)), pad_part=np.full((N,1),'Slider'))
        task = dict(title='Push the slider to the stop',
                    description='An authored right glove moves a slider along a guide and withdraws.',
                    phases=[dict(start=a,end=b,description=text) for a,b,text in
                            [(1,FIRST-1,'Approach'),(FIRST,LAST,'Push'),(LAST+1,N,'Withdraw')]],
                    interactions=[dict(start=FIRST,end=LAST,hand='R',object_ids=['slider','rail'],
                                       description='The fingertip moves the slider 80 mm along the rail.')])
        ep = delivery.blender_episode(
            source=preview, motion=m, fps=FPS, camera='Camera',
            objects=[dict(id=k, root=k.title(), static=k!='slider',pose=delivery.pose_fields(p))
                     for k,p in [('slider','slide'),('rail','rail'),('table','table')]],
            coordinates='World Z up, Y along rail. Wrist origin at cuff, local Y distal and Z palm-facing.',
            scale='Authored dimensions in metres', task=task,
            contacts=[dict(prefix='pad',active='touch',hand='R',object_id='slider',regions=['index'],
                           interpretation='Authored tip location on the slider. No force measurement.')],
            quality=dict(synthetic=True, limitations=['Illustrative rigid glove. No MANO, video fit or dynamics.',
                         'The generated preview is the source reference. No external footage.',
                         'Exact tip contact may trigger triangle overlap reports at floating-point precision.']))
        delivery.save(dest,ep,blend=blend,preview=preview)


if __name__ == '__main__':
    if 'bpy' in sys.modules and '--' in sys.argv:
        build(Path(sys.argv[-1]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('dest', type=Path)
        export(parser.parse_args().dest)

