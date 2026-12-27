"""Optional Blender helper. Animate one physical axis even at fractional playback frames.
Coordinates in parent's local frame. A free point and axis define the moving assembly.
Both links use the same rest coordinates unless child_rest is supplied.
"""
def hinge_link(parent,child,point,axis,angle_rad,frames,child_rest=None,name='Hinge'):
    import bpy,math
    from mathutils import Vector,Matrix
    angle_rad=list(angle_rad);frames=list(frames)
    if not len(frames) or len(frames)!=len(angle_rad) or any(a>=b for a,b in zip(frames,frames[1:])):
        raise ValueError('Provide aligned angles and increasing frames')
    n=Vector(axis);origin=Vector(point)
    if n.length<1e-8 or not all(map(math.isfinite,[*angle_rad,*frames,*origin,*n])):
        raise ValueError('Nonfinite data or degenerate hinge')
    if child.animation_data or child.constraints:
        raise ValueError('Create a new unanimated root for the link')
    n.normalize()
    joint=bpy.data.objects.new(name,None)
    parent.users_collection[0].objects.link(joint)
    joint.parent=parent;joint.location=origin
    joint.empty_display_type='ARROWS';joint.empty_display_size=.025
    joint.rotation_mode='AXIS_ANGLE'
    joint.rotation_axis_angle=(float(angle_rad[0]),*n)
    joint.animation_data_create()
    joint.animation_data.action=bpy.data.actions.new(name+' | radians')
    c=joint.animation_data.action.fcurves.new('rotation_axis_angle',index=0)
    c.keyframe_points.add(len(frames))
    for f,a,k in zip(frames,angle_rad,c.keyframe_points):
        k.co=(float(f),float(a));k.interpolation='LINEAR'
    c.update()
    child.parent=joint;child.matrix_parent_inverse=Matrix.Identity(4)
    child.matrix_basis=Matrix.Translation(-origin)@(Matrix.Identity(4) if child_rest is None else Matrix(child_rest))
    joint['axis_parent']=list(n);joint['origin_parent']=list(origin)
    return joint
