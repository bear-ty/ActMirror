"""Small optional Blender building blocks. Import with Blender Python.

Object origins, vertices, thicknesses and radii in mm. Scene units in m.
Use regular bpy objects, replace/edit them freely. No global reset or operators.
"""
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix


def packed(path):
    image=bpy.data.images.load(str(Path(path).resolve()),check_existing=False)
    image.pack()
    image.filepath_raw='//'+Path(path).name
    return image


def material(name,color,texture=None,roughness=.56,metallic=0.):
    m=bpy.data.materials.new(name)
    rgb=np.float64([int(color[i:i+2],16) for i in (0,2,4)])/255
    m.diffuse_color=tuple(np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4))+(1.,)
    m.use_nodes=True
    t=m.node_tree
    bs=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED')
    bs.inputs['Base Color'].default_value=m.diffuse_color
    bs.inputs['Roughness'].default_value=roughness
    bs.inputs['Metallic'].default_value=metallic
    if texture:
        x=t.nodes.new('ShaderNodeTexImage')
        x.image=packed(texture)
        x.location=(-390,220)
        t.nodes.active=x
        t.links.new(x.outputs['Color'],bs.inputs['Base Color'])
    return m


def bevel(o,radius,segments=3):
    q=o.modifiers.new('Edge radius','BEVEL')
    q.limit_method='ANGLE'
    q.width=radius*.001
    q.segments=segments
    q.harden_normals=True
    if hasattr(o.data,'use_auto_smooth'):
        o.data.use_auto_smooth=True
    return o


class Parts:
    def __init__(self,collection):
        if isinstance(collection,str):
            collection=bpy.data.collections.new(collection)
            bpy.context.scene.collection.children.link(collection)
        self.collection=collection

    def link(self,name,data,parent=None,col=None):
        ob=bpy.data.objects.new(name,data)
        (col or self.collection).objects.link(ob)
        ob.parent=parent
        if data is None:ob.empty_display_size=.024
        return ob

    def root(self,name,origin=(0,0,0),R=None,parent=None):
        node=self.link(name,None,parent)
        node.location=np.asarray(origin)*.001
        if R is not None:node.rotation_euler=Matrix(np.asarray(R).tolist()).to_euler()
        return node

    def mesh(self,name,v,f,m,parent=None,smooth=False,col=None):
        a=bpy.data.meshes.new(name);a.from_pydata((np.asarray(v)*.001).tolist(),[],list(f))
        a.materials.append(m)
        if smooth:
            for p in a.polygons:p.use_smooth=True
        a.update()
        return self.link(name,a,parent,col)
    def box(self,name,center,wh,m,parent,top=None,col=None):
        p=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
        fs=[[0,3,2,1],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7]]
        o=self.mesh(name,p*wh*.5+center,fs,m,parent,False,col)
        if top:
            o.data.materials.append(top);o.data.polygons[-1].material_index=1
        uv=o.data.uv_layers.new()
        for i,l in enumerate(uv.data):l.uv=[(0,0),(1,0),(1,1),(0,1)][i%4]
        return o
    def tube(self,name,points,r,m,parent,n=10,closed=False):
        path=np.float64(points);t=np.roll(path,-1,0)-np.roll(path,1,0)
        if not closed:t[0]=path[1]-path[0];t[-1]=path[-1]-path[-2]
        if (np.linalg.norm(t,axis=1)<1.e-10).any():raise ValueError("degenerate tube path")
        t/=np.linalg.norm(t,axis=1,keepdims=True)
        u=np.eye(3)[np.argmin(np.abs(t[0]))]
        v=[];fs=[]
        for i,w in enumerate(t):
            if abs(u.dot(w))>.99999:u=np.eye(3)[np.argmin(np.abs(w))]
            u=u-u.dot(w)*w;u/=np.linalg.norm(u);b=np.cross(w,u)
            for j,z in enumerate(np.arange(n)*2*np.pi/n):
                v.append(path[i]+r*(u*np.cos(z)+b*np.sin(z)))
                if i<len(path)-1 or closed:
                    a=i*n+j;c=i*n+(j+1)%n
                    fs.append([a,c,(c+n)%(len(path)*n),(a+n)%(len(path)*n)])
        if not closed:fs.extend([list(range(n-1,-1,-1)),list(range(len(v)-n,len(v)))])
        return self.mesh(name,v,fs,m,parent,True)
    def lathe(self,name,profile,m,parent,origin=(0,0,0),n=48,loop=False,smooth=True):
        v=[];fs=[]
        for i,(r,z) in enumerate(profile):
            for j,a in enumerate(np.arange(n)*2*np.pi/n):
                v.append([r*np.cos(a),r*np.sin(a),z])
                if i>0:
                    p=(i-1)*n+j;q=(i-1)*n+(j+1)%n
                    fs.append([p,q,q+n,p+n])
        if loop:
            for j in range(n):
                a=len(v)-n+j;b=len(v)-n+(j+1)%n
                fs.append([a,b,(j+1)%n,j])
        else:fs.extend([list(range(n-1,-1,-1)),list(range(len(v)-n,len(v)))])
        return self.mesh(name,np.array(v)+origin,fs,m,parent,smooth)
