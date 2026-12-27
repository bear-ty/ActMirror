"""Optional construction helpers injected into a Blender model script. Direct bpy also works."""
import math,numpy as np
def shell(n,r,h,col,inside='fdf8e9',t=.003,taper=.91):
    lathe(n,(0,0,0),[(r*taper,-h/2),(r,h/2),(r-t,h/2),(r*taper-t,-h/2+.005)],col)
    # Thin lip and cavity are real mesh geometry.
def tube(n,points,r,col,sides=10):
    pts=np.array(points,float);t=np.gradient(pts,axis=0);t/=np.linalg.norm(t,axis=1,keepdims=True)
    a=np.eye(3)[np.argmin(abs(t[0]))];v=[];f=[]
    for i,u in enumerate(t):
        b=np.cross(u,a);b/=np.linalg.norm(b);a=np.cross(b,u)
        for j in range(sides):
            angle=j*math.tau/sides
            v.append((pts[i]+r*(math.cos(angle)*a+math.sin(angle)*b)).tolist())
            if i:
                l=(i-1)*sides+j;m=(i-1)*sides+(j+1)%sides
                f.append((l,m,m+sides,l+sides))
    f.extend([list(range(sides-1,-1,-1)),list(range(len(v)-sides,len(v)))])
    part(n,v,f,col,soft=True)
def vessel(r,h,col,handle_col):
    shell('Wall',r,h,col)
    tube('Handle',[(r*.94+.036*math.sin(u),0,h*(.015+.31*math.cos(u))) for u in np.linspace(0,math.pi,21)],.006,handle_col)
    tube('Lip',[((r-.0015)*math.cos(i),(r-.0015)*math.sin(i),h/2) for i in np.linspace(0,2*math.pi,49)],.0016,'efd28a',6)
def desk(size=(1.05,.74),color='c99160',center=(0,0)):
    root('Table','01 Support',0)
    box('Surface',[*center,-.016],[*size,.032],color,.004)
def slab(n,x,y,z,w,l,h,col):
    box(n,[x,y,z],[w,l,h],col,.001)
