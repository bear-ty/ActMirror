"""Check for transient contacts between keys on the evaluated Blender mesh."""
import bpy,numpy as np,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blend_geometry import init,mesh,mat,tree,local
folder,output=map(Path,sys.argv[-2:]);sc,rigid,hands,data=init(folder/'scene.blend')
T=sc.frame_end;names=list(rigid);sweep=np.zeros((T-1,2,len(names)),dtype='i4')
show=np.zeros((T-1,2),bool);hand_pair=np.zeros(T-1,dtype='i4')
for j in range(T-1):
    sc.frame_set(j+1,subframe=.5)
    dg=bpy.context.evaluated_depsgraph_get()
    hv={}
    for h,ob in enumerate(hands):
        if ob.hide_render:continue
        v,f=mesh(ob,dg);hv[h]=(v,f);show[j,h]=True
        for k,s in enumerate(names):
            root=sc.objects[s]
            if root.hide_render:continue
            b,lo,hi,parts=rigid[s]
            if not any(not child.hide_render for child in parts):continue
            q=local(v,mat(root))
            if (q.max(0)<lo).any() or (q.min(0)>hi).any():continue
            sweep[j,h,k]=len(tree(q,f).overlap(b))
    if len(hv)==2:hand_pair[j]=len(tree(*hv[0]).overlap(tree(*hv[1])))
np.savez_compressed(str(output),sweep=sweep,shown=show,names=names,hands=hand_pair)
