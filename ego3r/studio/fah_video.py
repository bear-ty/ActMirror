"""Optional FAH video observations for an agent's own fit.

One row per returned detection, including multiple same-side tracks; frame_ptr
retains empty frames. Coordinates are OpenCV camera metres and image pixels.
Neither fitted vertices nor probabilities are replayable MANO parameters,
a hand-object assignment, or a certificate of contact.
"""
from pathlib import Path
import argparse
import os
import numpy as np

def observe(model,frames,parameters=False):
    """Yield (zero-based frame, raw hands) for (BGR, K or None) inputs in order."""
    model.reset()
    for t,(image,K) in enumerate(frames):
        if parameters:
            # Request the parameter-emitting path but cold-start each fit.
            # FAH's video tracker and temporal refiner continue uninterrupted.
            impl=getattr(model,'method',None)
            if hasattr(impl,'_fit_prev'):impl._fit_prev={}
        hands=model(image,K)
        if parameters:
            from .fah_fit import capture
            capture(model,hands)
        yield t,hands

def fields(detections,parameters=False):
    """Normalize the FAH video + MANO + contact API. Keep raw predictions separate."""
    dims=dict(joints2d=(21,2),joints3d=(21,3),bbox=(4,),verts3d=(778,3),
              contact=(778,),contact_video=(778,),contact_score_video=(),score=(),
              contact_score=(),contact_fingers=(6,))
    values={k:[] for k in dims}
    times=[];tracks=[];right=[];flags=[];fitted=[];ptr=[0]
    optional=('contact','contact_video','contact_score_video','contact_flag_video','contact_score','contact_fingers')
    fits=[]
    availability={k:[] for k in optional}
    for t,hands in detections:
        if t!=len(ptr)-1:raise ValueError('expected frames in order, including empty frames')
        for h in hands:
            if parameters:fits.append(h.get('_fit',np.full(64,np.nan)))
            times.append(t);tracks.append(h.get('track_id',-1));right.append(h['is_right'])
            # In video mode a newly recovered/occluded track can lack contact
            # fields even when its image and geometry observations are usable.
            for k in optional:availability[k].append(h.get(k) is not None)
            flags.append(bool(h.get('contact_flag_video',False)))
            fitted.append(bool(h.get('mesh_param',False)))
            for k,shape in dims.items():
                if k in availability and not availability[k][-1]:
                    values[k].append(np.full(shape,np.nan,np.float32))
                    continue
                x=np.asarray(h[k],np.float32)
                if x.shape!=shape or not np.isfinite(x).all():raise ValueError((t,k,x.shape))
                values[k].append(x.copy())
        ptr.append(len(times))
    if len(ptr)<2:raise ValueError('no input frames')
    out={k:np.asarray(v,np.float32).reshape((-1,)+dims[k]) for k,v in values.items()}
    out.update({k+'_valid':np.asarray(x,bool) for k,x in availability.items()})
    if parameters:out['_fit']=np.asarray(fits,np.float32).reshape(-1,64)
    out['positive_score']=out['score']>0
    out['zero_score_or_fill']=~out['positive_score']
    return dict(out,t=np.asarray(times,np.int64),track_id=np.asarray(tracks,np.int64),
                h=(~np.asarray(right,bool)).astype(np.uint8),frame_ptr=np.array(ptr,np.int64),
                mesh_fitted=np.asarray(fitted,bool),contact_flag_video=np.asarray(flags,bool))

def main():
    p=argparse.ArgumentParser(description='Local FAH observations for a short clip. No side assignment across people.')
    p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--weights',default=os.getenv('EGO_FAH'));p.add_argument('--sam3d',default=os.getenv('EGO_SAM3D'))
    p.add_argument('--mano',default=os.getenv('EGO_MANO'))
    p.add_argument('--model', default='fah',
                   help='FAH-L (default: fah). Use fah-s for the optional small variant.')
    p.add_argument('--device',default='cuda')
    p.add_argument('--intrinsics',nargs=4,type=float,metavar=('FX','FY','CX','CY'))
    p.add_argument('--clock',type=Path,help='optional .npy of int64 source timestamps, ns')
    p.add_argument('--parameters',action='store_true',help='read FAH optimizer state and verify each final MANO mesh via smplx')
    p.add_argument('--cameras',type=Path,help='aligned npz with C or T_world_cam (OpenCV, metric), K, t_ns, optional source_wh')
    args=p.parse_args()
    if not all((args.weights,args.sam3d,args.mano)):p.error('provide --weights, --sam3d, --mano or EGO_FAH, EGO_SAM3D, EGO_MANO')
    import cv2
    import fah
    if args.out.exists():raise FileExistsError(args.out)
    cap=cv2.VideoCapture(str(args.source))
    if not cap.isOpened():raise OSError(args.source)
    w,h=[int(cap.get(i)) for i in [cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT]]
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps<=0:raise ValueError('missing nominal frame rate')
    if args.intrinsics:
        fx,fy,cx,cy=args.intrinsics
        K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]],np.float32)
    else:
        from fah.estimator import default_cam_int
        K=np.asarray(default_cam_int(h,w),np.float32)
    if not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:raise ValueError('invalid K')
    C=None
    if args.cameras:
        if args.intrinsics:p.error('K is supplied by --cameras')
        with np.load(args.cameras,allow_pickle=False) as z:
            C=z['C'] if 'C' in z else z['T_world_cam']
            cam_clock=z['t_ns']
            K=z['K'].astype(np.float32)
            if K.shape not in ((3,3),(len(C),3,3)) or not np.isfinite(K).all() or np.any(K[..., [0,1],[0,1]]<=0):
                raise ValueError('invalid camera intrinsics')
            if 'source_wh' in z and not np.array_equal(z['source_wh'],[w,h]):raise ValueError('source dimensions')
            if 'index' in z and not np.array_equal(z['index'],np.arange(len(C))):raise ValueError('align camera indices first')
            if 'source_sha256' in z:
                from .delivery import sha
                if str(z['source_sha256'])!=sha(args.source):raise ValueError('camera source digest')
    def frames():
        i=0
        while True:
            ok,image=cap.read()
            if not ok:break
            if image.shape[:2]!=(h,w):raise ValueError('frame size changed')
            yield image,K if K.ndim==2 else K[i]
            i+=1
    try:
        # Mask-guided distal stretching changes the exported mesh outside
        # the MANO manifold. Keep FAH's default for plain observations.
        net=fah.load(args.model,mode='video' if C is None else 'world',mesh='mano',contact=True,device=args.device,
                     tips=not args.parameters,
                     **({'mesh_fit_warm':1} if args.parameters else {}),
                     fps=fps,weights=args.weights,sam3d=args.sam3d,mano_dir=args.mano)
        result=fields(observe(net,frames(),args.parameters),args.parameters)
        n=len(result['frame_ptr'])-1
        expected=round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if expected>0 and n!=expected:print('check declared/decoded frame counts',expected,n)
    finally:
        cap.release()
    clock=np.load(args.clock) if args.clock else np.rint(np.arange(n)*1.e9/fps).astype(np.int64)
    if clock.dtype!=np.int64 or clock.shape!=(n,) or np.any(np.diff(clock)<=0):raise ValueError('invalid source clock')
    if args.parameters:
        from .fah_fit import verify
        verify(result,args.mano,args.device)
        print('verified MANO rows',int(result['fit_valid'].sum()),'of',len(result['t']))
    if C is not None:
        from .fah_fit import world
        if cam_clock.dtype!=np.int64 or not np.array_equal(clock,cam_clock):raise ValueError('camera clock differs, align it or supply --clock')
        world(result,C)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('xb') as output:
        np.savez_compressed(output,**result,t_ns=clock,K=K,width=w,height=h,model=args.model,
                            assumed_K=args.intrinsics is None and C is None,clock_source='input' if args.clock else 'nominal_cfr',
                            tips_enabled=not args.parameters,world_source='provided camera' if C is not None else 'none')
    print(args.out,'frames',n,'hands',len(result['t']),'fitted',int(result['mesh_fitted'].sum()),
          'empty frames',int(np.sum(np.diff(result['frame_ptr'])==0)))
if __name__=='__main__':main()
