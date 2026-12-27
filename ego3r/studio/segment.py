"""Optional promptable SAM 2 tracker on a single workspace. No category list."""
import numpy as np,cv2,json,zipfile,time,sys,torch
from pathlib import Path
from transformers import Sam2VideoModel,Sam2VideoProcessor
def propagate(model,proc,cid,seed,nframes,reverse):
    # A separate history per direction prevents the reverse pass using forward memory.
    t=seed['frame'];order=list(range(t,-1,-1)) if reverse else list(range(t,nframes))
    n=len(seed['boxes']);first=rgb(t);h,w=first.shape[:2]
    # Stream preprocessed frames into SAM2 rather than padding unknown observations.
    masks=np.zeros((nframes,n,h,w),bool);logit=np.full((nframes,n),-50.,dtype='f')
    seq=[rgb(i) for i in order]
    session=proc.init_video_session(video=seq,inference_device='cuda',video_storage_device='cpu',processing_device='cpu',dtype=torch.float32)
    proc.add_inputs_to_inference_session(inference_session=session,frame_idx=0,obj_ids=list(range(1,n+1)),input_boxes=[seed['boxes']])
    for output in model.propagate_in_video_iterator(inference_session=session,start_frame_idx=0):
        k=order[int(output.frame_idx)]
        raw=torch.nn.functional.interpolate(output.pred_masks.float(),size=(h,w),mode='bilinear',align_corners=False)[:,0]
        masks[k]=(raw>0).cpu().numpy()
        logit[k]=output.object_score_logits.reshape(-1).cpu().numpy()
    return masks,logit

if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(2)
    W=Path(sys.argv[1]);D=Path(sys.argv[2]);plan=json.loads(Path(sys.argv[3]).read_text())
    model=Sam2VideoModel.from_pretrained(W,local_files_only=True).cuda().eval()
    proc=Sam2VideoProcessor.from_pretrained(W,local_files_only=True)
    start=time.monotonic()
    with zipfile.ZipFile(D/'rgb.zip') as z, torch.inference_mode():
        def rgb(i):return cv2.imdecode(np.frombuffer(z.read('%03d.jpg'%i),'u1'),1)[:,:,::-1].copy()
        keys=list(plan['boxes']);s=dict(frame=plan['frame'],boxes=list(plan['boxes'].values()))
        n=len(z.namelist());t=s['frame'];v,p=propagate(model,proc,None,s,n,False)
        if t:
            w,q=propagate(model,proc,None,s,n,True);v[:t]=w[:t];p[:t]=q[:t]
        masks={}
        for j,key in enumerate(keys):
            area=v[:,j].sum((1,2));print(key,int(area[t]),int((area>60).sum()),flush=True)
            masks[key]=np.packbits(v[:,j],axis=-1);masks[key+'_score']=p[:,j]
        np.savez_compressed(D/'tracks.npz',**masks)
        print('DONE',time.monotonic()-start)
