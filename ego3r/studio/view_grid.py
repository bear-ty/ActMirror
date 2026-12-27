"""Optional synchronized evidence reel from arbitrary BGR callbacks.
No solver layout or expected cameras. Indices passed through unchanged.
Use native frame numbers and fps for a faithful constant-rate review.
For irregular timestamps resample explicitly or choose a variable-rate muxer.
"""
from pathlib import Path
import subprocess
import numpy as np


def tile(image, label, size):
    """Fit a single BGR view, preserving aspect ratio (width, height)."""
    import cv2
    w,h=size
    if image is None or image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8:
        raise ValueError("expected uint8 BGR frame for "+label)
    y,x=image.shape[:2]
    factor=min(w/x,h/y)
    ww,hh=max(1,round(x*factor)),max(1,round(y*factor))
    a=np.full((h+30,w,3),[34,28,23],np.uint8)
    left=(w-ww)//2
    top=30+(h-hh)//2
    a[top:top+hh,left:left+ww]=cv2.resize(image,(ww,hh),interpolation=cv2.INTER_AREA if factor<1 else cv2.INTER_LINEAR)
    cv2.putText(a,label,(12,21),0,.5,(238,235,227),1,cv2.LINE_AA)
    return a


def render(views, frame, *, columns=2, size=(640,346)):
    """views is [(label, read), ...]. read(frame) may crop, overlay or switch
    sources. A label may itself be a per-frame callback. English labels.
    """
    if not views or columns<1 or len(views)%columns:
        raise ValueError("specify a rectangular grid")
    panels=[tile(read(frame),label(frame) if callable(label) else label,size)
            for label,read in views]
    return np.vstack([np.hstack(panels[i:i+columns])for i in range(0,len(panels),columns)])


def _av_encode(path,frames,fps,width,height,crf,threads):
    from fractions import Fraction
    import av
    rate=Fraction(str(fps)).limit_denominator(100000)
    with av.open(str(path),'w',options={'movflags':'+faststart'}) as output:
        stream=output.add_stream('libx264',rate=rate)
        stream.width=width
        stream.height=height
        stream.pix_fmt='yuv420p'
        stream.thread_count=int(threads)
        stream.options={'crf':str(crf),'preset':'veryfast'}
        for count,image in enumerate(frames,1):
            frame=av.VideoFrame.from_ndarray(image,format='bgr24')
            frame.pts=count-1
            frame.time_base=1/rate
            for packet in stream.encode(frame):output.mux(packet)
        for packet in stream.encode():output.mux(packet)
    return count


def encode(dest, images, fps, *, ffmpeg="ffmpeg", crf=16, threads=4, backend="auto"):
    """Encode a finite stream without dropping frames. Reject overwrites.
    An omitted view is an error at the point of reading, not a black image.
    Auto uses PyAV/libx264 if the default ffmpeg executable is unavailable.
    Explicit paths and encoding failures are never silently retried.
    """
    import tempfile,shutil,math
    from itertools import chain
    if backend not in ("auto","ffmpeg","pyav"):raise ValueError("expected auto, ffmpeg or pyav")
    use_av=backend=="pyav" or (backend=="auto" and ffmpeg=="ffmpeg" and not shutil.which("ffmpeg"))
    dest=Path(dest)
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    if not math.isfinite(fps) or fps<=0:raise ValueError("positive fps")
    it=iter(images)
    first=next(it,None)
    if first is None:raise ValueError("empty frame stream")
    if not isinstance(first,np.ndarray) or first.ndim!=3 or first.shape[2]!=3:
        raise ValueError("expected H x W x 3 BGR frame")
    h,w=first.shape[:2]
    if not w or not h or w%2 or h%2:raise ValueError("positive even dimensions required for 4:2:0")
    def checked():
        for i,image in enumerate(chain((first,),it),1):
            if not isinstance(image,np.ndarray) or image.shape!=(h,w,3) or image.dtype!=np.uint8:
                raise ValueError(f"invalid BGR frame {i}")
            yield image
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path=Path(tmp)/"reel.mp4"
        cmd=[str(ffmpeg),"-nostdin","-n","-v","error","-f","rawvideo","-pix_fmt","bgr24",
             "-s",f"{w}x{h}","-framerate",str(fps),"-i","-","-an","-c:v","libx264","-threads",str(threads),
             "-preset","veryfast","-crf",str(crf),"-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
        if use_av:
            count=_av_encode(path,checked(),fps,w,h,crf,threads)
        else:
            with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
                for count,image in enumerate(checked(),1):
                    proc.stdin.write(image.tobytes())
                proc.stdin.close()
                if proc.wait():raise RuntimeError("ffmpeg failed")
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        path.rename(dest)
    return count
