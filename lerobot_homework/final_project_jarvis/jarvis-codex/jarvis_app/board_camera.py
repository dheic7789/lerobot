"""Local image worker. Return symbols or calibration grid statistics, never images."""
import json
from pathlib import Path
import sys
import subprocess
import os


def named_camera(api):
    import cv2
    enumerate_devices=getattr(cv2.videoio_registry,"enumerateDevices",None)
    if enumerate_devices is None:
        raise ValueError("opencv_version")
    matches=[d.cam_idx for d in enumerate_devices(api)
             if d.backend==api and d.cam_name=="GENERAL WEBCAM"]
    if len(matches)!=1 or not 0<=matches[0]<100:
        raise ValueError("missing")
    return matches[0]


def video_frames(backend,count=5):
    import ctypes
    # OpenCV's DirectShow enumeration on a fresh worker needs COM initialized.
    com=ctypes.windll.ole32
    status=com.CoInitializeEx(None,0)
    if status not in (0,1,-2147417850):  # An existing STA also supports enumeration.
        raise ValueError("com")
    try:
        return _read_frames(backend,count)
    finally:
        if status in (0,1):
            com.CoUninitialize()


def _highlight_ratio(frame):
    import cv2
    gray=cv2.cvtColor(frame[::4,::4],cv2.COLOR_BGR2GRAY)
    return float((gray>=250).mean())


def _read_frames(backend,count=5):
    from contextlib import closing
    frames=[]
    # Allow auto exposure to settle, but bound the wait even for white paper.
    with closing(_capture_frames(backend)) as stream:
        for i,frame in enumerate(stream):
            if i<11 or (not frames and i<51 and _highlight_ratio(frame)>.22):
                continue
            frames.append(frame)
            if len(frames)==count:
                break
    return frames


def _capture_frames(backend):
    import cv2
    api={"dshow":cv2.CAP_DSHOW,"msmf":cv2.CAP_MSMF}[backend]
    index=named_camera(api)
    dev=cv2.VideoCapture()
    try:
        if not dev.open(index,api):
            raise ValueError("open_"+backend)
        if named_camera(api)!=index or int(dev.get(cv2.CAP_PROP_BACKEND))!=api:
            raise ValueError("changed")
        dev.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
        dev.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
        while True:
            ok,frame=dev.read()
            if not ok or frame is None or not frame.size:
                raise ValueError("no_frame")
            yield frame
    finally:
        dev.release()


def webcam():
    """Only the explicitly selected external video device, no audio or disk files."""
    import cv2
    import numpy as np
    ps=Path(os.environ["SystemRoot"])/"System32/WindowsPowerShell/v1.0/powershell.exe"
    cmd=[str(ps),"-NoProfile","-NonInteractive","-ExecutionPolicy","Bypass",
         "-File",str(Path(__file__).with_name("wrist_camera.ps1")),"-Frames","5"]
    try:
        session=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                               creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),timeout=9)
    except (OSError,subprocess.SubprocessError):
        raise ValueError("camera") from None
    if session.returncode:
        if b"0x80070005" in session.stderr:
            raise ValueError("access")
        if b"external camera missing" in session.stderr:
            raise ValueError("missing")
        raise ValueError("camera")
    end=bytes.fromhex("0000000049454e44ae426082")
    chunks=session.stdout.split(end)
    if len(chunks)!=6 or chunks[-1]:
        raise ValueError("camera")
    for chunk in chunks[:-1]:
        frame=cv2.imdecode(np.frombuffer(chunk+end,dtype=np.uint8),1)
        if frame is None:
            raise ValueError("camera")
        yield frame


def checkerboard(frame):
    import cv2
    import numpy as np
    sys.path.insert(0,str(COURSE.parent/"第6周-视觉伺服"))
    import vision
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    info={"resolution":[w,h],"inner_corners":0,"mean_luma":round(float(gray.mean()),1)}
    ratio=min(1.,1200/max(w,h))
    if ratio<1:
        gray=cv2.resize(gray,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
        h,w=gray.shape
    for cols,rows in ((9,6),(8,6),(6,5)):
        found=vision.find_checkerboard(gray,(cols,rows))
        if found is None:
            continue
        pts=found.reshape(-1,2)
        xy=np.mgrid[:rows,:cols][::-1].reshape(2,-1).T.astype(np.float32)
        mat,_=cv2.findHomography(xy,pts)
        if mat is None or not np.isfinite(mat).all():
            continue
        bounds=np.float32([[-1,-1],[cols,-1],[cols,rows],[-1,rows]])
        border=cv2.perspectiveTransform(bounds[None],mat)[0]
        margins=np.minimum(border.min(axis=0),[w,h]-border.max(axis=0))
        info.update(pattern=[cols,rows],inner_corners=len(pts),
                    grid_area_pct=round(abs(cv2.contourArea(border))*100/(w*h),1),
                    est_min_edge_px=round(float(margins.min()/ratio)))
        break
    return info


def _dividers(mask):
    """Locate two slightly uneven hand-drawn dividers and verify the outer edges."""
    import cv2
    import numpy as np
    # The photographed sheet bows out beyond the straight corner-to-corner lines.
    coverage=cv2.dilate(mask[40:640],np.ones((1,31),np.uint8)).mean(axis=0)/255
    centers=[]
    for lo,hi in ((0,68),(190,291),(390,491),(612,680)):
        region=coverage[lo:hi]
        if region.max()<.72:
            return None
        centers.append(int(lo+np.median(np.flatnonzero(region>=region.max()*.92))))
    # A paper edge can surround the actual closed grid. Reject extra full lines.
    peaks=np.flatnonzero(coverage>=.72)
    if np.any(np.min(np.abs(peaks[:,None]-centers),axis=1)>33):
        return None
    return centers if min(np.diff(centers))>=127 else None


def _cell_mark(cell):
    import cv2
    import numpy as np
    h,s,v=cv2.split(cv2.cvtColor(cell,cv2.COLOR_BGR2HSV))
    # Saturation alone is unstable on shaded paper and near black marker.
    color=(s>=65)&(v>=60)&(np.ptp(cell,axis=2)>=34)
    red=color&((h<=13)|(h>=165))
    blue=color&(h>=91)&(h<=139)
    # Shadows from the wrist can span several cells. Estimate nearby paper
    # brightness so that a faint pen stroke survives on either side.
    smooth=cv2.GaussianBlur(v,(5,5),1.1)
    paper=cv2.morphologyEx(smooth,cv2.MORPH_CLOSE,np.ones((35,35),np.uint8))
    dark=(cv2.subtract(paper,smooth)>np.maximum(8,paper*.062))&~(red|blue)
    # Ignore isolated speckle and dark tails of a lighting gradient at the crop edge.
    dark[:6]=dark[-6:]=False
    dark[:,:6]=dark[:,-6:]=False
    dark|=(v<min(78,np.percentile(v,85)*.52))&~(red|blue)
    # A gradient may leave a narrow strip at the edge after closing.
    if dark[12:-12,12:-12].mean()<.002:
        dark[:12]=dark[-12:]=False
        dark[:,:12]=dark[:,-12:]=False
    else:
        # Preserve antialiased edges where a real stroke runs into the crop.
        dark|=(v<np.percentile(v,85)*.52)&~(red|blue)
    ratios=[m.mean() for m in (red,blue,dark)]
    if max(ratios)<.004:
        return ""
    if min(ratios[:2])>.005 or max(ratios)>.60:
        raise ValueError("ink")
    for mark,mask in (("O",red),("X",blue)):
        if mask.mean()>=.008:
            y,x=np.nonzero(mask)
            if np.ptp(x)>=.18*cell.shape[1] and np.ptp(y)>=.18*cell.shape[0]:
                return mark
            raise ValueError("ink")
    # A single dark pen also works for a closed ring or two crossing diagonals.
    ink=cv2.morphologyEx(dark.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    curves,_=cv2.findContours(ink,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not curves:
        raise ValueError("ink")
    x,y,w,h=cv2.boundingRect(max(curves,key=lambda c:cv2.arcLength(c,True)))
    if w<cell.shape[1]*.23 or h<cell.shape[0]*.23 or not .45<w/h<2.2:
        raise ValueError("ink")
    shape=cv2.resize(ink[y:y+h,x:x+w]*255,(60,60),interpolation=cv2.INTER_NEAREST)
    edges,hierarchy=cv2.findContours(shape,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None and any(k[3]>=0 and cv2.contourArea(c)>320 for c,k in zip(edges,hierarchy[0])):
        return "O"
    if shape[21:39,21:39].any() and all(shape[i:i+19,j:j+19].any() for i in (0,41) for j in (0,41)):
        return "X"
    raise ValueError("ink")


def _grid_candidates(gray, foreground=None):
    """Try the exterior first, then holes in the grid if an object touches it."""
    import cv2
    import numpy as np
    for level,sigma in ((5,0),(3,1.35),(3,0),(2,1.8)):
        kernel=11 if sigma>1.5 else 7
        clean=cv2.GaussianBlur(gray,(kernel,kernel),sigma) if sigma else gray
        mask=cv2.adaptiveThreshold(clean,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV,39,level)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        if foreground is not None:
            mask[foreground!=0]=0
        contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        ranked=sorted(contours,key=cv2.contourArea,reverse=True)[:40]
        for contour in ranked:
            if cv2.contourArea(contour)<max(120**2,gray.size*.045):
                break
            yield mask,contour
        # In a binary ink mask the paper inside each cell has positive
        # oriented area. Ignore pen loops and disconnected dark objects.
        holes=[]
        for contour in ranked:
            area=cv2.contourArea(contour,oriented=True)
            if area<max(700,gray.size*.003) or area>gray.size*.16:
                continue
            hull=cv2.convexHull(contour)
            if area>.8*cv2.contourArea(hull) and len(cv2.approxPolyDP(
                    hull,.035*cv2.arcLength(hull,True),True))==4:
                holes.append(contour)
        for start in range(min(5,len(holes)-8)):
            group=holes[start:start+9]
            if cv2.contourArea(group[0])<=3.5*cv2.contourArea(group[-1]):
                yield mask,np.concatenate(group)


def detect(frame, *, centers=None, geometry=None):
    """Read a black 3 x 3 grid in camera orientation. No printed tags required."""
    import cv2
    import numpy as np
    height,width=frame.shape[:2]
    scale=min(1.,1280/max(height,width))
    if scale<1:
        frame=cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    if __package__:
        from .gripper import fingers
    else:
        from gripper import fingers
    foreground=fingers(gray)
    dst=np.float32([[40,40],[639,40],[639,639],[40,639]])
    for mask,contour in _grid_candidates(gray,foreground):
        hull=cv2.convexHull(contour)
        poly=cv2.approxPolyDP(hull,.028*cv2.arcLength(hull,True),True)
        if len(poly)!=4:
            continue
        pts=np.float32(poly.reshape(4,2))
        pts=pts[np.argsort(np.arctan2(*(pts-pts.mean(0)).T[::-1]))]
        pts=np.roll(pts,-int(np.argmin(pts.sum(1))),axis=0)
        lengths=np.linalg.norm(pts-np.roll(pts,1,axis=0),axis=1)
        if lengths.min()<100 or lengths.max()>2.1*lengths.min():
            continue
        transform=cv2.getPerspectiveTransform(pts,dst)
        lines=cv2.warpPerspective(mask,transform,(680,680),flags=cv2.INTER_NEAREST)
        xs,ys=_dividers(lines),_dividers(lines.T)
        if xs is None or ys is None:
            continue
        square=cv2.warpPerspective(frame,transform,(680,680))
        blocked=cv2.warpPerspective(foreground,transform,(680,680),flags=cv2.INTER_NEAREST)
        cells=[]
        for y,b in zip(ys,ys[1:]):
            for x,r in zip(xs,xs[1:]):
                dx,dy=round(.14*(r-x)),round(.14*(b-y))
                if blocked[y+dy:b-dy,x+dx:r-dx].mean()>.01:
                    raise ValueError("gripper")
                cells.append(square[y+dy:b-dy,x+dx:r-dx])
        if any(np.mean(c.max(axis=2)<55)>.65 for c in cells):
            continue
        marks=[_cell_mark(c) for c in cells]
        inv=np.linalg.inv(transform) if (centers is not None or geometry is not None) else None
        if centers is not None:
            points=np.float32([[(x+r)/2,(y+b)/2] for y,b in zip(ys,ys[1:])
                               for x,r in zip(xs,xs[1:])])
            pixels=cv2.perspectiveTransform(points[None],inv)[0]
            centers.extend(((pixels.astype(float)+.5)/scale-.5).round(2).tolist())
        if geometry is not None:
            def _to_orig(pts_sq):
                arr=np.float32(pts_sq)
                px=cv2.perspectiveTransform(arr[None],inv)[0]
                return ((px.astype(float)+.5)/scale-.5).round(2).tolist()
            outer_sq=[[xs[0],ys[0]],[xs[-1],ys[0]],[xs[-1],ys[-1]],[xs[0],ys[-1]]]
            cell_quads=[_to_orig([[x,y],[r,y],[r,b],[x,b]])
                        for y,b in zip(ys,ys[1:]) for x,r in zip(xs,xs[1:])]
            cell_centers=_to_orig([[(x+r)/2,(y+b)/2]
                                   for y,b in zip(ys,ys[1:]) for x,r in zip(xs,xs[1:])])
            geometry.update(
                resolution=[width,height],
                outer_px=_to_orig(outer_sq),
                cells_px=cell_quads,
                centers_px=cell_centers,
                warped_dividers={"xs":[int(v) for v in xs],"ys":[int(v) for v in ys]},
            )
        return marks
    raise ValueError("grid_missing")


COURSE=Path(__file__).resolve().parents[2]/"期末项目"


def scan(data):
    import cv2
    import numpy as np
    sys.path.append(str(COURSE.parent/".venv/Lib/site-packages"))
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    if "file" in data:
        path=Path(data["file"])
        if path.suffix.lower() not in (".jpg",".jpeg",".png") or path.stat().st_size>16*1024**2:
            raise ValueError("format")
        frame=cv2.imdecode(np.fromfile(path,dtype=np.uint8),1)
        if frame is None:
            raise ValueError("format")
        if data.get("probe") is True:
            return {"grid":checkerboard(frame)}
        frames=[frame]
        required=1
    elif (data.get("camera")=="GENERAL WEBCAM" and
          set(data).issubset({"camera","backend","probe","piano","centers"})):
        backend=data.get("backend","dshow")
        if backend not in ("dshow","msmf","winrt"):
            raise ValueError("camera")
        if backend=="winrt":
            frames=list(webcam())
        elif data.get("piano") or data.get("centers"):
            frames=video_frames(backend,10)
        else:
            frames=video_frames(backend)
        if data.get("probe") is True:
            grid=checkerboard(frames[-1])
            grid.update(backend=backend,frames=len(frames),
                        luma_std=round(float(cv2.cvtColor(frames[-1],cv2.COLOR_BGR2GRAY).std()),2))
            return {"grid":grid}
        required=3
    else:
        raise ValueError("camera")
    # Rotate only the gameplay stream; calibration always uses raw sensor pixels.
    if "camera" in data or data.get("piano"):
        frames=[cv2.rotate(f,cv2.ROTATE_180) for f in frames]
    if data.get("piano"):
        from toy_piano import read_keys
        return {"piano":read_keys(frames,required)}
    last=None
    anchor=None
    same=0
    issue="unstable"
    for frame in frames:
        try:
            centers=[]
            current=detect(frame,centers=centers)
        except ValueError as error:
            issue=str(error)
            same=0
            continue
        issue="unstable"
        h,w=frame.shape[:2]
        if not same or current!=last or np.max(np.linalg.norm(np.array(centers)-anchor,axis=1))>max(4,w*.01):
            same=0
            anchor=np.array(centers)
        same+=1
        last=current
        if same>=required:
            if data.get("centers") and "camera" in data:
                return {"board":current,"resolution":[w,h],"upright_px":centers,
                        "sensor_px":([w-1,h-1]-np.array(centers)).round(2).tolist()}
            return {"board":current}
    if issue=="grid_missing" and last is None:
        if data.get("centers") and "camera" in data and _highlight_ratio(frame)>.22:
            raise ValueError("highlights")
        grid=checkerboard(frame)
        if grid["inner_corners"] or "camera" in data:
            return {"grid":grid}
    raise ValueError(issue)


if __name__=="__main__":
    vendor = Path(__file__).resolve().parents[1] / "vendor"
    if vendor.is_dir():
        sys.path.insert(0, str(vendor))
    try:
        result=scan(json.loads(sys.stdin.read(8192)))
    except ValueError as error:
        result={"error":str(error)}
    except Exception:
        result={"error":"unavailable"}
    print(json.dumps(result))
