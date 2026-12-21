"""Localize the eight labelled white keys. Outputs are image measurements only."""
from itertools import combinations
import cv2
import numpy as np


def _fraction(mask, xy, radius):
    x,y=np.rint(xy).astype(int)
    r=max(1,round(radius))
    if x<r or y<r or x+r>=mask.shape[1] or y+r>=mask.shape[0]:
        return 0.
    return float(mask[y-r:y+r+1,x-r:x+r+1].mean())


def locate(frame, diagnostics=None):
    """Use red glyphs, white key faces, the seven black gaps and the red rim.

    Orient the keys by the black-key side so that the first key is low do.
    A missing label, partial keyboard, or two valid keyboards is ambiguous.
    """
    return _row(frame,8,diagnostics)


def piano_cue(frame):
    """Only a presence cue. Never assign key numbers from a clipped view."""
    return _row(frame,3,None)


def _row(frame,n,diagnostics):
    h,w=frame.shape[:2]
    hue,sat,val=cv2.split(cv2.cvtColor(frame,cv2.COLOR_BGR2HSV))
    red=((hue<13)|(hue>165))&(sat>=53)&(val>72)
    white=(sat<87)&(val>120)
    if __package__:
        from .gripper import fingers
    else:
        from gripper import fingers
    foreground=fingers(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
    dark=(val<106)&(foreground==0)
    mask=cv2.morphologyEx(red.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    _,_,stats,centers=cv2.connectedComponentsWithStats(mask)
    candidates=[]
    for i,(x,y,a,b,area) in enumerate(stats[1:],1):
        if (min(a,b)>=3 and max(a,b)<.09*max(h,w) and .22<a/b<2.3 and
                area>=max(8,.12*a*b) and _fraction(white,centers[i],max(a,b)*.95)>.40):
            candidates.append(centers[i])
    if diagnostics is not None:
        diagnostics.update(candidates=len(candidates),rows=0,white=0,black=0,
                           light=int(np.mean(val)),red_pct=round(100*float(red.mean()),2))
    if not n<=len(candidates)<=100:
        raise ValueError('piano_missing')
    c=np.array(candidates)
    answers=[]
    for start,end in combinations(c,2):
        vector=(end-start)/(n-1)
        step=np.linalg.norm(vector)
        if step<max(16,.02*max(w,h)):
            continue
        predicted=start+np.arange(n)[:,None]*vector
        distances=np.linalg.norm(predicted[:,None]-c[None,:],axis=2)
        ids=distances.argmin(axis=1)
        if distances.min(axis=1).max()>.32*step:
            continue
        row=c[ids]
        if np.max(abs(np.linalg.norm(np.diff(row,axis=0),axis=1)/step-1))>.30:
            continue
        normal=np.array([-vector[1],vector[0]])
        if diagnostics is not None:
            diagnostics["rows"]+=1
        if any(_fraction(white,p,.29*step)<.47 or _fraction(foreground,p,.29*step)>.01 for p in row):
            continue
        if diagnostics is not None:
            diagnostics["white"]+=1
        for sign in (1,-1):
            front=sign*normal
            gaps=(row[1:]+row[:-1])/2
            black = all(max(_fraction(dark,p-front*t,.105*step) for t in (.83,1.05,1.25))>.51 for p in gaps)
            if not black:
                # At a side edge the black keys may be outside the frame.
                # Only use this for direction, never for numbering the keys.
                if n != 3:
                    continue
                behind = gaps[:,0]-front[0]*1.25
                if not (np.all(behind < .04*w) or np.all(behind > .96*w)):
                    continue
                if not all(max(_fraction(red,p+front*t,.13*step) for t in (.8,1.,1.2))>.65 for p in gaps):
                    continue
            if diagnostics is not None:
                diagnostics["black"]+=1
            if sum(max(_fraction(red,p+front*t,.10*step) for t in (.73,.9,1.1))>.35 for p in row)<min(n,5):
                continue
            answers.append(row if sign>0 else row[::-1])
    if n==3 and answers:
        # Adjacent triplets on the same keyboard must share a key.
        group=list(answers.pop())
        while answers:
            match=next((i for i,r in enumerate(answers) if any(np.array_equal(a,b) for a in r for b in group)),None)
            if match is None:
                raise ValueError("piano_multiple")
            group.extend(answers.pop(match))
        return np.unique(group,axis=0).mean(axis=0)
    if len(answers)!=1:
        raise ValueError('piano_missing' if not answers else 'piano_multiple')
    return answers[0]


class KeyTrack:
    """Collect coherent observations from a short rolling window, never cache images."""
    def __init__(self):
        self.samples=[]
        self.tick=0

    def update(self,frame,required=3,diagnostics=None):
        self.tick+=1
        self.samples=[v for v in self.samples if self.tick-v[0]<10]
        try:
            row=locate(frame,diagnostics)
        except ValueError as exc:
            if str(exc)=='piano_multiple':
                self.samples.clear()
                raise
            return None
        h,w=frame.shape[:2]
        pitch=np.median(np.linalg.norm(np.diff(row,axis=0),axis=1))
        tolerance=max(2.5,min(w*.006,pitch*.08))
        if any(np.max(np.linalg.norm(row-r,axis=1))>tolerance for _,r in self.samples):
            self.samples.clear()
        self.samples.append((self.tick,row))
        if len(self.samples)<required:
            return None
        centers=np.median([r for _,r in self.samples],axis=0)
        return dict(resolution=[w,h],labels=list("1234567i"),upright_px=centers.round(2).tolist(),
                    sensor_px=([w-1,h-1]-centers).round(2).tolist(),stable_frames=len(self.samples),
                    motion_approved=False)


def read_keys(frames, required=3):
    if not frames:
        raise ValueError('no_frame')
    track=KeyTrack()
    for frame in frames:
        answer=track.update(frame,required)
    if not answer:
        raise ValueError('piano_unstable' if track.samples else 'piano_missing')
    return answer
