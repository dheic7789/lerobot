"""Foreground exclusion in the upright wrist view, never in calibration or preview."""
import cv2
import numpy as np


def fingers(gray):
    """Find bottom-connected dark fingers; never erase a fixed band of the board."""
    h,w=gray.shape
    # Start with the dark cores. A broad threshold merges the right finger with
    # the shadow of the wrist. An open gripper may appear as two separate blobs.
    mask=np.zeros_like(gray)
    base=(gray<35).astype(np.uint8)
    base=cv2.morphologyEx(base,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    _,labels,stats,_=cv2.connectedComponentsWithStats(base)
    for i,(x,y,a,b,area) in enumerate(stats[1:],1):
        if (y+b<h-2 or y<h*.51 or x+a<w*.2 or x>w*.8
                or not .035*w<=a<=.56*w or b<.045*h
                or area<.002*h*w or area<.18*a*b):
            continue
        roi=np.s_[y:y+b,x:x+a]
        mask[roi][labels[roi]==i]=1
    return cv2.dilate(mask,np.ones((7,7),np.uint8))
