"""从完整外框测量棋盘各条网格线，不能从较大的棋盘截取子网格。"""
import cv2
import numpy as np

from .connect_k import Rules


def _centers(profile, n):
    # 透视校正后，连续贯穿棋盘的墨迹才是格线。每条粗线只计一次。
    hits = np.flatnonzero(profile >= .55)
    runs = np.split(hits, np.flatnonzero(np.diff(hits)>2)+1)
    if not hits.size or len(runs) != n+1:
        return None
    pitch = (len(profile)-1)/n
    if any(len(r) > .42*pitch for r in runs):
        return None
    coords = np.array([np.average(r, weights=profile[r]) for r in runs])
    if coords[0] > pitch*.22 or coords[-1] < len(profile)-1-pitch*.22:
        return None
    gaps = np.diff(coords)
    if gaps.min() < .58*pitch or gaps.max() > 1.45*pitch:
        return None
    return coords


def find_grid(gray,blocked,n):
    """识别两轴各 N+1 条线，返回按左上到右下排列的实测交点。"""
    Rules(n,2)
    smooth=cv2.GaussianBlur(gray,(3,3),.8)
    ink=cv2.adaptiveThreshold(smooth,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV,35,6)
    ink[blocked>0]=0
    joined=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(joined,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    size=max(256,40*n)
    square=np.float32([[0,0],[size,0],[size,size],[0,size]])
    results=[]
    for contour in sorted(contours,key=cv2.contourArea,reverse=True):
        if cv2.contourArea(contour)<(13*n)**2:
            break
        poly=cv2.approxPolyDP(contour,.025*cv2.arcLength(contour,True),True)
        if len(poly)!=4 or not cv2.isContourConvex(poly):
            hull=cv2.convexHull(contour)
            poly=cv2.approxPolyDP(hull,.025*cv2.arcLength(hull,True),True)
        if len(poly)!=4 or not cv2.isContourConvex(poly):
            continue
        points=poly.reshape(4,2).astype(np.float32)
        sums, diffs=points.sum(axis=1),points[:,0]-points[:,1]
        quad=points[[sums.argmin(),diffs.argmax(),sums.argmax(),diffs.argmin()]]
        if np.linalg.norm(np.roll(quad,-1,axis=0)-quad,axis=1).min() < 12*n:
            continue
        matrix=cv2.getPerspectiveTransform(quad,square)
        warped=cv2.warpPerspective(ink,matrix,(size+1,size+1))
        thick=cv2.dilate(warped,np.ones((3,3),np.uint8))
        # 先沿线方向过滤短墨迹，避免一排同色或异色纸团被当成额外格线。
        segment = np.ones((int(.8*size/n) | 1, 1), np.uint8)
        vertical = cv2.morphologyEx(thick,cv2.MORPH_OPEN,segment)
        horizontal = cv2.morphologyEx(thick,cv2.MORPH_OPEN,segment.T)
        xs=_centers((vertical>90).mean(axis=0),n)
        ys=_centers((horizontal>90).mean(axis=1),n)
        if xs is None or ys is None:
            continue
        uv=np.stack(np.meshgrid(xs,ys),axis=-1).astype(np.float32)
        found=cv2.perspectiveTransform(uv,cv2.getPerspectiveTransform(square,quad))
        corners=found[[0,0,-1,-1],[0,-1,-1,0]]
        if any(np.linalg.norm(prev[[0,0,-1,-1],[0,-1,-1,0]]-corners,axis=1).max()<=15.0 for prev in results):
            continue
        results.append(found)
    if len(results)!=1:
        raise ValueError(f"请确认画面中只有一张完整的 {n}×{n} 棋盘，每边应有 {n+1} 条线")
    return results[0]
