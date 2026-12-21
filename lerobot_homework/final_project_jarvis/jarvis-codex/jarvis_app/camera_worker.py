"""Isolated one-frame camera worker. No user files, device scanning or model access."""
import base64
import json
import sys


def take(index, cv):
    if type(index) is not int or not 0 <= index <= 99:
        raise ValueError("invalid device")
    device = cv.VideoCapture(index)
    try:
        if not device.isOpened():
            return {"error":"unavailable"}
        ok, frame = device.read()
        if not ok or frame is None or frame.size == 0:
            return {"error":"empty"}
    finally:
        device.release()
    height,width = frame.shape[:2]
    scale = min(1.0,640/max(width,height))
    if scale < 1.0:
        frame = cv.resize(frame,(max(1,round(width*scale)),max(1,round(height*scale))),
                          interpolation=cv.INTER_AREA)
    ok, png = cv.imencode(".png",frame)
    if not ok or png.nbytes > 2*1024*1024:
        return {"error":"format"}
    return {"png":base64.b64encode(png).decode("ascii")}


def main():
    # Only send pixels to the local parent through a private pipe.
    if sys.stdin.isatty() or sys.stdout.isatty():
        return 2
    try:
        request = json.loads(sys.stdin.read(128))
        if not isinstance(request,dict) or set(request)!={"camera_index"}:
            return 2
        import cv2
        result = take(request["camera_index"],cv2)
    except ImportError:
        result = {"error":"dependency"}
    except Exception:
        result = {"error":"unavailable"}
    print(json.dumps(result))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
