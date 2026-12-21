"""Render local piano audio and independently verify it by pitch."""
import io
import wave

import numpy as np

from .robot import check_cancel
from .stage.sound import FREQUENCIES, RATE, render


def waveform(score, rate, cancel):
    with wave.open(io.BytesIO(render(score,cancel)),"rb") as wav:
        src = np.frombuffer(wav.readframes(wav.getnframes()),dtype="<i2") / 32768.
    track = np.interp(np.arange(round(len(src)*rate/RATE))*RATE/rate,np.arange(len(src)),src)
    return np.pad((track*.55).astype("float32"),(round(.24*rate),round(1.06*rate)))


def pitch(samples, rate, floor):
    data = np.asarray(samples,dtype=float)
    if len(data)<rate*.10 or not np.isfinite(data).all():
        return None
    data -= data.mean()
    if np.sqrt(np.mean(data**2))<floor:
        return None
    size = 1 << (len(data)*3).bit_length()
    mag = np.abs(np.fft.rfft(data*np.hanning(len(data)),size))
    hz = np.fft.rfftfreq(size,1/rate)
    band = np.flatnonzero((hz>=245)&(hz<=545))
    peak = band[mag[band].argmax()]
    power = mag**2
    if power[np.abs(hz-hz[peak])<12].sum() < .10*power[(hz>100)&(hz<2000)].sum():
        return None
    if mag[peak]<5*np.median(mag[band]) or mag[peak]<1.5*np.max(mag[band[np.abs(hz[band]-hz[peak])>12]]):
        return None
    cents = np.abs(1200*np.log2(hz[peak]/np.asarray(FREQUENCIES)))
    return int(cents.argmin())+1 if cents.min()<46 else None


def listen(samples,rate,score,*,timing=None):
    """Use beat times only. No expected pitch enters the classifier."""
    x = np.asarray(samples,dtype=float).reshape(-1)
    if len(x)<int(.3*rate):
        return (None,)*len(score.keys)
    noise = x[:round(.16*rate)]
    floor=max(.00006,float(np.std(noise))*1.5)
    # Require a tonal onset. Fan noise or a key click must not start the beat clock.
    hop = round(rate*.02)
    onset = .24
    span = round(.14*rate)
    for i in range(round(.20*rate),min(round(1.12*rate),len(x)-span-hop),hop):
        key = pitch(x[i:i+span].copy(),rate,floor)
        if key and key==pitch(x[i+hop:i+hop+span].copy(),rate,floor):
            onset = max(.24,i/rate+.06)
            break
    if timing is not None:
        timing["onset_s"]=round(onset,3)
    heard=[]
    for beats in score.beats:
        length=beats*60/score.bpm
        a,b=round((onset+.055)*rate),round((onset+min(.32,.78*length))*rate)
        heard.append(pitch(x[a:b].copy(),rate,floor))
        onset+=length
    return tuple(heard)


def perform(score,cancel,*,microphone,on_start,timing=None):
    """Local sound only. Microphone samples are never written to disk."""
    import sounddevice as sd
    rate=int(sd.query_devices(kind="output")["default_samplerate"])
    signal=waveform(score,rate,cancel)
    check_cancel(cancel)
    try:
        if microphone:
            recorded=sd.playrec(signal,rate,channels=1,dtype="float32")
            if timing is not None:
                timing["latency_s"]=list(sd.get_stream().latency)
        else:
            sd.play(signal,rate)
        on_start()
        while sd.get_stream().active:
            if cancel.wait(.035):
                check_cancel(cancel)
        if sd.wait():
            raise ValueError("音频出现丢帧，无法判定本次演奏。")
        check_cancel(cancel)
        return listen(recorded if microphone else signal,rate,score,timing=timing)
    finally:
        sd.stop()
