"""Side-channel tail measurements on the microphone and WOLA-aligned output."""
import numpy as np
from scipy.signal import find_peaks

RATE = 16000
WINDOW = 4000
STEP = 800


def tail_metrics(output, feedback, target):
    n=len(target)
    if min(len(output),len(feedback)) < n+32000:
        raise ValueError('incomplete observation')
    power=np.mean(np.asarray(target,dtype=np.float64)**2)
    if power<=0:
        return dict(tail_db=None, tail_alert=None, sustained_candidate=None, longest_windows=None)
    o=np.asarray(output[n:n+32000],dtype=np.float64)
    b=np.asarray(feedback[n:n+32000],dtype=np.float64)
    tail_db=float(10*np.log10(max(np.mean(o[-8000:]**2)/power,1e-30)))
    taper=np.hanning(WINDOW)
    def peaks(x):
        spec=abs(np.fft.rfft(x*taper))
        # Absolute RMS-equivalent floor limits spurious peaks in a silent tail.
        candidates=find_peaks(spec,height=max(1e-9,1e-6*np.sqrt(power))*taper.sum()/2)[0]
        found=[]
        # Track the dominant resolved peak, not coincident noise maxima.
        for idx in sorted(candidates, key=spec.__getitem__, reverse=True)[:1]:
            neighbours=np.r_[spec[max(1,idx-20):max(1,idx-2)],spec[idx+3:idx+21]]
            if len(neighbours) and spec[idx]>max(1e-20,np.median(neighbours))*10**(12/20):
                found.append(idx)
        return found
    prev={}
    longest=0
    for i in range(0,len(o)-WINDOW+1,STEP):
        # In this observation interval the target is identically zero.
        bp=set(peaks(b[i:i+WINDOW]))
        cur={k:1+max((prev.get(j,0) for j in range(k-2,k+3)),default=0)
             for k in peaks(o[i:i+WINDOW]) if any(j in bp for j in range(k-2,k+3))}
        longest=max(longest,max(cur.values(),default=0))
        prev=cur
    return dict(tail_db=tail_db,tail_alert=tail_db>-30,
                sustained_candidate=tail_db>-30 and longest>=4,longest_windows=longest)
