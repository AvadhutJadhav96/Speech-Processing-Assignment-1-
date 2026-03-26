import numpy as np
import scipy.io.wavfile as wav
import matplotlib.pyplot as plt
from mfcc_manual import frame_sig, window, pre_emp

def get_vu(frames, sr):
    flags = []
    low = int(0.002 * sr) 
    high = int(0.015 * sr) 
    
    for f in frames:
        cpx = np.fft.rfft(f)
        spec = np.sqrt(cpx.real**2 + cpx.imag**2)
        lspec = np.log(spec + 1e-10)
        ceps = np.fft.irfft(lspec)
        
        eng = np.max(np.abs(ceps[low:high]))
        flags.append(1 if eng > 0.1 else 0)
            
    return np.array(flags)

if __name__ == "__main__":
    sr, sig = wav.read('data/test.wav')
    sig = sig / np.max(np.abs(sig))
    
    frames = frame_sig(pre_emp(sig), 0.025, 0.01, sr)
    wframes = window(frames, 'hamming')
    
    arr = get_vu(wframes, sr)
    
    taxis = np.linspace(0, len(sig)/sr, len(sig))
    ftimes = np.arange(len(arr)) * 0.01
    
    plt.figure(figsize=(10, 4))
    plt.title("voiced vs unvoiced")
    plt.plot(taxis, sig, alpha=0.5)
    plt.plot(ftimes, arr * np.max(sig), color='red')
    plt.show()