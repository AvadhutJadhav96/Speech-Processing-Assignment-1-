import numpy as np
import scipy.io.wavfile as wav
from mfcc_manual import frame_sig, window, pre_emp

def calc_leak_snr(frame, w_type):
    wframe = window(np.array([frame]), w_type)[0]
    
    res = np.fft.fft(wframe)
    spec = (res.real ** 2) + (res.imag ** 2)
    
    peak = np.argmax(spec)
    ind1 = max(0, peak - 2)
    ind2 = min(len(spec), peak + 3)
    
    main_e = np.sum(spec[ind1:ind2])
    tot = np.sum(spec)
    
    leak = (tot - main_e) / tot
    noise = tot - main_e
    
    snr = 10 * np.log10(main_e / (noise + 1e-10))
    
    return leak, snr

if __name__ == "__main__":
    sr, sig = wav.read('data/test.wav')
    
    sig = sig / np.max(np.abs(sig))
    
    frames = frame_sig(pre_emp(sig), 0.025, 0.01, sr)
    mid_frame = frames[len(frames) // 2]
    
    wins = ['rectangular', 'hamming', 'hanning']
    
    print("running window analysis")
    for w in wins:
        l, s = calc_leak_snr(mid_frame, w)
        print(f"checking {w}... leakage: {l:.4f}, snr: {s:.2f} dB")