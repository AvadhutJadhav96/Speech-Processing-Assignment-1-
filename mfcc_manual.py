import numpy as np
import scipy.io.wavfile as wav
from scipy.fftpack import dct

def pre_emp(sig, a=0.97):
    return np.append(sig[0], sig[1:] - a * sig[:-1])

def frame_sig(sig, fsize, stride, sr):
    flen = int(round(fsize * sr))
    step = int(round(stride * sr))
    slen = len(sig)
    num = int(np.ceil(float(np.abs(slen - flen)) / step))
    
    plen = num * step + flen
    z = np.zeros((plen - slen))
    pad = np.append(sig, z)
    
    idx1 = np.tile(np.arange(0, flen), (num, 1))
    idx2 = np.tile(np.arange(0, num * step, step), (flen, 1)).T
    idx = idx1 + idx2
    return pad[idx.astype(np.int32, copy=False)]

def window(frames, wtype='hamming'):
    flen = frames.shape[1]
    if wtype == 'hamming':
        w = np.hamming(flen)
    elif wtype == 'hanning':
        w = np.hanning(flen)
    else:
        w = np.ones(flen)
    return frames * w

def fft_pow(frames, nfft=512):
    cpx = np.fft.rfft(frames, nfft)
    mag = (cpx.real ** 2) + (cpx.imag ** 2)
    return (1.0 / nfft) * mag

def mel_bank(powf, sr, nfilt=40, nfft=512):
    low = 0
    high = (2595 * np.log10(1 + (sr / 2) / 700))
    melp = np.linspace(low, high, nfilt + 2)
    hzp = (700 * (10**(melp / 2595) - 1))
    bins = np.floor((nfft + 1) * hzp / sr)

    fbank = np.zeros((nfilt, int(np.floor(nfft / 2 + 1))))
    for m in range(1, nfilt + 1):
        f1 = int(bins[m - 1])
        f2 = int(bins[m])
        f3 = int(bins[m + 1])
        for k in range(f1, f2):
            fbank[m - 1, k] = (k - bins[m - 1]) / (bins[m] - bins[m - 1])
        for k in range(f2, f3):
            fbank[m - 1, k] = (bins[m + 1] - k) / (bins[m + 1] - bins[m])
    
    filt = np.dot(powf, fbank.T)
    filt = np.where(filt == 0, np.finfo(float).eps, filt)
    return 20 * np.log10(filt)

if __name__ == "__main__":
    sr, sig = wav.read('data/test.wav')
    sig = sig / np.max(np.abs(sig)) 
    
    emp = pre_emp(sig)
    frames = frame_sig(emp, 0.025, 0.01, sr)
    wframes = window(frames, 'hamming')
    pframes = fft_pow(wframes)
    lmel = mel_bank(pframes, sr)
    mfcc = dct(lmel, type=2, axis=1, norm='ortho')[:, 1:13] 
    
    print(f"extracted mfccs. shape is {mfcc.shape}")