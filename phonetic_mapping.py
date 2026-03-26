import numpy as np
import scipy.io.wavfile as wav
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from voiced_unvoiced import get_vu
from mfcc_manual import frame_sig, window, pre_emp

def calc_err(man, mod):
    mlen = min(len(man), len(mod))
    if mlen == 0: return 0.0
    a = np.array(man[:mlen])
    b = np.array(mod[:mlen])
    return np.sqrt(np.mean((a - b) ** 2))

if __name__ == "__main__":
    sr, sig = wav.read('data/test.wav')
    sig = sig / np.max(np.abs(sig))
    
    frames = frame_sig(pre_emp(sig), 0.025, 0.01, sr)
    wframes = window(frames, 'hamming')
    arr = get_vu(wframes, sr)
    mtimes = np.arange(len(arr)) * 0.01
    
    proc = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
    mdl = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")
    
    vals = proc(sig, return_tensors="pt", sampling_rate=16000).input_values
    with torch.no_grad():
        out = mdl(vals).logits
    
    ptimes = np.linspace(0, len(sig)/sr, out.shape[1])
    
    err = calc_err(mtimes, ptimes)
    text = proc.batch_decode(torch.argmax(out, dim=-1))[0]
    
    print(f"what it heard: {text}")
    print(f"rmse difference is {err:.4f}")