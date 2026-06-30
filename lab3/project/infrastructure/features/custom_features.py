   

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from project.domain.audio.signal import AudioSignal
from project.domain.features.features import SpectralFeatures

FloatArray = NDArray[np.float64]

_EPS = 1e-10

                                                                             
                 
                                                                             

def _frame_signal(samples: FloatArray, frame_length: int, hop_length: int) -> FloatArray:
                                                            
    n_frames = 1 + max(0, (len(samples) - frame_length) // hop_length)
    idx = (
        np.arange(frame_length)[np.newaxis, :]
        + hop_length * np.arange(n_frames)[:, np.newaxis]
    )
    idx = np.clip(idx, 0, len(samples) - 1)
    return samples[idx].astype(np.float64)

                                                                             
     
                                                                             

def compute_zcr(samples: FloatArray, frame_length: int, hop_length: int) -> FloatArray:
       
    frames = _frame_signal(samples, frame_length, hop_length)                  
    signs = np.sign(frames)                                                      
                                                 
    crossings = np.abs(np.diff(signs, axis=1))                                                     
    zcr = crossings.sum(axis=1) / (2.0 * frame_length)                        
    return zcr

                                                                             
                                                            
                                                                             

def _compute_centroid(magnitude: FloatArray, freq_hz: FloatArray) -> FloatArray:
       
    weights = magnitude                                                          
    numerator = (freq_hz[:, np.newaxis] * weights).sum(axis=0)               
    denominator = weights.sum(axis=0) + _EPS                                 
    return numerator / denominator

                                                                             
                    
                                                                             

def compute_spectral_bandwidth(
    samples: FloatArray,
    sample_rate_hz: int,
    n_fft: int,
    hop_length: int,
) -> tuple[FloatArray, FloatArray]:
       
    frame_length = n_fft
    window = np.hanning(n_fft)

    frames = _frame_signal(samples, frame_length, hop_length)                      
    windowed = frames * window[np.newaxis, :]

    stft = np.fft.rfft(windowed, n=n_fft, axis=1)                                    
    magnitude = np.abs(stft).T                                                        

    freq_hz = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate_hz)               

    centroid = _compute_centroid(magnitude, freq_hz)                          

    deviation_sq = (freq_hz[:, np.newaxis] - centroid[np.newaxis, :]) ** 2
    power = magnitude ** 2                                                            
    numerator = (deviation_sq * power).sum(axis=0)                           
    denominator = power.sum(axis=0) + _EPS                                   
    bandwidth = np.sqrt(numerator / denominator)                              

    return bandwidth, centroid

                                                                             
                                    
                                                                             

@dataclass(frozen=True, slots=True)
class CustomFeatureExtractor:
                                                                   

    n_fft: int = 2048
    hop_length: int = 512
    n_mfcc: int = 13

    def extract(self, signal: AudioSignal) -> SpectralFeatures:
        import librosa

        sr = signal.sample_rate_hz
        y = signal.samples
        n_fft = int(self.n_fft)
        hop = int(self.hop_length)

                                                                            
        zcr = compute_zcr(y, frame_length=n_fft, hop_length=hop)

                                                                             
        bandwidth, _ = compute_spectral_bandwidth(y, sr, n_fft, hop)

        n_frames = zcr.shape[0]

                                                                            
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop)[0]
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop)[0]
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc, n_fft=n_fft, hop_length=hop)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft, hop_length=hop)

                                                                
        n_min = min(n_frames, centroid.shape[0], rolloff.shape[0],
                    mfcc.shape[1], chroma.shape[1])
        time_s = librosa.frames_to_time(np.arange(n_min), sr=sr, hop_length=hop)

        return SpectralFeatures(
            zcr=zcr[:n_min],
            bandwidth=bandwidth[:n_min],
            centroid=centroid[:n_min],
            rolloff=rolloff[:n_min],
            mfcc=mfcc[:, :n_min],
            chroma=chroma[:, :n_min],
            time_s=time_s,
            source="custom",
        )
