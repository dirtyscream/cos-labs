   

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from project.domain.audio.signal import AudioSignal
from project.domain.spectrogram.spectrogram import MelSpectrogram

FloatArray = NDArray[np.float64]

_EPS = 1e-10

                                                                             
                                   
                                                                             

def _hz_to_mel(hz: FloatArray) -> FloatArray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def _mel_to_hz(mel: FloatArray) -> FloatArray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

                                                                             
                        
                                                                             

def _build_filterbank(
    n_mels: int,
    n_fft: int,
    sample_rate_hz: int,
    f_min_hz: float,
    f_max_hz: float,
) -> FloatArray:
       
    n_freqs = n_fft // 2 + 1

    mel_min = _hz_to_mel(np.array([f_min_hz]))[0]
    mel_max = _hz_to_mel(np.array([f_max_hz]))[0]

                                                    
    mel_points: FloatArray = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points: FloatArray = _mel_to_hz(mel_points)

                                                      
    fft_bins = np.floor((n_fft + 1) * hz_points / sample_rate_hz).astype(int)
    fft_bins = np.clip(fft_bins, 0, n_freqs - 1)

    filterbank = np.zeros((n_mels, n_freqs), dtype=np.float64)

    for m in range(n_mels):
        left = fft_bins[m]
        centre = fft_bins[m + 1]
        right = fft_bins[m + 2]

                                     
        if centre > left:
            k = np.arange(left, centre + 1)
            filterbank[m, k] = (k - left) / float(centre - left)

                                       
        if right > centre:
            k = np.arange(centre, right + 1)
            filterbank[m, k] = (right - k) / float(right - centre)

    return filterbank

                                                                             
                     
                                                                             

@dataclass(frozen=True, slots=True)
class CustomMelSpectrogramComputer:
       

    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    f_min_hz: float = 0.0
    f_max_hz: float | None = None

    def compute(self, signal: AudioSignal) -> MelSpectrogram:
        sr = signal.sample_rate_hz
        f_max = float(self.f_max_hz) if self.f_max_hz is not None else sr / 2.0

        n_fft = int(self.n_fft)
        hop = int(self.hop_length)

                                                                            
        window: FloatArray = np.hanning(n_fft).astype(np.float64)
        samples = signal.samples

                                   
        n_frames = 1 + max(0, (len(samples) - n_fft) // hop)
        if n_frames == 0:
            raise ValueError(
                f"Signal too short ({len(samples)} samples) for n_fft={n_fft}"
            )

                                                     
        indices = (
            np.arange(n_fft)[np.newaxis, :]                       
            + hop * np.arange(n_frames)[:, np.newaxis]                 
        )
        indices = np.clip(indices, 0, len(samples) - 1)
        frames: FloatArray = samples[indices] * window[np.newaxis, :]

                                                                            
        stft = np.fft.rfft(frames, n=n_fft, axis=1)                          
                        
        power: FloatArray = (np.abs(stft) ** 2) / n_fft                       

                                                                             
        filterbank = _build_filterbank(
            n_mels=int(self.n_mels),
            n_fft=n_fft,
            sample_rate_hz=sr,
            f_min_hz=float(self.f_min_hz),
            f_max_hz=f_max,
        )                     

                                                                         
        mel_energy: FloatArray = filterbank @ power.T                      

                                                                            
        mel_db: FloatArray = 10.0 * np.log10(np.maximum(mel_energy, _EPS))

                   
        time_s: FloatArray = np.arange(n_frames, dtype=np.float64) * hop / sr

                                                             
        mel_min = _hz_to_mel(np.array([float(self.f_min_hz)]))[0]
        mel_max = _hz_to_mel(np.array([f_max]))[0]
        mel_freq_hz: FloatArray = _mel_to_hz(np.linspace(mel_min, mel_max, int(self.n_mels)))

        return MelSpectrogram(
            mel_db=mel_db,
            time_s=time_s,
            mel_freq_hz=mel_freq_hz,
            n_mels=int(self.n_mels),
            source="custom",
        )
