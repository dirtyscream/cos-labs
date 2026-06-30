from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from project.domain.audio.signal import AudioSignal
from project.domain.features.features import SpectralFeatures

@dataclass(frozen=True, slots=True)
class LibrosaFeatureExtractor:
                                                      

    n_fft: int = 2048
    hop_length: int = 512
    n_mfcc: int = 13
    rolloff_pct: float = 0.85                                          

    def extract(self, signal: AudioSignal) -> SpectralFeatures:
        sr = signal.sample_rate_hz
        y = signal.samples
        n_fft = int(self.n_fft)
        hop = int(self.hop_length)

        zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop)[0]
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop)[0]
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=hop)[0]
        rolloff = librosa.feature.spectral_rolloff(
            y=y, sr=sr, n_fft=n_fft, hop_length=hop, roll_percent=self.rolloff_pct
        )[0]
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc, n_fft=n_fft, hop_length=hop)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft, hop_length=hop)

        n_frames = min(
            zcr.shape[0], centroid.shape[0], bandwidth.shape[0],
            rolloff.shape[0], mfcc.shape[1], chroma.shape[1],
        )
        time_s = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)

        return SpectralFeatures(
            zcr=zcr[:n_frames],
            bandwidth=bandwidth[:n_frames],
            centroid=centroid[:n_frames],
            rolloff=rolloff[:n_frames],
            mfcc=mfcc[:, :n_frames],
            chroma=chroma[:, :n_frames],
            time_s=time_s,
            source="librosa",
        )
