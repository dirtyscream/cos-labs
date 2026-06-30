from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from project.domain.audio.signal import AudioSignal
from project.domain.spectrogram.spectrogram import MelSpectrogram, Spectrogram

@dataclass(frozen=True, slots=True)
class LibrosaSpectrogramComputer:
                                                                  

    n_fft: int = 2048
    hop_length: int = 512

    def compute(self, signal: AudioSignal) -> Spectrogram:
        sr = signal.sample_rate_hz
        stft = librosa.stft(
            signal.samples,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window="hann",
        )
        power_db = librosa.amplitude_to_db(np.abs(stft), ref=np.max)
        freq_hz = librosa.fft_frequencies(sr=sr, n_fft=self.n_fft)
        n_frames = power_db.shape[1]
        time_s = librosa.frames_to_time(
            np.arange(n_frames), sr=sr, hop_length=self.hop_length
        )
        return Spectrogram(
            power_db=power_db.astype(np.float64),
            time_s=time_s.astype(np.float64),
            freq_hz=freq_hz.astype(np.float64),
            source="librosa",
        )

@dataclass(frozen=True, slots=True)
class LibrosaMelSpectrogramComputer:
                                                            
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    f_min_hz: float = 0.0
    f_max_hz: float | None = None

    def compute(self, signal: AudioSignal) -> MelSpectrogram:
        sr = signal.sample_rate_hz
        f_max = float(self.f_max_hz) if self.f_max_hz is not None else None

        mel_s = librosa.feature.melspectrogram(
            y=signal.samples,
            sr=sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.f_min_hz,
            fmax=f_max,
        )
        mel_db = librosa.power_to_db(mel_s, ref=np.max)
        n_frames = mel_db.shape[1]
        time_s = librosa.frames_to_time(
            np.arange(n_frames), sr=sr, hop_length=self.hop_length
        )
        mel_freq_hz = librosa.mel_frequencies(
            n_mels=self.n_mels, fmin=self.f_min_hz, fmax=f_max or sr / 2.0
        )
        return MelSpectrogram(
            mel_db=mel_db.astype(np.float64),
            time_s=time_s.astype(np.float64),
            mel_freq_hz=mel_freq_hz.astype(np.float64),
            n_mels=self.n_mels,
            source="librosa",
        )
