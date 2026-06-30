from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from project.domain.audio.signal import AudioSignal

@dataclass(frozen=True, slots=True)
class SoundfileAudioRepository:
       

    target_sample_rate_hz: int = 22050

    def load(self, path: str) -> AudioSignal:
        data, sr = sf.read(path, dtype="float64", always_2d=True)
                     
        samples: np.ndarray = data.mean(axis=1)
        name = Path(path).stem
        signal = AudioSignal(samples=samples, sample_rate_hz=int(sr), name=name)
        if sr != self.target_sample_rate_hz:
            signal = signal.resampled(self.target_sample_rate_hz)
        return signal

    def save(self, path: str, signal: AudioSignal) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        sf.write(path, signal.samples, signal.sample_rate_hz, subtype="PCM_16")
