from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

@dataclass(frozen=True, slots=True)
class AudioSignal:
                                                     

    samples: FloatArray
    sample_rate_hz: int
    name: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "samples", np.asarray(self.samples, dtype=np.float64).copy())
        if self.samples.ndim != 1:
            raise ValueError("AudioSignal.samples must be 1-D")
        if self.sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")

                                                                        
                        
                                                                        

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.sample_rate_hz

    def time_axis_s(self) -> FloatArray:
        return np.arange(self.n_samples, dtype=np.float64) / self.sample_rate_hz

                                                                        
                                            
                                                                        

    def with_samples(self, samples: FloatArray) -> AudioSignal:
        return AudioSignal(samples=samples, sample_rate_hz=self.sample_rate_hz, name=self.name)

    def normalized(self, peak: float = 0.999) -> AudioSignal:
        current = float(np.max(np.abs(self.samples)))
        if current <= 0.0:
            return self
        return self.with_samples(self.samples * (peak / current))

    def trimmed(self, length: int) -> AudioSignal:
        return self.with_samples(self.samples[:length])

    def zero_padded(self, length: int) -> AudioSignal:
        if self.n_samples >= length:
            return self.trimmed(length)
        pad = np.zeros(length - self.n_samples, dtype=np.float64)
        return self.with_samples(np.concatenate([self.samples, pad]))

    def resampled(self, target_sr: int) -> AudioSignal:
        import librosa

        if self.sample_rate_hz == target_sr:
            return self
        data = librosa.resample(self.samples, orig_sr=self.sample_rate_hz, target_sr=target_sr)
        return AudioSignal(samples=data, sample_rate_hz=target_sr, name=self.name)
