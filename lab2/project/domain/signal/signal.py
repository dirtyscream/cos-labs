from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Signal:
    samples: FloatArray
    sample_rate_hz: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "samples", np.asarray(self.samples, dtype=np.float64).copy())
        if self.samples.ndim != 1:
            raise ValueError("Signal.samples must be 1D")
        if self.sample_rate_hz <= 0:
            raise ValueError("Signal.sample_rate_hz must be positive")

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration_s(self) -> float:
        return float(self.n_samples) / float(self.sample_rate_hz)

    def time_axis_s(self) -> FloatArray:
        return np.arange(self.n_samples, dtype=np.float64) / float(self.sample_rate_hz)

    def with_samples(self, samples: FloatArray) -> Signal:
        return Signal(samples=samples, sample_rate_hz=self.sample_rate_hz)

    def peak_abs(self) -> float:
        if self.n_samples == 0:
            return 0.0
        return float(np.max(np.abs(self.samples)))

    def normalized(self, peak: float = 0.999) -> Signal:
        current = self.peak_abs()
        if current <= 0.0:
            return self
        scale = peak / current
        return self.with_samples(self.samples * scale)

    def clipped(self, lo: float = -1.0, hi: float = 1.0) -> Signal:
        return self.with_samples(np.clip(self.samples, lo, hi))

