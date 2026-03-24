from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Spectrum:
    freq_hz: FloatArray
    magnitude: FloatArray


def rfft_magnitude(x: FloatArray, sample_rate_hz: int, n_fft: int) -> Spectrum:
    if n_fft <= 0:
        raise ValueError("n_fft must be positive")
    x = np.asarray(x, dtype=np.float64)
    freq = np.fft.rfftfreq(int(n_fft), d=1.0 / float(sample_rate_hz)).astype(np.float64, copy=False)
    spec = np.fft.rfft(x, n=int(n_fft))
    mag = np.abs(spec).astype(np.float64, copy=False)
    return Spectrum(freq_hz=freq, magnitude=mag)


def magnitude_to_db(magnitude: FloatArray, floor: float = 1e-12) -> FloatArray:
    magnitude = np.asarray(magnitude, dtype=np.float64)
    return (20.0 * np.log10(np.maximum(magnitude, float(floor)))).astype(np.float64, copy=False)

