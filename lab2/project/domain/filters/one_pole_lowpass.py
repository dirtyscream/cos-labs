from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from project.domain.filters.base import BaseFilter, FilterCoefficients


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class OnePoleLowPassFilter(BaseFilter):
    sample_rate_hz: int
    cutoff_hz: float = 350.0

    @property
    def name(self) -> str:
        return "iir_one_pole_lowpass"

    def _alpha(self) -> float:
        if self.cutoff_hz <= 0.0:
            raise ValueError("cutoff_hz must be positive")
        return float(np.exp((-2.0 * np.pi * float(self.cutoff_hz)) / float(self.sample_rate_hz)))

    def coefficients(self) -> FilterCoefficients:
        alpha = self._alpha()
        b = np.array([1.0 - alpha], dtype=np.float64)
        a = np.array([1.0, -alpha], dtype=np.float64)
        return FilterCoefficients(b=b, a=a)

    def apply_array(self, x: FloatArray) -> FloatArray:
        alpha = self._alpha()
        x = np.asarray(x, dtype=np.float64)
        y = np.empty_like(x, dtype=np.float64)
        y_prev = 0.0
        one_minus = 1.0 - alpha
        for n in range(int(x.shape[0])):
            y_prev = one_minus * float(x[n]) + alpha * y_prev
            y[n] = y_prev
        return y

