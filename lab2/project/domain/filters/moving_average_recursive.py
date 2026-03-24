from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from project.domain.filters.base import BaseFilter, FilterCoefficients


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class MovingAverageRecursiveFilter(BaseFilter):
    sample_rate_hz: int
    window_size: int = 159

    @property
    def name(self) -> str:
        return "moving_average_recursive"

    def coefficients(self) -> FilterCoefficients:
        m = int(self.window_size)
        b = np.zeros(m + 1, dtype=np.float64)
        b[0] = 1.0 / float(m)
        b[m] = -1.0 / float(m)
        a = np.array([1.0, -1.0], dtype=np.float64)
        return FilterCoefficients(b=b, a=a)

    def apply_array(self, x: FloatArray) -> FloatArray:
        m = int(self.window_size)
        if m <= 0:
            raise ValueError("window_size must be positive")
        x = np.asarray(x, dtype=np.float64)
        y = np.empty_like(x, dtype=np.float64)
        buf = np.zeros(m, dtype=np.float64)
        idx = 0
        y_prev = 0.0
        inv_m = 1.0 / float(m)
        for n in range(int(x.shape[0])):
            x_n = float(x[n])
            x_old = float(buf[idx])
            buf[idx] = x_n
            idx += 1
            if idx == m:
                idx = 0
            y_prev = y_prev + (x_n - x_old) * inv_m
            y[n] = y_prev
        return y

