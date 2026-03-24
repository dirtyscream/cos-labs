from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from project.domain.signal.signal import Signal


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FilterCoefficients:
    b: FloatArray
    a: FloatArray

    def __post_init__(self) -> None:
        object.__setattr__(self, "b", np.asarray(self.b, dtype=np.float64).copy())
        object.__setattr__(self, "a", np.asarray(self.a, dtype=np.float64).copy())
        if self.b.ndim != 1 or self.a.ndim != 1:
            raise ValueError("FilterCoefficients must be 1D arrays")
        if self.a.size == 0 or not np.isfinite(self.a[0]) or self.a[0] == 0.0:
            raise ValueError("Invalid denominator coefficients")


class BaseFilter(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def sample_rate_hz(self) -> int: ...

    @abstractmethod
    def coefficients(self) -> FilterCoefficients: ...

    @abstractmethod
    def apply_array(self, x: FloatArray) -> FloatArray: ...

    def apply(self, signal: Signal) -> Signal:
        if signal.sample_rate_hz != self.sample_rate_hz:
            raise ValueError("Sample rate mismatch")
        return signal.with_samples(self.apply_array(signal.samples))

    def impulse_response(self, length: int) -> FloatArray:
        if length <= 0:
            raise ValueError("length must be positive")
        x = np.zeros(int(length), dtype=np.float64)
        x[0] = 1.0
        return self.apply_array(x)

