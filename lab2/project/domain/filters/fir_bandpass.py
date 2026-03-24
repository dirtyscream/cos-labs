from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from project.domain.filters.base import BaseFilter, FilterCoefficients


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FIRBandPassFilter(BaseFilter):
    sample_rate_hz: int
    f1_hz: float = 200.0
    f2_hz: float = 800.0
    order: int = 151

    @property
    def name(self) -> str:
        return "fir_bandpass_hann"

    def coefficients(self) -> FilterCoefficients:
        m = int(self.order)
        if m <= 0:
            raise ValueError("order must be positive")
        if self.f1_hz <= 0.0 or self.f2_hz <= 0.0 or self.f2_hz <= self.f1_hz:
            raise ValueError("Invalid band edges")
        fs = float(self.sample_rate_hz)
        f1 = float(self.f1_hz) / fs
        f2 = float(self.f2_hz) / fs

        n = np.arange(m + 1, dtype=np.float64)
        center = float(m) / 2.0

        h_ideal = (2.0 * f2) * np.sinc(2.0 * f2 * (n - center)) - (2.0 * f1) * np.sinc(
            2.0 * f1 * (n - center)
        )
        w = 0.5 - 0.5 * np.cos((2.0 * np.pi * n) / float(m))
        h = h_ideal * w

        f_ref_hz = 0.5 * (float(self.f1_hz) + float(self.f2_hz))
        w_ref = 2.0 * np.pi * f_ref_hz / fs
        h_resp = np.sum(h * np.exp(-1j * w_ref * n))
        scale = float(np.abs(h_resp))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        h = h / scale

        return FilterCoefficients(b=h.astype(np.float64, copy=False), a=np.array([1.0], dtype=np.float64))

    def apply_array(self, x: FloatArray) -> FloatArray:
        b = self.coefficients().b
        x = np.asarray(x, dtype=np.float64)
        full = np.convolve(x, b, mode="full")
        return full[: x.size].astype(np.float64, copy=False)
