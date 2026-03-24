from __future__ import annotations

import numpy as np

from project.domain.signal.signal import Signal


def generate_c4_sine(
    *,
    duration_s: float,
    sample_rate_hz: int,
    frequency_hz: float = 262.0,
    amplitude: float = 0.6,
) -> Signal:
    if duration_s <= 0.0:
        raise ValueError("duration_s must be positive")
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    n = int(round(duration_s * float(sample_rate_hz)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate_hz)
    x = float(amplitude) * np.sin(2.0 * np.pi * float(frequency_hz) * t)
    return Signal(samples=x.astype(np.float64, copy=False), sample_rate_hz=sample_rate_hz)

