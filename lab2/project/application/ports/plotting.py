from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from project.domain.signal.signal import Signal


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FilterFrequencyResponse:
    name: str
    freq_hz: FloatArray
    magnitude_db: FloatArray


@dataclass(frozen=True, slots=True)
class LabPlotsData:
    original: Signal
    noisy: Signal
    moving_average: Signal
    fir_bandpass: Signal
    iir_lowpass: Signal
    responses: tuple[FilterFrequencyResponse, ...]


class Plotter(Protocol):
    def plot_lab(self, data: LabPlotsData, output_path: str | None, show: bool) -> None: ...

