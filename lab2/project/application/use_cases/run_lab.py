from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from project.application.ports.plotting import FilterFrequencyResponse, LabPlotsData
from project.application.use_cases.add_noise import NoiseConfig, add_noise
from project.application.use_cases.fft import magnitude_to_db, rfft_magnitude
from project.domain.filters.base import BaseFilter
from project.domain.filters.fir_bandpass import FIRBandPassFilter
from project.domain.filters.moving_average_recursive import MovingAverageRecursiveFilter
from project.domain.filters.one_pole_lowpass import OnePoleLowPassFilter
from project.domain.signal.signal import Signal


@dataclass(frozen=True, slots=True)
class LabConfig:
    impulse_response_n_fft: int = 8192
    noise: NoiseConfig = NoiseConfig()


@dataclass(frozen=True, slots=True)
class LabResult:
    data: LabPlotsData
    filters: tuple[BaseFilter, ...]


def _filter_frequency_response(filter_: BaseFilter, n_fft: int) -> FilterFrequencyResponse:
    impulse = filter_.impulse_response(n_fft)
    spectrum = rfft_magnitude(impulse, filter_.sample_rate_hz, n_fft)
    db = magnitude_to_db(spectrum.magnitude)
    return FilterFrequencyResponse(name=filter_.name, freq_hz=spectrum.freq_hz, magnitude_db=db)


def run_lab(original: Signal, cfg: LabConfig) -> LabResult:
    noisy = add_noise(original, cfg.noise)

    moving = MovingAverageRecursiveFilter(sample_rate_hz=original.sample_rate_hz, window_size=159)
    fir = FIRBandPassFilter(
        sample_rate_hz=original.sample_rate_hz,
        f1_hz=200.0,
        f2_hz=800.0,
        order=151,
    )
    iir = OnePoleLowPassFilter(sample_rate_hz=original.sample_rate_hz, cutoff_hz=350.0)

    moving_out = moving.apply(noisy)
    fir_out = fir.apply(noisy)
    iir_out = iir.apply(noisy)

    n_fft = int(cfg.impulse_response_n_fft)
    n_fft = int(2 ** int(np.ceil(np.log2(max(256, n_fft)))))
    responses = (
        _filter_frequency_response(moving, n_fft),
        _filter_frequency_response(fir, n_fft),
        _filter_frequency_response(iir, n_fft),
    )
    data = LabPlotsData(
        original=original,
        noisy=noisy,
        moving_average=moving_out,
        fir_bandpass=fir_out,
        iir_lowpass=iir_out,
        responses=responses,
    )
    return LabResult(data=data, filters=(moving, fir, iir))

