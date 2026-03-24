from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from project.domain.signal.signal import Signal


@dataclass(frozen=True, slots=True)
class NoiseConfig:
    white_noise_std: float = 0.08
    high_freq_sine_hz: float = 6000.0
    high_freq_sine_amplitude: float = 0.05
    high_freq_random_std: float = 0.03
    seed: int = 0


def add_noise(signal: Signal, cfg: NoiseConfig) -> Signal:
    rng = np.random.default_rng(int(cfg.seed))
    x = signal.samples
    n = x.size
    t = np.arange(n, dtype=np.float64) / float(signal.sample_rate_hz)
    white = rng.normal(loc=0.0, scale=float(cfg.white_noise_std), size=n).astype(np.float64, copy=False)
    hf_sine = float(cfg.high_freq_sine_amplitude) * np.sin(2.0 * np.pi * float(cfg.high_freq_sine_hz) * t)
    hf_rand = rng.normal(loc=0.0, scale=float(cfg.high_freq_random_std), size=n).astype(np.float64, copy=False)
    noisy = x + white + hf_sine + hf_rand
    return signal.with_samples(noisy).clipped()

