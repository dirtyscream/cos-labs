from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from project.domain.audio.signal import AudioSignal

@dataclass(frozen=True, slots=True)
class NoiseMixConfig:
    snr_values_db: tuple[float, ...] = (-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0)
    seed: int = 42

@dataclass(frozen=True, slots=True)
class NoiseMixResult:
    clean: AudioSignal
    noise: AudioSignal                                     
    noisy_signals: tuple[AudioSignal, ...]
    snr_values_db: tuple[float, ...]

def _repeat_to_length(arr: np.ndarray, length: int) -> np.ndarray:
                                                                      
    reps = int(np.ceil(length / len(arr)))
    return np.tile(arr, reps)[:length]

def mix_at_snr(
    clean: AudioSignal,
    noise: AudioSignal,
    target_snr_db: float,
) -> tuple[AudioSignal, AudioSignal]:
       
    n = clean.n_samples
    noise_arr = _repeat_to_length(noise.samples, n)

    clean_power = float(np.mean(clean.samples ** 2))
    noise_power = float(np.mean(noise_arr ** 2))

    if noise_power == 0.0:
        raise ValueError("Noise signal has zero power")
    if clean_power == 0.0:
        raise ValueError("Clean signal has zero power")

    desired_noise_power = clean_power / (10.0 ** (target_snr_db / 10.0))
    scale = float(np.sqrt(desired_noise_power / noise_power))
    scaled_noise = noise_arr * scale
    mixed = clean.samples + scaled_noise

    tag = f"snr{target_snr_db:+.0f}dB"
    noisy_signal = AudioSignal(samples=mixed, sample_rate_hz=clean.sample_rate_hz, name=f"{clean.name}_{tag}")
    noise_signal = AudioSignal(samples=scaled_noise, sample_rate_hz=clean.sample_rate_hz, name=f"noise_{tag}")
    return noisy_signal, noise_signal

def mix_noise(
    clean: AudioSignal,
    noise: AudioSignal,
    cfg: NoiseMixConfig,
) -> NoiseMixResult:
                                                                         
    noisy_list: list[AudioSignal] = []
    for snr in cfg.snr_values_db:
        noisy, _ = mix_at_snr(clean, noise, snr)
        noisy_list.append(noisy)

    return NoiseMixResult(
        clean=clean,
        noise=noise,
        noisy_signals=tuple(noisy_list),
        snr_values_db=cfg.snr_values_db,
    )
