   

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from project.domain.audio.signal import AudioSignal
from project.domain.metrics.metrics import QualityMetrics

_EPS = 1e-10

                                                                             
                             
                                                                             

def snr_db(clean: np.ndarray, degraded: np.ndarray) -> float:
       
    signal_power = float(np.sum(clean ** 2))
    noise_power = float(np.sum((degraded - clean) ** 2))
    if noise_power < _EPS:
        return float("inf")
    return float(10.0 * np.log10(signal_power / noise_power))

def sdr_db(clean: np.ndarray, degraded: np.ndarray) -> float:
       
    signal_power = float(np.sum(clean ** 2))
    distortion_power = float(np.sum((degraded - clean) ** 2))
    if distortion_power < _EPS:
        return float("inf")
    return float(10.0 * np.log10(signal_power / distortion_power))

def si_sdr_db(clean: np.ndarray, degraded: np.ndarray) -> float:
       
    clean_energy = float(np.sum(clean ** 2))
    if clean_energy < _EPS:
        return float("-inf")

    dot = float(np.dot(degraded, clean))
    scale = dot / clean_energy
    s_target = scale * clean
    e_noise = degraded - s_target

    target_power = float(np.sum(s_target ** 2))
    noise_power = float(np.sum(e_noise ** 2))
    if noise_power < _EPS:
        return float("inf")
    return float(10.0 * np.log10(target_power / noise_power))

                                                                             
                                    
                                                                             

@dataclass(frozen=True, slots=True)
class CustomMetricsEvaluator:
       

    def evaluate(
        self, clean: AudioSignal, degraded: AudioSignal, label: str
    ) -> QualityMetrics:
        if clean.sample_rate_hz != degraded.sample_rate_hz:
            raise ValueError(
                f"Sample-rate mismatch: clean={clean.sample_rate_hz} "
                f"vs degraded={degraded.sample_rate_hz}"
            )
        n = min(clean.n_samples, degraded.n_samples)
        s = clean.samples[:n]
        s_hat = degraded.samples[:n]

        return QualityMetrics(
            label=label,
            snr_db=snr_db(s, s_hat),
            sdr_db=sdr_db(s, s_hat),
            si_sdr_db=si_sdr_db(s, s_hat),
        )
