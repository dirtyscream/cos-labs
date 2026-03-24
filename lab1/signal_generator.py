import numpy as np
from typing import List, Tuple


def generate_organ_signal(
    amplitudes: List[float],
    fundamental_frequency: float,
    harmonics: List[int],
    phase: float,
    duration: float,
    sample_rate: int
) -> Tuple[np.ndarray, np.ndarray]:
    time_array = np.arange(0, duration, 1.0 / sample_rate)
    signal = np.zeros_like(time_array, dtype=float)

    for amplitude, harmonic_multiplier in zip(amplitudes, harmonics):
        frequency = harmonic_multiplier * fundamental_frequency
        signal += amplitude * \
            np.sin(2 * np.pi * frequency * time_array + phase)

    return time_array, signal
