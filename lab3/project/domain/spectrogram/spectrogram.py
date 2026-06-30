from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

@dataclass(frozen=True, slots=True)
class Spectrogram:

    power_db: FloatArray
    time_s: FloatArray
    freq_hz: FloatArray
    source: str = ""

    def __post_init__(self) -> None:
        for attr in ("power_db", "time_s", "freq_hz"):
            object.__setattr__(self, attr, np.asarray(getattr(self, attr), dtype=np.float64).copy())
        if self.power_db.ndim != 2:
            raise ValueError("power_db must be 2-D (n_freqs × n_frames)")

@dataclass(frozen=True, slots=True)
class MelSpectrogram:

    mel_db: FloatArray
    time_s: FloatArray
    mel_freq_hz: FloatArray
    n_mels: int
    source: str = ""

    def __post_init__(self) -> None:
        for attr in ("mel_db", "time_s", "mel_freq_hz"):
            object.__setattr__(self, attr, np.asarray(getattr(self, attr), dtype=np.float64).copy())
        if self.mel_db.ndim != 2:
            raise ValueError("mel_db must be 2-D (n_mels × n_frames)")
        if self.mel_db.shape[0] != self.n_mels:
            raise ValueError("mel_db first dimension must equal n_mels")
