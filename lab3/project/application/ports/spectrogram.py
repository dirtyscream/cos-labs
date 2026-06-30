from __future__ import annotations

from typing import Protocol

from project.domain.audio.signal import AudioSignal
from project.domain.spectrogram.spectrogram import MelSpectrogram, Spectrogram

class SpectrogramComputer(Protocol):
    def compute(self, signal: AudioSignal) -> Spectrogram: ...

class MelSpectrogramComputer(Protocol):
    def compute(self, signal: AudioSignal) -> MelSpectrogram: ...
