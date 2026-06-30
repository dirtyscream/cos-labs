from __future__ import annotations

from typing import Protocol

from project.domain.audio.signal import AudioSignal
from project.domain.features.features import SpectralFeatures

class FeatureExtractor(Protocol):
    def extract(self, signal: AudioSignal) -> SpectralFeatures: ...
