from __future__ import annotations

from typing import Protocol

from project.domain.audio.signal import AudioSignal
from project.domain.metrics.metrics import QualityMetrics

class MetricsEvaluator(Protocol):
    def evaluate(self, clean: AudioSignal, degraded: AudioSignal, label: str) -> QualityMetrics: ...
