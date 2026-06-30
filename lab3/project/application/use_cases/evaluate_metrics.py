from __future__ import annotations

from dataclasses import dataclass

from project.application.ports.metrics import MetricsEvaluator
from project.domain.audio.signal import AudioSignal
from project.domain.metrics.metrics import QualityMetrics

@dataclass(frozen=True, slots=True)
class MetricsReport:
    rows: tuple[QualityMetrics, ...]

    def as_table(self) -> list[dict[str, object]]:
        return [r.as_row() for r in self.rows]

def evaluate_metrics(
    clean: AudioSignal,
    degraded_signals: list[tuple[str, AudioSignal]],
    evaluator: MetricsEvaluator,
) -> MetricsReport:
                                                                                   
    rows: list[QualityMetrics] = []
    for label, degraded in degraded_signals:
        rows.append(evaluator.evaluate(clean=clean, degraded=degraded, label=label))
    return MetricsReport(rows=tuple(rows))
